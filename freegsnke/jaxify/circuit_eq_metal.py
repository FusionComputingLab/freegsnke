import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .GSstaticsolver import Greens
from .implicit_euler import implicit_euler_solver
from .normal_modes import mode_decomposition


class metal_currents(eqx.Module):
    """Sets up framework for all metal currents. Calculates residuals of full
    nonlinear circuit equation. Sets up to solve metal circuit equation for
    vacuum shots.

    Parameters
    ----------

    flag_vessel_eig : bool
        Flag to use vessel eigenmodes.
    flag_plasma : bool
        Whether to include plasma in circuit equation. If True, plasma_grids
        must be provided.
    plasma_pts : freegsnke.limiter_handler.plasma_pts
        Domain points in the solution domain (inside the limiter). Defaults to None.
    max_mode_frequency : float
        Maximum frequency of vessel eigenmodes to include in circuit equation.
        Defaults to 1.
    max_internal_timestep : float
        Maximum internal timestep for implicit euler solver. Defaults to .0001.
    full_timestep : float
        Full timestep for implicit euler solver. Defaults to .0001.
    """

    Mey_matrix: jax.Array
    max_internal_timestep: float
    full_timestep: float
    max_mode_frequency: float
    empty_U: jax.Array
    n_coils: int
    n_active_coils: int
    n_independent_vars: int
    solver: eqx.Module
    plasma_pts: jax.Array
    selected_modes_mask: jax.Array
    P: jax.Array
    Pm1: jax.Array
    Lambdam1: jax.Array
    Rm1: jax.Array
    rm1l_non_symm: jax.Array
    coil_resist: jax.Array
    active_coil_resistances: jax.Array
    coil_self_ind: jax.Array
    normal_modes: eqx.Module

    def __init__(
        self,
        eq,
        flag_vessel_eig,
        flag_plasma,
        max_mode_frequency,
        max_internal_timestep,
        full_timestep,
        selected_modes_mask=None,
        mode_coupling_masks=None,
        fixed_n_passive_modes=None,
        plasma_pts=None,
        coil_resist=None,
        coil_self_ind=None,
        verbose=True,
    ):

        self.n_coils = eq.tokamak.n_coils
        self.n_active_coils = eq.tokamak.n_active_coils

        # prepare resistance and inductance data
        if coil_resist is not None:
            if len(coil_resist) != self.n_coils:
                raise ValueError(
                    "Resistance vector provided is not compatible with machine description"
                )
            self.coil_resist = coil_resist
        else:
            self.coil_resist = jnp.asarray(eq.tokamak.coil_resist)

        self.Rm1 = 1.0 / self.coil_resist
        self.active_coil_resistances = self.coil_resist[: self.n_active_coils]

        # prepare inductance data
        if coil_self_ind is not None:
            if np.size(coil_self_ind) != self.n_coils**2:
                raise ValueError(
                    "Mutual inductance matrix provided is not compatible with machine description"
                )
            self.coil_self_ind = jnp.asarray(coil_self_ind)
        else:
            self.coil_self_ind = jnp.asarray(eq.tokamak.coil_self_ind)

        self.build_rm1l()

        self.max_internal_timestep = max_internal_timestep
        self.full_timestep = full_timestep

        if flag_vessel_eig:
            # builds mode decomposition
            self.normal_modes = mode_decomposition(
                coil_resist=self.coil_resist,
                coil_self_ind=self.coil_self_ind,
                n_coils=self.n_coils,
                n_active_coils=self.n_active_coils,
            )
            self.max_mode_frequency = max_mode_frequency
            self.initialize_for_eig(
                selected_modes_mask, mode_coupling_masks, verbose, fixed_n_passive_modes
            )

        else:
            self.max_mode_frequency = 0.0
            self.initialize_for_no_eig()

        if flag_plasma:
            self.plasma_pts = jnp.asarray(plasma_pts)
            self.Mey_matrix = self.Mey(eq)

        # Dummy voltage vector
        self.empty_U = jnp.zeros(self.n_coils)

    def build_rm1l(
        self,
    ):
        # active + passive
        self.rm1l_non_symm = jnp.diag(self.coil_resist**-1.0) @ self.coil_self_ind

    def make_selected_mode_mask_from_max_freq(self):
        """Creates a mask for the vessel normal modes to include in the circuit
        equation based on the maximum frequency of the modes.
        """
        # this is for passives alone
        selected_modes_mask = self.normal_modes.w_passive < self.max_mode_frequency
        freq_only_number = np.sum(selected_modes_mask)

        # selected_modes_mask = [True,...,True, False,...,False]
        # this includes the actives too
        selected_modes_mask = np.concatenate(
            (np.ones(self.n_active_coils).astype(bool), selected_modes_mask)
        )
        self.n_independent_vars = np.sum(selected_modes_mask)
        self.selected_modes_mask = jnp.asarray(selected_modes_mask)
        # if verbose:
        print(f"   Active coils")
        print(
            f"      total selected = {self.n_active_coils} (out of {self.n_active_coils})"
        )
        print(f"   Passive structures")
        print(
            f"      {freq_only_number} selected with characteristic timescales larger than 'max_mode_frequency'"
        )

    def make_selected_mode_mask(
        self,
        mode_coupling_masks: tuple[np.ndarray, np.ndarray] | None,
        verbose: bool,
        fixed_n_passive_modes: int | None = None,
    ) -> None:
        """
        Build selection mask for vessel normal modes used in circuit equations.

        This method selects which passive structure eigenmodes are included in the
        reduced-order circuit model based on a frequency cutoff and optional
        plasma-coupling criteria.

        Active coil variables are always included. Passive vessel modes are selected
        in one of two ways:

        - if `fixed_n_passive_modes` is provided, retain exactly that many modes,
          starting with the lowest-frequency (longest-timescale) modes;
        - otherwise, apply `self.max_mode_frequency` and then, if provided, the
          plasma-coupling inclusion and exclusion masks.

        Coupling masks describe the plasma response at the equilibrium where they
        were calculated. If the plasma is expected to move or change shape
        substantially, the retained modes should be validated at representative
        equilibria or selected using equilibrium-independent timescale criteria.

        Parameters
        ----------
        mode_coupling_masks : tuple[np.ndarray, np.ndarray] or None
            Optional pair of boolean masks used to:

            - reintroduce strongly coupled modes
            - remove weakly coupled modes

            These masks are local to the equilibrium used to calculate them.
        verbose : bool
            If True, print diagnostic information about mode selection.
        fixed_n_passive_modes : int or None, optional
            If provided, retain exactly this many lowest-frequency passive modes.
            `mode_coupling_masks` must be None in this mode.

        Raises
        ------
        ValueError
            If `fixed_n_passive_modes` is combined with `mode_coupling_masks`, or
            lies outside the range zero to the number of passive modes.

        Notes
        -----
        Updates the attributes `self.selected_modes_mask` and
        `self.n_independent_vars`.
        """
        if fixed_n_passive_modes is not None:
            if mode_coupling_masks is not None:
                raise ValueError(
                    "fixed_n_passive_modes cannot be combined with coupling masks."
                )
            n_passive_modes = self.n_coils - self.n_active_coils
            if not 0 <= fixed_n_passive_modes <= n_passive_modes:
                raise ValueError(
                    "fixed_n_passive_modes must be between zero and the number "
                    f"of passive modes ({n_passive_modes}); received "
                    f"{fixed_n_passive_modes}."
                )
            selected_modes_mask = np.zeros(n_passive_modes, dtype=bool)
            selected_modes_mask[:fixed_n_passive_modes] = True
        else:
            selected_modes_mask = self.normal_modes.w_passive < self.max_mode_frequency
        freq_only_number = np.sum(selected_modes_mask)

        # selected_modes_mask = [True,...,True, False,...,False]
        # this includes the actives too
        selected_modes_mask_1 = np.concatenate(
            (np.ones(self.n_active_coils).astype(bool), selected_modes_mask)
        )
        if verbose:
            print(f"   Active coils")
            print(
                f"      total selected = {self.n_active_coils} (out of {self.n_active_coils})"
            )
            print(f"   Passive structures")
            if fixed_n_passive_modes is None:
                print(f"      {freq_only_number} selected below 'max_mode_frequency'")
            else:
                print(
                    f"      {freq_only_number} lowest-frequency "
                    "(longest-timescale) modes selected"
                )

        if mode_coupling_masks is not None:
            # reintroduce modes that couple strongly
            selected_modes_mask_1 = (
                selected_modes_mask_1 + mode_coupling_masks[0]
            ).astype(bool)
            freq_and_thresh_number = np.sum(selected_modes_mask_1)
            if verbose:
                print(
                    f"      {freq_and_thresh_number - (freq_only_number + self.n_active_coils)} recovered that couple with the plasma more than 'threshold_dIy_dI'"
                )

            # exclude modes that do not couple enough
            selected_modes_mask_1 = (
                selected_modes_mask_1 * mode_coupling_masks[1]
            ).astype(bool)
            final_number = np.sum(selected_modes_mask_1)
            if verbose:
                print(
                    f"      {freq_and_thresh_number - final_number} removed that couple with the plasma less than 'min_dIy_dI'"
                )
                print(
                    f"      total selected = {final_number - self.n_active_coils} (out of {self.n_coils - self.n_active_coils})"
                )
                print(
                    f"   Total number of modes = {final_number} ({self.n_active_coils} active coils + {final_number - self.n_active_coils} passive structures)"
                )

        self.selected_modes_mask = jnp.array(selected_modes_mask_1)
        self.n_independent_vars = np.sum(self.selected_modes_mask)

    def initialize_for_eig(
        self, selected_modes_mask, mode_coupling_masks, verbose, fixed_n_passive_modes
    ):
        """Initializes the metal currents object for the case where vessel
        eigenmodes are used.

        Parameters
        ----------
        selected_modes_mask : np.ndarray
            Mask for the vessel normal modes to include in the circuit equation.
        """
        if selected_modes_mask is None:
            # this is the case when mode_coupling_masks are used to build self.selected_modes_mask
            self.make_selected_mode_mask(
                mode_coupling_masks,
                verbose,
                fixed_n_passive_modes=fixed_n_passive_modes,
            )
            # Pmatrix is the full matrix that changes the basis in the current space
            # from the normal modes Id (for diagonal) to the metal currents I:
            # I = Pmatrix Id
            # And also
            # Id = Pmatrixm1 I
            # Therefore, taking the truncation into account:
            self.P = self.normal_modes.Pmatrix[:, self.selected_modes_mask]
            self.Pm1 = self.normal_modes.Pmatrix_inverse[self.selected_modes_mask]
        elif selected_modes_mask is False:
            # this is to include ALL modes
            self.selected_modes_mask = jnp.ones(self.n_coils).astype(bool)
            self.n_independent_vars = np.sum(self.selected_modes_mask)
            self.P = self.normal_modes.Pmatrix[:, self.selected_modes_mask]
            self.Pm1 = self.normal_modes.Pmatrix_inverse[self.selected_modes_mask]

        # Equation is Lambda**(-1)Iddot + I = F
        # where Lambda is such that Lambda**(-1) = Rm1 M
        # Note Lambda is not diagonal because of active/passive mode coupling
        # although the modes of used for the passive structures diagonalise the isolated dynamics of the walls
        self.Lambdam1 = self.Pm1 @ (self.rm1l_non_symm @ self.P)

        # Equation is MIdot + I = F
        self.solver = implicit_euler_solver(
            Mmatrix=self.Lambdam1,
            Rmatrix=jnp.eye(self.n_independent_vars),
            max_internal_timestep=self.max_internal_timestep,
            full_timestep=self.full_timestep,
        )

    def initialize_for_no_eig(self):
        """Initializes the metal currents object for the case where vessel
        eigenmodes are not used."""
        self.n_independent_vars = self.n_coils
        # self.Mm1 = jnp.asarray(normal_modes.Mm1)
        # self.R = np.diag(machine_config.coil_resist)
        # self.Rm1 = 1 / machine_config.coil_resist  # it's a vector!
        # self.Mm1R = self.Mm1 @ self.R
        # self.Rm1M = np.diag(1 / machine_config.coil_resist) @ self.M

        # Equation is Mmatrix Idot + Rmatrix I = F
        self.solver = implicit_euler_solver(
            Mmatrix=self.coil_self_ind,
            Rmatrix=jnp.diag(self.coil_resist),
            max_internal_timestep=self.max_internal_timestep,
            full_timestep=self.full_timestep,
        )
        self.P = None
        self.Pm1 = None
        self.Mey_matrix = None
        self.Lambdam1 = None
        self.selected_modes_mask = None

    # def reset_mode(
    #     self,
    #     flag_vessel_eig,
    #     flag_plasma,
    #     plasma_pts=None,
    #     max_mode_frequency=1,
    #     max_internal_timestep=0.0001,
    #     full_timestep=0.0001,
    # ):
    #     """Resets init inputs.

    #     Parameters
    #     ----------
    #     flag_vessel_eig : bool
    #         Flag to use vessel eigenmodes.
    #     flag_plasma : bool
    #         Whether to include plasma in circuit equation. If True, plasma_grids
    #         must be provided.
    #     plasma_grids : freegsnke.plasma_grids
    #         Plasma grids object. Defaults to None.
    #     max_mode_frequency : float
    #         Maximum frequency of vessel eigenmodes to include in circuit
    #         equation.
    #     max_internal_timestep : float
    #         Maximum internal timestep for implicit euler solver.
    #     full_timestep : float
    #         Full timestep for implicit euler solver.
    #     """
    #     control = self.max_internal_timestep != max_internal_timestep
    #     self.max_internal_timestep = max_internal_timestep

    #     control += self.full_timestep != full_timestep
    #     self.full_timestep = full_timestep

    #     control += flag_plasma != self.flag_plasma
    #     self.flag_plasma = flag_plasma

    #     if control * flag_plasma:
    #         self.plasma_pts = plasma_pts
    #         self.Mey_matrix = self.Mey()

    #     control += flag_vessel_eig != self.flag_vessel_eig
    #     self.flag_vessel_eig = flag_vessel_eig

    #     if flag_vessel_eig:
    #         control += max_mode_frequency != self.max_mode_frequency
    #         self.max_mode_frequency = max_mode_frequency
    #     if control * flag_vessel_eig:
    #         self.initialize_for_eig(self.selected_modes_mask)
    #     else:
    #         self.initialize_for_no_eig()

    # def forcing_term_eig_plasma(self, active_voltage_vec, Iydot):
    #     """Right-hand-side of circuit equation in eigenmode basis with plasma.

    #     Parameters
    #     ----------
    #     active_voltage_vec : np.ndarray
    #         Vector of active coil voltages.
    #     Iydot : np.ndarray
    #         Vector of rate of change of plasma currents.

    #     Returns
    #     -------
    #     all_Us : np.ndarray
    #         Voltages.
    #     """
    #     all_Us = jnp.zeros_like(self.empty_U)
    #     all_Us = all_Us.at[: self.n_active_coils].set(active_voltage_vec)
    #     all_Us -= self.Mey @ Iydot
    #     all_Us = jnp.dot(self.P.T, self.Rm1 * all_Us)
    #     return all_Us

    # def forcing_term_eig_no_plasma(self, active_voltage_vec, Iydot=0):
    #     """Right-hand-side of circuit equation in eigenmode basis without
    #     plasma.

    #     Parameters
    #     ----------
    #     active_voltage_vec : np.ndarray
    #         Vector of active coil voltages.
    #     Iydot : np.ndarray, optional
    #         This is not used.

    #     Returns
    #     -------
    #     all_Us : np.ndarray
    #         Voltages."""
    #     all_Us = self.empty_U.copy()
    #     all_Us[: self.n_active_coils] = active_voltage_vec
    #     all_Us = np.dot(self.Pm1, self.Rm1 * all_Us)
    #     return all_Us

    # def forcing_term_no_eig_plasma(self, active_voltage_vec, Iydot):
    #     """Right-hand-side of circuit equation in normal mode basis with plasma.

    #     Parameters
    #     ----------
    #     active_voltage_vec : np.ndarray
    #         Vector of active coil voltages.
    #     Iydot : np.ndarray
    #         Vector of rate of change of plasma currents.

    #     Returns
    #     -------
    #     all_Us : np.ndarray
    #         Voltages.
    #     """
    #     all_Us = self.empty_U.copy()
    #     all_Us[: self.n_active_coils] = active_voltage_vec
    #     all_Us -= jnp.dot(self.Mey, Iydot)
    #     return all_Us

    # def forcing_term_no_eig_no_plasma(self, active_voltage_vec, Iydot=0):
    #     """Right-hand-side of circuit equation in normal mode basis without
    #     plasma.

    #     Parameters
    #     ----------
    #     active_voltage_vec : np.ndarray
    #         Vector of active coil voltages.
    #     Iydot : np.ndarray, optional
    #         This is not used.

    #     Returns
    #     -------
    #     all_Us : np.ndarray
    #         Voltages.
    #     """
    #     all_Us = self.empty_U.copy()
    #     all_Us[: self.n_active_coils] = active_voltage_vec
    #     return all_Us

    def forcing_term(self, active_voltage_vec, Iydot=0):
        """Right-hand-side of circuit equation.

        Parameters
        ----------
        active_voltage_vec : np.ndarray
            Vector of active coil voltages.
        Iydot : np.ndarray, optional
            Vector of rate of change of plasma currents.

        Returns
        -------
        all_Us : np.ndarray
            RHS of circuit equation.
        """
        U_test = self.empty_U.at[: self.n_active_coils].set(active_voltage_vec)
        U_test = U_test - self.Mey_matrix @ Iydot
        all_Us = jnp.dot(self.Pm1, self.Rm1 * U_test)

        return all_Us

    def IvesseltoId(self, Ivessel):
        """
        Given the vector of currents in the metals, this returns Id,
        the vector of currents in the eigenmodes basis.

        Parameters
        ----------
        Ivessel : np.ndarray
            Vessel currents (all metals).

        Returns
        -------
        Id : np.ndarray
            Currents in the eigenmode basis.
        """

        return self.Pm1 @ Ivessel

    def IdtoIvessel(self, Id):
        """
        Given the vector of currents in the eigenmode basis, this returns Ivessel,
        the vector of currents in all the metals.

        Parameters
        ----------
        Id : np.ndarray
            Currents in the eigenmode basis.

        Returns
        -------
        Ivessel : np.ndarray
            Vessel currents (all metals).
        """

        return self.P @ Id

    def stepper(self, It, active_voltage_vec, Iydot=0):
        """Steps the circuit equation forward in time.

        Parameters
        ----------
        It : np.ndarray
            Currents at time t.
        active_voltage_vec : np.ndarray
            Vector of active coil voltages.
        Iydot : np.ndarray or float, optional
            Vector of rate of change of plasma currents. Defaults to 0.

        Returns
        -------
        It : np.ndarray
            Currents at time t+dt.
        """
        forcing = self.forcing_term(active_voltage_vec, Iydot)
        It = self.solver.full_stepper(It, forcing)
        return It

    def Mey(
        self,
        eq,
    ):
        """Calculates the matrix of mutual inductances between plasma grid points and all vessel coils

        Parameters
        ----------
        plasma_pts : np.ndarray
            Array with R and Z coordinates of all the points inside the limiter

        Returns
        -------
        Mey : np.ndarray
            Array of mutual inductances between plasma grid points and all vessel coils
        """
        coils_dict = eq.tokamak.coils_dict
        mey = np.zeros((eq.tokamak.n_coils, len(self.plasma_pts)))
        for j, labelj in enumerate(eq.tokamak.coils_list):
            greenm = Greens(
                self.plasma_pts[:, 0, np.newaxis],
                self.plasma_pts[:, 1, np.newaxis],
                coils_dict[labelj]["coords"][0][np.newaxis, :],
                coils_dict[labelj]["coords"][1][np.newaxis, :],
            )
            greenm *= coils_dict[labelj]["polarity"][np.newaxis, :]
            greenm *= coils_dict[labelj]["multiplier"][np.newaxis, :]
            mey[j] = np.sum(greenm, axis=-1)
        return jnp.asarray(2 * jnp.pi * mey)
