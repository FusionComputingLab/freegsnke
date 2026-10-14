"""
Implements the core non-linear solver for the evolutive GS problem. Also handles the linearised evolution capabilites.

Copyright 2025 UKAEA, UKRI-STFC, and The Authors, as per the COPYRIGHT and README files.

This file is part of FreeGSNKE.

FreeGSNKE is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Lesser General Public License for more details.

FreeGSNKE is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
  
You should have received a copy of the GNU Lesser General Public License
along with FreeGSNKE.  If not, see <http://www.gnu.org/licenses/>.   
"""

import warnings
from copy import deepcopy
from timeit import default_timer as timer

import equinox as eqx
import interpax as ix
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from . import nk_solver
from .circuit_eq_metal import metal_currents
from .GSstaticsolver import KrylovSolver, NKGSsolver
from .simplified_solve import simplified_solver_J1

# from .linear_solve import linear_solver
from .test_Myy import Myy_handler

# from freegs4e import bilinear_interpolation
# from freegs4e.gradshafranov import GreensBr, GreensdBrdz
# from scipy.signal import convolve2d


class nl_solver(eqx.Module):
    """
    Nonlinear solver for time-evolution of plasma equilibria and circuit dynamics.

    This class provides an interface to evolve both the linearised and nonlinear
    dynamic problems. It sets up plasma and metal circuit equations, handles vessel
    mode decomposition and selection, and enables coupled nonlinear simulation of
    plasma and machine dynamics.

    Main features
    -------------
    - Linear and nonlinear timestepping of equilibrium dynamics
    - Automatic timestep control based on growth rates
    - Passive vessel mode decomposition and mode selection
    - Coupling to FreeGSNKE profiles and equilibria
    - Support for regularization in nonlinear solves
    - Interfaces to Newton–Krylov solvers for plasma flux and circuit equations
    """

    eqR: jax.Array
    eqZ: jax.Array
    dRdZ: float
    n_coils: int
    n_active_coils: int
    n_passive_coils: int
    limiter_handler: eqx.Module
    NK: eqx.Module
    handleMyy: eqx.Module
    plasma_norm_factor: float
    dt_step: float
    max_internal_timestep: float
    plasma_resistivity: jax.Array
    plasma_resistance_1d: jax.Array
    max_mode_frequency: float
    evol_metal_curr: eqx.Module
    n_metal_modes: int
    # vessel_modes_greens: jax.Array
    init_state: tuple
    # simplified_solver_J1: eqx.Module
    krylov_solver: eqx.Module

    def __init__(
        self,
        profiles,
        eq,
        GSStaticSolver,
        custom_coil_resist=None,
        custom_self_ind=None,
        full_timestep=0.0001,
        max_internal_timestep=0.0001,
        automatic_timestep=False,
        plasma_resistivity=1e-6,
        plasma_norm_factor=1e3,
        blend_hatJ=0,
        max_mode_frequency=10**2.0,
        fix_n_vessel_modes=-1,
        selected_modes_mask=None,
        threshold_dIy_dI=0.025,
        min_dIy_dI=0.01,
        mode_removal=True,
        linearize=True,
        dIydI=None,
        dIydtheta=None,
        target_relative_tolerance_linearization=1e-8,
        target_dIy=1e-3,
        force_core_mask_linearization=False,
        l2_reg=1e-6,
        collinearity_reg=1e-6,
        verbose=False,
    ):
        """
        Initialize the nonlinear solver.

        Sets up the equilibrium, profiles, circuit equations, vessel modes,
        Jacobians, and linearization for the coupled plasma–machine system.

        Parameters
        ----------
        profiles : FreeGSNKE profiles
            Initial plasma profiles used to set up the linearisation.
        eq : FreeGSNKE equilibrium
            Equilibrium object providing grid, machine geometry, and limiter info.
        GSStaticSolver : FreeGSNKE static solver
            Static Grad–Shafranov solver for equilibrium solves.
        custom_coil_resist : ndarray, optional
            Resistances for all coils (active + passive). Defaults to tokamak values.
        custom_self_ind : ndarray, optional
            Mutual inductance matrix for coils. Defaults to tokamak values.
        full_timestep : float, default=1e-4
            Time increment for full steps (dt).
        max_internal_timestep : float, default=1e-4
            Maximum sub-step size for advancing circuit equations.
        automatic_timestep : tuple(float, float) or False, default=False
            If set, determines timestep size from growth rates.
        plasma_resistivity : float, default=1e-6
            Plasma resistivity value.
        plasma_norm_factor : float, default=1e3
            Normalization factor for plasma current.
        blend_hatJ : float, default=0
            Coefficient for blending plasma current distributions at t and t+dt.
        max_mode_frequency : float, optional
            Threshold frequency for retaining vessel modes.
        fix_n_vessel_modes : int, default=-1
            Fix number of passive vessel modes; -1 = auto-selection.
        threshold_dIy_dI : float, default=0.025
            Relative coupling threshold for including vessel modes (must be a
            number in [0,1]).
        min_dIy_dI : float, default=0.01
            Minimum coupling threshold for excluding vessel modes (must be a
            number in [0,1]).
        mode_removal : bool, default=True
            If True, remove weakly coupled vessel modes after Jacobian calculation.
        linearize : bool, default=True
            Whether to set up the linearised problem.
        dIydI : ndarray, optional
            Plasma current Jacobian wrt coil and plasma currents.
        dIydtheta : ndarray, optional
            Plasma current Jacobian wrt profile parameters.
        target_relative_tolerance_linearization : float, default=1e-8
            Relative tolerance for GS solve during Jacobian computation.
        target_dIy : float, default=1e-3
            Target perturbation size for Jacobian finite differences.
        force_core_mask_linearization : bool, default=False
            Enforce same core mask during finite-difference Jacobian evaluation.
        l2_reg : float, default=1e-6
            L2 Tikhonov regularization for nonlinear solver.
        collinearity_reg : float, default=1e-6
            Additional penalty for collinear terms in nonlinear solver.
        verbose : bool, default=False
            Print diagnostic output during initialization.
        """
        print("-----")

        # grid parameters inherited from static solver
        self.eqR = GSStaticSolver.R
        self.eqZ = GSStaticSolver.Z

        # area factor for Iy
        self.dRdZ = GSStaticSolver.dRdZ

        # store number of coils and their names/order
        self.n_active_coils = eq.tokamak.n_active_coils
        self.n_coils = eq.tokamak.n_coils
        self.n_passive_coils = eq.tokamak.n_coils - eq.tokamak.n_active_coils
        # self.coils_order = list(eq.tokamak.coils_dict.keys())
        # self.currents_vec = np.zeros(self.n_coils + 1)

        # setting up reduced domain for plasma circuit eq.:
        self.limiter_handler = GSStaticSolver.limiter
        # self.plasma_domain_size = np.sum(self.limiter_handler.mask_inside_limiter)
        # check threshold values
        if fix_n_vessel_modes < 0:
            if min_dIy_dI > threshold_dIy_dI:
                raise ValueError(
                    "Inputs require that 'min_dIy_dI' <= 'threshold_dIy_dI', please adjust parameters."
                )

        # check number of passives
        if self.n_passive_coils < fix_n_vessel_modes:
            print(
                f"'fix_n_vessel_modes' ({fix_n_vessel_modes}) exceeds number of passive strucutres ({self.n_passive_coils}), setting 'fix_n_vessel_modes' to {self.n_passive_coils} "
            )
            fix_n_vessel_modes = self.n_passive_coils

        # check input eq and profiles are a GS solution
        print("Checking that the provided 'eq' and 'profiles' are a GS solution...")

        # storing the static solver
        self.NK = GSStaticSolver
        self.krylov_solver = KrylovSolver(tol=1e-6)
        # vessel_currents_vec is the vector of tokamak coil currents (the metal values, not the normal modes)
        # initial self.vessel_currents_vec values are taken from eq.tokamak
        # does not include plasma current
        eq_currents = eq.tokamak.getCurrents()
        vessel_currents_vec = jnp.array(
            [eq_currents[key] for key in eq_currents.keys()]
        )

        # init_psi = self.NK.solve(
        #     eq.psi(),
        #     profiles.init_params,
        #     vessel_currents_vec,
        #     target_relative_tolerance=target_relative_tolerance_linearization,
        #     verbose=False,
        # )
        print("-----")

        # instantiate the Myy_handler object
        self.handleMyy = Myy_handler(self.limiter_handler)

        # Extract relevant information on the type of profiles function used and on the actual value of associated parameters
        # self.get_profiles_values(profiles)

        self.plasma_norm_factor = plasma_norm_factor
        self.dt_step = full_timestep
        self.max_internal_timestep = max_internal_timestep
        self.set_plasma_resistivity(plasma_resistivity)

        # prepare for mode selection
        if max_mode_frequency is None:
            self.max_mode_frequency = 1 / (5 * full_timestep)
            print(
                "Value of 'max_mode_frequency' has not been provided. Set to",
                self.max_mode_frequency,
                "based on value of 'full_timestep' as provided.",
            )
        else:
            self.max_mode_frequency = max_mode_frequency

        print("Instantiating nonlinear solver objects and selecting modes...")

        plasma_pts = jnp.concatenate(
            (
                eq.R.reshape(-1)[:, jnp.newaxis],
                eq.Z.reshape(-1)[:, jnp.newaxis],
            ),
            axis=-1,
        )

        # handles the metal circuit eq, mode properties, and performs the vessel mode decomposition
        self.evol_metal_curr = metal_currents(
            eq=eq,
            flag_vessel_eig=1,
            flag_plasma=1,
            plasma_pts=plasma_pts,
            max_mode_frequency=self.max_mode_frequency,
            selected_modes_mask=selected_modes_mask,
            max_internal_timestep=self.max_internal_timestep,
            full_timestep=self.dt_step,
            coil_resist=custom_coil_resist,
            coil_self_ind=custom_self_ind,
        )
        self.n_metal_modes = self.evol_metal_curr.n_independent_vars

        # prepare the vectorised green functions of the vessel modes
        # self.vessel_modes_greens = (
        #     self.evol_metal_curr.normal_modes.normal_modes_greens(eq._vgreen)
        # )
        # build full vector of vessel mode currents
        # self.build_current_vec(eq, profiles)

        print("done.")
        print("-----")

        # This solves the system of circuit eqs based on an assumption
        # for the direction of the plasma current distribution at time t+dt
        # NOT BEING USED
        # self.simplified_solver_J1 = simplified_solver_J1(
        #     Lambdam1=self.evol_metal_curr.Lambdam1,
        #     P=self.evol_metal_curr.P,
        #     Pm1=self.evol_metal_curr.Pm1,
        #     Rm1=jnp.diag(self.evol_metal_curr.Rm1),
        #     Mey=self.evol_metal_curr.Mey_matrix,
        #     plasma_norm_factor=self.plasma_norm_factor,
        #     plasma_resistance_1d=self.plasma_resistance_1d,
        #     full_timestep=self.dt_step,
        # )
        print("Setting initial state...")

        init_currs = jnp.zeros(self.n_metal_modes + 1)
        init_currs = init_currs.at[0 : self.n_metal_modes].set(
            self.evol_metal_curr.IvesseltoId(vessel_currents_vec)
        )
        init_currs = init_currs.at[-1].set(
            profiles.init_params[0] / self.plasma_norm_factor
        )

        init_psi, _ = self.assign_currents_solve_GS(
            init_currs, eq.psi(), profiles.init_params[1], rtol_NK=1e-8
        )
        init_Iy = self.limiter_handler.Iy_from_jtor(
            self.NK.jtor(profiles.init_params, init_psi)
        )
        self.init_state = init_currs, init_psi, init_Iy

        print("-----")

    def set_plasma_resistivity(self, plasma_resistivity):
        """
        Set the resistivity of the plasma and update the corresponding diagonal
        plasma resistance vector used in circuit calculations.

        The vector `self.plasma_resistance_1d` represents the diagonal of the plasma
        resistance matrix R_yy, restricted to the reduced domain defined by
        `plasma_domain_mask` (grid points inside the limiter).

        Parameters
        ----------
        plasma_resistivity : float
            Scalar value of the plasma resistivity [Ohm·m]. The resistance at each
            grid point in the reduced domain is computed as

                R_yy = 2 * π * plasma_resistivity * R / (dR * dZ)

            where `R` is the major radius of the grid point and `dR*dZ` is the
            area of the corresponding domain element.
        """

        self.plasma_resistivity = jnp.asarray(plasma_resistivity)
        plasma_resistance_matrix = (
            self.eqR * (2 * jnp.pi / self.dRdZ) * self.plasma_resistivity
        )
        self.plasma_resistance_1d = plasma_resistance_matrix.reshape(-1)

    def build_current_vec(self, eq, profiles):
        """
        Constructs the vector of currents for the dynamics solver.

        The vector `self.init_currents_vec` includes, in order:
        - Active coil currents
        - Selected vessel normal mode currents
        - Total plasma current normalized by `plasma_norm_factor`

        Parameters
        ----------
        eq : FreeGSNKE equilibrium object
            The equilibrium used to extract all metal currents before any mode truncation.
        profiles : FreeGS4E profiles object
            Profiles of the initial equilibrium. Used to extract the total plasma current.
        """

        # gets metal currents, note these are before mode truncation!
        self.get_vessel_currents(eq)

        # transforms in normal modes (including truncation)
        self.currents_vec[: self.n_metal_modes] = self.evol_metal_curr.IvesseltoId(
            Ivessel=self.vessel_currents_vec
        )

        # extracts total plasma current value
        self.currents_vec[-1] = profiles.Ip / self.plasma_norm_factor

    def assign_currents(self, currents_vec, profilePars):
        """
        Returns the input currents for the static GS solver.

        The function returns:
        - The total plasma current in profilePars.
        - The metal (vessel + active coil) currents in the tokamak, converting
            from normal mode representation to physical coil currents.

        Inputs
        ----------
        currents_vec : np.array
            Vector of current values to assign. Format:
                (active coil currents, vessel normal mode currents, total plasma current / plasma_norm_factor)
        profilePars : Tuple of Profile Params without total plasma current

        Outputs
        ------------
        vessel_currents_vec : np.array
            Vector of reconstructed physical vessel currents used for Static Solve

        jprofilePars : Tuple of Profile Params with total plasma current updated
        """

        # assign plasma current to profile Parameters
        Ip = self.plasma_norm_factor * currents_vec[-1]
        jProfilePars = (Ip, profilePars)

        # calculate vessel currents from normal modes and assign
        vessel_currents_vec = self.evol_metal_curr.IdtoIvessel(Id=currents_vec[:-1])

        return vessel_currents_vec, jProfilePars

    def assign_currents_solve_GS(self, currents_vec, trial_psi, profilePars, rtol_NK):
        """
        Assigns the input currents to the auxiliary equilibrium (`self.eq2`) and profiles (`self.profiles2`),
        then solves the static Grad-Shafranov (GS) problem to find the resulting plasma flux and current distribution.

        Parameters
        ----------
        currents_vec : np.array
            Vector of current values to assign. Format matches `self.assign_currents`:
                (active coil currents, vessel normal mode currents, total plasma current / plasma_norm_factor)
        rtol_NK : float
            Relative tolerance to be used in the static GS solver.

        Side Effects
        ------------
        - Updates `self.eq2._current` and `self.profiles2.Ip`.
        - Updates `self.eq2.tokamak.current_vec` with the reconstructed physical currents.
        - Solves the GS equation, updating `self.eq2.plasma_psi` and `self.profiles2.jtor`.
        """
        vessel_currents_vec, jProfilePars = self.assign_currents(
            currents_vec, profilePars
        )

        # print("Ip in GS solve:",jProfilePars[0])
        psi_new = self.NK.solve(
            trial_psi,
            jProfilePars,
            vessel_currents_vec,
            target_relative_tolerance=rtol_NK,
            verbose=False,
            max_solving_iterations=100,
        )
        # nr,nz=psi_new.shape

        # ppsi_new = psi_new - jnp.dot(vessel_currents_vec,self.NK.coil_greens).reshape((nr,nz))

        return psi_new, jProfilePars

    def calculate_Iy_GS(self, currents, trial_psi, profilePars):

        psi_new, jProfilePars = self.assign_currents_solve_GS(
            currents,
            trial_psi,
            profilePars,
            rtol_NK=1e-8,
        )

        Iy = self.limiter_handler.Iy_from_jtor(self.NK.jtor(jProfilePars, psi_new))
        hatIy = self.limiter_handler.normalize_sum(Iy)

        return Iy, hatIy

    @jax.jit
    def calculate_Iy_noGS(self, currents, plasma_psi, profilePars):

        nr, nz = self.eqR.shape
        jCurr, jProfilePars = self.assign_currents(currents, profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        Iy = self.limiter_handler.Iy_from_jtor(
            self.NK.jtor(jProfilePars, (tpsi + plasma_psi).reshape(nr, nz))
        )
        hatIy = self.limiter_handler.normalize_sum(Iy)

        return Iy, hatIy

    def build_linearization(self, currents, psi, profilePars):

        Jacs, hatIy = jax.jacfwd(self.calculate_Iy_GS, argnums=(0, 2), has_aux=True)(
            currents, psi, profilePars
        )

        return Jacs, hatIy

    @jax.jit
    def build_linearization2(self, currents, plasma_psi, profilePars):

        (dIydIe_noGS, dIydpsi_noGS, dIydtheta_noGS), hatIy = jax.jacfwd(
            self.calculate_Iy_noGS, argnums=(0, 1, 2), has_aux=True
        )(currents, plasma_psi, profilePars)

        # Compute VJPs for the implicit Grad-Shafranov operator
        _, vjp_gs = jax.vjp(
            lambda p: self.F_function_GS(currents, p, profilePars), plasma_psi
        )
        _, vjp_I = jax.vjp(
            lambda c: self.F_function_GS(c, plasma_psi, profilePars), currents
        )
        _, vjp_pars = jax.vjp(
            lambda pars: self.F_function_GS(currents, plasma_psi, pars), profilePars
        )

        # Adjoint linear solve: Solve (dG/dpsi)^T * lambda = dIydpsi_noGS
        # x0 set to zero vector (x0=None) for stable Krylov subspace initialization
        def solve_adjoint_row(b):
            lam, _ = jax.scipy.sparse.linalg.gmres(
                lambda x: vjp_gs(x)[0],
                b,
                x0=b,
                restart=10,
                solve_method="incremental",
                atol=1e-6,
            )
            return lam

        # Solve adjoint system across all RHS rows
        lambdas = jax.vmap(solve_adjoint_row)(dIydpsi_noGS)

        # Map lambdas through parameter VJPs to compute Schur complement additions
        J_Ie = jax.vmap(lambda lam: vjp_I(lam)[0])(lambdas)
        J_pars = jax.vmap(lambda lam: vjp_pars(lam)[0])(lambdas)

        dIydIe = dIydIe_noGS - J_Ie
        dIydtheta = dIydtheta_noGS - J_pars

        return (dIydIe, dIydtheta), hatIy

    @jax.jit
    def build_linearization3(self, currents, plasma_psi, profilePars):
        (dIydIe_noGS, dIydtheta_noGS), hatIy = jax.jacfwd(
            self.calculate_Iy_noGS, argnums=(0, 2), has_aux=True
        )(currents, plasma_psi, profilePars)

        nIe = currents.size
        nTheta = profilePars.size

        # ==========================================================
        # Gψ operator
        # ==========================================================
        # _, vjp_gs = jax.vjp(
        #     lambda p: self.F_function_GS(currents, p, profilePars),
        #     plasma_psi,
        # )

        # _, Gpsi = jax.linearize(
        #     lambda p: self.F_function_GS(currents, p, profilePars),
        #     plasma_psi,
        # )
        _, Gpsi = jax.linearize(
            lambda psi: self.F_function_GS(
                currents,
                psi,
                profilePars,
            ),
            plasma_psi,
        )

        # key = jax.random.PRNGKey(0)
        # x = jax.random.normal(key, plasma_psi.shape)
        # y = jax.random.normal(key, plasma_psi.shape)
        # lhs = jnp.vdot(y, Gpsi(x))
        # rhs = jnp.vdot(vjp_gs(y)[0], x)
        # print(lhs)
        # print(rhs)
        # print(abs(lhs-rhs))
        # ==========================================================
        # Iyψ operator
        # ==========================================================

        _, Iypsi = jax.linearize(
            lambda psi: self.calculate_Iy_noGS(
                currents,
                psi,
                profilePars,
            )[0],
            plasma_psi,
        )

        # ==========================================================
        # Current sensitivities
        # ==========================================================

        current_basis = jnp.eye(nIe)

        def current_direction(v):

            # RHS = -(dG/dIe)v
            _, rhs = jax.jvp(
                lambda Ie: self.F_function_GS(
                    Ie,
                    plasma_psi,
                    profilePars,
                ),
                (currents,),
                (v,),
            )

            # dpsi, _ = jax.scipy.sparse.linalg.gmres(
            #     Gpsi,
            #     -rhs,
            #     restart=10,
            #     solve_method="incremental",
            #     atol=1e-6,
            # )
            dpsi = self.NK.krylov_solver(Gpsi, -rhs)

            # implicit term
            implicit = Iypsi(dpsi)

            # explicit term
            _, explicit = jax.jvp(
                lambda Ie: self.calculate_Iy_noGS(
                    Ie,
                    plasma_psi,
                    profilePars,
                )[0],
                (currents,),
                (v,),
            )

            # jax.debug.print("v shape {}", v.shape)
            # jax.debug.print("rhs shape {}", rhs.shape)
            # jax.debug.print("dpsi shape {}", dpsi.shape)

            return implicit + explicit

        dIy_dIe = jax.vmap(current_direction)(current_basis)

        # ==========================================================
        # Profile parameter sensitivities
        # ==========================================================

        theta_basis = jnp.eye(nTheta)

        def theta_direction(v):

            _, rhs = jax.jvp(
                lambda pars: self.F_function_GS(
                    currents,
                    plasma_psi,
                    pars,
                ),
                (profilePars,),
                (v,),
            )

            # dpsi, _ = jax.scipy.sparse.linalg.gmres(
            #     Gpsi,
            #     -rhs,
            #     restart=10,
            #     solve_method="incremental",
            #     atol=1e-6,
            # )
            dpsi = self.NK.krylov_solver(Gpsi, -rhs)

            implicit = Iypsi(dpsi)

            _, explicit = jax.jvp(
                lambda pars: self.calculate_Iy_noGS(
                    currents,
                    plasma_psi,
                    pars,
                )[0],
                (profilePars,),
                (v,),
            )

            return implicit + explicit

        dIy_dTheta = jax.vmap(theta_direction)(theta_basis)

        # ----------------------------------------------------------
        # Shapes:
        #
        # dIy_dIe    : (nIe, nIy)
        # dIy_dTheta : (nTheta, nIy)
        #
        # transpose if you want:
        #
        # (nIy, nIe)
        # (nIy, nTheta)
        # ----------------------------------------------------------

        return (
            dIy_dIe.T,
            dIy_dTheta.T,
        ), hatIy

    # def make_blended_hatIy_(self, hatIy1, blend):
    #     """
    #     Produces a weighted average of the current plasma distribution at time t
    #     (`self.hatIy`) and a guess for the distribution at time t+dt (`hatIy1`).

    #     Parameters
    #     ----------
    #     hatIy1 : np.array
    #         Guess for the normalized plasma current distribution at time t+dt.
    #         Must sum to 1. Only covers the reduced plasma domain.
    #     blend : float
    #         Weighting factor between 0 and 1.
    #         - blend=0 → only uses hatIy1
    #         - blend=1 → only uses hatIy (current time)

    #     Side Effects
    #     ------------
    #     - Sets `self.blended_hatIy` to the weighted combination:
    #         blended_hatIy = (1 - blend) * hatIy1 + blend * self.hatIy
    #     """

    #     self.blended_hatIy = (1 - blend) * hatIy1 + blend * self.hatIy

    def currents_from_hatIy(self, hatIy1, hatIy0, active_voltage_vec):
        """
        Computes the full set of currents at time t+dt from a guess of the normalized plasma current distribution,
        using the simplified circuit solver.

        Parameters
        ----------
        hatIy1 : np.array
            Guess for the normalized plasma current distribution at time t+dt (sum=1, reduced plasma domain).
        active_voltage_vec : np.array
            Voltages applied to the active coils between t and t+dt.

        Returns
        -------
        np.array
            Full current vector at t+dt, matching the format of self.currents_vec.

        Workflow
        --------
        1. Computes a blended plasma distribution using `make_blended_hatIy`.
        2. Computes `Myy_hatIy_left = self.handleMyy.dot(blended_hatIy)`.
        3. Calls `self.simplified_solver_J1.stepper` to solve for all currents, given the blended distribution
        and applied coil voltages.
        """
        # self.make_blended_hatIy(hatIy1)
        Myy_hatIy_left = self.handleMyy.dot(hatIy1)
        current_from_hatIy = self.simplified_solver_J1.stepper(
            It=self.currents_vec,
            hatIy_left=hatIy1,
            hatIy_0=hatIy0,
            hatIy_1=hatIy1,
            active_voltage_vec=active_voltage_vec,
            Myy_hatIy_left=Myy_hatIy_left,
        )
        return current_from_hatIy

    # def hatIy1_iterative_cycle(self, hatIy1, active_voltage_vec, rtol_NK):
    #     """
    #     Performs one iteration of the cycle:
    #     1. Uses a guessed plasma current distribution at t+dt (`hatIy1`) to compute all currents.
    #     2. Solves the static Grad-Shafranov (GS) problem to find the resulting plasma flux and updated plasma current distribution.

    #     Parameters
    #     ----------
    #     hatIy1 : np.array
    #         Guess for the normalized plasma current distribution at t+dt.
    #         Must sum to 1 (reduced plasma domain only).
    #     active_voltage_vec : np.array
    #         Voltages applied to the active coils between t and t+dt.
    #     rtol_NK : float
    #         Relative tolerance for the static GS solver.
    #     """
    #     current_from_hatIy = self.currents_from_hatIy(hatIy1, active_voltage_vec)
    #     self.assign_currents_solve_GS(currents_vec=current_from_hatIy, rtol_NK=rtol_NK)

    # def calculate_hatIy(self, trial_currents, plasma_psi):
    #     """
    #     Computes the normalized plasma current distribution (hatIy) corresponding
    #     to a given set of currents and plasma flux.

    #     Parameters
    #     ----------
    #     trial_currents : np.array
    #         Full vector of currents (active coils, vessel modes, plasma current).
    #     plasma_psi : np.array
    #         Plasma flux on the full grid (2D array).

    #     Returns
    #     -------
    #     np.array
    #         Normalized plasma current distribution on the reduced domain.
    #     """
    #     self.assign_currents(trial_currents, profiles=self.profiles2, eq=self.eq2)
    #     self.tokamak_psi = self.eq2.tokamak.getPsitokamak(vgreen=self.eq2._vgreen)
    #     jtor_ = self.profiles2.Jtor(self.eqR, self.eqZ, self.tokamak_psi + plasma_psi)
    #     hat_Iy1 = self.limiter_handler.hat_Iy_from_jtor(jtor_)
    #     return hat_Iy1

    # def calculate_hatIy_GS(self, trial_currents, rtol_NK, record_for_updates=False):
    #     """
    #     Computes the normalized plasma current distribution (hatIy) corresponding
    #     to a given set of currents by **solving the static Grad-Shafranov problem**.

    #     Parameters
    #     ----------
    #     trial_currents : np.array
    #         Full vector of currents (active coils, vessel modes, plasma current).
    #     rtol_NK : float
    #         Relative tolerance for the static GS solver.
    #     record_for_updates : bool, optional
    #         If True, records auxiliary updates (not always needed).

    #     Returns
    #     -------
    #     np.array
    #         Normalized plasma current distribution on the reduced plasma domain.
    #     """
    #     self.assign_currents_solve_GS(
    #         trial_currents, rtol_NK=rtol_NK, record_for_updates=record_for_updates
    #     )
    #     hatIy1 = self.limiter_handler.hat_Iy_from_jtor(self.profiles2.jtor)
    #     return hatIy1

    @jax.jit
    def F_function_GS(self, trial_currents, trial_ppsi, profilePars):
        jCurr, jProfilePars = self.assign_currents(trial_currents, profilePars)

        trial_tpsi = jnp.dot(jCurr, self.NK.coil_green)

        return self.NK.F_function(trial_ppsi, trial_tpsi, jProfilePars)

    @jax.jit
    def F_function2_GS(self, trial_currents, trial_ppsi, profilePars):
        jCurr, jProfilePars = self.assign_currents(trial_currents, profilePars)

        trial_tpsi = jnp.dot(jCurr, self.NK.coil_green)

        return self.NK.F_function2(trial_ppsi, trial_tpsi, jProfilePars)

    @jax.jit
    def F_function_curr(
        self, trial_currents, trial_ppsi, old_state, active_voltage_vec, plasma_params
    ):

        profilePars, var_resis = plasma_params

        Id = trial_currents[:-1]
        Ip = trial_currents[-1] * self.plasma_norm_factor
        currents_old, _, Iy_old = old_state
        Id_old = currents_old[:-1]
        timestep = self.dt_step
        # jCurr, profileParsIp = self.assign_currents(trial_currents, profilePars)

        # Calculate hatIy from psi
        Iy, hatIy = self.calculate_Iy_noGS(trial_currents, trial_ppsi, profilePars)

        Rp = jnp.sum(self.plasma_resistance_1d * var_resis * hatIy * hatIy)

        Pm1Rm1 = self.evol_metal_curr.Pm1 @ jnp.diag(self.evol_metal_curr.Rm1)

        full_vec = jnp.zeros(Pm1Rm1.shape[1])
        n_active_coils = active_voltage_vec.size
        full_vec = full_vec.at[:n_active_coils].set(active_voltage_vec)

        # Residual for circuit equations
        resid1 = self.evol_metal_curr.Lambdam1 @ (Id - Id_old)
        resid1 += jnp.matmul(Pm1Rm1, self.evol_metal_curr.Mey_matrix) @ (Iy - Iy_old)
        resid1 += timestep * Id
        resid1 -= timestep * (Pm1Rm1 @ full_vec)

        # Residual for plasma current equation
        resid2 = (
            jnp.dot(
                hatIy,
                (
                    self.handleMyy(Iy - Iy_old)
                    + (self.evol_metal_curr.Mey_matrix.T @ self.evol_metal_curr.P)
                    @ (Id - Id_old)
                ),
            )
            / Rp
        )
        resid2 += timestep * Ip

        resid = jnp.zeros_like(trial_currents)
        resid = resid.at[0:-1].set(resid1)
        resid = resid.at[-1].set(resid2)

        return resid, Iy

    @jax.jit
    def F_function_curr_full(
        self,
        trial_currents,
        trial_ppsi,
        old_currents,
        old_ppsi,
        active_voltage_vec,
        plasma_params,
    ):

        profilePars, var_resis = plasma_params

        Id = trial_currents[:-1]
        Ip = trial_currents[-1] * self.plasma_norm_factor
        Id_old = old_currents[:-1]
        timestep = self.dt_step

        # Calculate Iyold from old_ppsi
        Iy_old, hatIy0 = self.calculate_Iy_noGS(old_currents, old_ppsi, profilePars)

        # Calculate hatIy from ppsi
        Iy, hatIy = self.calculate_Iy_noGS(trial_currents, trial_ppsi, profilePars)

        Rp = jnp.sum(self.plasma_resistance_1d * var_resis * hatIy * hatIy)

        Pm1Rm1 = self.evol_metal_curr.Pm1 @ jnp.diag(self.evol_metal_curr.Rm1)

        full_vec = jnp.zeros(Pm1Rm1.shape[1])
        n_active_coils = active_voltage_vec.size
        full_vec = full_vec.at[:n_active_coils].set(active_voltage_vec)

        # Residual for circuit equations
        resid1 = self.evol_metal_curr.Lambdam1 @ (Id - Id_old)
        resid1 += jnp.matmul(Pm1Rm1, self.evol_metal_curr.Mey_matrix) @ (Iy - Iy_old)
        resid1 += timestep * Id
        resid1 -= timestep * (Pm1Rm1 @ full_vec)

        # Residual for plasma current equation
        resid2 = (
            jnp.dot(
                hatIy,
                (
                    self.handleMyy(Iy - Iy_old)
                    + (self.evol_metal_curr.Mey_matrix.T @ self.evol_metal_curr.P)
                    @ (Id - Id_old)
                ),
            )
            / Rp
        )
        resid2 += timestep * Ip

        resid = jnp.zeros_like(trial_currents)
        resid = resid.at[0:-1].set(resid1)
        resid = resid.at[-1].set(resid2)

        return resid, Iy

    @jax.jit
    def F_function_curr_psi(
        self, trial_x, old_state, active_voltage_vec, plasma_params
    ):

        profilePars, var_resis = plasma_params

        nr, nz = old_state[1].shape
        ipsi = nr * nz
        trial_currents = trial_x[ipsi:] * 1000.0
        trial_ppsi = trial_x[:ipsi]

        resid_psi = self.F_function_GS(trial_currents, trial_ppsi, profilePars)

        resid_curr, _ = self.F_function_curr(
            trial_currents, trial_ppsi, old_state, active_voltage_vec, plasma_params
        )

        resid = jnp.concatenate([resid_psi, resid_curr])

        return resid

    @jax.jit
    def F_function_curr_it(
        self, trial_currents, trial_ppsi, old_state, active_voltage_vec, plasma_params
    ):
        profilePars, var_resis = plasma_params

        jCurr, profileParsIp = self.assign_currents(trial_currents, profilePars)

        # Calculate hatIy from psi
        trial_tpsi = jnp.dot(jCurr, self.NK.coil_green)
        nr, nz = old_state[1].shape
        trial_psi = (trial_tpsi + trial_ppsi).reshape((nr, nz))
        jtor = self.NK.jtor(profileParsIp, trial_psi)
        Iy = self.limiter_handler.Iy_from_jtor(jtor)
        hatIy = self.limiter_handler.normalize_sum(Iy)

        Iy0 = old_state[2]
        hatIy0 = self.limiter_handler.normalize_sum(Iy0)
        Myy_hatIy_left = self.handleMyy(hatIy)
        iterated_currs = self.simplified_solver_J1.stepper(
            var_resis,
            It=old_state[0],
            hatIy_left=hatIy,
            hatIy_0=hatIy0,
            hatIy_1=hatIy,
            active_voltage_vec=active_voltage_vec,
            Myy_hatIy_left=Myy_hatIy_left,
        )

        current_res = iterated_currs - trial_currents

        return current_res, Iy

    def F_function_psi_it(
        self, trial_currents, trial_ppsi, old_state, active_voltage_vec, plasma_params
    ):

        profilePars, var_resis = plasma_params
        jCurr, profileParsIp = self.assign_currents(trial_currents, profilePars)

        # Calculate hatIy from psi
        trial_tpsi = jnp.dot(jCurr, self.NK.coil_green)
        nr, nz = old_state[1].shape
        trial_psi = (trial_tpsi + trial_ppsi).reshape((nr, nz))
        jtor = self.NK.jtor(profileParsIp, trial_psi)
        Iy = self.limiter_handler.Iy_from_jtor(jtor)
        hatIy = self.limiter_handler.normalize_sum(Iy)

        Iy0 = old_state[2]
        hatIy0 = self.limiter_handler.normalize_sum(Iy0)
        Myy_hatIy_left = self.handleMyy(hatIy)
        iterated_currs = self.simplified_solver_J1.stepper(
            var_resis,
            It=old_state[0],
            hatIy_left=hatIy,
            hatIy_0=hatIy0,
            hatIy_1=hatIy,
            active_voltage_vec=active_voltage_vec,
            Myy_hatIy_left=Myy_hatIy_left,
        )

        # Get new GS solution corresponding to trial currents
        jCurr, jProfilePars = self.assign_currents(iterated_currs, profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        psi = self.NK.solve(
            old_state[1],
            jProfilePars,
            jCurr,
            target_relative_tolerance=1e-6,
            verbose=False,
            max_solving_iterations=20,
        )
        iterated_ppsi = psi.reshape(-1) - tpsi

        return iterated_ppsi - trial_ppsi

    def F_reduced_curr_GS(
        self, trial_currents, old_state, active_voltage_vec, plasma_params, rtol_GS
    ):
        """Full non-linear system of circuit eqs written as root problem
        in the vector of current values at time t+dt.
        Note that, differently from self.F_function_curr, here the plasma flux
        is not imposed, but self-consistently solved for based on the input trial_currents.

        Lambda^-1 * Id_dot + P^-1 * R_{m,m}^-1 * M_{m,y} * Iy_dot + Id - P^-1 * R_{m,m}^-1 * V_m = 0
        hatIy^T * ( M_{y,y} * Iy_dot + M_{y_m} * P * Id_dot + R_{y,y} * Iy ) / R_p = 0

        Parameters
        ----------
        trial_currents : np.array
            Vector of current values. Same format as self.currents_vec.
        active_voltage_vec : np.array
            Vector of active voltages for the active coils, applied between t and t+dt.
        rtol_NK : float
            Relative tolerance to be used in the static GS problem.

        Returns
        -------
        np.array
            Residual for circuit eq and plasma current eq
        """
        profilePars, var_resis = plasma_params

        # Get old GS solution corresponding to old currents
        jCurr, jProfilePars = self.assign_currents(old_state[0], profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        psi = self.NK.solve(
            old_state[1],
            jProfilePars,
            jCurr,
            target_relative_tolerance=rtol_GS,
            verbose=False,
            max_solving_iterations=10,
        )
        old_ppsi = psi.reshape(-1) - tpsi

        # Get new GS solution corresponding to trial currents
        jCurr, jProfilePars = self.assign_currents(trial_currents, profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        psi = self.NK.solve(
            old_state[1],
            jProfilePars,
            jCurr,
            target_relative_tolerance=rtol_GS,
            verbose=False,
            max_solving_iterations=10,
        )
        trial_ppsi = psi.reshape(-1) - tpsi

        resid, Iy = self.F_function_curr_full(
            trial_currents,
            trial_ppsi,
            old_state[0],
            old_ppsi,
            active_voltage_vec,
            plasma_params,
        )

        new_state = (trial_currents, psi, Iy)

        return resid, new_state

    def F_function_curr_GS(
        self, trial_currents, old_state, active_voltage_vec, plasma_params, rtol_GS
    ):
        """Full non-linear system of circuit eqs written as root problem
        in the vector of current values at time t+dt.
        Note that, differently from self.F_function_curr, here the plasma flux
        is not imposed, but self-consistently solved for based on the input trial_currents.

        Lambda^-1 * Id_dot + P^-1 * R_{m,m}^-1 * M_{m,y} * Iy_dot + Id - P^-1 * R_{m,m}^-1 * V_m = 0
        hatIy^T * ( M_{y,y} * Iy_dot + M_{y_m} * P * Id_dot + R_{y,y} * Iy ) / R_p = 0

        Parameters
        ----------
        trial_currents : np.array
            Vector of current values. Same format as self.currents_vec.
        active_voltage_vec : np.array
            Vector of active voltages for the active coils, applied between t and t+dt.
        rtol_NK : float
            Relative tolerance to be used in the static GS problem.

        Returns
        -------
        np.array
            Residual for circuit eq and plasma current eq
        """
        profilePars, var_resis = plasma_params

        # Get new GS solution corresponding to trial currents
        jCurr, jProfilePars = self.assign_currents(trial_currents, profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        psi = self.NK.solve(
            old_state[1],
            jProfilePars,
            jCurr,
            target_relative_tolerance=rtol_GS,
            verbose=False,
            max_solving_iterations=10,
        )
        trial_ppsi = psi.reshape(-1) - tpsi

        resid, Iy = self.F_function_curr(
            trial_currents, trial_ppsi, old_state, active_voltage_vec, plasma_params
        )

        new_state = (trial_currents, psi, Iy)

        return resid, new_state

    @jax.jit
    def Jac_function_curr_GS(self, trial_state, old_state, voltage_vec, plasma_params):

        profilePars, var_resis = plasma_params

        curr = trial_state[0]
        psi = trial_state[1]
        jCurr, _ = self.assign_currents(curr, profilePars)
        ppsi = psi.reshape(-1) - jnp.dot(jCurr, self.NK.coil_green)

        # 3. Jacobians w.r.t. curr and ppsi
        Jacs, _ = jax.jacrev(self.F_function_curr, argnums=(0, 1), has_aux=True)(
            curr, ppsi, old_state, voltage_vec, plasma_params
        )
        J22, J21 = Jacs

        _, vjp_gs = jax.vjp(lambda p: self.F_function_GS(curr, p, profilePars), ppsi)

        # Solve for Lambda: This is the 'linear solve' step on the grid
        # We solve (dG/dpsi)^T * lambda = J21 for each circuit equation
        # def solve_adjoint(j21_row):
        #     # This uses your existing linear solver/preconditioner
        #     return solver.linear_solve_gs_transpose(vjp_gs, j21_row)
        def op_vjp_gs(b_flat):
            out_flat = vjp_gs(b_flat)[0]
            return out_flat

        # def solve_with_gmres(b):
        #     return jax.scipy.sparse.linalg.gmres(
        #         op_vjp_gs, b, x0=b, restart=10, solve_method="incremental", atol=1e-6
        #     )[0]
        def solve_with_gmres(b):
            return self.krylov_solver(op_vjp_gs, b)

        lambdas = jax.vmap(solve_with_gmres)(J21)

        # Now compute Jpert = Λ @ (∂G/∂I) without forming ∂G/∂I.
        # Using VJP wrt currents: (lam @ dG/dI) == (J^T lam)^T with J = dG/dI
        _, vjp_I = jax.vjp(lambda c: self.F_function_GS(c, ppsi, profilePars), curr)

        # Each row i: row_i = J^T lam_i  (shape (n_curr,))
        # Stack rows to get (n_curr, n_curr)
        Jpert = jax.vmap(lambda lam: vjp_I(lam)[0])(lambdas)

        return J22 - Jpert

    @jax.jit
    def Jac_function_curr_full_GS(
        self, trial_state, old_state, voltage_vec, plasma_params
    ):

        profilePars, var_resis = plasma_params

        curr = trial_state[0]
        psi = trial_state[1]
        jCurr, _ = self.assign_currents(curr, profilePars)
        ppsi = psi.reshape(-1) - jnp.dot(jCurr, self.NK.coil_green)

        old_curr = old_state[0]
        old_psi = old_state[1]
        jCurr_old, _ = self.assign_currents(old_curr, profilePars)
        old_ppsi = old_psi.reshape(-1) - jnp.dot(jCurr_old, self.NK.coil_green)

        # 3. Jacobians w.r.t. curr and ppsi
        Jacs, _ = jax.jacrev(
            self.F_function_curr_full, argnums=(0, 1, 2, 3), has_aux=True
        )(curr, ppsi, old_curr, old_ppsi, voltage_vec, plasma_params)
        J22, J21, J22_old, J21_old = Jacs

        _, vjp_gs = jax.vjp(lambda p: self.F_function_GS(curr, p, profilePars), ppsi)
        _, vjp_gs_old = jax.vjp(
            lambda p: self.F_function_GS(old_curr, p, profilePars), old_ppsi
        )

        # Solve for Lambda: This is the 'linear solve' step on the grid
        # We solve (dG/dpsi)^T * lambda = J21 for each circuit equation
        # def solve_adjoint(j21_row):
        #     # This uses your existing linear solver/preconditioner
        #     return solver.linear_solve_gs_transpose(vjp_gs, j21_row)
        def op_vjp_gs(b_flat):
            out_flat = vjp_gs(b_flat)[0]
            return out_flat

        def op_vjp_gs_old(b_flat):
            out_flat = vjp_gs_old(b_flat)[0]
            return out_flat

        # def solve_with_gmres(b):
        #     return jax.scipy.sparse.linalg.gmres(
        #         op_vjp_gs, b, x0=b, restart=10, solve_method="incremental", atol=1e-6
        #     )[0]
        def solve_with_gmres(b):
            return self.krylov_solver(op_vjp_gs, b)

        def solve_with_gmres_old(b):
            return self.krylov_solver(op_vjp_gs_old, b)

        lambdas = jax.vmap(solve_with_gmres)(J21)
        lambdas_old = jax.vmap(solve_with_gmres_old)(J21_old)

        # Now compute Jpert = Λ @ (∂G/∂I) without forming ∂G/∂I.
        # Using VJP wrt currents: (lam @ dG/dI) == (J^T lam)^T with J = dG/dI
        _, vjp_I = jax.vjp(lambda c: self.F_function_GS(c, ppsi, profilePars), curr)
        _, vjp_I_old = jax.vjp(
            lambda c: self.F_function_GS(c, old_ppsi, profilePars), old_curr
        )
        # Each row i: row_i = J^T lam_i  (shape (n_curr,))
        # Stack rows to get (n_curr, n_curr)
        Jpert = jax.vmap(lambda lam: vjp_I(lam)[0])(lambdas)
        Jpert_old = jax.vmap(lambda lam: vjp_I_old(lam)[0])(lambdas_old)

        return J22 - Jpert, J22_old - Jpert_old

    # def F_function_psi(self, trial_plasma_psi, active_voltage_vec, rtol_NK):
    #     """
    #     Evaluates the residual of the full non-linear plasma + circuit system
    #     for a given guess of currents at time t+dt, solving the plasma flux
    #     self-consistently via the static Grad-Shafranov (GS) problem.

    #     Unlike `F_function_curr`, the plasma flux is not imposed but computed
    #     from the trial currents. The residual is defined as the difference
    #     between the currents predicted by the simplified circuit equations
    #     (given the resulting plasma distribution) and the input trial currents.
    #     A zero residual indicates that the trial currents form a self-consistent
    #     solution of the full non-linear system, including the plasma response.

    #     Iteration steps:
    #     1. Compute the plasma flux corresponding to `trial_currents` by solving the static GS problem.
    #     2. Compute the normalized plasma current distribution `hatIy1` from
    #     the combination of trial currents and computed plasma flux.
    #     3. Compute iterated currents from the simplified circuit equations using `hatIy1`.
    #     4. Residual: `residual = iterated_currents - trial_currents`.

    #     Parameters
    #     ----------
    #     trial_currents : np.ndarray
    #         Vector of current values at time t+dt. Format matches `self.currents_vec`,
    #         typically including active coil currents, vessel mode currents, and total
    #         plasma current (normalized by `plasma_norm_factor`).

    #     active_voltage_vec : np.ndarray
    #         Vector of voltages applied to the active coils over the timestep.

    #     rtol_NK : float
    #         Relative tolerance to be used in the static GS solver for the plasma flux.

    #     Returns
    #     -------
    #     np.ndarray
    #         Residual vector of currents, same format as `self.currents_vec`.
    #         Zero residual indicates a self-consistent solution of the plasma + circuit system.
    #     """
    #     jtor_ = self.profiles2.Jtor(
    #         self.eqR,
    #         self.eqZ,
    #         (self.tokamak_psi + trial_plasma_psi).reshape(self.nx, self.ny),
    #     )
    #     hatIy1 = self.limiter_handler.hat_Iy_from_jtor(jtor_)
    #     self.hatIy1_iterative_cycle(
    #         hatIy1=hatIy1, active_voltage_vec=active_voltage_vec, rtol_NK=rtol_NK
    #     )
    #     psi_residual = self.eq2.plasma_psi.reshape(-1) - trial_plasma_psi
    #     return psi_residual

    # def calculate_rel_tolerance_currents(self, current_residual, curr_eps):
    #     """
    #     Computes the relative residual of the current update compared to the
    #     actual step taken in the currents. This quantifies the convergence
    #     of the timestepper by comparing the residual to the magnitude of the
    #     current change.

    #     The relative residual is defined as:

    #         relative_residual_i = |current_residual_i / max(|ΔI_i|, curr_eps)|

    #     where ΔI_i = trial_currents_i - currents_vec_m1_i, and `curr_eps` prevents
    #     division by very small steps.

    #     Parameters
    #     ----------
    #     current_residual : np.ndarray
    #         Residual of the current values at the current timestep. Same format
    #         as `self.currents_vec`.

    #     curr_eps : float
    #         Minimum allowable step size in the currents. Used to avoid
    #         artificially large relative residuals when the step is very small.

    #     Returns
    #     -------
    #     np.ndarray
    #         Relative residual of the current update. Same format as `self.currents_vec`.
    #         Values close to 0 indicate good convergence of the timestep.
    #     """
    #     curr_step = abs(self.trial_currents - self.currents_vec_m1)
    #     self.curr_step = np.where(curr_step > curr_eps, curr_step, curr_eps)
    #     rel_curr_res = abs(current_residual / self.curr_step)
    #     return rel_curr_res

    # def calculate_rel_tolerance_GS(self, trial_plasma_psi, a_res_GS=None):
    #     """
    #     Computes the relative residual of the plasma flux for the static Grad-Shafranov (GS)
    #     problem, comparing the GS residual to the actual change in plasma flux due to dynamics.
    #     This metric quantifies the convergence of the timestepper for the plasma flux update.

    #     The relative residual is defined as:

    #         r_res_GS = max(|GS_residual|) / max(|Δpsi|)

    #     where Δpsi = psi(t+dt) - psi(t). If the GS residual `a_res_GS` is not provided,
    #     it is computed internally using the static GS solver.

    #     Parameters
    #     ----------
    #     trial_plasma_psi : np.ndarray
    #         Plasma flux at the current timestep, psi(t+dt), shape (nx, ny).

    #     a_res_GS : np.ndarray, optional
    #         Residual of the static GS problem at t+dt. If None, it will be calculated
    #         internally. Shape should match the flattened plasma flux.

    #     Returns
    #     -------
    #     float
    #         Relative plasma flux residual. Values close to 0 indicate good convergence
    #         of the plasma flux update.
    #     """
    #     plasma_psi_step = trial_plasma_psi - self.eq1.plasma_psi
    #     self.d_plasma_psi_step = np.amax(plasma_psi_step) - np.amin(plasma_psi_step)

    #     if a_res_GS is None:
    #         a_res_GS = self.NK.F_function(
    #             trial_plasma_psi.reshape(-1),
    #             self.tokamak_psi.reshape(-1),
    #             self.profiles2,
    #         )
    #     a_res_GS = np.amax(abs(a_res_GS))

    #     r_res_GS = a_res_GS / self.d_plasma_psi_step
    #     return r_res_GS

    # def check_and_change_profiles(self, profiles_parameters=None):
    #     """
    #     Updates the plasma current profile parameters at time t+dt if new values are provided.

    #     This method checks whether a dictionary of new profile parameters is supplied.
    #     If so, it updates both the evolving equilibrium profiles (`self.profiles1`)
    #     and the auxiliary profiles (`self.profiles2`) accordingly.
    #     For profiles of type "Lao85", the internal profile initialization routine is called
    #     after updating the parameters. A flag is set to indicate that a change occurred.

    #     Parameters
    #     ----------
    #     profiles_parameters : dict or None, optional
    #         Dictionary of profile parameters to update. Keys and values should match the
    #         attributes of the profile object (see `get_profiles_values` for structure).
    #         If None, no changes are made and the profiles remain unchanged.

    #     Notes
    #     -----
    #     - Sets `self.profiles_change_flag = 1` if parameters are updated, otherwise 0.
    #     - Both the main (`profiles1`) and auxiliary (`profiles2`) profiles are updated
    #     to ensure consistency during timestep calculations.
    #     """
    #     self.profiles_change_flag = 0

    #     if profiles_parameters is not None:
    #         for par in profiles_parameters:
    #             setattr(self.profiles1, par, profiles_parameters[par])
    #             setattr(self.profiles2, par, profiles_parameters[par])
    #         if self.profiles_type == "Lao85":
    #             self.profiles1.initialize_profile()
    #             self.profiles2.initialize_profile()
    #         self.profiles_change_flag = 1

    # def check_and_change_active_coil_resistances(self, active_coil_resistances):
    #     """
    #     Checks if new active coil resistances are provided and updates them if needed.

    #     This method compares the input array of active coil resistances with the current
    #     resistances stored in `self.evol_metal_curr`. If the input is different, it resets
    #     the resistances, updates the solvers accordingly, and prints the new coil resistances.

    #     Parameters
    #     ----------
    #     active_coil_resistances : np.array or None
    #         Array of new resistances for the active coils. If None, no changes are made.

    #     Notes
    #     -----
    #     - If the input resistances are identical to the current ones, the method does nothing.
    #     - When resistances are updated, `self.set_solvers()` is called to ensure the
    #     solvers reflect the new electrical properties.
    #     - The updated resistances are printed for confirmation.
    #     """

    #     if active_coil_resistances is None:
    #         return
    #     else:
    #         if np.array_equal(
    #             active_coil_resistances, self.evol_metal_curr.active_coil_resistances
    #         ):
    #             return
    #         else:
    #             self.evol_metal_curr.reset_active_coil_resistances(
    #                 active_coil_resistances
    #             )
    #             self.set_solvers()
    #             print(self.evol_metal_curr.coil_resist)

    def nlstepper(
        self,
        active_voltage_vec,
        trial_state,
        old_state,
        profile_parameters,
        Jac=None,
        method="broyden",
        tol_curr=1e-5,
        tol_GS=1e-8,
        max_solving_iterations=20,
        verbose=1,
    ):
        init_state = trial_state

        # candidate_state = self.nlstepper2(active_voltage_vec, trial_state, old_state, profile_parameters, max_solving_iterations=3)

        trial_curr, trial_psi, _ = trial_state

        iterations = 0

        # --- Initial residual (common to both methods) ---
        resid, state_after_resid = self.F_function_curr_GS(
            trial_curr,
            old_state,
            active_voltage_vec,
            profile_parameters,
            tol_GS,
        )
        err = jnp.linalg.norm(resid) / jnp.linalg.norm(trial_curr)

        if verbose:
            print(f"Initial residual = {err:.3e}")

        # --- Both methods require initial Jacobian ---
        # Reinitialise Jac is step is too large
        if (Jac is None) and not (jnp.isnan(err)):
            Jac = self.Jac_function_curr_GS(
                trial_state, old_state, active_voltage_vec, profile_parameters
            )

        # -------------------------
        #     MAIN ITERATION
        # -------------------------
        while (
            (err > tol_curr)
            and not (jnp.isnan(err))
            and (iterations < max_solving_iterations)
        ):

            # Solve J * delta = -residual
            direction = jnp.linalg.solve(Jac, -resid)

            # 2. Backtracking line search to prevent pushing inner static solve out of bounds
            alpha = 1.0
            min_alpha = 1e-3
            step_accepted = False

            while alpha >= min_alpha:
                candidate_curr = trial_curr + alpha * direction

                # Evaluate function at candidate step
                candidate_resid, candidate_state = self.F_function_curr_GS(
                    candidate_curr,
                    old_state,
                    active_voltage_vec,
                    profile_parameters,
                    tol_GS,
                )
                candidate_err = jnp.linalg.norm(candidate_resid) / jnp.linalg.norm(
                    candidate_curr
                )

                # Accept step if residual is valid and doesn't explode
                if jnp.all(jnp.isfinite(candidate_resid)) and (
                    candidate_err < 2.0 * err
                ):
                    step_accepted = True
                    break

                alpha *= 0.5  # Reduce step size

            # 3. Fallback recovery if step fails, residual spikes, or returns NaN
            if not step_accepted or jnp.isnan(candidate_err):
                if verbose:
                    print(
                        f"\n[Warning] Step rejected at iteration {iterations+1}. recomputing Jacobian..."
                    )

                # # Recompute exact Jacobian
                Jac = self.Jac_function_curr_GS(
                    candidate_state, old_state, active_voltage_vec, profile_parameters
                )
                direction = jnp.linalg.solve(Jac, -resid)

                # # Try a conservative damped step
                candidate_curr = trial_curr + 0.1 * direction
                # candidate_resid, candidate_state = self.F_function_curr_GS(
                #     candidate_curr, old_state, active_voltage_vec, profile_parameters, tol_GS
                # )
                # candidate_err = float(jnp.linalg.norm(candidate_resid))
                # candidate_state = self.nlstepper2(
                #     active_voltage_vec,
                #     init_state,
                #     old_state,
                #     profile_parameters,
                #     max_solving_iterations=1,
                # )
                candidate_curr = candidate_state[0]
                candidate_resid, candidate_state = self.F_function_curr_GS(
                    candidate_curr,
                    old_state,
                    active_voltage_vec,
                    profile_parameters,
                    tol_GS,
                )
                candidate_err = jnp.linalg.norm(candidate_resid) / jnp.linalg.norm(
                    candidate_curr
                )

            if method == "vjp":
                # ==============================================
                #        FULL NEWTON VIA ADJOINT VJP
                # ==============================================
                Jac = self.Jac_function_curr_GS(
                    candidate_state, old_state, active_voltage_vec, profile_parameters
                )

            elif method == "broyden":
                # ==============================================
                #           QUASI-NEWTON BROYDEN
                # =============================================

                # Rank-1 update
                s = candidate_curr - trial_curr
                y = candidate_resid - resid
                denom = jnp.dot(s, s)

                if denom == 0.0:
                    raise RuntimeError("Zero denominator in Broyden update.")

                Jac = Jac + jnp.outer((y - Jac @ s), s) / denom
                if iterations > 10:
                    Jac = self.Jac_function_curr_GS(
                        candidate_state,
                        old_state,
                        active_voltage_vec,
                        profile_parameters,
                    )

            # Update state
            trial_curr = candidate_curr
            resid = candidate_resid
            state_after_resid = candidate_state

            # --- Update residual norm ---
            err = jnp.linalg.norm(resid) / jnp.linalg.norm(trial_curr)
            iterations += 1
            if verbose:
                print(
                    f"\nIteration {iterations}, residual {err:.3e}, alpha {alpha:.2e} using method={method}"
                )

        # Final state:
        new_curr = trial_curr
        new_psi, jProfilePars = self.assign_currents_solve_GS(
            new_curr,
            state_after_resid[1],
            profile_parameters[0],
            rtol_NK=tol_GS,
        )

        new_Iy = self.limiter_handler.Iy_from_jtor(self.NK.jtor(jProfilePars, new_psi))
        return (new_curr, new_psi, new_Iy), Jac

    def nlstepper2(
        self,
        active_voltage_vec,
        trial_state,
        old_state,
        profile_parameters,
        tol_curr=1e-3,
        tol_GS=1e-8,
        max_solving_iterations=10,
        verbose=1,
    ):

        trial_curr, trial_psi, _ = trial_state
        profilePars, new_resis = profile_parameters
        jCurr, jProfilePars = self.assign_currents(trial_curr, profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        trial_ppsi = trial_psi.reshape(-1) - tpsi

        iterations = 0

        # --- Initial residual (common to both methods) ---
        resid_curr, _ = self.F_function_curr_it(
            trial_curr, trial_ppsi, old_state, active_voltage_vec, profile_parameters
        )
        err_curr = jnp.linalg.norm(resid_curr) / jnp.linalg.norm(trial_curr)

        if verbose:
            print(f"Initial residual = {err_curr:.3e}")

        while iterations < max_solving_iterations:

            # update plasma flux if trial_currents and plasma_flux exceedingly far from GS solution
            # Get new GS solution corresponding to trial currents
            print("Update psi...")
            jCurr, jProfilePars = self.assign_currents(trial_curr, profilePars)
            tpsi = jnp.dot(jCurr, self.NK.coil_green)
            psi = self.NK.solve(
                trial_psi,
                jProfilePars,
                jCurr,
                target_relative_tolerance=tol_GS,
                verbose=False,
                max_solving_iterations=20,
            )
            trial_ppsi = psi.reshape(-1) - tpsi

            def Ffunc_psi(x):
                return self.F_function_psi_it(
                    trial_curr, x, old_state, active_voltage_vec, profile_parameters
                )

            print("Arnoldi on Psi...")
            res_psi = Ffunc_psi(trial_ppsi)
            update_psi, _ = nk_solver.Arnoldi_iteration(
                x0=trial_ppsi,  # trial_current expansion point
                dx=res_psi,  # first vector for current basis
                R0=res_psi,  # circuit eq. residual at trial_current expansion point: Fresidual(trial_current)
                F_function=Ffunc_psi,
                step_size=2.0,
                scaling_with_n=0.0,
                target_relative_unexplained_residual=0.5,
                max_n_directions=3,  # max number of basis vectors (must be less than number of modes + 1)
                clip=5,
            )

            trial_ppsi = trial_ppsi + update_psi

            def Ffunc_curr(x):
                return self.F_function_curr_it(
                    x, trial_ppsi, old_state, active_voltage_vec, profile_parameters
                )[0]

            print("Arnoldi on Currs...")
            res_curr = Ffunc_curr(trial_curr)
            Jac_curr = jax.jacfwd(Ffunc_curr)(trial_curr)
            update_curr = jnp.linalg.solve(Jac_curr, -res_curr)
            # update_curr, _ = nk_solver.Arnoldi_iteration(
            #                     x0=trial_curr, #trial_current expansion point
            #                     dx=res_curr, #first vector for current basis
            #                     R0=res_curr, #circuit eq. residual at trial_current expansion point: Fresidual(trial_current)
            #                     F_function=Ffunc_curr,
            #                     step_size=2.0,
            #                     scaling_with_n=0.0,
            #                     target_relative_unexplained_residual=0.5,
            #                     max_n_directions=3, # max number of basis vectors (must be less than number of modes + 1)
            #                     clip=5,
            #                     )

            trial_curr = trial_curr + update_curr

            print("Check residuals...")
            res_curr = Ffunc_curr(trial_curr)
            err_curr = jnp.linalg.norm(res_curr) / jnp.linalg.norm(trial_curr)

            res_psi = Ffunc_psi(trial_ppsi)
            err_psi = jnp.linalg.norm(res_psi) / jnp.linalg.norm(trial_ppsi)

            iterations += 1
            print(
                f"\nIteration {iterations}, residual_curr {err_curr:.3e}, residual_psi {err_psi:.3e}"
            )

            if (err_curr < 1e-5) and (err_psi < 1e-5):
                break

        # Final state:
        print("Update final state...")
        new_curr = trial_curr
        new_psi, jProfilePars = self.assign_currents_solve_GS(
            new_curr, old_state[1], profile_parameters[0], rtol_NK=1e-8
        )

        new_Iy = self.limiter_handler.Iy_from_jtor(self.NK.jtor(jProfilePars, new_psi))
        return (new_curr, new_psi, new_Iy)

    # def nlstepper(
    #     self,
    #     active_voltage_vec,
    #     trial_state,
    #     old_state,
    #     profile_parameters,
    #     Jac=None,
    #     method="broyden",
    #     tol_curr=1e-3,
    #     tol_GS=1e-4,
    #     max_solving_iterations=20,
    #     verbose=1,
    # ):
    #     trial_curr, trial_psi, _ = trial_state
    #     iterations = 0

    #     # Initial residual evaluation
    #     resid, state_after_resid = self.F_function_curr_GS(
    #         trial_curr,
    #         old_state,
    #         active_voltage_vec,
    #         profile_parameters,
    #         tol_GS,
    #     )
    #     err = float(jnp.linalg.norm(resid))

    #     if verbose:
    #         print(f"Initial residual = {err:.3e}")

    #     # Compute exact Jacobian initially or if initial residual is very high
    #     if (Jac is None) or (err > 1e3):
    #         Jac = self.Jac_function_curr_GS(
    #             trial_state, old_state, active_voltage_vec, profile_parameters
    #         )

    #     while (err > tol_curr) and (iterations < max_solving_iterations):
    #         # 1. Direct solve: J * direction = -resid
    #         try:
    #             direction = jnp.linalg.solve(Jac, -resid)
    #         except Exception:
    #             # Fallback if Jac becomes singular
    #             if verbose:
    #                 print(
    #                     "\n[Warning] Jacobian solve failed. Recomputing exact Jacobian..."
    #                 )
    #             Jac = self.Jac_function_curr_GS(
    #                 state_after_resid, old_state, active_voltage_vec, profile_parameters
    #             )
    #             direction = jnp.linalg.solve(Jac, -resid)

    #         # 2. Backtracking line search to prevent pushing inner static solve out of bounds
    #         alpha = 1.0
    #         min_alpha = 1e-3
    #         step_accepted = False

    #         while alpha >= min_alpha:
    #             candidate_curr = trial_curr + alpha * direction

    #             # Evaluate function at candidate step
    #             candidate_resid, candidate_state = self.F_function_curr_GS(
    #                 candidate_curr,
    #                 old_state,
    #                 active_voltage_vec,
    #                 profile_parameters,
    #                 tol_GS,
    #             )
    #             candidate_err = float(jnp.linalg.norm(candidate_resid))

    #             # Accept step if residual is valid and doesn't explode
    #             if jnp.all(jnp.isfinite(candidate_resid)) and (
    #                 candidate_err < 10.0 * err
    #             ):
    #                 step_accepted = True
    #                 break

    #             alpha *= 0.5  # Reduce step size

    #         # 3. Fallback recovery if step fails, residual spikes, or returns NaN
    #         if not step_accepted or jnp.isnan(candidate_err):
    #             if verbose:
    #                 print(
    #                     f"\n[Warning] Step rejected at iteration {iterations+1}. Recomputing exact Jacobian..."
    #                 )

    #             # Recompute exact Jacobian
    #             Jac = self.Jac_function_curr_GS(
    #                 state_after_resid, old_state, active_voltage_vec, profile_parameters
    #             )
    #             direction = jnp.linalg.solve(Jac, -resid)

    #             # Try a conservative damped step
    #             candidate_curr = trial_curr + 0.1 * direction
    #             candidate_resid, candidate_state = self.F_function_curr_GS(
    #                 candidate_curr,
    #                 old_state,
    #                 active_voltage_vec,
    #                 profile_parameters,
    #                 tol_GS,
    #             )
    #             candidate_err = float(jnp.linalg.norm(candidate_resid))

    #         # 4. Update Jacobian Matrix
    #         if method == "vjp":
    #             # Recompute full exact Jacobian via VJP / AD
    #             Jac = self.Jac_function_curr_GS(
    #                 candidate_state, old_state, active_voltage_vec, profile_parameters
    #             )

    #         elif method == "broyden":
    #             # Standard Direct Broyden (Rank-1 update to Jacobian matrix B)
    #             s = candidate_curr - trial_curr
    #             y = candidate_resid - resid
    #             denom = jnp.dot(s, s)

    #             # Update Jacobian matrix if step energy is non-zero
    #             if denom > 1e-12:
    #                 Jac = Jac + jnp.outer((y - Jac @ s), s) / denom
    #             else:
    #                 # Refresh exact Jacobian if step magnitude is too small
    #                 Jac = self.Jac_function_curr_GS(
    #                     candidate_state,
    #                     old_state,
    #                     active_voltage_vec,
    #                     profile_parameters,
    #                     tol_GS,
    #                 )

    #         # Advance state variables
    #         trial_curr = candidate_curr
    #         resid = candidate_resid
    #         state_after_resid = candidate_state
    #         err = candidate_err
    #         iterations += 1

    #         if verbose:
    #             print(
    #                 f"Iteration {iterations}, residual {err:.3e} (alpha={alpha:.3f}) using method={method}"
    #             )

    #     return state_after_resid, Jac

    # def unstable_mode_deformations(self, starting_dI=50, rtol_NK=1e-7, target_dIy=2e-3):
    #     """
    #     Applies the first unstable mode to evaluate plasma centroid deformations and
    #     the corresponding plasma current distribution response.

    #     This method calculates the derivatives of the current-averaged plasma coordinates
    #     (R, Z) with respect to the magnitude of the current in the unstable mode (Im),
    #     i.e., dR/dIm and dZ/dIm. It also records the plasma current distribution after
    #     applying Im and constructs a "rigidly displaced" version of the original current
    #     map for comparison.

    #     Parameters
    #     ----------
    #     starting_dI : float, optional
    #         Initial perturbation amplitude in the unstable mode used to estimate the slope
    #         of ||delta(Iy)|| / delta(Im). Default is 50.
    #     rtol_NK : float, optional
    #         Relative tolerance to be used in the static Grad-Shafranov (GS) problem.
    #         Default is 1e-7.
    #     target_dIy : float, optional
    #         Target norm of the plasma current change vector (delta(Iy)) used to scale
    #         the mode perturbation. Default is 2e-3.

    #     Attributes Updated
    #     ------------------
    #     dRZd_unstable_mode : np.ndarray
    #         Array [dR/dIm, dZ/dIm] representing the sensitivity of the plasma centroid
    #         to the applied unstable mode current.
    #     deformable_vs_rigid_jtor : tuple of np.ndarray
    #         Tuple containing:
    #         - The plasma current distribution with the unstable mode applied.
    #         - The "rigidly displaced" plasma current distribution obtained by shifting
    #         the original distribution to match the new centroid (R, Z) positions.
    #     """

    #     # apply self.linearised_sol.unstable_modes[:,0] shift to the currents
    #     # so that the Iy vector changes by a target_dIy relative change
    #     current_ = np.copy(self.currents_vec)

    #     current_[:-1] += starting_dI * np.real(self.linearised_sol.unstable_modes[:, 0])
    #     self.assign_currents_solve_GS(current_, rtol_NK)

    #     dIy_0 = self.limiter_handler.Iy_from_jtor(self.profiles2.jtor) - self.Iy

    #     rel_ndIy_0 = np.linalg.norm(dIy_0) / self.nIy
    #     final_dI = starting_dI * target_dIy / rel_ndIy_0

    #     current_ = np.copy(self.currents_vec)
    #     current_[:-1] += final_dI * np.real(self.linearised_sol.unstable_modes[:, 0])
    #     self.assign_currents_solve_GS(current_, rtol_NK)

    #     # calculcate resulting positions
    #     R0n = self.eq2.Rcurrent()
    #     Z0n = self.eq2.Zcurrent()

    #     self.dRZd_unstable_mode = np.array([R0n - self.R0, Z0n - self.Z0]) / final_dI

    #     # build vector of coordinates as needed by bilint
    #     # to 'shift' the original jtor so to match R0n and Z0n
    #     grid = np.concatenate(
    #         (
    #             self.eqR[:, :, np.newaxis] - R0n + self.R0,
    #             self.eqZ[:, :, np.newaxis] - Z0n + self.Z0,
    #         ),
    #         axis=-1,
    #     )

    #     # shift the original current
    #     shifted_current = bilinear_interpolation.biliint(
    #         self.eqR, self.eqZ, self.eq1._profiles.jtor, grid.reshape(-1, 2).T
    #     )

    #     self.deformable_vs_rigid_jtor = (
    #         self.eq2._profiles.jtor,
    #         shifted_current.reshape(self.nx, self.ny),
    #     )

    # def calculate_Leuer_parameter(self):
    #     """
    #     Calculates the Leuer stability parameter for the plasma, which quantifies
    #     the passive vertical stability provided by surrounding metals and active coils.

    #     The Leuer parameter, as defined in Leuer (1989, "Passive Vertical Stability in the Next Generation Tokamaks",
    #     Eq. 6), is the ratio of stabilising force gradients induced by metals to
    #     the de-stabilising force gradients caused by the plasma and coil currents.

    #     The calculation involves:
    #     - Mutual inductance derivatives between coils and plasma points (first and second z-derivatives).
    #     - Mutual inductances between metal coils themselves.
    #     - Plasma current distribution and coil currents.
    #     - Stabilising forces (from active and passive coils) and de-stabilising forces.
    #     - Computation of Leuer parameters in different configurations.

    #     Attributes Updated
    #     ------------------
    #     actives_stab_force : float
    #         Stabilising force due to active coils.
    #     passives_stab_force : float
    #         Stabilising force due to passive coils.
    #     all_coils_stab_force : float
    #         Stabilising force due to all metal coils (active + passive).

    #     actives_destab_force : float
    #         De-stabilising force due to active coils.
    #     passives_destab_force : float
    #         De-stabilising force due to passive coils.
    #     all_coils_destab_force : float
    #         De-stabilising force due to all metal coils.

    #     Leuer_passive_stab_over_active_destab : float
    #         Ratio of passive stabilising force to active coil de-stabilising force.
    #     Leuer_metals_stab_over_active_destab : float
    #         Ratio of total metal stabilising force to active coil de-stabilising force.
    #     Leuer_metals_stab_over_metals_destab : float
    #         Ratio of total metal stabilising force to total metal de-stabilising force.

    #     References
    #     ----------
    #     Leuer, J. A., "Passive Vertical Stability in the Next Generation Tokamaks," 1989,
    #     10.13182/FST89-A39747.
    #     """

    #     # calculate z derivative of mutual inductance matrix (between coils and plasma points)
    #     M_prime_all_coils_plasma = self.M_coils_plasma(eq=self.eq1, greens=GreensBr)
    #     M_prime_actives_plasma = M_prime_all_coils_plasma[0 : self.n_active_coils, :]
    #     M_prime_passives_plasma = M_prime_all_coils_plasma[self.n_active_coils :, :]

    #     # extract mutual inductances between metals
    #     M_coils_coils = self.evol_metal_curr.coil_self_ind
    #     M_actives_active = M_coils_coils[
    #         0 : self.n_active_coils, 0 : self.n_active_coils
    #     ]
    #     M_passives_passives = M_coils_coils[
    #         self.n_active_coils :, self.n_active_coils :
    #     ]

    #     # calculate second z derivative of mutual inductance matrix (between coils and plasma points)
    #     M_prime_prime_all_coils_plasma = self.M_coils_plasma(
    #         eq=self.eq1, greens=GreensdBrdz
    #     )
    #     M_prime_prime_actives_plasma = M_prime_prime_all_coils_plasma[
    #         0 : self.n_active_coils, :
    #     ]
    #     M_prime_prime_passives_plasma = M_prime_prime_all_coils_plasma[
    #         self.n_active_coils :, :
    #     ]

    #     # extract plasma current density vector and currents in the metals
    #     I_all_coils = self.eq1.tokamak.getCurrentsVec()
    #     I_actives = I_all_coils[0 : self.n_active_coils]
    #     I_passives = I_all_coils[self.n_active_coils :]

    #     # calculate stabilising force gradients created by actives, passives, and all metals
    #     self.actives_stab_force = (
    #         self.Iy @ M_prime_actives_plasma.T
    #     ) @ np.linalg.solve(M_actives_active, M_prime_actives_plasma @ self.Iy)
    #     self.passives_stab_force = (
    #         self.Iy @ M_prime_passives_plasma.T
    #     ) @ np.linalg.solve(M_passives_passives, M_prime_passives_plasma @ self.Iy)
    #     self.all_coils_stab_force = (
    #         self.Iy @ M_prime_all_coils_plasma.T
    #     ) @ np.linalg.solve(M_coils_coils, M_prime_all_coils_plasma @ self.Iy)

    #     # calculate de-stabilising force gradients created by actives, passives, and all metals
    #     self.actives_destab_force = self.Iy @ (
    #         M_prime_prime_actives_plasma.T @ I_actives
    #     )
    #     self.passives_destab_force = self.Iy @ (
    #         M_prime_prime_passives_plasma.T @ I_passives
    #     )
    #     self.all_coils_destab_force = self.Iy @ (
    #         M_prime_prime_all_coils_plasma.T @ I_all_coils
    #     )

    #     # use these to return the Leuer parameters in different cases
    #     self.Leuer_passive_stab_over_active_destab = (
    #         self.passives_stab_force / self.actives_destab_force
    #     )
    #     self.Leuer_metals_stab_over_active_destab = (
    #         self.all_coils_stab_force / self.actives_destab_force
    #     )
    #     self.Leuer_metals_stab_over_metals_destab = (
    #         self.all_coils_stab_force / self.all_coils_destab_force
    #     )

    # def M_coils_plasma(
    #     self,
    #     eq,
    #     greens,
    # ):
    #     """
    #     Calculates the mutual inductance matrix between all tokamak coils and plasma grid points.

    #     The matrix represents either the first or second derivative of the mutual inductance
    #     with respect to the vertical coordinate z, depending on the Greens function provided.
    #     This is used in stability and force calculations involving coil-plasma interactions.

    #     Parameters
    #     ----------
    #     eq : FreeGSNKE equilibrium Object
    #         The equilibrium containing plasma and tokamak coil information.
    #     greens : function
    #         The Greens function used for the calculation:
    #         - "GreensBr" for the first z-derivative of the magnetic field.
    #         - "GreensdBrdz" for the second z-derivative of the magnetic field.

    #     Returns
    #     -------
    #     M : np.ndarray, shape (n_coils, n_plasma_pts)
    #         Mutual inductance matrix between each coil (rows) and plasma grid point (columns),
    #         including coil polarity, multipliers, and R-coordinate weighting. The returned matrix
    #         is multiplied by -2π as per the standard formulation.

    #     Notes
    #     -----
    #     - `plasma_pts` are taken from `eq.limiter_handler.plasma_pts`, i.e., the reduced plasma domain.
    #     - Coil contributions are summed over all filaments in each coil.
    #     """

    #     # plasma grid points (inside limiter)
    #     plasma_pts = eq.limiter_handler.plasma_pts

    #     # create mutual inductance matrix
    #     M = np.zeros((len(eq.tokamak.coils_list), len(plasma_pts)))
    #     for j, labelj in enumerate(eq.tokamak.coils_list):
    #         greenm = greens(
    #             plasma_pts[:, 0, np.newaxis],
    #             plasma_pts[:, 1, np.newaxis],
    #             eq.tokamak.coils_dict[labelj]["coords"][0][np.newaxis, :],
    #             eq.tokamak.coils_dict[labelj]["coords"][1][np.newaxis, :],
    #         )
    #         greenm *= eq.tokamak.coils_dict[labelj]["polarity"][
    #             np.newaxis, :
    #         ]  # mulitply by polarity of filaments
    #         greenm *= eq.tokamak.coils_dict[labelj]["multiplier"][
    #             np.newaxis, :
    #         ]  # mulitply by mulitplier of filaments
    #         greenm *= eq.tokamak.coils_dict[labelj]["coords"][0][
    #             np.newaxis, :
    #         ]  # multiply by R co-ords
    #         M[j] = np.sum(greenm, axis=-1)  # sum over filaments

    #     return -2 * np.pi * M
