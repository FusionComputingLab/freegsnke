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
from dataclasses import dataclass
from functools import partial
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
    init_state: tuple  # (currents, plasma flux psi_p (flat), Iy)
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
        threshold_dIy_dI=0.025,
        min_dIy_dI=0.01,
        mode_removal=True,
        linearize=True,
        dIydI=None,
        dIydtheta=None,
        target_relative_tolerance_linearization=1e-8,
        force_core_mask_linearization=False,
        verbose=False,
        mode_selection="coupling",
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
        # print("Checking that the provided 'eq' and 'profiles' are a GS solution...")

        # storing the static solver
        self.NK = GSStaticSolver
        self.krylov_solver = KrylovSolver(tol=1e-6)
        # vessel_currents_vec is the vector of tokamak coil currents (the metal values, not the normal modes)
        # initial self.vessel_currents_vec values are taken from eq.tokamak
        # does not include plasma current
        vessel_currents_vec = jnp.array(eq.tokamak.getCurrentsVec())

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

        print("Instantiating nonlinear solver objects...")

        # use all points for plasma domain
        plasma_pts = jnp.concatenate(
            (
                eq.R.reshape(-1)[:, jnp.newaxis],
                eq.Z.reshape(-1)[:, jnp.newaxis],
            ),
            axis=-1,
        )

        # handles the metal circuit eq, mode properties, and performs the vessel mode decomposition
        trial_evol_metal_curr = metal_currents(
            eq=eq,
            flag_vessel_eig=1,
            flag_plasma=1,
            plasma_pts=plasma_pts,
            max_mode_frequency=10**10.0,
            selected_modes_mask=None,
            max_internal_timestep=self.max_internal_timestep,
            full_timestep=self.dt_step,
            coil_resist=custom_coil_resist,
            coil_self_ind=custom_self_ind,
        )
        trial_init_modal_currs = trial_evol_metal_curr.IvesseltoId(vessel_currents_vec)

        print("Identifying mode selection criteria...")
        if self.n_passive_coils > 0:
            fixed_n_timescale_modes = None
            if mode_selection == "timescale":
                mode_coupling_masks = None
                if fix_n_vessel_modes >= 0:
                    fixed_n_timescale_modes = fix_n_vessel_modes
                    print(
                        "      'mode_selection=timescale' selected: retaining "
                        f"the {fix_n_vessel_modes} lowest-frequency passive modes."
                    )
                else:
                    print(
                        "      'mode_selection=timescale' selected: retaining only "
                        "passive modes below 'max_mode_frequency'."
                    )
                print("      Plasma-coupling metrics are not used for mode selection. ")
            else:
                # Coupling selection starts from the GS response norm. The
                # frequency mask may also include slow modes in the threshold mode.
                # Calculate dIydI using all metal modes
                trial_dIydI = jax.jacfwd(self._calculate_init_Iy_GS, argnums=1)(
                    trial_evol_metal_curr,
                    trial_init_modal_currs,
                    eq.psi(),
                    profiles.init_params,
                )
                ndIydI = jnp.linalg.norm(trial_dIydI, axis=0)
                ordered_ndIydI = jnp.sort(ndIydI[self.n_active_coils :])
                strongest_coupling_vessel_mode = ordered_ndIydI[-1]

            if mode_selection == "coupling" and fix_n_vessel_modes >= 0:
                # select modes based on ndIydI up to fix_n_modes exactly
                print(
                    f"      'fix_n_vessel_modes' option selected --> passive structure modes that couple most to the strongest passive structure mode are being selected."
                )

                if fix_n_vessel_modes > 0:
                    threshold_value = ordered_ndIydI[-fix_n_vessel_modes]
                else:  # zero modes to be selected
                    threshold_value = (
                        strongest_coupling_vessel_mode * 1.1
                    )  # scale up so no modes are selected

                mode_coupling_mask_include = np.concatenate(
                    (
                        [True] * self.n_active_coils,
                        ndIydI[self.n_active_coils :] >= threshold_value,
                    )
                )
                mode_coupling_mask_exclude = np.concatenate(
                    (
                        [True] * self.n_active_coils,
                        ndIydI[self.n_active_coils :] >= threshold_value,
                    )
                )

            elif mode_selection == "coupling":
                print(
                    f"      'threshold_dIy_dI', 'min_dIy_dI', and 'max_mode_frequency' options selected --> passive structure modes are selected according to these thresholds."
                )
                # select modes based on ndIydI using values of threshold_dIy_dI
                mode_coupling_mask_include = np.concatenate(
                    (
                        [True] * self.n_active_coils,
                        ndIydI[self.n_active_coils :]
                        >= threshold_dIy_dI * strongest_coupling_vessel_mode,
                    )
                )
                # exclude all modes that couple less than min_dIy_dI
                mode_coupling_mask_exclude = np.concatenate(
                    (
                        [True] * self.n_active_coils,
                        ndIydI[self.n_active_coils :]
                        >= min_dIy_dI * strongest_coupling_vessel_mode,
                    )
                )
            if mode_selection == "coupling":
                mode_coupling_masks = (
                    mode_coupling_mask_include,
                    mode_coupling_mask_exclude,
                )
        else:
            print("      no passive modes present!")

            # only active coils selected
            mode_coupling_mask_include = [True] * self.n_active_coils

            # exclude all modes that couple less than min_dIy_dI
            mode_coupling_mask_exclude = mode_coupling_mask_include

            # set mode removal to false
            mode_removal = False

            mode_coupling_masks = None
            fixed_n_timescale_modes = None

        print("-----")

        print(f"Initial mode selection:")

        # enact the mode selection
        self.evol_metal_curr = metal_currents(
            eq=eq,
            flag_vessel_eig=1,
            flag_plasma=1,
            plasma_pts=plasma_pts,
            max_mode_frequency=self.max_mode_frequency,
            selected_modes_mask=None,
            mode_coupling_masks=mode_coupling_masks,
            verbose=(mode_selection == "timescale" or fix_n_vessel_modes < 0),
            fixed_n_passive_modes=fixed_n_timescale_modes,
            max_internal_timestep=self.max_internal_timestep,
            full_timestep=self.dt_step,
            coil_resist=custom_coil_resist,
            coil_self_ind=custom_self_ind,
        )

        if mode_selection == "coupling" and fix_n_vessel_modes >= 0:
            print(f"   Active coils")
            print(
                f"      total selected = {self.n_active_coils} (out of {self.n_active_coils})"
            )
            print(f"   Passive structures")
            print(f"      {fix_n_vessel_modes} selected using 'fix_n_vessel_modes'")
            print(
                f"   Total number of modes = {self.evol_metal_curr.n_independent_vars} ({self.n_active_coils} active coils + {fix_n_vessel_modes} passive structures)"
            )
        print("-----")
        self.n_metal_modes = self.evol_metal_curr.n_independent_vars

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

        init_ppsi = self.solve_plasma_flux(
            init_currs,
            profiles.init_params[1],
            self.plasma_flux(init_currs, eq.psi(), profiles.init_params[1]),
            tol_GS=1e-8,
            max_it_GS=100,
        )
        init_Iy, _ = self.calculate_Iy_noGS(
            init_currs, init_ppsi, profiles.init_params[1]
        )
        # state = (currents, plasma flux psi_p (flat), Iy)
        self.init_state = init_currs, init_ppsi, init_Iy

        print("-----")

    def _calculate_init_Iy_GS(self, metals_object, Id, trial_psi, jProfilePars):

        Ivessel = metals_object.IdtoIvessel(Id)
        init_psi = self.NK.solve(
            trial_psi,
            jProfilePars,
            Ivessel,
            target_relative_tolerance=1e-8,
            verbose=False,
            max_solving_iterations=100,
        )

        Iy = self.limiter_handler.Iy_from_jtor(self.NK.jtor(jProfilePars, init_psi))

        return Iy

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

    def plasma_flux(self, currents, psi, profilePars):
        """Plasma flux psi_p = psi - psi_tokamak(I), flat."""
        jCurr, _ = self.assign_currents(currents, profilePars)
        return psi.reshape(-1) - jnp.dot(jCurr, self.NK.coil_green)

    def total_flux(self, currents, ppsi, profilePars):
        """Total flux psi = psi_p + psi_tokamak(I), grid (nx, ny)."""
        jCurr, _ = self.assign_currents(currents, profilePars)
        return (ppsi + jnp.dot(jCurr, self.NK.coil_green)).reshape(self.eqR.shape)

    def solve_plasma_flux(
        self, currents, profilePars, ppsi_guess, tol_GS, max_it_GS=50
    ):
        """Plasma flux (flat) of the static GS solution for the given currents.
        The warm start is ppsi_guess plus the tokamak flux of these currents."""
        jCurr, jProfilePars = self.assign_currents(currents, profilePars)
        tpsi = jnp.dot(jCurr, self.NK.coil_green)
        psi = self.NK.solve(
            (ppsi_guess + tpsi).reshape(self.eqR.shape),
            jProfilePars,
            jCurr,
            target_relative_tolerance=tol_GS,
            suppress=True,
            max_solving_iterations=max_it_GS,
        )
        return psi.reshape(-1) - tpsi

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

    def calculate_Iy_GS(self, currents, trial_ppsi, profilePars):
        """(Iy, hatIy) of the static GS solution for the currents (plasma-flux warm start)."""
        ppsi = self.solve_plasma_flux(
            currents, profilePars, trial_ppsi, tol_GS=1e-8, max_it_GS=50
        )
        return self.calculate_Iy_noGS(currents, ppsi, profilePars)

    def build_linearization(self, currents, ppsi, profilePars):

        Jacs, hatIy = jax.jacfwd(self.calculate_Iy_GS, argnums=(0, 2), has_aux=True)(
            currents, ppsi, profilePars
        )

        return Jacs, hatIy

    @jax.jit
    def F_function_GS(self, trial_currents, trial_ppsi, profilePars):
        jCurr, jProfilePars = self.assign_currents(trial_currents, profilePars)

        trial_tpsi = jnp.dot(jCurr, self.NK.coil_green)

        return self.NK.F_function(trial_ppsi, trial_tpsi, jProfilePars)

    @jax.jit
    def F_function_curr(
        self,
        trial_currents,
        trial_ppsi,
        currents_old,
        Iy_old,
        active_voltage_vec,
        profilePars,
        var_resis,
    ):
        """Circuit residual R at fixed plasma flux; returns (R, Iy)."""

        Id = trial_currents[:-1]
        Ip = trial_currents[-1] * self.plasma_norm_factor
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
    def F_function_curr_psi(
        self, trial_x, currents_old, Iy_old, active_voltage_vec, profilePars, var_resis
    ):
        """Coupled residual [G; R] in x = [psi_p, I/1000]."""

        ipsi = self.eqR.size
        trial_currents = trial_x[ipsi:] * 1000.0
        trial_ppsi = trial_x[:ipsi]

        resid_psi = self.F_function_GS(trial_currents, trial_ppsi, profilePars)

        resid_curr, _ = self.F_function_curr(
            trial_currents,
            trial_ppsi,
            currents_old,
            Iy_old,
            active_voltage_vec,
            profilePars,
            var_resis,
        )

        resid = jnp.concatenate([resid_psi, resid_curr])

        return resid

    def linearize(
        self,
        new_state,
        old_state,
        active_voltage_vec,
        profile_parameters,
        wrt=("x_n1",),
    ):
        """Partial derivatives of the circuit residual R(x_n, x_{n+1}, V, theta, eta)
        on the GS manifold, at the step old_state -> new_state (both GS solutions,
        e.g. as returned by nlstepper; x = currents, psi_p = psi_p*(x)).

        wrt : any of
            "x_n1"           dR/dI_{n+1}          (n_curr, n_curr)
            "x_n"            dR/dI_n, with Iy_n = Iy(I_n, psi_p*(I_n))   (n_curr, n_curr)
            "voltage"        dR/dV                (n_curr, n_active)
            "profile_params" dR/dtheta            (n_curr, n_theta)
            "resistivity"    dR/deta              (n_curr, 1)

        Returns {name: Jacobian}. step_jacobians(...) turns them into dI_{n+1}/dz.
        Not jitted as a whole: it calls separately jitted blocks (the solver's
        _jac_reduced, _jac_old, _explicit_partials), so each compiles once per
        process whatever wrt is requested, and x_n1 reuses the solver's compile.
        """
        unknown = set(wrt) - {"x_n1", "x_n", "voltage", "profile_params", "resistivity"}
        if unknown:
            raise ValueError(f"Unknown wrt entries: {sorted(unknown)}")
        I, ppsi, _ = new_state
        I_old, ppsi_old, Iy_old = old_state
        profilePars, var_resis = profile_parameters

        out = {}
        if "x_n1" in wrt or "profile_params" in wrt:
            A, Lam = self._jac_reduced(
                I, ppsi, I_old, Iy_old, active_voltage_vec, profilePars, var_resis
            )
        if "x_n1" in wrt:
            out["x_n1"] = A
        if "x_n" in wrt:
            out["x_n"] = self._jac_old(
                I, ppsi, I_old, ppsi_old, active_voltage_vec, profilePars, var_resis
            )
        if {"voltage", "profile_params", "resistivity"} & set(wrt):
            e = self._explicit_partials(
                I, ppsi, I_old, Iy_old, active_voltage_vec, profilePars, var_resis
            )
            if "voltage" in wrt:
                out["voltage"] = e["voltage"]
            if "profile_params" in wrt:
                # theta also moves psi_p* through G: - Lambda dG/dtheta
                out["profile_params"] = e["R_theta"] - Lam @ e["G_theta"]
            if "resistivity" in wrt:
                out["resistivity"] = e["resistivity"]
        return out

    def Jac_function_curr_GS(
        self,
        new_state,
        old_state,
        active_voltage_vec,
        profile_parameters,
        wrt_old=False,
    ):
        """dR/dI_{n+1} (wrt_old=False), or (dR/dI_{n+1}, dR/dI_n) (wrt_old=True),
        see linearize. Linearised model: dI_{n+1} = -solve(A_new, A_old) dI_n."""
        if not wrt_old:
            return self.linearize(
                new_state, old_state, active_voltage_vec, profile_parameters
            )["x_n1"]
        jacs = self.linearize(
            new_state,
            old_state,
            active_voltage_vec,
            profile_parameters,
            wrt=("x_n1", "x_n"),
        )
        return jacs["x_n1"], jacs["x_n"]

    @jax.jit
    def _jac_old(
        self,
        trial_currents,
        trial_ppsi,
        currents_old,
        ppsi_old,
        active_voltage_vec,
        profilePars,
        var_resis,
    ):
        """dR/dI_n on the GS manifold, with Iy_n = Iy(I_n, psi_p,n), see _schur."""

        def R_of_old(c, p):
            Iy_c, _ = self.calculate_Iy_noGS(c, p, profilePars)
            return self.F_function_curr(
                trial_currents,
                trial_ppsi,
                c,
                Iy_c,
                active_voltage_vec,
                profilePars,
                var_resis,
            )[0]

        return self._schur(R_of_old, currents_old, ppsi_old, profilePars)[0]

    @jax.jit
    def _explicit_partials(
        self,
        trial_currents,
        trial_ppsi,
        currents_old,
        Iy_old,
        active_voltage_vec,
        profilePars,
        var_resis,
    ):
        """Explicit partials at fixed (I, psi_p): dR/dV, dR/dtheta, dG/dtheta, dR/deta."""

        def R(V, theta, eta):
            return self.F_function_curr(
                trial_currents, trial_ppsi, currents_old, Iy_old, V, theta, eta
            )[0]

        R_V, R_theta, R_eta = jax.jacfwd(R, argnums=(0, 1, 2))(
            active_voltage_vec, profilePars, var_resis
        )
        G_theta = jax.jacfwd(self.F_function_GS, argnums=2)(
            trial_currents, trial_ppsi, profilePars
        )
        return dict(
            voltage=R_V,
            R_theta=R_theta,
            G_theta=G_theta,
            resistivity=R_eta.reshape(trial_currents.size, -1),
        )

    @jax.jit
    def _jac_reduced(
        self,
        trial_currents,
        trial_ppsi,
        currents_old,
        Iy_old,
        active_voltage_vec,
        profilePars,
        var_resis,
    ):
        """(A, Lambda) of the reduced system at a GS point (trial_currents,
        trial_ppsi): A = dR/dI on the GS manifold, see _schur."""

        def R_fn(c, p):
            return self.F_function_curr(
                c, p, currents_old, Iy_old, active_voltage_vec, profilePars, var_resis
            )[0]

        return self._schur(R_fn, trial_currents, trial_ppsi, profilePars)

    def _schur(self, R_fn, curr, ppsi, profilePars):
        """Circuit residual R_fn(curr, ppsi) differentiated on the GS manifold:
        A = dR/dI - Lambda dG/dI, Lambda = dR/dpsi (dG/dpsi)^-1 (n_curr adjoint
        Krylov solves; dG/dpsi is never formed). Returns (A, Lambda)."""

        # 3. Jacobians w.r.t. curr and ppsi
        J22, J21 = jax.jacrev(R_fn, argnums=(0, 1))(curr, ppsi)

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

        return J22 - Jpert, lambdas

    @partial(jax.jit, static_argnames=("transpose",))
    def _coupled_solve(self, A_pre, I, ppsi, args, a, c, transpose=False):
        """Solve the linearised coupled system at a solution (I, ppsi),
            [R_I R_psi; G_I G_psi] [x; y] = [a; c]   (or its transpose),
        by eliminating y: A x = a - R_psi G_psi^-1 c with the Schur operator
        A = R_I - R_psi G_psi^-1 G_I applied matrix-free and inverted by GMRES,
        preconditioned with A_pre (approximate A). G_psi solves are Krylov.
        Forward-only (used as solve / transpose_solve of custom_linear_solve)."""
        theta = args[3]
        R = lambda c_, p_: self.F_function_curr(c_, p_, *args)[0]
        G = lambda c_, p_: self.F_function_GS(c_, p_, theta)
        lu = jax.scipy.linalg.lu_factor(A_pre)

        def gmres(op, b):
            return jax.scipy.sparse.linalg.gmres(
                op,
                b,
                M=lambda r: jax.scipy.linalg.lu_solve(lu, r, trans=int(transpose)),
                tol=1e-10,
                atol=0.0,
                restart=20,
                maxiter=4,
            )[0]

        if not transpose:
            _, R_I = jax.linearize(lambda c_: R(c_, ppsi), I)
            _, R_psi = jax.linearize(lambda p_: R(I, p_), ppsi)
            _, G_I = jax.linearize(lambda c_: G(c_, ppsi), I)
            _, G_psi = jax.linearize(lambda p_: G(I, p_), ppsi)
            G_psi_inv = lambda b: self.krylov_solver(G_psi, b)
            x = gmres(
                lambda v: R_I(v) - R_psi(G_psi_inv(G_I(v))), a - R_psi(G_psi_inv(c))
            )
            y = G_psi_inv(c - G_I(x))
        else:
            # [R_I^T G_I^T; R_psi^T G_psi^T] [x; y] = [a; c]
            _, R_T = jax.vjp(R, I, ppsi)  # x -> (R_I^T x, R_psi^T x)
            _, G_T = jax.vjp(G, I, ppsi)  # y -> (G_I^T y, G_psi^T y)
            G_psi_invT = lambda b: self.krylov_solver(lambda y_: G_T(y_)[1], b)
            AT = lambda v: R_T(v)[0] - G_T(G_psi_invT(R_T(v)[1]))[0]
            x = gmres(AT, a - G_T(G_psi_invT(c))[0])
            y = G_psi_invT(c - R_T(x)[1])
        return x, y

    @jax.jit
    def _jac_full(
        self, x, currents_old, Iy_old, active_voltage_vec, profilePars, var_resis
    ):
        """Dense Jacobian of F_function_curr_psi w.r.t. x = [psi_p, I/1000]."""
        return jax.jacfwd(self.F_function_curr_psi)(
            x, currents_old, Iy_old, active_voltage_vec, profilePars, var_resis
        )

    def nlstepper(
        self,
        active_voltage_vec,
        trial_state,
        old_state,
        profile_parameters,
        Jac=None,
        state="reduced",
        method="broyden",
        tol_curr=1e-5,
        tol_GS=1e-8,
        max_solving_iterations=20,
        jac_refresh=5,
        verbose=1,
        adjoint="dense",
    ):
        """Advance the coupled plasma/circuit system by one implicit time step.

        Parameters
        ----------
        active_voltage_vec : jax.Array
            Voltages applied to the active coils over [t, t+dt].
        trial_state, old_state : tuple
            (currents, psi_p, Iy), psi_p the flat plasma flux (total flux grid:
            total_flux(currents, psi_p, profilePars)). old_state is the state at
            time t; trial_state is the initial guess for t+dt (often old_state).
        profile_parameters : tuple
            (profilePars, var_resis): profile parameters (without Ip) and the
            plasma resistivity multiplier.
        Jac : jax.Array, optional
            Jacobian matrix from a previous call (same `state`), reused as the
            starting Jacobian.
        state : "reduced" | "full"
            reduced: Newton on the currents, the plasma held in GS equilibrium at
            every residual evaluation. full: Newton on (psi_p, currents) together,
            with a dense Jacobian.
        method : "newton" | "lagged" | "broyden"
            newton: Jacobian rebuilt every iteration. lagged: rebuilt every
            jac_refresh iterations. broyden: rank-1 updates, rebuilt every
            jac_refresh iterations. All rebuild it when the line search fails.
        adjoint : "dense" | "matfree"
            How the implicit derivatives are computed (state="reduced" only).
            dense: the exact Jacobian A is rebuilt at the solution (n_curr
            adjoint Krylov solves); best for many tangents (jacfwd, linearize).
            matfree: A is applied as an operator and inverted by GMRES,
            preconditioned with the solve's approximate A; one GMRES per tangent
            or cotangent, so much cheaper for jax.grad or a few vjps.

        Returns
        -------
        (new_state, Jac)

        Derivatives
        -----------
        The step is differentiable (jax.jvp / jax.grad, also through several
        steps) w.r.t. active_voltage_vec, old_state and profile_parameters, by an
        implicit-function custom_jvp rule (_step). trial_state gets no derivative.
        """
        profilePars, var_resis = profile_parameters
        currents_old, _, Iy_old = old_state  # the old flux is not needed
        if adjoint not in ("dense", "matfree"):
            raise ValueError(f"Unknown adjoint='{adjoint}'")
        if state == "reduced":
            form = _Reduced(tol_GS, adjoint)
        elif state == "full":
            if adjoint != "dense":
                raise ValueError(
                    "adjoint='matfree' is only available for state='reduced'"
                )
            form = _Full()
        else:
            raise ValueError(f"Unknown state='{state}'")

        x0, guess = form.initial(self, trial_state, profilePars)
        jac = None if Jac is None else form.from_matrix(Jac)
        new_curr, new_ppsi, Jac, _ = _step(
            self,
            form,
            (method, tol_curr, max_solving_iterations, jac_refresh, verbose),
            jac,
            x0,
            guess,
            currents_old,
            Iy_old,
            active_voltage_vec,
            profilePars,
            var_resis,
        )
        # outside the custom_jvp: ordinary AD carries the derivatives to Iy
        new_Iy, _ = self.calculate_Iy_noGS(new_curr, new_ppsi, profilePars)
        return (new_curr, new_ppsi, new_Iy), Jac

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


# ======================================================================
# Time step: the two formulations and the quasi-Newton loop
# ======================================================================


@dataclass(frozen=True)
class _Reduced:
    """Unknown x = currents; psi_p = psi_p*(x) by a GS solve at every residual.
    Jacobian: (A, Lambda) from nl_solver._schur. Implicit derivatives: from the
    exact A at the solution (adjoint="dense") or matrix-free (adjoint="matfree",
    nl_solver._tangent_matfree, the solve's approximate A as preconditioner)."""

    tol_GS: float
    adjoint: str = "dense"

    @property
    def exact_jacobian(self):
        return self.adjoint == "dense"

    def initial(self, model, trial_state, profilePars):
        return trial_state[0], trial_state[1]

    def residual(self, model, x, ppsi_guess, *args):
        ppsi = model.solve_plasma_flux(x, args[3], ppsi_guess, self.tol_GS)
        resid, _ = model.F_function_curr(x, ppsi, *args)
        return resid, (x, ppsi), ppsi

    def jacobian(self, model, x, sol, *args):
        return model._jac_reduced(sol[0], sol[1], *args)

    def matrix(self, jac):
        return jac[0]

    def with_matrix(self, jac, A):
        return (A, jac[1])

    def from_matrix(self, A):
        return (A, None)

    def tangent(self, model, jac, x, sol, args, dargs):
        """(dI, dpsi_p) from the exact (A, Lambda) at the solution:
        dI = -A^-1 (dR - Lambda dG_theta), dpsi_p = -G_psi^-1 (G_I dI + dG_theta)."""
        I, ppsi = sol
        if self.adjoint == "matfree":
            return self._tangent_matfree(model, jac[0], sol, args, dargs)
        A, Lam = jac
        theta, dtheta = args[3], dargs[3]
        _, dR = jax.jvp(lambda *a: model.F_function_curr(I, ppsi, *a)[0], args, dargs)
        _, dG = jax.jvp(
            lambda th: model.F_function_GS(I, ppsi, th), (theta,), (dtheta,)
        )
        dI = _lu_linear_solve(A, -(dR - Lam @ dG))
        _, G_I = jax.linearize(lambda c: model.F_function_GS(c, ppsi, theta), I)
        _, G_psi = jax.linearize(lambda p: model.F_function_GS(I, p, theta), ppsi)
        dppsi = jax.lax.custom_linear_solve(
            G_psi,
            -(G_I(dI) + dG),
            solve=lambda mv, b: model.krylov_solver(mv, b),
            transpose_solve=lambda mvT, b: model.krylov_solver(mvT, b),
        )
        return dI, dppsi

    def _tangent_matfree(self, model, A_pre, sol, args, dargs):
        """(dI, dpsi_p) from [R_I R_psi; G_I G_psi] [dI; dpsi_p] = -[dR; dG_theta]
        without forming A (nl_solver._coupled_solve). The matvec is the
        linearised (R, G), so jax.grad transposes it; the solves are not."""
        I, ppsi = sol
        theta, dtheta = args[3], dargs[3]
        _, dR = jax.jvp(lambda *a: model.F_function_curr(I, ppsi, *a)[0], args, dargs)
        _, dG = jax.jvp(
            lambda th: model.F_function_GS(I, ppsi, th), (theta,), (dtheta,)
        )
        _, R_lin = jax.linearize(
            lambda c, p: model.F_function_curr(c, p, *args)[0], I, ppsi
        )
        _, G_lin = jax.linearize(lambda c, p: model.F_function_GS(c, p, theta), I, ppsi)
        # one flat right-hand side [-dR; -dG]: linear in the tangents as a whole
        # (dG alone is a constant zero when theta is not differentiated)
        n = I.size
        split = lambda v: (v[:n], v[n:])

        def solve(b, transpose):
            return jnp.concatenate(
                model._coupled_solve(
                    A_pre, I, ppsi, args, *split(b), transpose=transpose
                )
            )

        dx = jax.lax.custom_linear_solve(
            lambda v: jnp.concatenate([R_lin(*split(v)), G_lin(*split(v))]),
            -jnp.concatenate([dR, dG]),
            solve=lambda _, b: solve(b, False),
            transpose_solve=lambda _, b: solve(b, True),
        )
        return split(dx)


@dataclass(frozen=True)
class _Full:
    """Unknown x = [psi_p, currents/1000] (as in F_function_curr_psi).
    Jacobian: dense, by forward-mode AD."""

    exact_jacobian = True

    def initial(self, model, trial_state, profilePars):
        return jnp.concatenate([trial_state[1], trial_state[0] / 1000.0]), None

    def residual(self, model, x, guess, *args):
        n = model.eqR.size
        resid = model.F_function_curr_psi(x, *args)
        return resid, (x[n:] * 1000.0, x[:n]), guess

    def jacobian(self, model, x, sol, *args):
        return model._jac_full(x, *args)

    def matrix(self, jac):
        return jac

    def with_matrix(self, jac, A):
        return A

    def from_matrix(self, A):
        return A

    def tangent(self, model, jac, x, sol, args, dargs):
        """(dI, dpsi_p) from the exact dense Jacobian J at the solution: dx = -J^-1 dF."""
        _, dF = jax.jvp(lambda *a: model.F_function_curr_psi(x, *a), args, dargs)
        dx = _lu_linear_solve(jac, -dF)
        n = model.eqR.size
        return dx[n:] * 1000.0, dx[:n]


def _rel_err(r, x):
    return jnp.linalg.norm(r) / jnp.maximum(jnp.linalg.norm(x), 1e-14)


def _newton_solve(
    form, model, args, jac, x, guess, method, tol, max_iter, jac_refresh, verbose
):
    """Damped quasi-Newton iteration for form.residual(x) = 0 (eager).

    Line search: alpha = 1, 1/2, ... down to 1e-3; a step is accepted if the
    residual is finite and below twice the current one. If no step is accepted,
    the Jacobian is rebuilt at the current point and a 0.1-damped step taken.

    Returns x, sol, jac, converged, jac_at_x (jac was built at the returned x).
    """
    if method not in ("newton", "lagged", "broyden"):
        raise ValueError(f"Unknown method='{method}'")

    resid, sol, guess = form.residual(model, x, guess, *args)
    err = _rel_err(resid, x)
    if verbose:
        print(f"Initial residual = {err:.3e}")
    if not (jnp.all(jnp.isfinite(resid)) and jnp.isfinite(err)):
        warnings.warn("Non-finite initial residual: time step not solved.")
        return x, sol, jac, False, False

    jac_at_x = False
    if jac is None:
        jac = form.jacobian(model, x, sol, *args)
        jac_at_x = True

    it = 0
    while err > tol and it < max_iter:
        direction = jnp.linalg.solve(form.matrix(jac), -resid)

        alpha, accepted = 1.0, False
        while alpha >= 1e-4:
            cx = x + alpha * direction
            cr, csol, cguess = form.residual(model, cx, guess, *args)
            cerr = _rel_err(cr, cx)
            if jnp.all(jnp.isfinite(cr)) and cerr < err:
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            if verbose:
                print(
                    f"[Warning] step rejected at iteration {it + 1}: rebuilding the Jacobian"
                )
            if not jac_at_x:
                jac = form.jacobian(model, x, sol, *args)
                jac_at_x = True
            alpha = 0.1
            cx = x + alpha * jnp.linalg.solve(form.matrix(jac), -resid)
            cr, csol, cguess = form.residual(model, cx, guess, *args)
            cerr = _rel_err(cr, cx)
            if not (jnp.all(jnp.isfinite(cr)) and jnp.isfinite(cerr)):
                warnings.warn("Non-finite residual after the damped step: stopping.")
                break

        s, y = cx - x, cr - resid
        x, resid, sol, guess, err = cx, cr, csol, cguess, cerr
        it += 1

        if err <= tol:  # converged: no Jacobian update needed
            jac_at_x = False
        elif method == "newton" or it % jac_refresh == 0:
            jac = form.jacobian(model, x, sol, *args)
            jac_at_x = True
        else:
            jac_at_x = False
            ss = jnp.dot(s, s)
            if method == "broyden" and ss > 0.0:
                A = form.matrix(jac)
                jac = form.with_matrix(jac, A + jnp.outer(y - A @ s, s) / ss)

        if verbose:
            print(f"Iteration {it}, residual {err:.3e}, alpha {alpha:.2e} ({method})")

    converged = bool(jnp.isfinite(err) and err <= tol)
    if not converged:
        warnings.warn(
            f"Time step not converged: residual {float(err):.2e} > {tol:.1e} after {it} iterations."
        )
    return x, sol, jac, converged, jac_at_x


def step_jacobians(jacs):
    """Step Jacobians dI_{n+1}/dz = -(dR/dI_{n+1})^-1 dR/dz for every entry z of
    nl_solver.linearize(...) other than "x_n1" (which must be included); one LU.
    E.g. linearised model dI_{n+1} = step["x_n"] dI_n + step["voltage"] dV + ..."""
    lu = jax.scipy.linalg.lu_factor(jacs["x_n1"])
    return {
        k: -jax.scipy.linalg.lu_solve(lu, v) for k, v in jacs.items() if k != "x_n1"
    }


def _lu_linear_solve(A, b):
    """A^-1 b with one LU factorisation, transposable (for jax.grad)."""
    lu = jax.scipy.linalg.lu_factor(A)
    return jax.lax.custom_linear_solve(
        lambda v: A @ v,
        b,
        solve=lambda _, r: jax.scipy.linalg.lu_solve(lu, r),
        transpose_solve=lambda _, r: jax.scipy.linalg.lu_solve(lu, r, trans=1),
    )


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _step(
    model, form, opts, jac, x0, guess, currents_old, Iy_old, V, profilePars, var_resis
):
    """One implicit time step: returns (I*, psi_p*, Jacobian matrix, converged).

    Derivatives w.r.t. (currents_old, Iy_old, V, profilePars, var_resis) come
    from the implicit function theorem (_step_jvp); jac, x0 and guess (warm
    starts) get none.
    """
    args = (currents_old, Iy_old, V, profilePars, var_resis)
    _, (I, ppsi), jac, converged, _ = _newton_solve(
        form, model, args, jac, x0, guess, *opts
    )
    return I, ppsi, form.matrix(jac), jnp.asarray(converged)


@_step.defjvp
def _step_jvp(model, form, opts, primals, tangents):
    """Implicit derivative at the solution of {R = 0, G = 0}: the formulation's
    Jacobian is rebuilt at the solution unless it was built there (or the
    formulation does not need it: reduced with adjoint="matfree"), then
    form.tangent solves for (dI, dpsi_p). Linear and transposable in the
    tangents, so jax.grad works by transposition."""
    jac, x0, guess = primals[:3]
    args, dargs = primals[3:], tangents[3:]

    x, sol, jac_out, converged, jac_at_x = _newton_solve(
        form, model, args, jac, x0, guess, *opts
    )
    if not converged:
        warnings.warn("Time step not converged: implicit derivatives are inaccurate.")
    if jac_at_x or not form.exact_jacobian:
        jac_exact = jac_out
    else:
        jac_exact = form.jacobian(model, x, sol, *args)
    dI, dppsi = form.tangent(model, jac_exact, x, sol, args, dargs)

    J = form.matrix(jac_out)
    primal_out = (sol[0], sol[1], J, jnp.asarray(converged))
    tangent_out = (dI, dppsi, jnp.zeros_like(J), np.zeros((), dtype=jax.dtypes.float0))
    return primal_out, tangent_out
