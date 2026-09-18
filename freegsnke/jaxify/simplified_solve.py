"""
Implements a 'simplified' set of discretised current equations (coupling metals and plasma)
in which the normalised distribution of the plasma current is assumed known (but not the magnitude of the plasma current).
This makes the system of current equations linear.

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

import equinox as eqx
import jax
import jax.numpy as jnp


class simplified_solver_J1(eqx.Module):
    """Takes the full system of circuit equations (discretised in time and over the reduced plasma domain)
    and applies that  $$I_y(t+dt) = \hat{I_y}*I_p(t+dt)$$
    where $\hat{I_y}$ is assigned and such that np.sum(\hat{I_y})=1.
    With this hypothesis, the system can be (linearly) solved to find ALL of the extensive currents at t+dt
    (metal current and total plasma current).
    """

    full_timestep: float
    plasma_norm_factor: float
    plasma_resistance_1d: jax.Array
    Lambdam1: jax.Array
    n_independent_vars: int = eqx.field(static=True)
    Pm1Rm1: jax.Array
    Pm1Rm1Mey: jax.Array
    MyeP: jax.Array
    Rmatrix: jax.Array

    def __init__(
        self,
        Lambdam1,
        P,
        Pm1,
        Rm1,
        Mey,
        plasma_norm_factor,
        plasma_resistance_1d,
        full_timestep=0.0001,
    ):
        """Initialises the solver for the extensive currents.

        Based on the input plasma properties and coupling matrices, it prepares:
            - an instance of the implicit Euler solver implicit_euler_solver()
            - internal time-stepper for the implicit-Euler

        Parameters
        ----------
        eq : class
            FreeGSNKE equilibrium Object
        Lambdam1: np.array
            State matrix of the circuit equations for the metal in normal mode form:
            P is the identity on the active coils and diagonalises the isolated dynamics
            of the passive coils, R^{-1}L_{passive}
        P: np.array
            change of basis matrix, as defined above, with modes appropriately removed
        Pm1: np.array
            Inverse of the change of basis matrix, as defined above, with modes appropriately removed
        Rm1: np.array
            matrix of all metal resitances to the power of -1. Diagonal.
        Mey: np.array
            matrix of inductance values between grid points in the reduced plasma domain and all metal coils
            (active coils and passive-structure filaments)
            Calculated by the metal_currents object
        plasma_norm_factor: float
            an overall factor to work with a rescaled plasma current, so that
            it's within a comparable range with metal currents
        plasma_resistance_1d: np.array
            plasma reistance in each (reduced domain) plasma cell, R_yy, raveled to be of the same shape as I_y,
            the lumped total plasma resistance is obtained by contracting
            \hat{I_y}R_{yy}\hat{I_{y}} = I_y R_{yy} I_{y} / I_{p}^2
        full_timestep: float
            full timestep requested to the implicit-Euler solver

        """

        self.full_timestep = full_timestep
        self.plasma_norm_factor = plasma_norm_factor
        self.n_independent_vars = jnp.shape(Lambdam1)[0]
        self.Lambdam1 = Lambdam1

        self.Pm1Rm1 = Pm1 @ Rm1
        self.Pm1Rm1Mey = jnp.matmul(self.Pm1Rm1, Mey)
        self.MyeP = jnp.matmul(Mey.T, P).T

        self.plasma_resistance_1d = plasma_resistance_1d
        self.Rmatrix = jnp.eye(self.n_independent_vars + 1)

    def prepare_solver(
        self,
        var_resis,
        hatIy_left,
        hatIy_0,
        hatIy_1,
        active_voltage_vec,
        Myy_hatIy_left,
    ):
        """Computes the actual matrices that are needed in the ODE for the extensive currents
         and that must be passed to the implicit-Euler solver.

        Parameters
        ----------
        hatIy_left: np.array
            normalised plasma current distribution on the reduced domain.
            This is used to left-contract the plasma evolution equation
            (e.g. at time t, or t+dt, or a combination)
        hatIy_0: np.array
            normalised plasma current distribution on the reduced domain at time t
        hatIy_1: np.array
            (guessed) normalised plasma current distribution on the reduced domain at time t+dt
        active_voltage_vec: np.array
            voltages applied to the active coils
        Myy_hatIy_left : np.array
            The matrix product np.dot(Myy, hatIy_left) in the same reduced domain as hatIy_left
            This is provided by Myy_handler
        """

        Rp = jnp.sum(self.plasma_resistance_1d * var_resis * hatIy_left * hatIy_1)
        Mmatrix = jnp.eye(self.n_independent_vars + 1)
        Mmatrix = Mmatrix.at[:-1, :-1].set(self.Lambdam1)
        Lmatrix = Mmatrix
        Mmatrix = Mmatrix.at[-1, :-1].set(
            jnp.dot(self.MyeP, hatIy_left) / (Rp * self.plasma_norm_factor)
        )
        Lmatrix = Lmatrix.at[-1, :-1].set(Mmatrix[-1, :-1])

        simplified_mutual = self.Pm1Rm1Mey * self.plasma_norm_factor
        Mmatrix = Mmatrix.at[:-1, -1].set(jnp.dot(simplified_mutual, hatIy_1))
        Lmatrix = Lmatrix.at[:-1, -1].set(jnp.dot(simplified_mutual, hatIy_0))

        simplified_self_left = Myy_hatIy_left / Rp
        simplified_self_1 = jnp.dot(simplified_self_left, hatIy_1)
        simplified_self_0 = jnp.dot(simplified_self_left, hatIy_0)
        Mmatrix = Mmatrix.at[-1, -1].set(simplified_self_1)
        Lmatrix = Lmatrix.at[-1, -1].set(simplified_self_0)

        # self.solver.set_Lmatrix(self.Lmatrix)
        # self.solver.set_Mmatrix(self.Mmatrix)
        # recalculate the inverse operator
        # self.solver.calc_inverse_operator()
        n_active_coils = active_voltage_vec.shape[0]
        empty_U = jnp.zeros(self.Pm1Rm1.shape[1])
        empty_U = empty_U.at[:n_active_coils].set(active_voltage_vec)
        forcing = jnp.zeros(self.n_independent_vars + 1)
        forcing = forcing.at[:-1].set(jnp.dot(self.Pm1Rm1, empty_U))

        return Mmatrix, Lmatrix, forcing

    @jax.jit
    def stepper(
        self,
        var_resis,
        It,
        hatIy_left,
        hatIy_0,
        hatIy_1,
        active_voltage_vec,
        Myy_hatIy_left,
    ):
        """Computes and returns the set of extensive currents at time t+dt

        Parameters
        ----------
        It: np.array
            vector of all extensive currents at time t: It = (all metals, plasma)
            with dimension self.n_independent_vars + 1. Metal currents expressed in
            terms of normal modes.
        hatIy_left: np.array
            normalised plasma current distribution on the reduced domain.
            This is used to left-contract the plasma evolution equation
            (e.g. at time t, or t+dt, or a combination)
        hatIy_0: np.array
            normalised plasma current distribution on the reduced domain at time t
        hatIy_1: np.array
            (guessed) normalised plasma current distribution on the reduced domain at time t+dt
        active_voltage_vec: np.array
            voltages applied to the active coils
        Myy_hatIy_left : np.array
            The matrix product np.dot(Myy, hatIy_left) in the same reduced domain as hatIy_left
            This is provided by Myy_handler

        Returns
        -------
        Itpdt: np.array
            currents (active coils, vessel eigenmodes, total plasma current) at time t+dt
        """
        Mmat, Lmat, forcing = self.prepare_solver(
            var_resis, hatIy_left, hatIy_0, hatIy_1, active_voltage_vec, Myy_hatIy_left
        )
        invOp = jnp.linalg.inv(Mmat + self.full_timestep * self.Rmatrix)
        Itpdt = jnp.dot(invOp, self.full_timestep * forcing + jnp.dot(Lmat, It))

        return Itpdt
