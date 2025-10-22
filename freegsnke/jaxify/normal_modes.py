import numpy as np
import jax.numpy as jnp
import equinox as eqx
import jax

"""This calculates matrix data needed for normal mode decomposition of the vessel.
Resistance data (coil_resist) and metal mutual inductance matrix (coil_self_ind)
are as calculated in self.py 
Matrix data calculated here is used to reformulate the system of circuit eqs,
primarily in circuit_eq_metal.py
"""


class mode_decomposition(eqx.Module):
    """Sets up the vessel mode decomposition to be used by the dynamic solver(s)"""

    coil_resist: jax.Array
    coil_self_ind: jax.Array
    Pmatrix: jax.Array
    Pmatrix_inverse: jax.Array
    w_passive: jax.Array
    n_coils: int
    n_active_coils: int

    def __init__(self, coil_resist, coil_self_ind, n_coils, n_active_coils):
        """Instantiates the class

        Parameters
        ----------
        coil_resist : np.array
            1d array of resistance values for all machine conducting elements,
            including both active coils and passive structures
        coil_self_ind : np.array
            2d matrix of mutual inductances between all pairs of machine conducting elements,
            including both active coils and passive structures
        """

        # check number of coils is compatible with data provided
        check = len(coil_resist) == n_coils
        check *= np.size(coil_self_ind) == n_coils**2
        if check == False:
            raise ValueError(
                "Resistance vector or self inductance matrix are not compatible with number of coils"
            )

        self.n_active_coils = n_active_coils
        self.n_coils = n_coils
        self.coil_resist = jnp.asarray(coil_resist)
        self.coil_self_ind = jnp.asarray(coil_self_ind)

        # 1. active coils
        # normal modes are not used for the active coils,
        # but they're calculated here for the check on negative eigenvalues below
        r12 = np.diag(self.coil_resist[: self.n_active_coils] ** 0.5)
        mm = self.coil_self_ind[: self.n_active_coils, : self.n_active_coils]
        w, v = np.linalg.eig(r12 @ np.linalg.solve(mm, r12))
        ordw = np.argsort(w)
        w_active = w[ordw]

        # 2. passive structures
        rm1 = np.diag(self.coil_resist[self.n_active_coils :] ** -1)
        mm = self.coil_self_ind[self.n_active_coils :, self.n_active_coils :]
        w, v = np.linalg.eig(rm1 @ mm)
        # w as calculated here are timescales
        # here we switch to frequencies
        w = 1.0 / w
        ordw = np.argsort(w)
        self.w_passive = w[ordw]
        Pmatrix_passive = v[:, ordw]

        # A sign convention for the sign of the normal modes is set
        # The way this is achieved is just a choice:
        # Pmatrix_passive /= np.sign(np.sum(Pmatrix_passive, axis=0, keepdims=True))

        # find inverse
        # Pmatrix_passive_m1 = np.linalg.inv(Pmatrix_passive)

        if np.any(w_active < 0):
            print(
                "Negative eigenvalues in active coils! Please check coil sizes and coordinates."
            )
        if np.any(self.w_passive < 0):
            print(
                "Negative eigenvalues in passive vessel! Please check coil sizes and coordinates."
            )

        # compose full
        Pmatrix = np.zeros((self.n_coils, self.n_coils))
        # self.Pmatrixm1 = np.zeros((self.n_coils, self.n_coils))
        # set active
        Pmatrix[: self.n_active_coils, : self.n_active_coils] = np.eye(
            self.n_active_coils
        )
        # self.Pmatrixm1[: self.n_active_coils, : self.n_active_coils] = np.eye(
        #     self.n_active_coils
        # )
        # set passive
        Pmatrix[self.n_active_coils :, self.n_active_coils :] = (
            1.0 * Pmatrix_passive
        )
        # self.Pmatrixm1[self.n_active_coils :, self.n_active_coils :] = (
        #     1.0 * Pmatrix_passive_m1
        # )

        self.Pmatrix = jnp.asarray(Pmatrix)

        # calculate the inverse
        self.Pmatrix_inverse = jnp.linalg.solve(
            self.Pmatrix.T @ self.Pmatrix, self.Pmatrix.T
        )

    def normal_modes_greens(self, eq_vgreen):
        """
        Calculates the green functions of the vessel normal modes,
        i.e. the psi flux per unit current for each mode.

        Parameters
        ----------
        eq_vgreen : np.array
            the vectorised green functions of each coil.
            Can be found at eq._vgreen. np.shape(eq_vgreen)=(n_coils, nx, ny)
        """

        dgreen = jnp.sum(
            eq_vgreen[jnp.newaxis, :, :, :]
            * self.Pmatrix_inverse[:, :, jnp.newaxis, jnp.newaxis],
            axis=1,
        )

        return dgreen
