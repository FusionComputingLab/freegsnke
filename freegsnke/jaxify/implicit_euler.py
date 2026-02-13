import jax
import jax.numpy as np
import equinox as eqx

class implicit_euler_solver(eqx.Module):
    """An implicit Euler time stepper for the linearized circuit equation. Solves an equation of type

    $$M\dot{I} + RI = F$$,

    with generic M, R and F. The internal_stepper and full_stepper solve for I(t+dt) using

    $$I(t+dt) = (M + Rdt)^{-1} (Fdt + MI(t))$$.

    It allows for a different M != L, where

    $$I(t+dt) = (M + Rdt)^{-1} (Fdt + LI(t))$$.
    """
    Mmatrix: jax.Array
    Rmatrix: jax.Array
    Lmatrix: jax.Array
    inverse_operator: jax.Array
    full_timestep: float
    max_internal_timestep: float
    internal_timestep: float
    n_steps: int
    empty_U: jax.Array

    def __init__(self, Mmatrix, Rmatrix, full_timestep, max_internal_timestep):
        """Sets up the implicit euler solver

        Parameters
        ----------
        Mmatrix : np.ndarray
            (NxN) Mutual inductance matrix
        Rmatrix : np.ndarray
            (NxN) Diagonal resistance matrix
        full_timestep : float
            Full timestep (dt) for the stepper
        max_internal_timestep : float
            Maximum size of the intermediate timesteps taken during the stepper. If max_internal_timestep >= full_timestep, then the stepper only takes one step of size full_timestep
        """
        self.Mmatrix = Mmatrix
        self.Lmatrix = Mmatrix
        self.Rmatrix = Rmatrix
        dims=Mmatrix.shape[0]
        
        self.set_timesteps(full_timestep, max_internal_timestep)
        self.empty_U = np.zeros(dims)  # dummy voltage vector

    # def set_Mmatrix(self, Mmatrix):
    #     """Updates the mutual inductance matrix. If the mutual inductance matrix and/or the resistance matrix is updated, the inverse operator needs to be recalculated using `self.calc_inverse_operator()`.

    #     Parameters
    #     ----------
    #     Mmatrix : np.ndarray
    #         (NxN) Mutual inductance matrix
    #     """
    #     self.Mmatrix = Mmatrix

    # def set_Lmatrix(self, Lmatrix):
    #     """Set a separate mutual inductance matrix L != M.

    #     Parameters
    #     ----------
    #     Lmatrix : np.ndarray
    #         (NxN) Mutual inductance matrix
    #     """
    #     self.Lmatrix = Lmatrix

    # def set_Rmatrix(self, Rmatrix):
    #     """Updates the resistance matrix. If the mutual inductance matrix and/or the resistance matrix is updated, the inverse operator needs to be recalculated using `self.calc_inverse_operator()`.

    #     Parameters
    #     ----------
    #     Rmatrix : np.ndarray
    #         (NxN) Diagonal resistance matrix
    #     """
    #     self.Rmatrix = Rmatrix

    def calc_inverse_operator(self):
        """Calculates the inverse operator (M + Rdt)^-1
        Note this needs done when M or R are updated
        """
        self.inverse_operator = np.linalg.inv(
            self.Mmatrix + self.internal_timestep * self.Rmatrix
        )

    def set_timesteps(self, full_timestep, max_internal_timestep):
        """Sets the timesteps for the stepper and (re)calculate the inverse operator

        Parameters
        ----------
        full_timestep : float
            Full timestep (dt) for the stepper
        max_internal_timestep : float
            Maximum size of the intermediate timesteps taken during the stepper.
            If max_internal_timestep < full_timestep, multiple steps are taken up to dt=full_timestep
        """
        self.full_timestep = full_timestep
        self.max_internal_timestep = max_internal_timestep
        self.n_steps = np.ceil(full_timestep / max_internal_timestep)
        self.internal_timestep = self.full_timestep / self.n_steps
        self.calc_inverse_operator()

    def internal_stepper(self, It, dtforcing):
        """Calculates the next internal timestep I(t + internal_timestep)

        Parameters
        ----------
        It : np.ndarray
            Length N vector of the currents, I, at time t
        dtforcing : np.ndarray
            Lenght N vector of the forcing F dt,  at time t
            multiplied by self.internal_timestep
        """
        Itpdt = np.dot(self.inverse_operator, dtforcing + np.dot(self.Lmatrix, It))
        return Itpdt

    def full_stepper(self, It, forcing):
        """Calculates the next full timestep I(t + `self.full_timestep`) by repeatedly
        solving for the internal timestep I(t + `self.internal_timestep`) for `self.n_steps` steps

        Parameters
        ----------
        It : np.ndarray
            Length N vector of the currents, I, at time t
        forcing : np.ndarray
            Lenght N vector of the forcing, F,  at time t
        """
        dtforcing = forcing * self.internal_timestep
        nsteps = int(self.n_steps)
        for _ in range(nsteps):
            It = self.internal_stepper(It, dtforcing)
            # self.intermediate_results[:, i] = It

        return It