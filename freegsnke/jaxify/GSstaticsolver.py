import numpy as np
import jax
import jax.numpy as jnp
import lineax as lx
import equinox as eqx

from functools import partial
from .plasma_domain import build_plasma_domain
from .greens import Greens, mu0

from . import gs_solver
from . import nk_solver

class KrylovSolver(eqx.Module):
    solver: lx.GMRES = eqx.field(static=True)

    def __init__(self, tol):
        self.solver = lx.GMRES(atol=tol,rtol=tol,restart=10)

    def __call__(self, A, b):
        operator = lx.FunctionLinearOperator(A, b)
        solution = lx.linear_solve(
            operator,
            b,
            solver=self.solver
        )
        return solution.value

class NKGSsolver(eqx.Module):

    """Solver for the non-linear forward Grad Shafranov (GS) 
    static problem. Here, the GS problem is written as a root
    problem in the plasma flux psi. This root problem is 
    solved by a Newton method or a Newton-Krylov method.

    The solution domain is set at instantiation time, through the 
    input freeGS equilibrium object.

    The non-linear solver itself is called using the 'solve' method.
    """
    R: jax.Array
    Z: jax.Array
    dRdZ: float
    coil_green: jax.Array
    bndry_indices: jax.Array
    bndry_green: jax.Array
    profile: eqx.Module
    limiter: eqx.Module
    linear_GS_solver: eqx.Module
    krylov_solver: eqx.Module
     
    def __init__(self, eq, profile, limiter_func, linear_solver='dst', precompute_boundary_greens=True):

        """Instantiates the solver object.
        Based on the domain grid of the input equilibrium object, it prepares
        - the linear solver 'self.linear_GS_solver'
        - the response matrix of boundary grid points 'self.greens_boundary'


        Parameters
        ----------
        eq : a freeGS equilibrium object.
             The domain grid defined by (eq.R, eq.Z) is the solution domain 
             adopted for the GS problems. Calls to the nonlinear solver will
             use the grid domain set at instantiation time. Re-instantiation 
             is necessary in order to change the propertes of either grid or
             domain.
        profile: a jaxify-ed profile object as defined in jaxify.jtor that
                defines the toroidal current profile parametrization
        limiter_func: a jaxify-ed limiter object as defined in 
                     jaxify.limiter_func that defines the limtier domain
        use_sparse_solver: Boolean to define whether a sparse linear solver
                          is used. If False, dense matrix inverse is 
                          calculated, stored, and used in every iteration.
        precompute_boundary_greens: Boolean to define whether the Green's
                        functions for the boundary condition is
                        calculated and stored or computed on-the-fly.
                        If True, self.greenfunc is stored and used.        
        """
     
        #eq is an Equilibrium instance, it has to have the same domain and grid as 
        #the ones the solver will be called on
        
        R = jnp.asarray(eq.R)
        Z = jnp.asarray(eq.Z)
        self.R = R
        self.Z = Z
        R_1D = R[:,0]
        Z_1D = Z[0,:]
        
        #for reshaping
        nx,ny = np.shape(R)
        
        #for integration
        dR = R[1, 0] - R[0, 0]
        dZ = Z[0, 1] - Z[0, 0]
        self.dRdZ = dR*dZ
        
        ncoils = eq._vgreen.shape[0]
        self.coil_green=jnp.array(eq._vgreen.reshape((ncoils,nx*ny)))

        #linear solver for del*Psi=RHS        
        if (linear_solver=='sparse-lu'):
            self.linear_GS_solver = gs_solver.SparseLUSolver(R,Z)
        elif linear_solver=='dst':
            self.linear_GS_solver = gs_solver.DSTSolver(R,Z)
        else :
            raise ValueError(f"Solver type {linear_solver} not recognized")
        
        # List of indices on the boundary
        bndry_indices = np.concatenate(
            [
                [(x, 0) for x in range(nx)],
                [(x, ny - 1) for x in range(nx)],
                [(0, y) for y in np.arange(1,ny-1)],
                [(nx - 1, y) for y in np.arange(1,ny-1)],
            ]
        )
        self.bndry_indices = jnp.asarray(bndry_indices)

        if (precompute_boundary_greens):
            # matrices of responses of boundary locations to each grid positions
            greenfunc = Greens(R[jnp.newaxis,:,:], 
                            Z[jnp.newaxis,:,:], 
                            R_1D[self.bndry_indices[:,0]][:,jnp.newaxis,jnp.newaxis], 
                            Z_1D[self.bndry_indices[:,1]][:,jnp.newaxis,jnp.newaxis])
            # Prevent infinity/nan by removing Greens(x,y;x,y) 
            zeros = jnp.ones_like(greenfunc)
            zeros=zeros.at[jnp.arange(len(self.bndry_indices)), self.bndry_indices[:,0], self.bndry_indices[:,1]].set(0.0)
            self.bndry_green = greenfunc*zeros*self.dRdZ
        else:
            self.bndry_green = None
        
        self.profile = profile
        self.limiter = limiter_func

        self.krylov_solver=KrylovSolver(tol=1e-12)

        # Test run
        init_params=profile.init_params
        ppsi=jnp.asarray(eq.plasma_psi.reshape(-1))
        tpsi=jnp.asarray(eq.tokamak.getPsitokamak(vgreen=eq._vgreen).reshape(-1))
        self.F_function(ppsi,tpsi,init_params)

    @jax.jit
    def gs_oper(self, psi):
        """
        Apply the full elliptic operator to 2D field L*psi_plasma

        Arguments:
        ----------
        psi: jax.Array of size (nx,ny)

        Returns:
        --------
        b: jax.Array of size (nx,ny)
           d2(psi)dR2 + d2(psi)/dZ2 + 1.0/R*d(psi)/dR
        """

        nx,ny = psi.shape
        dR = self.R[1, 0] - self.R[0, 0]
        dZ = self.Z[0, 1] - self.Z[0, 0]

        b = jnp.zeros_like(psi)

        invdR2 = 1.0 / dR ** 2
        invdZ2 = 1.0 / dZ ** 2

        iR = 1.0/(2.0*self.R*dR)

        # set 2ndorder accurate derivatives first (at 1 to N-1)
        d2R=invdR2*(psi[2:,1:-1]+psi[:-2,1:-1]-2.0*psi[1:-1,1:-1])
        d2Z=invdZ2*(psi[1:-1,2:]+psi[1:-1,:-2]-2.0*psi[1:-1,1:-1])
        iRdR=iR[1:-1,1:-1]*(psi[2:,1:-1]-psi[:-2,1:-1])

        b=b.at[1:-1,1:-1].set(d2R+d2Z-iRdR)

        # set fourth order derivatives first (at 2 to N-2)
        d2R=invdR2*(-1/12*psi[4:,2:-2]+4/3*psi[3:-1,2:-2]-2.5*psi[2:-2,2:-2]+4/3*psi[1:-3,2:-2]-1/12*psi[:-4,2:-2])
        d2Z=invdZ2*(-1/12*psi[2:-2,4:]+4/3*psi[2:-2,3:-1]-2.5*psi[2:-2,2:-2]+4/3*psi[2:-2,1:-3]-1/12*psi[2:-2,:-4])
        iRdR=2.0*iR[2:-2,2:-2]*(-1/12*psi[4:,2:-2]+2/3*psi[3:-1,2:-2]-2/3*psi[1:-3,2:-2]+1/12*psi[:-4,2:-2])

        b=b.at[2:-2,2:-2].set(d2R+d2Z-iRdR)

        return b

    @jax.jit
    def jtor(self, profilePars, psi):
        """
        Calculate the toroidal plasma current 

        Arguments:
        ----------
        psi: jax.Array of size (nx,ny)
            Total Psi (plasma + metal)
        profilePars: Tuple containing (Ip, (plasma_pars)) 
            defining toroidal current profile

        Returns:
        --------
        jtor: jax.Array of size (nx,ny)
            Toroidal plasma current density
        """

        pldomain = build_plasma_domain(
                            self.R,
                            self.Z,
                            self.limiter,
                            psi
                            )
        
        jtor = self.profile.jtor(self, profilePars, psi, 
                    pldomain.psi_axis,
                    pldomain.psi_boundary, 
                    pldomain.mask)

        return jtor

    @jax.jit
    def freeboundary(self, profilePars, psi):
        """
        Calculate the RHS of GS problem and impose boundary
        conditions. 

        Arguments
        ----------
        psi : jax.Array of size (nx,ny)
            Total psi (metal + plasma)
        profilePars: Tuple containing (Ip, (plasma_pars)) 
            defining toroidal current profile

        Returns
        -------
        rhs: jax.Array of size (nx,ny)
        """
      
        #jtor and RHS given tokamak_psi above and the input plasma_psi
        nx,ny=self.R.shape
        ppsi = psi.reshape(nx,ny)
        jtor = self.jtor(profilePars, ppsi)    
        rhs = -mu0*self.R*jtor

        def _psibound(x,y):
            greenfunc = Greens(self.R, self.Z, self.R[x, y], self.Z[x, y])
            # Prevent infinity/nan by removing (x,y) point
            greenfunc = greenfunc.at[x, y].set(0.0)
            # Integrate over the domain
            psival = jnp.sum(jnp.sum(greenfunc * jtor))

            return psival

        _psibound_vmap=jax.vmap(_psibound,in_axes=(0,0))
        
        #calculates and assignes boundary conditions
        psi_boundary = jnp.zeros_like(self.R)
        if self.bndry_green is None:
            # calculate greenfunctions on-the-fly using vmapped function
            xb, yb = self.bndry_indices[:,0], self.bndry_indices[:,1]
            psi_bnd = _psibound_vmap(xb, yb)
            psi_boundary = psi_boundary.at[xb,yb].set(psi_bnd*self.dRdZ)
        else:
            # weighted sum over the last two axes.
            # "contract" axis 1 of greenfunc with axis 0 of jtor
            # contract axis 2 of greenfunc with axis 1 of jtor
            psi_bnd = jnp.tensordot(self.bndry_green, jtor, axes=([1, 2], [0, 1]))

            psi_boundary=psi_boundary.at[:, 0].set(psi_bnd[:nx])
            psi_boundary=psi_boundary.at[:, -1].set(psi_bnd[nx:2*nx])
            psi_boundary=psi_boundary.at[0, 1:ny-1].set(psi_bnd[2*nx:2*nx+ny-2])
            psi_boundary=psi_boundary.at[-1, 1:ny-1].set(psi_bnd[2*nx+ny-2:])
        
        rhs=rhs.at[0, 1:ny-1].set(psi_boundary[0, 1:ny-1])
        rhs=rhs.at[:, 0].set(psi_boundary[:, 0])
        rhs=rhs.at[-1, 1:ny-1].set(psi_boundary[-1, 1:ny-1])
        rhs=rhs.at[:, -1].set(psi_boundary[:, -1])

        return rhs

    @jax.jit
    def F_function2(self, plasma_psi, tokamak_psi, profilePars):
        """
        Nonlinear Grad Shafranov equation written as a root problem
        F(plasma_psi) \equiv \delta* (plasma_psi) - J(plasma_psi + tokamak_psi)

        The plasma_psi that solves the Grad Shafranov problem satisfies
        F(plasma_psi) = 0

        Arguments
        ----------
        plasma_psi : 1-D jax.Array of size (nx*ny)
            Magnetic flux contribution from plasma
        tokamak_psi : 1-D jax.Array of size (nx*ny)
            Magnetic flux contribution from metal objects
            (coils + passive structures)
        profilePars: Tuple containing (Ip, (plasma_pars)) 
            defining toroidal current profile

        Returns
        -------
        resid: 1-D jax.Array of size (nx*ny)
            Residual of GS problem 
        """

        nx,ny = self.R.shape
        psi = plasma_psi + tokamak_psi
        rhs = self.freeboundary(profilePars, psi)
        ppsi = plasma_psi.reshape(nx,ny)
        resid = self.gs_oper(ppsi) - rhs

        # Apply boundary condition to residual
        resid = resid.at[0,:].set(ppsi[0,:]-rhs[0,:])
        resid = resid.at[:,0].set(ppsi[:,0]-rhs[:,0])
        resid = resid.at[-1,:].set(ppsi[-1,:]-rhs[-1,:])
        resid = resid.at[:,-1].set(ppsi[:,-1]-rhs[:,-1])

        return resid.reshape(-1)
    
    @jax.jit
    def F_function(self, plasma_psi, tokamak_psi, profilePars): 
        """Nonlinear Grad Shafranov equation written as a root problem
        F(plasma_psi) \equiv plasma_psi - \delta*^{-1}( J(plasma_psi + tokamak_psi))

        The plasma_psi that solves the Grad Shafranov problem satisfies
        F(plasma_psi) = 0

        
        Parameters
        ----------
        plasma_psi : np.array of size eq.nx*eq.ny
            magnetic flux due to the plasma
        tokamak_psi : np.array of size eq.nx*eq.ny
            magnetic flux due to the tokamak alone, including all metal currents,
            in both active coils and passive structures
        profiles : freeGS profile object
            profile object describing target plasma properties, 
            used to calculate current density jtor
        
        Returns
        -------
        residual : np.array of size eq.nx*eq.ny
            residual of the GS equation
        """ 
        psi = plasma_psi + tokamak_psi
        rhs = self.freeboundary(profilePars, psi)
        residual = plasma_psi - self.linear_GS_solver(rhs)

        return residual

    @jax.jit
    def relative_norm_residual(self, res, psi):
        """Calculates a normalised relative residual, based on linalg.norm

        Parameters
        ----------
        res : ndarray
            Residual
        psi : ndarray
            plasma_psi

        Returns
        -------
        float
            Relative normalised residual
        """
        return jnp.linalg.norm(res) / jnp.linalg.norm(psi)

    @jax.jit 
    def relative_del_residual(self, res, psi):
        """Calculates a normalised relative residual, based on the norm max(.) - min(.)

        Parameters
        ----------
        res : ndarray
            Residual
        psi : ndarray
            plasma_psi

        Returns
        -------
        float, float
            Relative normalised residual, norm(plasma_psi)
        """
        del_psi = jnp.amax(psi) - jnp.amin(psi)
        del_res = jnp.amax(res) - jnp.amin(res)
        return del_res / del_psi, del_psi

    def solve(self,     
        init_psi,
        profilePars,
        currentvec,
        target_relative_tolerance,
        solver_type='newton-krylov',
        lag_Jacobian=1, 
        max_solving_iterations=100,
        Picard_handover=0.11,
        step_size=2.5,
        scaling_with_n=-1.0,
        target_relative_unexplained_residual=0.2,  
        max_n_directions=16,
        clip=10,
        verbose=False,
        max_rel_update_size=0.2,
    ):
        
        """The method that actually solves the GS problem.
        The problem is specified by the profile parameters and currents.       

        Arguments:
        ----------
        init_psi : jax.Array of size (nx,ny)
            Initial guess for the nonlinear solver
        profilePars: Tuple of Profile Parameters
        currentvec: jax.Array of 1-D currents vector 
        target_relative_tolerance : float
            NK/NR iterations are interrupted when this criterion is 
            satisfied. Relative convergence
        use_newton: boolean 
            Choose whether Newton-Krylov or Newton-Raphson method is used
        lag_Jacobian: int
            How often to recalculate the Jacobian in the NR method
            1 means every iteration, 2 means every 2 iterations, etc
        max_solving_iterations : int
            NK iterations are interrupted when this limit is surpassed
        Picard_handover : float
            Value of relative tolerance above which a Picard iteration
            is performed instead of a full NK call
        step_size : float
            l2 norm of proposed step, in units of the size of the residual R0
        scaling_with_n : float
            allows to further scale the proposed steps as a function of the
            number of previous steps already attempted
            (1 + n_it)**scaling_with_n
        target_relative_unexplained_residual : float between 0 and 1
            terminates internal iterations when the considered directions
            can (linearly) explain such a fraction of the initial residual R0
        max_n_directions : int
            terminates iteration even though condition on
            explained residual is not met
        max_rel_update_size : float
            maximum relative update, in norm, to plasma_psi. If larger than this,
            the norm of the update is reduced
        clip : float
            maximum size of the update due to each explored direction, in units
            of exploratory step used to calculate the finite difference derivative
        verbose : bool
            flag to allow progress printouts
        """
        
        nx,ny=init_psi.shape
        tokamak_psi = jnp.dot(currentvec,self.coil_green)
        trial_plasma_psi = jnp.asarray(init_psi).reshape(-1) - tokamak_psi

        # update solution
        if (solver_type=='newton'):
            solver_params = (
                            target_relative_tolerance, 
                            max_solving_iterations,
                            Picard_handover,
                            lag_Jacobian,
                            verbose,
                            )
            plasma_psi = _nsolve(self,
                            solver_params,
                            trial_plasma_psi,
                            tokamak_psi,
                            profilePars,
                            )
        elif solver_type == 'newton-krylov':
            solver_params = (
                            target_relative_tolerance, 
                            max_solving_iterations,
                            Picard_handover,
                            step_size,
                            scaling_with_n,
                            target_relative_unexplained_residual,  
                            max_n_directions,
                            clip,
                            verbose,
                            max_rel_update_size,
                            )
            plasma_psi = _nksolve(self,
                            solver_params,
                            trial_plasma_psi,
                            tokamak_psi,
                            profilePars,
                            )
        elif solver_type == 'jvp-newton-krylov':
            solver_params = (
                            target_relative_tolerance, 
                            max_solving_iterations,
                            Picard_handover,
                            verbose,
                            max_rel_update_size,
                            )
            
            plasma_psi = _jnksolve(self,
                            solver_params,
                            trial_plasma_psi,
                            tokamak_psi,
                            profilePars,
                            )
    
        # return new solution
        return (plasma_psi+tokamak_psi).reshape(nx,ny)

@partial(jax.custom_jvp, nondiff_argnums=(0,1))
def _nksolve(solver,
            solver_params,
            trial_plasma_psi,
            tokamak_psi, 
            profilePars, 
            ):

    trial_plasma_psi = jax.lax.stop_gradient(trial_plasma_psi)

    # Unpack solver parameters
    (target_relative_tolerance, 
    max_solving_iterations,
    Picard_handover,
    step_size,
    scaling_with_n,
    target_relative_unexplained_residual,  
    max_n_directions,
    clip,
    verbose,
    max_rel_update_size) = solver_params

    def Ffunc(x):
        return solver.F_function(x, tokamak_psi, profilePars)
    

    # PICARD symmetry helper
    nx, ny = solver.R.shape
    def symmetrise_updown(v):
        v2 = v.reshape(nx, ny)
        return 0.5 * (v2 + v2[:, ::-1]).reshape(-1)


    res0 = Ffunc(trial_plasma_psi)
    norm_rel_change = solver.relative_norm_residual(res0, trial_plasma_psi)
    rel_change, del_psi = solver.relative_del_residual(res0, trial_plasma_psi)
    relative_change = rel_change
    best_relative_change = rel_change
    best_psi = trial_plasma_psi
    history_norm_rel_change = [norm_rel_change]
    starting_direction = res0
    log = []
    picard_flag = 0
    nx,ny = solver.R.shape

    log.append("Initial relative error ="+str(rel_change))
    if verbose:
        for x in log:
            print(x)
    
    iter = 0

    def condfun(rel_change, iter):
        return jnp.logical_and(
                    rel_change > target_relative_tolerance, 
                    (iter < max_solving_iterations)
                    )
    rel_change = jnp.maximum(rel_change,2*target_relative_tolerance)
    while (condfun(rel_change, iter)):
        if rel_change > Picard_handover:
            log.append("-----")
            log.append("Picard iteration: " + str(iter))
            # using Picard instead of NK
            if picard_flag < min(max_solving_iterations - 1, 3):
                    # make picard update to the flux up-down symmetric
                    # this combats the instability of picard iterations
                    res0 = symmetrise_updown(res0)
                    picard_flag += 1
            else:
                    # update = -1.0 * res0
                    picard_flag = 1
            update = -1.0 * res0
        else:
            log.append("-----")
            log.append("Newton-Krylov iteration: " + str(iter))
            picard_flag = False
            update, Abasis = nk_solver.Arnoldi_iteration(x0=trial_plasma_psi, #trial_current expansion point
                                                dx=starting_direction, #first vector for current basis
                                                R0=res0, #circuit eq. residual at trial_current expansion point: Fresidual(trial_current)
                                                F_function=Ffunc,
                                                step_size=step_size,
                                                scaling_with_n=scaling_with_n,
                                                target_relative_unexplained_residual=target_relative_unexplained_residual,  
                                                max_n_directions=max_n_directions, # max number of basis vectors (must be less than number of modes + 1)
                                                clip=clip)
            log.append(
                    f"...number of Krylov vectors used =  {(Abasis[1].shape[1])}"
                )

        # --------------------------------------------------------
        # Trust-region style update limiting
        # --------------------------------------------------------
        del_update = jnp.amax(update) - jnp.amin(update)
        if del_update / del_psi > max_rel_update_size:
            # Reduce the size of the update as found too large
            update *= jnp.abs(max_rel_update_size * del_psi / del_update)
            log.append("Update too large, resized.")

        # --------------------------------------------------------
        # Attempt update
        # If critical points disappear, shrink step
        # --------------------------------------------------------
        check_nan_resid = True
        reduce_for_nan = 1.0
        while (check_nan_resid):
            new_trial_plasma_psi = trial_plasma_psi + update*reduce_for_nan
            new_res0 = Ffunc(new_trial_plasma_psi)
            new_norm_rel_change = solver.relative_norm_residual(
                        new_res0, new_trial_plasma_psi
                    )
            new_rel_change, new_del_psi = solver.relative_del_residual(
                        new_res0, new_trial_plasma_psi
                    )
            check_nan_resid = jnp.isnan(new_norm_rel_change) & (reduce_for_nan>1e-2)
            if (check_nan_resid):
                log.append(
                        "Update resizing triggered due to failure to find critical points..."
                    )
                reduce_for_nan = reduce_for_nan*0.75

        # --------------------------------------------------------
        # Accept or reject update
        # --------------------------------------------------------
        if new_norm_rel_change < 1.2 * history_norm_rel_change[-1]:
            # accept update
            trial_plasma_psi = new_trial_plasma_psi

            # Detect residual collinearity
            # If residuals are nearly parallel,
            # generate random direction to escape stagnation
            residual_collinearity = jnp.sum(res0 * new_res0) / (
                jnp.linalg.norm(res0) * jnp.linalg.norm(new_res0)
            )
            residual_reduction = (
                        jnp.linalg.norm(new_res0)
                        / jnp.linalg.norm(res0)
                    )
            # res0 = new_res0
            # starting_direction = res0

            if (
                residual_collinearity > 0.98 and
                residual_reduction > 0.8 and (picard_flag is False)
            ):
                log.append(
                    f"Residual collinearity: {residual_collinearity:.2e}"
                        )
                starting_direction = (
                    new_res0
                    - jnp.dot(new_res0,res0)
                    / jnp.dot(res0,res0)
                    * res0
                )
                res0 = new_res0
            # if (residual_collinearity > 0.9) and (picard_flag is False):
                # Generate a random Krylov vector to continue the exploration
                # This is arbitrary and can be improved
                # rng = np.random.default_rng(seed=42)
                # starting_direction = jnp.sin(
                #     jnp.linspace(0, 2 * jnp.pi, nx) * 1.5 * rng.random()
                # )[:, jnp.newaxis]
                # starting_direction = (
                #     starting_direction
                #     * jnp.sin(
                #         jnp.linspace(0, 2 * jnp.pi, ny)
                #         * 1.5
                #         * rng.random()
                #     )[jnp.newaxis, :]
                # )
                # starting_direction = starting_direction.reshape(-1)
                # starting_direction *= trial_plasma_psi
            else:
                res0 = new_res0
                starting_direction = res0
            rel_change = new_rel_change
            norm_rel_change = new_norm_rel_change
            del_psi = new_del_psi

        # Reject → reduce step
        else:
            reduce_by = reduce_for_nan*0.75
            # log.append(reduce_by)
            new_residual_flag = True
            while reduce_by > 1e-4:
                log.append(f"Increase in residual, trying update reduced by  {reduce_by:.2e}")
                new_trial_plasma_psi = trial_plasma_psi + update * reduce_by
                new_res0 = Ffunc(new_trial_plasma_psi)
                new_norm_rel_change = solver.relative_norm_residual(
                        new_res0, new_trial_plasma_psi
                    )
                new_rel_change, new_del_psi = solver.relative_del_residual(
                        new_res0, new_trial_plasma_psi
                    )
                if new_norm_rel_change < 1.2 * history_norm_rel_change[-1]:
                    break

                reduce_by *= 0.75

            # If critical point failure, use damped Picard
            reduce_picard = 0.2
            while (jnp.isnan(new_norm_rel_change)):
                log.append(f"Critical point failure, trying Picard update reduced by  {reduce_picard:.2e}")
                update = -1.0*res0
                new_trial_plasma_psi = trial_plasma_psi + update*reduce_picard
                new_res0 = Ffunc(new_trial_plasma_psi)
                new_norm_rel_change = solver.relative_norm_residual(
                                    new_res0, new_trial_plasma_psi
                                )
                new_rel_change, new_del_psi = solver.relative_del_residual(
                                    new_res0, new_trial_plasma_psi
                                )
                reduce_picard *= 0.75
                
            res0 = new_res0
            starting_direction = res0
            trial_plasma_psi = new_trial_plasma_psi
            norm_rel_change = new_norm_rel_change
            rel_change, del_psi = new_rel_change, new_del_psi

        # track best solution encountered
        if rel_change < best_relative_change:
            best_relative_change = rel_change
            best_psi = trial_plasma_psi

        history_norm_rel_change.append(norm_rel_change)
        log.append(f"...relative error =  {rel_change:.2e}")
        log.append("-----")

        if verbose:
            for x in log:
                print(x)

        log = []

        iter +=1

    if best_relative_change < rel_change:
        rel_change = best_relative_change
        trial_plasma_psi = best_psi

    # ------------------------------------------------------------
    # Print output to user
    # ------------------------------------------------------------
    if rel_change > target_relative_tolerance:
        print(
            f"Forward static solve DID NOT CONVERGE. Tolerance {rel_change:.2e} (vs. requested {target_relative_tolerance:.2e}) reached in {int(iter)}/{int(max_solving_iterations)} iterations."
            )
    else:
        print(
            f"Forward static solve SUCCESS. Tolerance {rel_change:.2e} (vs. requested {target_relative_tolerance:.2e}) reached in {int(iter)}/{int(max_solving_iterations)} iterations."
            )

    return trial_plasma_psi

@_nksolve.defjvp
def _nksolve_jvp(solver, solver_params, primals, tangents):

    trial_plasma_psi, tokamak_psi, profilePars, = primals
    dppsi, dtpsi, dprofile, = tangents

    # Unpack solver parameters
    # (target_relative_tolerance, 
    # max_solving_iterations,
    # Picard_handover,
    # step_size,
    # scaling_with_n,
    # target_relative_unexplained_residual,  
    # max_n_directions,
    # clip,
    # verbose,
    # max_rel_update_size) = solver_params 

    opsi = _nksolve(solver, solver_params, trial_plasma_psi, tokamak_psi, profilePars)

    def Ffunc(x):
        return solver.F_function(x, tokamak_psi, profilePars)

    def Floc(t, p):
        return solver.F_function(opsi, t ,p)

    _, dFfunc = jax.linearize(Ffunc, opsi)
    _, dFloc = jax.linearize(Floc,tokamak_psi,profilePars)
    
    jvp_res0 = dFloc(dtpsi, dprofile,)
    tangent_out = solver.krylov_solver(dFfunc,-jvp_res0)
    
    primal_out = opsi

    return (primal_out, tangent_out)

@partial(jax.custom_jvp,nondiff_argnums=(0,1))
def _nsolve(solver,
            solver_params,
            trial_plasma_psi,
            tokamak_psi, 
            profilePars, 
            ):

    trial_plasma_psi = jax.lax.stop_gradient(trial_plasma_psi)

    # Unpack solver parameters
    (target_relative_tolerance, 
    max_solving_iterations,
    Picard_handover,
    lag_Jacobian,
    verbose) = solver_params 

    res0 = solver.F_function2(trial_plasma_psi, tokamak_psi, profilePars)
    norm_rel_change = solver.relative_norm_residual(res0, trial_plasma_psi)
    rel_change, del_psi = solver.relative_del_residual(res0, trial_plasma_psi)
    relative_change = 1.0 * rel_change
    history_norm_rel_change = [norm_rel_change]
    log = []
    picard_flag = 0
    nx,ny = solver.R.shape

    log.append(f"Initial relative error = {rel_change:.2e}")
    if verbose:
        for x in log:
            print(x)
    
    iter = 0
        
    def Ffunc(x):
        return solver.F_function2(x, tokamak_psi, profilePars)

    def condfun(rel_change, iter):
        return jnp.logical_and(
                    rel_change > target_relative_tolerance, 
                    (iter < max_solving_iterations)
                    )
    rel_change = jnp.maximum(rel_change,2*target_relative_tolerance)

    while (condfun(rel_change, iter)):
        log.append("-----")
        log.append("Newton iteration: " + str(iter))
        psi0 = trial_plasma_psi
        if(jnp.mod(iter,lag_Jacobian)==0):
            log.append("...Assembling Jacobian...")
            Jmat = jax.jacfwd(solver.F_function2,argnums=0)(trial_plasma_psi, tokamak_psi, profilePars)
        update = jnp.linalg.solve(Jmat,res0)
        err=jnp.linalg.norm(update)
        
        trial_plasma_psi = trial_plasma_psi - update
        res0 = solver.F_function2(trial_plasma_psi, tokamak_psi, profilePars)
        norm_rel_change = solver.relative_norm_residual(update, trial_plasma_psi)
        rel_change, del_psi = solver.relative_del_residual(update, trial_plasma_psi)
        relative_change = 1.0 * rel_change
        history_norm_rel_change.append(norm_rel_change)
        log.append(f"...relative error =  {rel_change:.2e}")
        log.append(f"...norm error =  {err:.2e}")
        log.append("-----")

        if verbose:
            for x in log:
                print(x)

        log = []
        iter +=1

    return trial_plasma_psi

@_nsolve.defjvp
def _nsolve_jvp(solver, solver_params, primals, tangents):

    trial_plasma_psi, tokamak_psi, profilePars, = primals
    dppsi, dtpsi, dprofile, = tangents

    opsi = _nsolve(solver, solver_params, trial_plasma_psi, tokamak_psi, profilePars)

    def Ffunc(x):
        return solver.F_function2(x, tokamak_psi, profilePars)

    def Floc(t, p):
        return solver.F_function2(opsi, t ,p)

    res0, jvp_res0 = jax.jvp(Floc,(tokamak_psi, profilePars), (dtpsi, dprofile,))
    primal_out = opsi

    Jmat = jax.jacfwd(Ffunc)(opsi)
    tangent_out = jnp.linalg.solve(Jmat, -jvp_res0)

    return (primal_out, tangent_out)

@partial(jax.custom_jvp, nondiff_argnums=(0,1))
def _jnksolve(solver,
            solver_params,
            trial_plasma_psi,
            tokamak_psi, 
            profilePars, 
            ):

    trial_plasma_psi = jax.lax.stop_gradient(trial_plasma_psi)

    # Unpack solver parameters
    (target_relative_tolerance, 
    max_solving_iterations,
    Picard_handover,
    verbose,
    max_rel_update_size) = solver_params

    def Ffunc(x):
        return solver.F_function(x, tokamak_psi, profilePars)
    

    # PICARD symmetry helper
    nx, ny = solver.R.shape
    def symmetrise_updown(v):
        v2 = v.reshape(nx, ny)
        return 0.5 * (v2 + v2[:, ::-1]).reshape(-1)


    res0, Jv = jax.linearize(Ffunc, trial_plasma_psi)
    norm_rel_change = solver.relative_norm_residual(res0, trial_plasma_psi)
    rel_change, del_psi = solver.relative_del_residual(res0, trial_plasma_psi)
    relative_change = 1.0 * rel_change
    history_norm_rel_change = [norm_rel_change]
    starting_direction = res0
    log = []
    picard_flag = 0
    nx,ny = solver.R.shape

    log.append("Initial relative error ="+str(rel_change))
    if verbose:
        for x in log:
            print(x)
    
    iter = 0

    def condfun(rel_change, iter):
        return jnp.logical_and(
                    rel_change > target_relative_tolerance, 
                    (iter < max_solving_iterations)
                    )
    rel_change = jnp.maximum(rel_change,2*target_relative_tolerance)
    while (condfun(rel_change, iter)):
        if rel_change > Picard_handover:
            log.append("-----")
            log.append("Picard iteration: " + str(iter))
            # using Picard instead of NK
            if picard_flag < min(max_solving_iterations - 1, 3):
                    # make picard update to the flux up-down symmetric
                    # this combats the instability of picard iterations
                    res0 = symmetrise_updown(res0)
                    picard_flag += 1
            else:
                    # update = -1.0 * res0
                    picard_flag = 1
            update = -1.0 * res0
        else:
            log.append("-----")
            log.append("JVP-Newton-Krylov iteration: " + str(iter))
            update = solver.krylov_solver(Jv, -res0)
            # log.append(
            #         f"...number of Krylov vectors used =  {(Abasis[1].shape[1])}"
            #     )
        del_update = jnp.amax(update) - jnp.amin(update)
        if del_update / del_psi > max_rel_update_size:
            # Reduce the size of the update as found too large
            update *= jnp.abs(max_rel_update_size * del_psi / del_update)
            log.append("Update too large, resized.")
        
        check_resid = True
        while (check_resid):
            new_trial_plasma_psi = trial_plasma_psi + update
            new_res0, new_Jv = jax.linearize(Ffunc, new_trial_plasma_psi)
            new_norm_rel_change = solver.relative_norm_residual(
                        new_res0, new_trial_plasma_psi
                    )
            nan_resid = jnp.isnan(new_norm_rel_change)
            norm_increase = (new_norm_rel_change > 1.2 * history_norm_rel_change[-1])
            check_resid = jnp.logical_or(nan_resid,norm_increase)
            if (check_resid):
                log.append(
                        "Update resizing triggered due to residual increase or NaN..."
                    )
                update = update*0.75

        trial_plasma_psi = new_trial_plasma_psi
        res0 = new_res0
        Jv = new_Jv
        norm_rel_change = new_norm_rel_change
        rel_change, del_psi = solver.relative_del_residual(res0, trial_plasma_psi)
        starting_direction = res0
        history_norm_rel_change.append(norm_rel_change)
        log.append("...relative error ="+str(rel_change))
        log.append("...norm error ="+str(jnp.linalg.norm(update)))
        log.append("-----")
        if verbose:
            for x in log:
                print(x)

        log = []
        iter +=1

    return trial_plasma_psi

@_jnksolve.defjvp
def _jnksolve_jvp(solver, solver_params, primals, tangents):

    trial_plasma_psi, tokamak_psi, profilePars, = primals
    dppsi, dtpsi, dprofile, = tangents

    opsi = _jnksolve(solver, solver_params, trial_plasma_psi, tokamak_psi, profilePars)

    def Floc(t, p):
        return solver.F_function(opsi, t ,p)
    
    def Ffunc(x):
        return solver.F_function(x, tokamak_psi ,profilePars)

    _, dFfunc = jax.linearize(Ffunc,opsi)
    _, dFloc = jax.linearize(Floc,tokamak_psi,profilePars)
    
    jvp_res0 = dFloc(dtpsi, dprofile,)
    tangent_out = solver.krylov_solver(dFfunc, -jvp_res0)
    
    primal_out = opsi

    return (primal_out, tangent_out)