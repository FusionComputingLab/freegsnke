# load_ext autoreload
# autoreload 2

import os
import matplotlib.pyplot as plt
import freegs4e
import numpy as np
import jax.numpy as jnp
import jax
from functools import partial

from copy import deepcopy
from IPython.display import display, clear_output
import time
from timeit import default_timer as timer


jax.config.update("jax_enable_x64", True)

# build machine
from freegsnke import build_machine
tokamak = build_machine.tokamak(
    active_coils_path=f"../machine_configs/MAST-U/MAST-U_like_active_coils.pickle",
    passive_coils_path=f"../machine_configs/MAST-U/MAST-U_like_passive_coils.pickle",
    limiter_path=f"../machine_configs/MAST-U/MAST-U_like_limiter.pickle",
    wall_path=f"../machine_configs/MAST-U/MAST-U_like_wall.pickle",
)

from freegsnke import equilibrium_update
eq = equilibrium_update.Equilibrium(    tokamak=tokamak,
    Rmin=0.1, Rmax=2.0,   # Radial range
    Zmin=-2.2, Zmax=2.2,  # Vertical range
    nx=65,   # Number of grid points in the radial direction
    ny=129,  # Number of grid points in the vertical direction
    # psi=plasma_psi
)  

from freegsnke.jtor_update import ConstrainPaxisIp

# Diverted plasma
profiles = ConstrainPaxisIp(
    eq=eq,
    paxis=8.1e3,
    Ip=6.2e5,
    fvac=0.5,
    alpha_m=1.8,
    alpha_n=1.2
)
# Limited plasma 
# profiles = ConstrainPaxisIp(
#     eq=eq,
#     paxis=6e3,
#     Ip=4e5,
#     fvac=0.5,
#     alpha_m=1.8,
#     alpha_n=1.2
# )

from freegsnke import GSstaticsolver
GSStaticSolver = GSstaticsolver.NKGSsolver(eq)

# load the coil currents
import pickle
with open('simple_diverted_currents_PaxisIp.pk', 'rb') as f:
# # with open('simple_limited_currents_PaxisIp.pk', 'rb') as f:

    currents_dict = pickle.load(f)
    
# assign currents to the eq object
# assign currents to the eq object
for key in currents_dict.keys():
    eq.tokamak.set_coil_current(coil_label=key, current_value=currents_dict[key])
    
eq.tokamak.getCurrents()
eq1=deepcopy(eq)

# set coil currents (these were found using the virtual circuits example)
# current_values = {'Solenoid': 5000.0,
#  'PX': 4664.8264042905585,
#  'D1': 4817.449859117131,
#  'D2': 1234.1293690145924,
#  'D3': 1369.133338804566,
#  'Dp': -905.4445404924389,
#  'D5': 3757.2659244120455,
#  'D6': -675.5868544077532,
#  'D7': -94.84095712236905,
#  'P4': -3536.0809826602153,
#  'P5': -4568.000388616427,
#  'P6': 0.0005793038603228533,
# }

# for key in current_values.keys():
#     eq.tokamak.set_coil_current(coil_label=key, current_value=current_values[key])


#call the solver
t1=timer()
GSStaticSolver.solve(
    eq=eq,
    profiles=profiles,
    constrain=None,
    target_relative_tolerance=1e-8,
    max_solving_iterations=50,
    verbose=True
    )
print("time GS solve=",timer()-t1)

# Do it using JAX solver now
from freegsnke.jaxify import limiter_func

jLimiter = limiter_func.Limiter_handler(eq, eq.tokamak.limiter)

from freegsnke.jaxify.jtor import JConstrainPaxisIp, JLao85

jProfile = JConstrainPaxisIp(
    paxis=8.1e3,
    Ip=6.2e5,
    fvac=0.5,
    alpha_m=1.8,
    alpha_n=1.2
)

# jProfile = JConstrainPaxisIp(
#     paxis=6e3,
#     Ip=4e5,
#     fvac=0.5,
#     alpha_m=1.8,
#     alpha_n=1.2
# )

# alpha, beta = profiles.Lao_parameters(4,4)
# jProfile = JLao85(Ip=6e5,fvac=0.5,alpha=alpha,beta=beta)

# Initialise the solver
from freegsnke.jaxify import GSstaticsolver
jGS = GSstaticsolver.NKGSsolver(eq, jProfile, jLimiter, use_sparse_solver=True)

# fig1, ax1 = plt.subplots(1, 1, figsize=(4, 8), dpi=80)
# ax1.grid(True, which='both')
# eq.plot(axis=ax1, show=False)
# eq.tokamak.plot(axis=ax1, show=False)
# ax1.set_xlim(0.1, 2.15)
# ax1.set_ylim(-2.25, 2.25)
# plt.tight_layout()

# Allocate current vector and tuple of profile parameters (Ip, (alpha_m, alpha_n, p_axis))
currentlist=eq.tokamak.getCurrents()
jcurr=jnp.array([1.0*currentlist[key] for key in currentlist.keys()])
jProfilePars=jProfile.init_params
# jGS.solve(
#     eq1.psi(),
#     jProfilePars,
#     jcurr,
#     target_relative_tolerance=1e-6,
#     use_newton=False,
#     verbose=False)
t1=timer()
# First JAX solve - will take longer because it is compiling code,
# subsequent calls should be much faster
psi_j=jGS.solve(
    eq.psi(),
    jProfilePars,
    jcurr,
    target_relative_tolerance=1e-8,
    use_newton=False,
    verbose=True)
print("time Jax GS solve=",timer()-t1)
# check psi field
print("Difference between Jax and default solver:",jnp.linalg.norm(psi_j-eq.psi()))


# fig1, ax1 = plt.subplots(1, 1, figsize=(5, 8), dpi=80)
# #ax1.grid(True, which='both')
# #plt.contourf(eq.R, eq.Z, np.abs(eq.psi()-psi_j),50)
# plt.contour(eq.R,eq.Z,eq.psi(),20,colors='black')
# plt.contourf(eq.R, eq.Z, np.abs((eq.psi()-psi_j)),50,cmap='hot_r')
# eq.tokamak.plot(axis=ax1, show=False)
# plt.plot(eq.tokamak.wall.R, eq.tokamak.wall.Z, 'k', 3.0)
# ax1.set_xlim(0.1, 2.15)
# ax1.set_ylim(-2.25, 2.25)
# plt.tight_layout()
# plt.colorbar(); plt.show()

# from freegsnke import nonlinear_solve

# stepping = nonlinear_solve.nl_solver(
#     eq=eq, 
#     profiles=profiles, 
#     GSStaticSolver=GSStaticSolver,
#     full_timestep=5e-4, 
#     plasma_resistivity=1e-6,
#     max_mode_frequency=10**2.5,
# )
# voltages = (stepping.vessel_currents_vec*stepping.evol_metal_curr.coil_resist)[:stepping.evol_metal_curr.n_active_coils]
# stepping.initialize_from_ICs(eq, profiles)
# # initialising some variables for iteration and logging
# counter = 0
# t = 0
# max_count = 10

# history_times_nl = [t]
# history_currents_nl = [stepping.currents_vec]

# # loop over the time steps
# t1=timer()
# while counter<max_count:

#     print(f'Step: {counter}/{max_count-1}')
#     print(f'--- t = {t:.2e}')
    
#     # carry out the time step
#     stepping.nlstepper(
#         active_voltage_vec=voltages, 
#         linear_only=False,
#         verbose=False,
#         max_solving_iterations=50,
#     )

#     # store information on the time step
#     t += stepping.dt_step
#     history_times_nl.append(t)
#     counter += 1
    
#     # store time-advanced equilibrium, currents, and profiles (+ other quantites of interest)
#     history_currents_nl.append(stepping.currents_vec)

# # transform lists to arrays
# print("Done in",timer()-t1," secs.")

# history_currents_nl = np.array(history_currents_nl)
# history_times_nl = np.array(history_times_nl)

# Test out static solves
# for j in np.arange(max_count):
#     jcurr = stepping.evol_metal_curr.IdtoIvessel(history_currents_nl[j,:-1])
#     Ip = history_currents_nl[j,-1]*stepping.plasma_norm_factor
#     jProfilePars1 = (Ip, jProfilePars[1])
#     t1=timer()
#     # First JAX solve - will take longer because it is compiling code,
#     # subsequent calls should be much faster
#     psi_j=jGS.solve(
#         psi_j,
#         jProfilePars1,
#         jcurr,
#         target_relative_tolerance=1e-6,
#         use_newton=False,
#         verbose=False)
#     print("time Jax GS solve=",timer()-t1)

# stop

from freegsnke.jaxify import nonlinear_solve, linear_solve

Jstepping = nonlinear_solve.nl_solver(
    eq=eq,
    profiles=jProfile,
    GSStaticSolver=jGS,
    full_timestep=5e-4,
    plasma_resistivity=1e-6,
    max_mode_frequency=10**10.0,
)
init_currs, init_psi, _ = Jstepping.init_state

# M1=Jstepping.handleMyy

# from freegsnke.jaxify.Myy_builder import Myy_handler
# M2 = Myy_handler(jLimiter)

# x1=jnp.ones(init_psi.reshape(-1).shape[0])
# print(jnp.linalg.norm(M1(x1)-M2.dot(x1)))

# stop
t0=timer()
Jacs, hatIy = Jstepping.build_linearization(init_psi, init_currs,jProfilePars[1])
t1=timer()
linJstepping = linear_solve.linear_solver(
    Jstepping.evol_metal_curr,
    Jstepping.handleMyy,
    Jacs,
    hatIy,
    Jstepping.plasma_norm_factor,
    Jstepping.plasma_resistance_1d,
    full_timestep=5e-4,
)
print("Analytical Linearization in", t1-t0, " and ", timer()-t0," secs.")
linJstepping.calculate_linear_growth_rate()

voltages = (jcurr*Jstepping.evol_metal_curr.coil_resist)

init_state = Jstepping.init_state
old_state = init_state
counter = 0
max_count = 10
t=0

def nlstep_hybrid(solver, trial_state, old_state, voltages, profile_pars):

    trial_curr, trial_psi, _ = trial_state
    tol_curr = 1e-4
    outer_max = 10

    for k in range(outer_max):

        # Step 1. Solve GS equation using trial currents
        t1=timer()
        trial_psi, _ = solver.assign_currents_solve_GS(trial_curr, old_state[1], profile_pars, rtol_NK=1e-6)

        # Step 2. Computer circuit equation residual
        t2=timer()
        resid_curr, Iy = solver.F_function_curr(trial_curr, trial_psi, old_state, voltages, profile_pars)
        err_curr = jnp.linalg.norm(resid_curr)
        print("outer iter, resid_curr: ",k, err_curr)

        if(err_curr<tol_curr):
            break
        t3=timer()
        Jacs, _ = jax.jacrev(solver.F_function_curr,argnums=(0,1),has_aux=True)(trial_curr, trial_psi, old_state, voltages, profile_pars)
        J22, J21 = Jacs
        t4=timer()
        dpsidI, _ = jax.jacfwd(solver.assign_currents_solve_GS,argnums=0,has_aux=True)(trial_curr, trial_psi, profile_pars, rtol_NK=1e-6)
        t5=timer()
        Jeff = J22 + jnp.tensordot(J21, dpsidI, axes=((1, 2), (0, 1)))
        t6=timer()
        update_curr = jnp.linalg.solve(Jeff, resid_curr)
        trial_curr = trial_curr - update_curr
        t7=timer()
        # print(t2-t1,t3-t2,t4-t3,t5-t4,t6-t5,t7-t6)
    return (trial_curr, trial_psi, Iy)

@jax.jit
def calc_Jeffpsi(solver, curr, ppsi, profile_pars, J21):

    _, vjp_gs = jax.vjp(lambda p: solver.F_function_GS(curr, p, profile_pars), ppsi)
    # Solve for Lambda: This is the 'linear solve' step on the grid
    # We solve (dG/dpsi)^T * lambda = J21 for each circuit equation
    # def solve_adjoint(j21_row):
    #     # This uses your existing linear solver/preconditioner
    #     return solver.linear_solve_gs_transpose(vjp_gs, j21_row)
    def op_vjp_gs(b_flat):
        out_flat = vjp_gs(b_flat)[0]
        return out_flat
    
    def solve_with_gmres(b):
        return jax.scipy.sparse.linalg.gmres(op_vjp_gs,b,x0=b,restart=10,solve_method='incremental',atol=1e-6)[0]

    lambdas = jax.vmap(solve_with_gmres)(J21)

    # Now compute Jpert = Λ @ (∂G/∂I) without forming ∂G/∂I.
    # Using VJP wrt currents: (lam @ dG/dI) == (J^T lam)^T with J = dG/dI
    _, vjp_I = jax.vjp(lambda c: solver.F_function_GS(c, ppsi, profile_pars), curr)

    # Each row i: row_i = J^T lam_i  (shape (n_curr,))
    # Stack rows to get (n_curr, n_curr)
    Jpert = jax.vmap(lambda lam: vjp_I(lam)[0])(lambdas)

    return Jpert

def nlstep_vjp(solver, trial_state, old_state, voltages, profile_pars):

    trial_curr, trial_psi, _ = trial_state
    tol_curr = 1e-3
    outer_max = 20
    # nr,nz = trial_psi.shape

    for k in range(outer_max):

        # Step 1. Solve GS equation using trial currents
        t1=timer()
        jCurr, jProfilePars = solver.assign_currents(trial_curr, profile_pars)
        tpsi = jnp.dot(jCurr, solver.NK.coil_green)
        # init_psi = (tpsi + trial_ppsi).reshape((nr,nz))
        init_psi = trial_state[1]
        print("starting static solve...")
        trial_psi = solver.NK.solve(init_psi, jProfilePars, jCurr, target_relative_tolerance = 1e-8, verbose=True)
        print("Iter:",k,", GS static solve in",timer()-t1)
        trial_ppsi = trial_psi.reshape(-1) - tpsi

        # Step 2. Computer circuit equation residual
        t2=timer()
        resid_curr, Iy = solver.F_function_curr(trial_curr, trial_ppsi, old_state, voltages, profile_pars)
        err_curr = jnp.linalg.norm(resid_curr)
        print("outer iter, resid_curr: ",k, err_curr)

        if(err_curr<tol_curr):
            # print("Converged in", k, "iterations to tolerance ",err_curr)
            break
        t3=timer()
        Jacs, _ = jax.jacrev(solver.F_function_curr,argnums=(0,1),has_aux=True)(trial_curr, trial_ppsi, old_state, voltages, profile_pars)
        J22, J21 = Jacs
        # 2. Use the Adjoint Method for the GS part
        # We need to solve: [dG/dpsi]^T * lambda = J21^T
        t4=timer()
        Jpert = calc_Jeffpsi(solver, trial_curr, trial_ppsi, profile_pars, J21)
        Jeff = J22 - Jpert
        # print("Linear growth rate estimate:", -jnp.sort(jnp.linalg.eigvals(Jeff))[0])
        t5=timer()
        update_curr = jnp.linalg.solve(Jeff, resid_curr)
        trial_curr = trial_curr - update_curr

        # print(t2-t1,t3-t2,t4-t3,t5-t4)

    return (trial_curr, trial_psi, Iy)

def nlstep_broyden(solver, trial_state, old_state, voltages, profile_pars, Jac=None):

    trial_curr, trial_psi, _ = trial_state
    tol_curr = 1e-3
    outer_max = 50

    # trial_psi, _ = solver.assign_currents_solve_GS(trial_curr, old_state[1], profile_pars, rtol_NK=1e-6)
    jCurr, jProfilePars = solver.assign_currents(trial_curr, profile_pars)
    trial_ppsi = trial_psi.reshape(-1) - jnp.dot(jCurr, solver.NK.coil_green)
    resid_curr, Iy = solver.F_function_curr(trial_curr, trial_ppsi, old_state, voltages, profile_pars)
    if Jac is None:
        Jac, _ = jax.jacfwd(solver.F_function_curr,argnums=0,has_aux=True)(trial_curr, trial_ppsi, old_state, voltages, profile_pars)

    for k in range(outer_max):

        err_curr = jnp.linalg.norm(resid_curr)
        print("outer iter, resid_curr: ",k, err_curr)

        if(err_curr<tol_curr):
            break
            
        # --- OUTER STEP ---
        update_curr =  jnp.linalg.solve(Jac, -resid_curr)
        new_curr = trial_curr + update_curr
        
        # # --- THE ONLY NK SOLVE IN THIS LOOP ---
        # # Warm start x1_new with current x1
        jCurr, jProfilePars = solver.assign_currents(new_curr, profile_pars)
        new_psi = solver.NK.solve(trial_psi, jProfilePars, jCurr, target_relative_tolerance=1e-8, verbose=False)
        new_ppsi = new_psi.reshape(-1) - jnp.dot(jCurr, solver.NK.coil_green)
        
        # # --- UPDATE BROYDEN APPROXIMATION ---
        new_resid_curr, new_Iy = solver.F_function_curr(new_curr, new_ppsi, old_state, voltages, profile_pars)
        y = new_resid_curr - resid_curr
        s = new_curr - trial_curr
        
        # Rank-1 update of B     
        Jac = Jac + jnp.outer((y - Jac @ s), s) / jnp.dot(s, s)
        # Update states for next iteration
        trial_psi, trial_curr, resid_curr = new_psi, new_curr, new_resid_curr

    return (trial_curr, trial_psi, new_Iy), Jac

def nlstep_psi(solver, trial_state, old_state, voltages, profile_pars):

    trial_curr, trial_psi, _ = trial_state
    ipsi = trial_psi.size
    tol = 1e-3
    max_iter = 10
    
    jCurr, jProfilePars = solver.assign_currents(trial_curr, profile_pars)
    trial_ppsi = trial_psi.reshape(-1) - jnp.dot(jCurr, solver.NK.coil_green)
    trial_x = jnp.concatenate([trial_ppsi,trial_curr])

    for k in range(max_iter):
        t1=timer()

        resid_x, dJx = jax.linearize(lambda x: solver.F_function_curr_psi(x, old_state, voltages, profile_pars), trial_x)
        err_resid_x = jnp.linalg.norm(resid_x)
        print("iter, resid_x: ",k, err_resid_x)

        if (err_resid_x < tol):
            break

        t2=timer()
        # Jmat, _ = jax.jacfwd(solver.F_function_curr_psi,argnums=0,has_aux=True)(trial_x, old_state, voltages, profile_pars)
        update_x = jax.scipy.sparse.linalg.gmres(dJx,resid_x,x0=resid_x,restart=10,solve_method='incremental',atol=1e-6)[0]
        trial_x = trial_x - update_x

    new_curr = trial_x[ipsi:]
    new_psi, jProfilePars = solver.assign_currents_solve_GS(
                        new_curr, trial_psi, profile_pars, rtol_NK=1e-8
                        )

    new_Iy = solver.limiter_handler.Iy_from_jtor(
                    solver.NK.jtor(jProfilePars, new_psi)
                    )
    return (new_curr, new_psi, new_Iy)

# trial_curr = init_state[0]
# trial_psi = init_state[1]
# resid_curr, _ = Jstepping.F_function_curr(trial_curr, trial_psi, old_state, voltages, jProfilePars[1])

# print(jnp.linalg.norm(resid_curr))

history_currents_jnl = [init_state[0]]
# t0=timer()
# J0,_ = jax.jacfwd(Jstepping.F_function_curr_GS, has_aux=True, argnums=0)(init_state[0], init_state, voltages, jProfilePars[1])
# print("Linearization in ", timer()-t0, " secs.")
# print("Initial growth rate:",jnp.sort(jnp.linalg.eigvals(J0))[0])
t0=timer()
while counter<max_count:
    t01=timer()
    lincurr = linJstepping.stepper(old_state[0],voltages)
    linpsi, _ = Jstepping.assign_currents_solve_GS(lincurr, old_state[1], jProfilePars[1], rtol_NK=1e-6)
    print("linear solution in:", timer()-t01, " secs.")
    trial_state = (lincurr, linpsi, old_state[2])
    trial_state = old_state
    t1=timer()
    new_state = nlstep_vjp(Jstepping, trial_state, old_state, voltages, jProfilePars[1])
    # new_state, J0 = nlstep_broyden(Jstepping, trial_state, old_state, voltages, jProfilePars[1], Jac=J0)
    # new_state = Jstepping.nlstepper(voltages, trial_state, old_state, jProfilePars[1], Jmat=J0)
    print("Time-Step:",counter,"Ip=",new_state[0][-1]*Jstepping.plasma_norm_factor,"in ",timer()-t1,"secs")
    old_state = new_state
    counter += 1
    t += Jstepping.dt_step

    # store time-advanced equilibrium, currents, and profiles (+ other quantites of interest)
    history_currents_jnl.append(new_state[0])

print("Done in",timer()-t0," secs.")

history_currents_jnl = jnp.array(history_currents_jnl)

# print(history_currents_nl[:,-1]*stepping.plasma_norm_factor)
# print(history_currents_jnl[:,-1]*Jstepping.plasma_norm_factor)

# print("error in Ip=",jnp.linalg.norm(history_currents_nl[:,-1]*stepping.plasma_norm_factor-history_currents_jnl[:,-1]*Jstepping.plasma_norm_factor))