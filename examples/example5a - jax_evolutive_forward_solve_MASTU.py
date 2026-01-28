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
# import pickle
# with open('simple_diverted_currents_PaxisIp.pk', 'rb') as f:
# # with open('simple_limited_currents_PaxisIp.pk', 'rb') as f:

#     currents_dict = pickle.load(f)
    
# # assign currents to the eq object
# # assign currents to the eq object
# for key in currents_dict.keys():
#     eq.tokamak.set_coil_current(coil_label=key, current_value=currents_dict[key])
    
# eq.tokamak.getCurrents()
    
eq1=deepcopy(eq)

# set coil currents (these were found using the virtual circuits example)
current_values = {'Solenoid': 5000.0,
 'PX': 4664.8264042905585,
 'D1': 4817.449859117131,
 'D2': 1234.1293690145924,
 'D3': 1369.133338804566,
 'Dp': -905.4445404924389,
 'D5': 3757.2659244120455,
 'D6': -675.5868544077532,
 'D7': -94.84095712236905,
 'P4': -3536.0809826602153,
 'P5': -4568.000388616427,
 'P6': 0.0005793038603228533,
}

for key in current_values.keys():
    eq.tokamak.set_coil_current(coil_label=key, current_value=current_values[key])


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
jGS = GSstaticsolver.NKGSsolver(eq, jProfile, jLimiter)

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
#     max_mode_frequency=10**10.0,
#     threshold_dIy_dI=1.0,
#     min_dIy_dI=0.0,
#     force_core_mask_linearization=True,
#     mode_removal=False,
# )

from freegsnke.jaxify import nonlinear_solve, linear_solve

Jstepping = nonlinear_solve.nl_solver(
    eq=eq,
    profiles=jProfile,
    GSStaticSolver=jGS,
    full_timestep=5e-4,
    plasma_resistivity=1e-6,
    max_mode_frequency=10**10.0,
    plasma_norm_factor=1e3,
)
init_currs, init_psi, _ = Jstepping.init_state

# M1=Jstepping.handleMyy

# from freegsnke.jaxify.Myy_builder import Myy_handler
# M2 = Myy_handler(jLimiter)

# x1=jnp.ones(init_psi.reshape(-1).shape[0])
# print(jnp.linalg.norm(M1(x1)-M2.dot(x1)))

# stop
# Jacs, hatIy = Jstepping.build_linearization(init_psi, init_currs,jProfilePars[1])

# linJstepping = linear_solve.linear_solver(
#     Jstepping.evol_metal_curr,
#     Jstepping.handleMyy,
#     Jacs,
#     hatIy,
#     Jstepping.plasma_norm_factor,
#     Jstepping.plasma_resistance_1d
# )
# linJstepping.calculate_linear_growth_rate()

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

def nlstep_broyden(solver, trial_state, old_state, voltages, profile_pars):

    trial_curr, _, _ = trial_state
    tol_curr = 1e-4
    outer_max = 50
    backtracking = True
    recalc_Jac = False
    max_backtracks = 5
    c1 = 1e-1

    trial_psi, _ = solver.assign_currents_solve_GS(trial_curr, old_state[1], profile_pars, rtol_NK=1e-6)
    resid_curr, Iy = solver.F_function_curr(trial_curr, trial_psi, old_state, voltages, profile_pars)
    Jac, _ = jax.jacfwd(solver.F_function_curr,argnums=0,has_aux=True)(trial_curr, trial_psi, old_state, voltages, profile_pars)

    for k in range(outer_max):

        err_curr = jnp.linalg.norm(resid_curr)
        print("outer iter, resid_curr: ",k, err_curr)

        if(err_curr<tol_curr):
            break
            
        # --- OUTER STEP ---
        step =  jnp.linalg.solve(Jac, -resid_curr)


        # Backtracking line search (monotone decrease of ||F||)
        t = 1.0
        def eval_at(alpha):
            x_new = trial_curr + alpha * step
            psi_new, _ = solver.assign_currents_solve_GS(x_new, old_state[1], profile_pars, rtol_NK=1e-6)
            r_new, Iy_new = solver.F_function_curr(x_new, psi_new, old_state, voltages, profile_pars)
            
            return x_new, psi_new, r_new, Iy_new

        new_curr, new_psi, new_resid_curr, new_Iy = eval_at(t)

        if backtracking:
            # Armijo-like: ||F(x+ts)|| <= (1 - c1*t) ||F(x)||
            target = 0.75 * err_curr
            for _ in range(max_backtracks):
                if jnp.linalg.norm(new_resid_curr) <= target:
                    break
                t *= 0.5
                target = 0.75 * err_curr
                print("Backtracking...update factor=",t)
                new_curr, new_psi, new_resid_curr, new_Iy = eval_at(t)

        # new_curr = trial_curr + update_curr
        
        # # --- THE ONLY NK SOLVE IN THIS LOOP ---
        # # Warm start x1_new with current x1
        # new_psi, _ = solver.assign_currents_solve_GS(new_curr, old_state[1], profile_pars, rtol_NK=1e-6)
        
        # # --- UPDATE BROYDEN APPROXIMATION ---
        # new_resid_curr, new_Iy = solver.F_function_curr(new_curr, new_psi, old_state, voltages, profile_pars)
        y = new_resid_curr - resid_curr
        s = new_curr - trial_curr
        
        # Rank-1 update of B
        if recalc_Jac:
            if jnp.linalg.norm(new_resid_curr) > err_curr:
                print("Recalculating Jac...")
                Jac, _ = jax.jacfwd(solver.F_function_curr,argnums=0,has_aux=True)(trial_curr, trial_psi, old_state, voltages, profile_pars)
        
        Jac = Jac + jnp.outer((y - Jac @ s), s) / jnp.dot(s, s)
        # Update states for next iteration
        trial_psi, trial_curr, resid_curr = new_psi, new_curr, new_resid_curr

    return (trial_curr, trial_psi, new_Iy)

# trial_curr = init_state[0]
# trial_psi = init_state[1]
# resid_curr, _ = Jstepping.F_function_curr(trial_curr, trial_psi, old_state, voltages, jProfilePars[1])

# print(jnp.linalg.norm(resid_curr))

while counter<max_count:
    trial_state = old_state
    t1=timer()
    new_state = nlstep_broyden(Jstepping, trial_state, old_state, voltages, jProfilePars[1])
    # new_state = Jstepping.nlstepper(voltages, trial_state, old_state, jProfilePars[1])
    print("Time-Step:",counter,"Ip=",new_state[0][-1]*Jstepping.plasma_norm_factor,"in ",timer()-t1,"secs")
    old_state = new_state
    counter += 1
    t += Jstepping.dt_step