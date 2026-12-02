import os
import time
from copy import deepcopy

import numpy as np
import pytest
from IPython.display import clear_output, display

from freegsnke import build_machine, nonlinear_solve


@pytest.fixture()
def create_machine():

    # build machine
    tokamak = build_machine.tokamak(
        active_coils_path=f"./machine_configs/test/active_coils.pickle",
        passive_coils_path=f"./machine_configs/test/passive_coils.pickle",
        limiter_path=f"./machine_configs/test/limiter.pickle",
        wall_path=f"./machine_configs/test/wall.pickle",
        magnetic_probe_path=f"./machine_configs/test/magnetic_probes.pickle",
    )

    # Creates equilibrium object and initializes it with
    # a "good" solution
    # plasma_psi = np.loadtxt('plasma_psi_example.txt')
    from freegsnke import equilibrium_update

    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak,
        # domains can be changed
        Rmin=0.1,
        Rmax=2.0,  # Radial domain
        Zmin=-2.2,
        Zmax=2.2,  # Height range
        # grid resolution can be changed
        nx=65,
        ny=129,  # Number of grid points
        # psi=plasma_psi[::2,:])
    )

    # Sets desired plasma properties for the 'starting equilibrium'
    # values can be changed
    from freegsnke.jtor_update import ConstrainPaxisIp

    profiles = ConstrainPaxisIp(
        eq,
        8.1e3,  # Plasma pressure on axis [Pascals]
        6.2e5,  # Plasma current [Amps]
        0.5,  # vacuum f = R*Bt
        alpha_m=1.8,
        alpha_n=1.2,
    )

    currents = np.array(
        [
            40000,
            623.1330076232998,
            15761.113413087669,
            6218.6648587680265,
            10169.401670695957,
            -1913.7157252356117,
            2440.9195954337097,
            -5349.68745069716,
            -1786.696839741781,
            93.17532977532858,
            -4057.3992383452764,
            -100,
        ]
    )
    keys = list(eq.tokamak.getCurrents().keys())
    for i in np.arange(12):
        eq.tokamak.set_coil_current(keys[i], currents[i])

    return tokamak, eq, profiles


@pytest.fixture()
def create_solver(create_machine, request):

    tokamak, eq, profiles = create_machine
    if not hasattr(request, "param") or request.param == "default":
        request.param = {
            "solver_type": "LUsparse",
            "myy_type": "reduced",
            "cache_myy": True,
        }

    from freegsnke import GSstaticsolver

    NK = GSstaticsolver.NKGSsolver(
        eq,
        solver_type=request.param["solver_type"],
    )
    NK.solve(eq, profiles, target_relative_tolerance=1e-8)

    # Initialize the evolution object
    # This uses the starting equilibrium to get all the geometric constraints/grids etc
    from freegsnke import nonlinear_solve

    stepping = nonlinear_solve.nl_solver(
        profiles=profiles,
        eq=eq,
        GSStaticSolver=NK,
        fix_n_vessel_modes=50,
        max_mode_frequency=10**2.5,
        full_timestep=3e-3,
        plasma_resistivity=5e-7,
        automatic_timestep=False,
        # This regression deliberately selects the 50 longest-timescale passive
        # modes. Plasma-coupling metrics may calibrate finite-difference steps but
        # must not change which modes are retained.
        mode_selection="timescale",
        myy_type=request.param["myy_type"],
        cache_myy=request.param["cache_myy"],
    )
    return stepping


@pytest.mark.parametrize(
    ("create_solver", "tolerance"),
    [
        ({"solver_type": "LUsparse", "myy_type": "reduced", "cache_myy": True}, 1e-3),
        ({"solver_type": "DST", "myy_type": "reduced", "cache_myy": True}, 1e-2),
    ],
    indirect=["create_solver"],
)
def test_linearised_growth_rate(create_machine, create_solver, tolerance):

    tokamak, eq, profiles = create_machine
    stepping = create_solver
    selected_passive_modes = stepping.evol_metal_curr.selected_modes_mask[
        stepping.n_active_coils :
    ]
    np.testing.assert_array_equal(
        np.flatnonzero(selected_passive_modes),
        np.arange(50),
    )
    true_GR = 0.05900

    assert (
        abs((stepping.linearised_sol.instability_timescale[0] - true_GR) / true_GR)
        < tolerance
    ), f"Growth rate deviates {abs((stepping.linearised_sol.instability_timescale[0]-true_GR)/true_GR):.2%} from baseline"


def test_relinearisation_reconverges_reference_at_user_tolerance(
    create_machine, create_solver
):
    """Refine a loose reference without changing its physical inputs or time."""
    _, eq, profiles = create_machine
    stepping = create_solver
    tolerance = 1e-7
    stepping.initialize_from_ICs(
        eq, profiles, target_relative_tolerance_linearization=tolerance
    )
    currents = stepping.currents_vec.copy()
    stepping.eq1.set_plasma_psi(stepping.eq1.plasma_psi * (1 + 1e-5))
    stepping.profiles1.Jtor(stepping.eqR, stepping.eqZ, stepping.eq1.psi())
    stepping.NK.port_critical(stepping.eq1, stepping.profiles1)
    vacuum = stepping.eq1.tokamak.getPsitokamak(stepping.eq1._vgreen).ravel()

    def reference_residual():
        flux = stepping.eq1.plasma_psi.ravel()
        residual = stepping.NK.F_function(flux, vacuum, stepping.profiles1)
        return stepping.NK.relative_del_residual(residual, flux)[0]

    assert reference_residual() > tolerance
    stepping.rtol_NK = 1e-4
    clock = stepping.time, stepping.step_no

    stepping.relinearise()

    assert reference_residual() <= tolerance
    np.testing.assert_allclose(stepping.currents_vec, currents, rtol=0, atol=1e-8)
    np.testing.assert_allclose(stepping.blended_hatIy, stepping.hatIy)
    assert stepping.rtol_NK == 1e-4
    assert (stepping.time, stepping.step_no) == clock


@pytest.mark.parametrize(
    "create_solver",
    [
        {"solver_type": "LUsparse", "myy_type": "reduced", "cache_myy": True},
        {"solver_type": "LUsparse", "myy_type": "fft", "cache_myy": True},
        {"solver_type": "LUsparse", "myy_type": "reduced", "cache_myy": False},
    ],
    indirect=True,
)
def test_linearised_stepper(create_machine, create_solver):

    tokamak, eq, profiles = create_machine
    stepping = create_solver

    U_active = (stepping.vessel_currents_vec * stepping.evol_metal_curr.coil_resist)[
        : stepping.evol_metal_curr.n_active_coils
    ]

    # Example of evolution with constant applied voltages
    t = 0
    history_times = [t]
    t_per_step = []
    # use the following to reset stepping.eq1 to a new IC
    stepping.initialize_from_ICs(eq, profiles)  # _level=0)
    #  noise_level=.001,
    #  noise_vec=None,
    #  update_linearization=False,
    #  update_n_steps=12,
    #  threshold_svd=.15)
    # eqs = deepcopy(stepping.eq1)

    # history_currents = [stepping.currents_vec]
    # history_equilibria = [deepcopy(stepping.eq1)]
    # shapes = faster_shape.shapes_f(stepping.eq1, stepping.profiles1)
    # history_width = [shapes[0]]
    # history_o_points = shapes[1]
    # history_o_points = [stepping.eq1.opt[0]]
    # history_elongation = [shapes[2]]
    # history_dJs = [stepping.dJ]

    history_o_points = [eq.opt[0]]
    history_x_points = [eq.xpt[0]]

    counter = 0
    max_count = 10
    while counter < max_count:
        clear_output(wait=True)
        display(f"Step: {counter}/{max_count-1}")
        display(f"current time t = {t}")
        display(f"current time step dt = {stepping.dt_step}")

        t_start = time.time()

        stepping.nlstepper(
            active_voltage_vec=U_active,
            target_relative_tol_currents=0.001,
            target_relative_tol_GS=0.001,
            verbose=False,
            linear_only=True,
        )

        t_end = time.time()
        t_per_step.append(t_end - t_start)

        t += stepping.dt_step
        history_times.append(t)
        # shapes = faster_shape.shapes_f(stepping.eq2, stepping.profiles2)

        # history_currents.append(stepping.currents_vec)
        # history_equilibria.append(deepcopy(stepping.eq2))
        # history_width.append(shapes[0])
        # history_o_points.append(stepping.eq1.opt[0])
        # history_o_points = np.array(history_o_points)
        # history_elongation.append(shapes[2])
        # history_dJs.append(stepping.dJ)
        history_o_points = np.append(history_o_points, [stepping.eq1.opt[0]], axis=0)
        history_x_points = np.append(history_x_points, [stepping.eq1.xpt[0]], axis=0)
        counter += 1

    # history_currents = np.array(history_currents)
    # history_times = np.array(history_times)
    # history_o_points = np.array(history_o_points)

    leeway = (
        np.array(
            [
                (stepping.eqR[-1, -1] - stepping.eqR[0, 0]) / stepping.nx,
                (stepping.eqZ[-1, -1] - stepping.eqZ[0, 0]) / stepping.ny,
            ]
        )
        / 2
    )  # 1/2 of the pixel size

    true_o_point = np.array([9.49e-01, 0.03])
    true_x_point = np.array([0.599, 1.08])

    assert np.all(
        np.abs((stepping.eq1.opt[0, :2] - true_o_point)) < leeway
    ), "O-point location deviates more than 1/2 of pixel size."
    assert np.all(
        np.abs((stepping.eq1.xpt[0, :2] - true_x_point)) < leeway
    ), "X-point location deviates more than 1/2 of pixel size."


@pytest.mark.parametrize(
    "create_solver",
    [
        {"solver_type": "LUsparse", "myy_type": "reduced", "cache_myy": True},
        {"solver_type": "LUsparse", "myy_type": "fft", "cache_myy": True},
    ],
    indirect=True,
)
def test_non_linear_stepper(create_machine, create_solver):

    tokamak, eq, profiles = create_machine
    stepping = create_solver

    U_active = (stepping.vessel_currents_vec * stepping.evol_metal_curr.coil_resist)[
        : stepping.evol_metal_curr.n_active_coils
    ]

    # Example of evolution with constant applied voltages
    t = 0
    history_times = [t]
    t_per_step = []
    # use the following to reset stepping.eq1 to a new IC
    stepping.initialize_from_ICs(eq, profiles)  # , noise_level=0)
    #  noise_level=.001,
    #  noise_vec=None,
    #  update_linearization=False,
    #  update_n_steps=12,
    #  threshold_svd=.15)
    # eqs = deepcopy(stepping.eq1)

    # history_currents = [stepping.currents_vec]
    # history_equilibria = [deepcopy(stepping.eq1)]
    # # shapes = faster_shape.shapes_f(stepping.eq1, stepping.profiles1)
    # # history_width = [shapes[0]]
    # # history_o_points = shapes[1]
    history_o_points = [stepping.eq1.opt[0]]
    history_x_points = [stepping.eq1.xpt[0]]
    # history_elongation = [shapes[2]]
    # history_dJs = [stepping.dJ]

    counter = 0
    max_count = 10
    while counter < max_count:
        clear_output(wait=True)
        display(f"Step: {counter}/{max_count-1}")
        display(f"current time t = {t}")
        display(f"current time step dt = {stepping.dt_step}")

        t_start = time.time()

        stepping.nlstepper(
            active_voltage_vec=U_active,
            target_relative_tol_currents=0.001,
            target_relative_tol_GS=0.001,
            verbose=False,
            linear_only=False,
        )

        t_end = time.time()
        t_per_step.append(t_end - t_start)

        t += stepping.dt_step
        history_times.append(t)
        # shapes = faster_shape.shapes_f(stepping.eq2, stepping.profiles2)

        # history_currents.append(stepping.currents_vec)
        # history_equilibria.append(deepcopy(stepping.eq2))
        # # history_width.append(shapes[0])
        # history_o_points.append(stepping.eq1.opt[0])
        # history_o_points = np.array(history_o_points)
        # history_elongation.append(shapes[2])
        # history_dJs.append(stepping.dJ)
        history_o_points = np.append(history_o_points, [stepping.eq1.opt[0]], axis=0)
        history_x_points = np.append(history_x_points, [stepping.eq1.xpt[0]], axis=0)
        counter += 1

    # history_currents = np.array(history_currents)
    # history_times = np.array(history_times)
    # history_o_points = np.array(history_o_points)

    leeway = (
        np.array(
            [
                (stepping.eqR[-1, -1] - stepping.eqR[0, 0]) / stepping.nx,
                (stepping.eqZ[-1, -1] - stepping.eqZ[0, 0]) / stepping.ny,
            ]
        )
        / 2
    )  # 1/2 of the pixel size

    true_o_point = np.array([9.49e-01, 0.03])
    true_x_point = np.array([0.599, 1.08])

    assert np.all(
        np.abs((history_o_points[-1, :2] - true_o_point)) < leeway
    ), "O-point location deviates more than 1/2 of pixel size."
    assert np.all(
        np.abs((stepping.eq1.xpt[0, :2] - true_x_point)) < leeway
    ), "X-point location deviates more than 1/2 of pixel size."


def test_reinitialisation_preserves_dRZdI(create_machine, create_solver):
    # Regression test for #116: no modes removed
    tokamak, eq, profiles = create_machine
    stepping = create_solver
    saved_drzdi = np.copy(stepping.dRZdI)

    assert (
        np.count_nonzero(saved_drzdi) > 0
    ), "Precondition failed: baseline dRZdI is all zero."

    stepping.initialize_from_ICs(eq, profiles)

    np.testing.assert_array_equal(stepping.dRZdI, saved_drzdi)


def test_reinitialisation_preserves_dRZdI_after_mode_removal(
    create_machine, create_solver
):
    # Regression test for #116: mode removal
    tokamak, eq, profiles = create_machine
    stepping = create_solver
    solver = nonlinear_solve.nl_solver(
        profiles=profiles,
        eq=eq,
        GSStaticSolver=stepping.NK,
        max_mode_frequency=10**2.5,
        full_timestep=3e-3,
        plasma_resistivity=5e-7,
        automatic_timestep=False,
    )

    assert hasattr(
        solver, "retained_modes_mask"
    ), "Solver missing 'retained_modes_mask' attribute."
    removed_count = (~solver.retained_modes_mask).sum()
    assert (
        removed_count >= 1
    ), f"Precondition: need >= 1 removed mode, got {removed_count}."

    saved_drzdi = np.copy(solver.dRZdI)
    assert (
        np.count_nonzero(saved_drzdi) > 0
    ), "Precondition failed: baseline dRZdI is all zero."

    solver.initialize_from_ICs(eq, profiles)

    assert solver.dRZdI.shape[1] == solver.dIydI.shape[1], (
        f"dRZdI width ({solver.dRZdI.shape[1]}) "
        f"must equal dIydI width ({solver.dIydI.shape[1]}) after masking."
    )

    np.testing.assert_array_equal(solver.dRZdI, saved_drzdi)


def test_myy_handler_backward_compatibility_and_fft_non_square(create_machine):
    """Direct Myy_handler instantiation returns Reduced_Myy_handler, and FFT_Myy_handler agrees with Reduced_Myy_handler on a non-square grid."""
    from freegsnke import equilibrium_update
    from freegsnke.Myy_builder import (
        FFT_Myy_handler,
        Myy_handler,
        Reduced_Myy_handler,
        make_Myy_handler,
    )

    tokamak, _, _ = create_machine
    eq_rect = equilibrium_update.Equilibrium(
        tokamak=tokamak,
        Rmin=0.1,
        Rmax=2.0,
        Zmin=-2.2,
        Zmax=2.2,
        nx=33,
        ny=65,
    )

    direct_handler = Myy_handler(eq_rect.limiter_handler)
    assert isinstance(direct_handler, Reduced_Myy_handler)

    fft_handler = make_Myy_handler("fft", eq_rect.limiter_handler)
    assert isinstance(fft_handler, FFT_Myy_handler)
    assert (fft_handler.nR, fft_handler.nZ) == (33, 65)

    n_pts = int(np.sum(eq_rect.limiter_handler.mask_inside_limiter))
    hat_iy = np.ones(n_pts, dtype=float) / n_pts
    direct_handler.force_build_Myy(hat_iy)

    np.testing.assert_allclose(
        fft_handler.dot(hat_iy),
        direct_handler.dot(hat_iy),
        rtol=1e-12,
        atol=1e-12,
    )
