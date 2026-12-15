from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke import build_machine, jtor, nonlinear_solve


def bare_solver():
    """Construct an nl_solver without running its initialisation."""
    return nonlinear_solve.nl_solver.__new__(nonlinear_solve.nl_solver)


def general_profiles(psi_n, pprime_data, ffprime_data):
    """General p'/FF' profiles that do not require an equilibrium."""
    return jtor.GeneralPprimeFFprime(
        Ip=6.2e5,
        fvac=0.5,
        psi_n=psi_n,
        pprime_data=pprime_data,
        ffprime_data=ffprime_data,
    )


def test_unsupported_profiles_raise():
    solver = bare_solver()
    profiles = SimpleNamespace(fvac=lambda: 0.5)

    with pytest.raises(NotImplementedError, match="SimpleNamespace"):
        solver.get_profiles_values(profiles)


def test_general_profiles_have_no_independent_parameters():
    solver = bare_solver()
    psi_n = np.linspace(0, 1, 11)
    profiles = general_profiles(psi_n, 1 - psi_n, 1 - psi_n**2)

    solver.get_profiles_values(profiles)

    assert solver.profiles_type == "GeneralPprimeFFprime"
    assert solver.n_profiles_parameters == 0
    assert solver.fvac == 0.5
    assert solver.independent_profiles_parameters(profiles).shape == (0,)


def test_check_and_change_profiles_rebuilds_general_profiles():
    solver = bare_solver()
    psi_n = np.linspace(0, 1, 11)
    solver.profiles1 = general_profiles(psi_n, 1 - psi_n, 1 - psi_n**2)
    solver.profiles2 = general_profiles(psi_n, 1 - psi_n, 1 - psi_n**2)

    new_pprime = 2 * (1 - psi_n)
    new_ffprime = 3 * (1 - psi_n**2)
    solver.check_and_change_profiles(
        {"pprime_data": new_pprime, "ffprime_data": new_ffprime, "fvac": 0.7}
    )

    assert solver.profiles_change_flag == 1
    for profiles in (solver.profiles1, solver.profiles2):
        # interpolating functions are rebuilt from the new data
        np.testing.assert_allclose(profiles.pprime_func(0.25), 1.5)
        np.testing.assert_allclose(profiles.ffprime_func(0.5), 2.25)
        # "fvac" updates the stored value without replacing the method
        assert profiles.fvac() == 0.7

    # the profiles do not share memory with the input or with each other
    new_pprime[:] = 0.0
    np.testing.assert_allclose(solver.profiles1.pprime_data, 2 * (1 - psi_n))
    assert solver.profiles1.pprime_data is not solver.profiles2.pprime_data


@pytest.fixture(scope="module")
def paired_solvers():
    """Equivalent Lao85 and tabulated GeneralPprimeFFprime solvers.

    Lao85 is used as the reference because, like GeneralPprimeFFprime, it keeps
    the shapes of p' and FF' fixed and only renormalises them to Ip (whereas
    e.g. ConstrainPaxisIp also rebalances p' and FF' to constrain the on-axis
    pressure, so its response to perturbations differs).
    """

    from freegsnke import GSstaticsolver, equilibrium_update
    from freegsnke.jtor_update import GeneralPprimeFFprime, Lao85

    tokamak = build_machine.tokamak(
        active_coils_path=f"./machine_configs/test/active_coils.pickle",
        passive_coils_path=f"./machine_configs/test/passive_coils.pickle",
        limiter_path=f"./machine_configs/test/limiter.pickle",
        wall_path=f"./machine_configs/test/wall.pickle",
    )
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak,
        Rmin=0.1,
        Rmax=2.0,
        Zmin=-2.2,
        Zmax=2.2,
        nx=65,
        ny=129,
    )
    profiles = Lao85(
        eq,
        Ip=6.2e5,  # Plasma current [Amps]
        fvac=0.5,  # vacuum f = R*Bt
        alpha=[1.127e5, 0.0],
        beta=[0.3, 0.2],
        alpha_logic=True,
        beta_logic=True,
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
    NK = GSstaticsolver.NKGSsolver(eq)
    NK.solve(eq, profiles, target_relative_tolerance=1e-8)

    # tabulate the profiles and solve the same equilibrium with them
    psi_n = np.linspace(0, 1, 129)
    eq_general = eq.create_auxiliary_equilibrium()
    profiles_general = GeneralPprimeFFprime(
        eq_general,
        Ip=profiles.Ip,
        fvac=profiles.fvac(),
        psi_n=psi_n,
        pprime_data=profiles.pprime(psi_n),
        ffprime_data=profiles.ffprime(psi_n),
        interpolator="cubic_spline",
    )
    NK.solve(eq_general, profiles_general, target_relative_tolerance=1e-8)

    solver_kwargs = dict(
        fix_n_vessel_modes=10,
        full_timestep=3e-3,
        plasma_resistivity=5e-7,
        mode_selection="timescale",
    )
    stepping = nonlinear_solve.nl_solver(
        profiles=profiles, eq=eq, GSStaticSolver=NK, **solver_kwargs
    )
    stepping_general = nonlinear_solve.nl_solver(
        profiles=profiles_general,
        eq=eq_general,
        GSStaticSolver=NK,
        **solver_kwargs,
    )
    return eq, profiles, stepping, eq_general, profiles_general, stepping_general


def constant_voltages(stepping):
    """Active coil voltages that hold the initial coil currents in steady state."""
    return (stepping.vessel_currents_vec * stepping.evol_metal_curr.coil_resist)[
        : stepping.evol_metal_curr.n_active_coils
    ]


def test_general_profiles_linearisation(paired_solvers):
    _, _, stepping, _, _, stepping_general = paired_solvers

    assert stepping_general.n_profiles_parameters == 0
    assert stepping_general.dIydtheta.shape == (stepping_general.plasma_domain_size, 0)
    assert stepping_general.n_metal_modes == stepping.n_metal_modes
    relative_difference = np.linalg.norm(
        stepping_general.dIydI - stepping.dIydI
    ) / np.linalg.norm(stepping.dIydI)
    assert relative_difference < 1e-3


@pytest.mark.parametrize("linear_only", [True, False])
def test_general_profiles_reproduce_parametric_evolution(paired_solvers, linear_only):
    eq, profiles, stepping, eq_general, profiles_general, stepping_general = (
        paired_solvers
    )
    stepping.initialize_from_ICs(eq, profiles)
    stepping_general.initialize_from_ICs(eq_general, profiles_general)
    voltages = constant_voltages(stepping)

    for _ in range(3):
        for solver in (stepping, stepping_general):
            solver.nlstepper(
                active_voltage_vec=voltages,
                target_relative_tol_currents=0.001,
                target_relative_tol_GS=0.001,
                linear_only=linear_only,
            )

    np.testing.assert_allclose(
        stepping_general.currents_vec,
        stepping.currents_vec,
        rtol=0,
        atol=1e-4 * np.linalg.norm(stepping.currents_vec),
    )
    np.testing.assert_allclose(
        stepping_general.profiles1.jtor,
        stepping.profiles1.jtor,
        rtol=0,
        atol=1e-3 * np.max(np.abs(stepping.profiles1.jtor)),
    )


def test_general_profiles_update_changes_evolution(paired_solvers):
    _, _, stepping, eq_general, profiles_general, stepping_general = paired_solvers
    voltages = constant_voltages(stepping)

    jtors = []
    for scale in (1.0, 1.5):
        stepping_general.initialize_from_ICs(eq_general, profiles_general)
        stepping_general.nlstepper(
            active_voltage_vec=voltages,
            profiles_parameters={
                "psi_n": profiles_general.psi_n,
                "pprime_data": profiles_general.pprime_data,
                "ffprime_data": scale * profiles_general.ffprime_data,
            },
            linear_only=True,
        )
        np.testing.assert_allclose(
            stepping_general.profiles1.ffprime_data,
            scale * profiles_general.ffprime_data,
        )
        jtors.append(stepping_general.profiles1.jtor.copy())

    # increasing FF' relative to p' redistributes the (Ip-normalised) current
    relative_change = np.linalg.norm(jtors[1] - jtors[0]) / np.linalg.norm(jtors[0])
    assert relative_change > 1e-2


def test_profiles_forcing_defaults(paired_solvers):
    _, _, stepping, _, _, stepping_general = paired_solvers

    assert stepping.profiles_forcing == "jacobian"
    assert stepping_general.profiles_forcing == "direct"


def test_invalid_profiles_forcing_raises(paired_solvers):
    eq, profiles, stepping, _, _, _ = paired_solvers

    with pytest.raises(ValueError, match="profiles_forcing"):
        nonlinear_solve.nl_solver(
            profiles=profiles,
            eq=eq,
            GSStaticSolver=stepping.NK,
            profiles_forcing="invalid",
        )


def test_direct_forcing_equals_jacobian_forcing(paired_solvers):
    _, _, stepping, _, _, _ = paired_solvers
    voltages = constant_voltages(stepping)
    dtheta_dt = np.random.default_rng(seed=0).normal(
        size=stepping.n_profiles_parameters
    )

    currents_jacobian = stepping.linearised_sol.stepper(
        stepping.currents_vec, voltages, dtheta_dt
    )
    currents_direct = stepping.linearised_sol.stepper(
        stepping.currents_vec,
        voltages,
        np.zeros_like(dtheta_dt),
        dIy_profiles_dt=stepping.dIydtheta @ dtheta_dt,
    )

    np.testing.assert_allclose(currents_direct, currents_jacobian, rtol=1e-12)


def evolve_with_profiles_ramp(stepping, eq, profiles, forcing, linear_only, ramp):
    """Final currents after three steps with the profiles changing at each step."""
    stepping.profiles_forcing = forcing
    stepping.initialize_from_ICs(eq, profiles)
    for step in range(1, 4):
        stepping.nlstepper(
            active_voltage_vec=constant_voltages(stepping),
            profiles_parameters=ramp(step),
            linear_only=linear_only,
            target_relative_tol_currents=0.001,
            target_relative_tol_GS=0.001,
        )
    return np.copy(stepping.currents_vec)


def test_direct_forcing_parametric_profiles(paired_solvers, monkeypatch):
    eq, profiles, stepping, _, _, _ = paired_solvers
    monkeypatch.setattr(stepping, "profiles_forcing", stepping.profiles_forcing)

    def ramp(step):
        return {
            "alpha": np.array([1.127e5, 0.0]),
            "beta": np.array([0.3 * (1 + 0.02 * step), 0.2]),
        }

    nonlinear = evolve_with_profiles_ramp(stepping, eq, profiles, "none", False, ramp)
    linear = {
        forcing: evolve_with_profiles_ramp(stepping, eq, profiles, forcing, True, ramp)
        for forcing in ("jacobian", "direct", "none")
    }

    # the direct forcing reproduces the Jacobian-based one for parametric profiles
    assert np.linalg.norm(
        linear["direct"] - linear["jacobian"]
    ) < 1e-3 * np.linalg.norm(linear["jacobian"])
    # and both bring the linear plasma current closer to the nonlinear one
    error_none = abs(linear["none"][-1] - nonlinear[-1])
    assert abs(linear["jacobian"][-1] - nonlinear[-1]) < 0.5 * error_none
    assert abs(linear["direct"][-1] - nonlinear[-1]) < 0.5 * error_none


def test_direct_forcing_general_profiles(paired_solvers, monkeypatch):
    _, _, _, eq_general, profiles_general, stepping_general = paired_solvers
    monkeypatch.setattr(
        stepping_general, "profiles_forcing", stepping_general.profiles_forcing
    )

    def ramp(step):
        return {
            "psi_n": profiles_general.psi_n,
            "pprime_data": profiles_general.pprime_data,
            "ffprime_data": (1 + 0.02 * step) * profiles_general.ffprime_data,
        }

    nonlinear = evolve_with_profiles_ramp(
        stepping_general, eq_general, profiles_general, "none", False, ramp
    )
    linear_direct = evolve_with_profiles_ramp(
        stepping_general, eq_general, profiles_general, "direct", True, ramp
    )
    linear_none = evolve_with_profiles_ramp(
        stepping_general, eq_general, profiles_general, "none", True, ramp
    )

    # without the forcing, the linear evolution misses the back-EMF of the profile
    # change on the plasma current; the direct forcing recovers it
    error_none = abs(linear_none[-1] - nonlinear[-1])
    error_direct = abs(linear_direct[-1] - nonlinear[-1])
    assert error_direct < 0.1 * error_none
