from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.critical import find_critical
from freegsnke.inverse import Inverse_optimizer
from freegsnke.jtor_update import ConstrainPaxisIp

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
MACHINE_CONFIG_DIR = REPO_ROOT / "machine_configs" / "MAST-U"

INVERSE_CURRENT_BASELINE = TEST_DATA_DIR / "test_inverse_control_currents.npy"
INVERSE_PSI_BASELINE = TEST_DATA_DIR / "test_inverse_psi.npy"


def _build_diverted_inverse_case():
    """Construct a diverted inverse-solve test case based on the MAST-U example machine.

    The returned objects define a static Grad-Shafranov inverse problem with a
    diverted plasma target, constrained pressure/current profile parameters, a
    fixed solenoid current, and explicit current limits for the active control
    coils.
    """
    tokamak = build_machine.tokamak(
        active_coils_path=str(MACHINE_CONFIG_DIR / "MAST-U_like_active_coils.pickle"),
        passive_coils_path=str(MACHINE_CONFIG_DIR / "MAST-U_like_passive_coils.pickle"),
        limiter_path=str(MACHINE_CONFIG_DIR / "MAST-U_like_limiter.pickle"),
        wall_path=str(MACHINE_CONFIG_DIR / "MAST-U_like_wall.pickle"),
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

    profiles = ConstrainPaxisIp(
        eq=eq,
        paxis=8e3,
        Ip=6e5,
        fvac=0.5,
        alpha_m=1.8,
        alpha_n=1.2,
    )

    rx = 0.6
    zx = 1.1
    rout = 1.4
    rin = 0.34

    null_points = [[rx, rx], [zx, -zx]]
    isoflux_set = np.array(
        [
            [
                [rx, rx, rin, rout, 1.0, 1.0, 0.8, 0.8],
                [zx, -zx, 0.0, 0.0, 2.0, -2.0, 1.62, -1.62],
            ]
        ]
    )
    coil_current_limits = [
        [5e3, 9e3, 9e3, 7e3, 7e3, 5e3, 4e3, 5e3, 0.0, 0.0, None],
        [-5e3, -9e3, -9e3, -7e3, -7e3, -5e3, -4e3, -5e3, -10e3, -10e3, None],
    ]

    constrain = Inverse_optimizer(
        null_points=null_points,
        isoflux_set=isoflux_set,
        coil_current_limits=coil_current_limits,
    )
    constrain.mu_coils = 1e5

    eq.tokamak.set_coil_current("Solenoid", 5000)
    eq.tokamak["Solenoid"].control = False

    return eq, profiles, constrain, coil_current_limits


def _generate_inverse_static_baselines():
    """Helper function to generate regression baselines for the diverted inverse static solver test.

    This should be run once and the generated .npy files should be committed to the repository.

    Only run this if there is a major change to the inverse static solver that would cause the control currents or psi map to change significantly, otherwise the regression test should catch any unintended changes.
    """
    eq, profiles, constrain, _ = _build_diverted_inverse_case()

    GSstaticsolver.NKGSsolver(eq=eq).solve(
        eq=eq,
        profiles=profiles,
        constrain=constrain,
        target_relative_tolerance=1e-6,
        target_relative_psit_update=1e-3,
        verbose=False,
        l2_reg=np.array([1e-12] * 10 + [1e-6]),
    )

    np.save(INVERSE_CURRENT_BASELINE, np.asarray(eq.tokamak.getCurrentsVec())[:12])
    np.save(INVERSE_PSI_BASELINE, eq.psi())


@pytest.fixture()
def diverted_inverse_case():
    return _build_diverted_inverse_case()


def test_inverse_static_diverted_solve_regression(diverted_inverse_case, capsys):
    """Regression test for the diverted inverse static solve.

    Solves the MAST-U-like diverted equilibrium, compares the resulting control
    currents and psi map against stored baselines, checks the magnetic axis and
    X-point locations, and verifies that the final coil currents respect the
    configured limits.
    """
    eq, profiles, constrain, coil_current_limits = diverted_inverse_case
    assert eq.converged is False

    solver = GSstaticsolver.NKGSsolver(eq=eq)
    solver.solve(
        eq=eq,
        profiles=profiles,
        constrain=constrain,
        target_relative_tolerance=1e-6,
        target_relative_psit_update=1e-3,
        verbose=False,
        l2_reg=np.array([1e-12] * 10 + [1e-6]),
    )

    solved_currents = np.asarray(eq.tokamak.getCurrentsVec())[:12]
    assert eq.converged is True
    assert eq.create_auxiliary_equilibrium().converged is True
    reference_currents = np.load(INVERSE_CURRENT_BASELINE)
    reference_psi = np.load(INVERSE_PSI_BASELINE)

    # Dense linear algebra implementations differ at the few-milliamp level
    # across the supported NumPy/Python stack.
    assert np.allclose(
        solved_currents, reference_currents, atol=2e-2
    ), "Inverse-solve control currents differ from the regression baseline"

    psi_tolerance = (np.max(reference_psi) - np.min(reference_psi)) * 0.003
    assert np.allclose(
        eq.psi(), reference_psi, atol=psi_tolerance
    ), "Inverse-solve psi map differs significantly from the regression baseline"

    opt, xpt = find_critical(
        eq.R,
        eq.Z,
        eq.psi(),
        eq.mask_inside_limiter.astype(bool),
        None,
    )

    assert len(opt) == 1, "Expected a single magnetic axis in the diverted solution"
    assert len(xpt) >= 2, "Expected at least two X-points in the diverted solution"
    assert np.allclose(
        opt[0][:2], [0.951053009, 0.0], atol=5e-4
    ), "Magnetic axis location drifted from the diverted regression solution"

    expected_xpts = np.array([[0.59848009, -1.09716935], [0.59848008, 1.09716927]])
    for expected_xpt in expected_xpts:
        distances = np.linalg.norm(xpt[:, :2] - expected_xpt, axis=1)
        assert (
            np.min(distances) <= 5e-4
        ), "Primary X-point locations drifted from the diverted regression solution"

    upper_limits = [None] + coil_current_limits[0]
    lower_limits = [None] + coil_current_limits[1]
    for coil_name, coil_current, upper_limit, lower_limit in zip(
        eq.tokamak.coils_dict,
        solved_currents,
        upper_limits,
        lower_limits,
    ):
        if upper_limit is None or lower_limit is None:
            continue

        assert (
            lower_limit <= coil_current <= upper_limit
        ), f"{coil_name} current {coil_current} violates [{lower_limit}, {upper_limit}]"

    # One more outer iteration can satisfy GS while missing a tighter coil-step target.
    capsys.readouterr()
    solver.solve(
        eq,
        profiles,
        constrain=constrain,
        target_relative_tolerance=1e-5,
        target_relative_psit_update=1e-12,
        max_solving_iterations=1,
        verbose=True,
        l2_reg=np.array([1e-12] * 10 + [1e-6]),
    )
    assert solver.relative_change <= 1e-5
    assert solver.requested_rel_psit_updates[-1] > 1e-12
    assert eq.solved is True
    assert eq.converged is False
    assert set(constrain.constraint_errors) == {
        "isoflux_set",
        "null_points",
        "coil_current_limits",
    }
    summary = capsys.readouterr().out
    assert "Inverse static solve DID NOT CONVERGE. Iteration limit reached." in summary
    assert f"GS residual {solver.relative_change:.2e} (target 1.00e-05)" in summary
    assert (
        f"flux update {solver.requested_rel_psit_updates[-1]:.2e} (target 1.00e-12)"
        in summary
    )
    assert "Final constraint fit:" in summary
    for label, _ in constrain.control_coils:
        assert f"{label}=" in summary
    assert "(target 1.000e-05, met)" in summary
    assert "(target 1.000e-12, missed)" in summary
    r, z = constrain.isoflux_set[0]
    assert f"isoflux set 1 spread {np.ptp(eq.psiRZ(r,z)):.3e} Wb/rad" in summary
    r, z = constrain.null_points
    for field in np.hypot(eq.Br(r, z), eq.Bz(r, z)):
        assert f"|Bp| {field:.3e} T" in summary
    assert "max coil-current bound violation 0.000e+00 A" in summary


def test_constraint_report_for_manufactured_flux(diverted_inverse_case):
    """For psi = R²Z the field is (-R, 2Z) and the largest gradient is 2 T/m."""
    eq, _, _, _ = diverted_inverse_case
    eq.tokamak.set_all_coil_currents(np.zeros_like(eq.tokamak.current_vec))
    eq.set_plasma_psi(eq.R**2 * eq.Z)
    eq.psi_axis, eq.psi_bndry = 0.0, 1.0
    constraints = Inverse_optimizer(
        null_points_2nd_order=[[1.0], [0.0]],
        psi_vals=[[1.0, 1.0], [0.0, 1.0], [0.25, -0.25]],
        psi_norm_limits=[[1.0, 0.0, 0.5, 1], [1.0, 1.0, 0.25, -1]],
    )
    constraints.prepare_for_solve(eq)
    upper = [None] * constraints.n_control_coils
    lower = [2.0] + [None] * (constraints.n_control_coils - 1)
    constraints.coil_current_limits = [upper, lower]
    errors = constraints.evaluate_constraints(eq)
    assert np.allclose(errors["null_points_2nd_order"]["bp"], [1.0])
    assert np.allclose(errors["null_points_2nd_order"]["max_gradient"], [2.0])
    assert np.isclose(errors["psi_vals"], 0.75)
    assert np.isclose(errors["psi_norm_limits"], 0.75)
    assert np.isclose(errors["coil_current_limits"], 2.0)
    assert constraints.constraint_errors is errors
    report = constraints._format_constraint_errors(eq)
    assert "|Bp| 1.000e+00 T, max field-gradient component 2.000e+00 T/m" in report
    assert "max centred flux target error 7.500e-01 Wb/rad" in report
    assert "max normalised flux bound violation 7.500e-01" in report
    assert "max coil-current bound violation 2.000e+00 A" in report


def test_inverse_symmetry_projects_initial_plasma_psi(diverted_inverse_case):
    """Symmetry forcing must apply before the first inverse current update."""
    eq, profiles, constrain, _ = diverted_inverse_case
    odd_perturbation = np.linspace(-1.0, 1.0, eq.ny)[None, :]
    eq.plasma_psi += 1e-3 * np.ptp(eq.plasma_psi) * odd_perturbation

    assert not np.allclose(eq.plasma_psi, eq.plasma_psi[:, ::-1])

    GSstaticsolver.NKGSsolver(eq=eq).inverse_solve(
        eq=eq,
        profiles=profiles,
        constrain=constrain,
        target_relative_tolerance=np.inf,
        target_relative_psit_update=1.0,
        max_solving_iterations=0,
        force_up_down_symmetric=True,
        suppress=True,
    )

    assert np.allclose(eq.plasma_psi, eq.plasma_psi[:, ::-1], atol=0.0, rtol=0.0)
    assert eq.converged is False


def test_failed_inverse_jacobian_clears_inner_forward_status(
    diverted_inverse_case, monkeypatch
):
    """A failure after the baseline forward solve must leave the inverse flag false."""
    eq, profiles, constrain, _ = diverted_inverse_case
    solver = GSstaticsolver.NKGSsolver(eq=eq)

    def fail_after_forward(**kwargs):
        eq.converged = True
        raise ValueError("Jacobian failed")

    monkeypatch.setattr(solver, "optimize_currents", fail_after_forward)
    with pytest.raises(ValueError, match="Jacobian failed"):
        solver.inverse_solve(
            eq,
            profiles,
            constrain,
            target_relative_tolerance=1e-6,
            full_jacobian_handover=[np.inf, np.inf],
        )
    assert eq.converged is False


def test_inverse_damping_cannot_mask_unconverged_step(
    diverted_inverse_case, monkeypatch
):
    """Heavy damping that shrinks the applied step must not trigger convergence."""
    eq, profiles, constrain, _ = diverted_inverse_case
    solver = GSstaticsolver.NKGSsolver(eq=eq)

    # First converge the forward GS residual on the initial currents so gs_met=True.
    solver.forward_solve(eq, profiles, target_relative_tolerance=1e-4, suppress=True)
    assert eq.converged is True

    # Perturb one coil so the optimiser requests a sizeable update, then apply
    # extreme damping so the applied update is tiny while the requested one is not.
    monkeypatch.setattr(solver, "get_rel_delta_psit", lambda *args: 0.05)
    monkeypatch.setattr(
        constrain,
        "optimize_currents",
        lambda **kwargs: (np.zeros(constrain.n_control_coils), 1.0),
    )

    solver.inverse_solve(
        eq,
        profiles,
        constrain=constrain,
        target_relative_tolerance=1e-3,
        target_relative_psit_update=1e-2,
        max_solving_iterations=1,
        max_rel_psit=1e-4,
        damping_factor=0.1,
        threshold_val=np.inf,
        use_full_Jacobian=False,
        suppress=True,
    )

    assert solver.requested_rel_psit_updates[-1] == pytest.approx(0.05)
    assert solver.rel_psit_updates[-1] <= 1e-2
    assert eq.converged is False


def test_inverse_reports_constraint_fit_and_bound_warnings_when_not_verbose(
    diverted_inverse_case, capsys
):
    """Non-verbose inverse solves still report final constraint fit and bound warnings."""
    eq, profiles, constrain, _ = diverted_inverse_case
    solver = GSstaticsolver.NKGSsolver(eq=eq)

    # Force a coil-current bound violation on the initial state and take 0 iterations.
    constrain.prepare_for_solve(eq)
    upper = [None] * constrain.n_control_coils
    lower = [1.0e8] + [None] * (constrain.n_control_coils - 1)
    constrain.coil_current_limits = [upper, lower]

    capsys.readouterr()
    solver.inverse_solve(
        eq,
        profiles,
        constrain=constrain,
        target_relative_tolerance=1e-6,
        max_solving_iterations=0,
        verbose=False,
        suppress=False,
    )
    out = capsys.readouterr().out
    assert "Final constraint fit:" in out
    assert "max coil-current bound violation" in out
    assert (
        "WARNING [freegsnke.GSstaticsolver]: Inverse solve finished with bound violations"
        in out
    )


def test_full_inverse_jacobian_forwards_symmetry_to_all_solves():
    """The baseline and every perturbed full-Jacobian solve use symmetry."""

    def make_equilibrium():
        tokamak = SimpleNamespace(
            current_vec=np.zeros(1), set_all_coil_currents=lambda currents: None
        )
        return SimpleNamespace(
            tokamak=tokamak,
            plasma_psi=np.zeros((3, 3)),
            _vgreen=np.zeros((1, 3, 3)),
            create_auxiliary_equilibrium=make_equilibrium,
        )

    constrain = SimpleNamespace(
        b=np.zeros(1),
        n_control_coils=1,
        control_mask=np.ones(1, dtype=bool),
        coil_current_limits=None,
        psi_norm_limits=None,
        rebuild_full_current_vec=np.asarray,
        build_plasma_vals=lambda trial_plasma_psi: None,
        build_lsq=lambda currents: None,
    )

    def optimize_currents(full_currents_vec, **kwargs):
        constrain.b = np.asarray(full_currents_vec)
        return np.ones(1), 0.0

    constrain.optimize_currents = optimize_currents
    solver = object.__new__(GSstaticsolver.NKGSsolver)
    symmetry_requests = []

    def record_forward_solve(**kwargs):
        symmetry_requests.append(kwargs["force_up_down_symmetric"])

    solver.forward_solve = record_forward_solve
    solver.get_rel_delta_psit = lambda *args, **kwargs: 1.0

    solver.optimize_currents(
        eq=make_equilibrium(),
        profiles=object(),
        constrain=constrain,
        target_relative_tolerance=1e-6,
        force_up_down_symmetric=True,
    )

    assert symmetry_requests == [True, True]
