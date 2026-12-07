"""Regression checks for bounded geometry retries without machine data."""

from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke.GSstaticsolver import NKGSsolver
from freegsnke.jtor_update import Jtor_universal


def fixture(evaluate):
    """Construct the minimal solver state used by geometry backtracking."""
    solver = NKGSsolver.__new__(NKGSsolver)
    solver.nx, solver.ny = 1, 2
    solver.F_function = evaluate
    solver.port_critical = lambda eq, profiles: setattr(
        eq, "profile_field", profiles.field.copy()
    )
    eq = SimpleNamespace(plasma_psi=np.zeros((1, 2)), solved=False)
    eq.set_plasma_psi = lambda field: setattr(eq, "plasma_psi", field.copy())
    return solver, eq, SimpleNamespace()


@pytest.mark.parametrize("inverse", [False, True])
def test_persistent_geometry_failure_is_bounded_and_restored(inverse):
    """Permanent geometry failure must end rather than shrink forever."""
    calls = []
    base = np.array([1.0, 2.0])

    def evaluate(plasma, vacuum, profiles):
        point = vacuum if inverse else plasma
        profiles.field = point.copy()
        calls.append(point.copy())
        profiles.xpt = []
        if not inverse and not np.array_equal(point, base):
            raise ValueError("No O-point")
        return np.ones(2)

    solver, eq, profiles = fixture(evaluate)
    with pytest.raises(RuntimeError, match="accepted equilibrium restored"):
        solver._backtrack_valid_update(
            eq,
            profiles,
            base,
            base,
            np.ones(2),
            vary_tokamak=inverse,
            require_xpoint=inverse,
            max_attempts=4,
        )
    assert len(calls) == 5  # four trials plus state restoration
    np.testing.assert_array_equal(profiles.field, base)
    np.testing.assert_array_equal(eq.plasma_psi.ravel(), base)


@pytest.mark.parametrize(
    "error",
    [KeyError("bug"), IndexError("bug"), RuntimeError("bug"), KeyboardInterrupt()],
)
def test_unexpected_error_is_not_retried(error):
    """Programming errors and user interrupts propagate after restoration."""
    calls = []
    base = np.array([1.0, 2.0])

    def evaluate(plasma, vacuum, profiles):
        profiles.field = plasma.copy()
        calls.append(plasma.copy())
        if not np.array_equal(plasma, base):
            raise error
        return np.ones(2)

    solver, eq, profiles = fixture(evaluate)
    with pytest.raises(type(error)):
        solver._backtrack_valid_update(eq, profiles, base, base, np.ones(2))
    assert len(calls) == 2
    np.testing.assert_array_equal(profiles.field, base)


def test_valid_reduced_step_preserves_original_reduction():
    """Successful retries retain the existing factor and source evaluation."""
    base = np.array([1.0, 2.0])

    def evaluate(plasma, vacuum, profiles):
        profiles.field = plasma.copy()
        if np.max(plasma - base) > 0.6:
            raise ValueError("Invalid geometry")
        return plasma - base

    solver, eq, profiles = fixture(evaluate)
    point, residual, scale = solver._backtrack_valid_update(
        eq, profiles, base, base, np.ones(2)
    )
    assert scale == 0.75**2
    np.testing.assert_allclose(point, base + scale)
    np.testing.assert_allclose(profiles.field, point)


@pytest.mark.parametrize("inverse", [False, True])
def test_sub_ulp_valid_initial_step_is_accepted(inverse):
    """A valid tiny initial step below float spacing must not abort at scale=1."""
    base = np.array([1.0, 2.0])
    calls = []

    def evaluate(plasma, vacuum, profiles):
        point = vacuum if inverse else plasma
        profiles.field = point.copy()
        profiles.xpt = [[1.0, 0.0]]
        calls.append(point.copy())
        return np.zeros(2)

    solver, eq, profiles = fixture(evaluate)
    point, residual, scale = solver._backtrack_valid_update(
        eq,
        profiles,
        base,
        base,
        np.full(2, 1e-30),
        vary_tokamak=inverse,
        require_xpoint=inverse,
    )
    assert scale == 1.0
    assert len(calls) == 1
    np.testing.assert_array_equal(point, base)
    np.testing.assert_array_equal(residual, np.zeros(2))


def test_unrepresentable_step_stops_without_retrying():
    """A failed step shrunk below floating-point spacing stops retrying."""
    base = np.array([1.0, 2.0])
    step = np.array([0.6 * np.spacing(1.0), 0.0])
    calls = []

    def evaluate(plasma, vacuum, profiles):
        profiles.field = plasma.copy()
        calls.append(plasma.copy())
        if not np.array_equal(plasma, base):
            raise ValueError("Invalid geometry")
        return np.ones(2)

    solver, eq, profiles = fixture(evaluate)
    with pytest.raises(RuntimeError, match="accepted equilibrium restored") as exc_info:
        solver._backtrack_valid_update(eq, profiles, base, base, step)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert len(calls) == 2  # one failed trial plus state restoration


@pytest.mark.parametrize("nonfinite_flux", [False, True])
def test_nonfinite_trials_are_rejected_and_state_restored(nonfinite_flux):
    """Neither a non-finite field nor residual may be accepted."""
    base = np.array([1.0, 2.0])

    def evaluate(plasma, vacuum, profiles):
        profiles.field = plasma.copy()
        return np.zeros(2) if np.array_equal(plasma, base) else np.full(2, np.nan)

    solver, eq, profiles = fixture(evaluate)
    update = np.full(2, np.nan) if nonfinite_flux else np.ones(2)
    with pytest.raises(RuntimeError, match="accepted equilibrium restored"):
        solver._backtrack_valid_update(eq, profiles, base, base, update, max_attempts=2)
    np.testing.assert_array_equal(eq.plasma_psi.ravel(), base)
    np.testing.assert_array_equal(profiles.field, base)


def test_inverse_reduction_retains_xpoint_and_returns_current_scale():
    """Coil-current updates use the same reduction as the trial vacuum flux."""
    base = np.array([1.0, 2.0])

    def evaluate(plasma, vacuum, profiles):
        profiles.field = vacuum.copy()
        profiles.xpt = [] if np.max(vacuum - base) > 0.6 else [[1.0, 0.0]]
        return vacuum - base

    solver, eq, profiles = fixture(evaluate)
    point, residual, scale = solver._backtrack_valid_update(
        eq, profiles, base, base, np.ones(2), vary_tokamak=True, require_xpoint=True
    )
    assert scale == 0.75**2
    assert len(profiles.xpt) == 1
    np.testing.assert_allclose(point, base + scale)
    np.testing.assert_allclose(residual, np.full(2, scale))


@pytest.mark.parametrize("rollback", [False, True])
def test_forward_reports_returned_field_without_changing_selection(capsys, rollback):
    """Diagnostics must not change the return path of short inner solves."""
    solver = NKGSsolver.__new__(NKGSsolver)
    solver.nx, solver.ny = 1, 2
    solver.rng = np.random.default_rng(42)
    nk = SimpleNamespace(dx=np.ones(2), coeffs=[1.0])
    nk.Arnoldi_iteration = lambda **kwargs: None
    solver.nksolver = nk
    eq = SimpleNamespace(
        plasma_psi=np.array([[1.0, 3.0]]),
        solved=False,
        _vgreen=None,
        tokamak=SimpleNamespace(getPsitokamak=lambda **kwargs: np.zeros((1, 2))),
    )
    eq.set_plasma_psi = lambda field: setattr(eq, "plasma_psi", field.copy())
    profiles = SimpleNamespace(jtor=np.zeros((1, 2)))

    def evaluate(plasma, vacuum, profiles):
        profiles.field = plasma.copy()
        profiles.jtor = plasma.reshape(1, 2).copy()
        if rollback:
            points = [1.0, 2.0, 3.0, 8.0 / 3.0, 11.0 / 3.0]
            values = [1.0, 0.2, 0.3, 0.1, 0.11]
            value = next(v for p, v in zip(points, values) if np.isclose(plasma[0], p))
        else:
            value = {1.0: 1.0, 2.0: 0.2, 3.0: 0.22}[plasma[0]]
        return np.array([0.0, value])

    solver.F_function = evaluate
    solver.relative_norm_residual = lambda res, psi: np.ptp(res)
    solver.port_critical = lambda eq, profiles: setattr(
        eq, "profile_field", profiles.field.copy()
    )
    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=0.01,
        max_solving_iterations=3 if rollback else 2,
        Picard_handover=1.0,
    )
    expected = np.array([8.0 / 3.0, 14.0 / 3.0]) if rollback else np.array([3.0, 5.0])
    np.testing.assert_allclose(eq.plasma_psi.ravel(), expected)
    np.testing.assert_allclose(eq.profile_field, expected)
    np.testing.assert_allclose(profiles.jtor.ravel(), expected)
    assert solver.relative_change == (0.05 if rollback else 0.11)
    assert (
        "Tolerance 5.00e-02" if rollback else "Tolerance 1.10e-01"
    ) in capsys.readouterr().out


@pytest.mark.parametrize("bump_height", [0.02, 0.08])
def test_diverted_critical_raises_value_error_without_enclosing_contour(bump_height):
    """Missing enclosing contours in diverted_critical raise ValueError, not IndexError."""
    nx, ny = 33, 33
    r_1d = np.linspace(0.5, 1.5, nx)
    z_1d = np.linspace(-1.0, 1.0, ny)
    R, Z = np.meshgrid(r_1d, z_1d, indexing="ij")

    profile = Jtor_universal()
    profile.Ip = 1e5
    profile.nx, profile.ny = nx, ny
    profile.dR = r_1d[1] - r_1d[0]
    profile.dZ = z_1d[1] - z_1d[0]
    profile.dR_dZ = np.array([profile.dR, profile.dZ])
    profile.R0Z0 = np.array([r_1d[0], z_1d[0]])
    profile.eqRidx, profile.eqZidx = np.meshgrid(
        np.arange(nx), np.arange(ny), indexing="ij"
    )
    profile.mask_inside_limiter = (R > 0.7) & (R < 1.3) & (Z > -0.5) & (Z < 0.5)
    mask_out = (~profile.mask_inside_limiter).astype(float) * 2.0

    # Strong external coil peak outside limiter plus shallow interior bump:
    # bump_height=0.02 drops below min(psi_map) (empty contour list);
    # bump_height=0.08 yields contours around the external peak only (non-enclosing).
    psi = np.exp(-((R - 0.55) ** 2 + (Z - 0.8) ** 2) / 0.02) + bump_height * np.exp(
        -((R - 1.0) ** 2 + Z**2) / 0.02
    )
    with pytest.raises(ValueError, match="No closed flux contour"):
        profile.diverted_critical(
            R, Z, psi, mask_outside_limiter=mask_out, starting_dx=0.05
        )


@pytest.mark.parametrize("initial_solved", [False, True])
def test_failed_backtracking_preserves_eq_solved_flag(initial_solved):
    """Rollback via port_critical must not mark an unsolved equilibrium solved."""
    base = np.array([1.0, 2.0])

    def evaluate(plasma, vacuum, profiles):
        profiles.field = plasma.copy()
        if not np.array_equal(plasma, base):
            raise ValueError("No O-point")
        return np.zeros(2)

    solver, eq, profiles = fixture(evaluate)
    eq.solved = initial_solved

    def port_critical(eq_obj, prof_obj):
        eq_obj.solved = True
        eq_obj.profile_field = prof_obj.field.copy()

    solver.port_critical = port_critical
    with pytest.raises(RuntimeError, match="accepted equilibrium restored"):
        solver._backtrack_valid_update(
            eq, profiles, base, base, np.ones(2), max_attempts=2
        )
    assert eq.solved is initial_solved
    np.testing.assert_array_equal(eq.profile_field, base)


def test_restoration_failure_does_not_mask_original_error():
    """A secondary failure in finally must preserve the original error and flux."""
    base = np.array([1.0, 2.0])
    calls = 0

    def evaluate(plasma, vacuum, profiles):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyError("original bug")
        raise RuntimeError("restoration failed")

    solver, eq, profiles = fixture(evaluate)
    eq.solved = False
    with pytest.raises(KeyError, match="original bug"):
        solver._backtrack_valid_update(eq, profiles, base, base, np.ones(2))
    assert eq.solved is False
    np.testing.assert_array_equal(eq.plasma_psi.ravel(), base)


def test_rejected_trial_restores_diverted_core_mask_before_retry():
    """A rejected trial that mutates diverted_core_mask must not taint retries."""
    base = np.array([1.0, 2.0])
    accepted_mask = np.array([[True, False]])
    seen_masks = []

    def evaluate(plasma, vacuum, profiles):
        seen_masks.append(profiles.diverted_core_mask)
        if np.max(vacuum - base) > 0.8:
            profiles.diverted_core_mask = None
            profiles.xpt = []
            return vacuum - base
        profiles.diverted_core_mask = accepted_mask
        profiles.xpt = [[1.0, 0.0]]
        return vacuum - base

    solver, eq, profiles = fixture(evaluate)
    profiles.diverted_core_mask = accepted_mask
    _, _, scale = solver._backtrack_valid_update(
        eq, profiles, base, base, np.ones(2), vary_tokamak=True, require_xpoint=True
    )
    assert scale == 0.75
    assert seen_masks == [accepted_mask, accepted_mask]
