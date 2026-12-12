"""Symmetric GS solves must constrain the inner search, not just its update."""

from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke.GSstaticsolver import NKGSsolver
from freegsnke.nk_solver_H import nksolver


def toy_solver(odd_residual=0.0):
    """Use a small linear residual with a known even root and optional odd bias."""
    shape = (3, 5)
    target = np.arange(15.0).reshape(shape)
    target = 1.0 + 0.5 * (target + target[:, ::-1])
    odd = np.tile(np.linspace(-1.0, 1.0, shape[1]), (shape[0], 1))
    eq = SimpleNamespace(
        plasma_psi=target + 0.05 * target,
        solved=True,
        target=target,
        _vgreen=None,
        tokamak=SimpleNamespace(
            getPsitokamak=lambda **kwargs: np.zeros(shape), current_vec=np.zeros(1)
        ),
    )
    eq.set_plasma_psi = lambda values: setattr(eq, "plasma_psi", values.copy())
    solver = NKGSsolver.__new__(NKGSsolver)
    solver.nx, solver.ny = shape
    solver.rng = np.random.default_rng(42)
    solver.nksolver = nksolver(target.size)
    solver.port_critical = lambda eq, profiles: None
    evaluations = []

    def residual(plasma_psi, tokamak_psi, profiles):
        evaluations.append(plasma_psi.copy())
        return plasma_psi - target.ravel() + odd_residual * odd.ravel()

    solver.F_function = residual
    return solver, eq, SimpleNamespace(), odd.ravel(), evaluations


@pytest.mark.parametrize("symmetric", [False, True])
def test_krylov_trials_and_random_restarts_respect_requested_symmetry(symmetric):
    """Exercise real Arnoldi searches, including random collinear restarts."""
    solver, eq, profiles, odd, evaluations = toy_solver()
    original = solver.nksolver.Arnoldi_iteration
    raw_residual = solver.F_function
    searches = []

    def spy(**kwargs):
        direction = kwargs["dx"].reshape(eq.plasma_psi.shape)
        searches.append(direction.copy())
        before = len(evaluations)
        # An asymmetric inner probe must reach the residual as an even field.
        value = kwargs["F_function"](kwargs["x0"] + odd, *kwargs["args"]).reshape(
            eq.plasma_psi.shape
        )
        probed = evaluations[before].reshape(eq.plasma_psi.shape)
        if symmetric:
            np.testing.assert_array_equal(direction, direction[:, ::-1])
            np.testing.assert_array_equal(probed, probed[:, ::-1])
            np.testing.assert_array_equal(value, value[:, ::-1])
        else:
            assert kwargs["F_function"] is raw_residual
            assert not np.array_equal(probed, probed[:, ::-1])
        original(**kwargs)
        if symmetric:
            q = solver.nksolver.Q.reshape(*eq.plasma_psi.shape, -1)
            np.testing.assert_array_equal(q, q[:, ::-1])

    solver.nksolver.Arnoldi_iteration = spy
    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-12,
        max_solving_iterations=4,
        max_n_directions=0,
        clip=0.1,
        force_up_down_symmetric=symmetric,
        suppress=True,
    )
    assert len(searches) == 4
    # Collinear progress forces a new random direction after the first search.
    if symmetric:
        np.testing.assert_array_equal(eq.plasma_psi, eq.plasma_psi[:, ::-1])
    else:
        assert any(not np.array_equal(v, v[:, ::-1]) for v in searches[1:])


@pytest.mark.parametrize("symmetric", [False, True])
def test_standalone_forward_uses_the_requested_residual_consistently(symmetric):
    """Forced symmetry uses P F(P psi) for both updates and convergence."""
    solver, eq, profiles, _, _ = toy_solver(odd_residual=0.01)
    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-7,
        max_solving_iterations=1,
        max_n_directions=0,
        force_up_down_symmetric=symmetric,
        suppress=True,
    )
    native = solver.F_function(eq.plasma_psi.ravel(), None, profiles)
    expected = (
        solver._symmetric_residual(eq.plasma_psi.ravel(), None, profiles)
        if symmetric
        else native
    )
    actual = solver.relative_del_residual(expected, eq.plasma_psi)[0]
    assert solver.relative_change == actual
    assert solver.relative_change < 1e-7
    if symmetric:
        np.testing.assert_array_equal(eq.plasma_psi, eq.plasma_psi[:, ::-1])
        assert solver.relative_del_residual(native, eq.plasma_psi)[0] > 1e-7
    else:
        assert not np.array_equal(eq.plasma_psi, eq.plasma_psi[:, ::-1])


@pytest.mark.parametrize("symmetric", [False, True])
def test_inverse_initial_check_uses_the_requested_residual(symmetric):
    """The inverse loop must use the same projected residual as forward solves."""
    solver, eq, profiles, _, _ = toy_solver(odd_residual=0.01)
    eq.plasma_psi = eq.target.copy()
    profiles.diverted_core_mask = None
    constrain = SimpleNamespace(prepare_for_solve=lambda eq: None)
    measured = []
    metric = solver.relative_del_residual

    def record(res, psi):
        measured.append(res.copy())
        return metric(res, psi)

    solver.relative_del_residual = record
    solver.inverse_solve(
        eq,
        profiles,
        constrain,
        target_relative_tolerance=1e-7,
        max_solving_iterations=0,
        force_up_down_symmetric=symmetric,
        suppress=True,
    )
    assert len(measured) == 1
    if symmetric:
        np.testing.assert_array_equal(measured[0], 0.0)
    else:
        assert np.linalg.norm(measured[0]) > 0.0
