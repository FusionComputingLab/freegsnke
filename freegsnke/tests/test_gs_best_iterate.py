"""Return the best visited state when the GS iteration budget is exhausted."""

from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke.GSstaticsolver import NKGSsolver


@pytest.mark.parametrize("first_residual", [0.05, 0.2], ids=["accepted", "reduced"])
def test_forward_solve_returns_best_iterate_after_later_deterioration(first_residual):
    # The first update improves the residual either directly or after the
    # existing step reduction. The second is accepted (less than 20% worse),
    # but is worse than the first. The solver must return the first state.
    best_position = 1.01 if first_residual == 0.05 else 1 + 0.01 * (0.1 / (0.2 / 1.01))
    best_residual = 0.05 if first_residual == 0.05 else 0.04
    samples = {
        1.0: 0.1,
        1.01: first_residual,
        best_position: best_residual,
        best_position + 0.01: 1.1 * best_residual,
    }
    positions = sorted(samples)
    residuals = [samples[x] for x in positions]
    solver = object.__new__(NKGSsolver)
    solver.nx, solver.ny = 1, 2
    solver.R = solver.Z = np.zeros((1, 2))
    solver.rng = np.random.default_rng(42)
    solver.nksolver = SimpleNamespace(
        dx=np.array([0.0, 0.01]),
        coeffs=np.ones(1),
        Arnoldi_iteration=lambda **kwargs: None,
    )
    eq = SimpleNamespace(
        plasma_psi=np.array([[0.0, 1.0]]),
        solved=True,
        _vgreen=None,
        tokamak=SimpleNamespace(getPsitokamak=lambda **kwargs: np.zeros((1, 2))),
    )
    eq.set_plasma_psi = lambda psi: setattr(eq, "plasma_psi", psi.copy())
    profiles = SimpleNamespace(jtor=np.zeros((1, 2)))
    profiles.Jtor = lambda r, z, psi: setattr(profiles, "jtor", psi.copy())

    def residual(psi, vacuum, profile):
        profile.Jtor(solver.R, solver.Z, psi.reshape(1, 2))
        return np.array([0.0, np.interp(psi[1], positions, residuals)])

    solver.F_function = residual
    solver.port_critical = lambda **kwargs: None

    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-8,
        max_solving_iterations=2,
        suppress=True,
    )

    np.testing.assert_allclose(
        eq.plasma_psi, [[0.0, best_position]], atol=1e-14, rtol=0
    )
    np.testing.assert_array_equal(profiles.jtor, eq.plasma_psi)
    np.testing.assert_array_equal(solver.best_psi, eq.plasma_psi.ravel())
    assert solver.relative_change == pytest.approx(best_residual / best_position)
