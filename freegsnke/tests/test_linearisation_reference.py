"""A loosely solved reference must not contaminate finite differences."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from freegsnke.nonlinear_solve import nl_solver


class ReferenceEquilibrium:
    """Keep a distinguishable reference flux and fixed physical current."""

    def __init__(self, flux=0.9):
        self.flux = flux
        self.current = 1.0

    def create_auxiliary_equilibrium(self):
        """Copy the state without sharing mutable reference data."""
        return deepcopy(self)


class ReferenceProfiles:
    """Keep the unresolved source separate from fixed profile parameters."""

    def __init__(self):
        self.jtor = np.array([0.9, 1.8])
        self.parameter = 3.0

    def copy(self):
        """Return an independent profile state."""
        return deepcopy(self)


def reference_solver(tolerance=1e-7, runtime_tolerance=1e-4, symmetric=False):
    """Provide a loose base and an exact, known current response."""
    solver = nl_solver.__new__(nl_solver)
    solver.eq1 = ReferenceEquilibrium()
    solver.eq2 = ReferenceEquilibrium()
    solver.profiles1 = ReferenceProfiles()
    solver.profiles2 = ReferenceProfiles()
    solver._target_relative_tolerance_linearization = tolerance
    solver._force_core_mask_linearization = False
    solver.force_up_down_symmetric = symmetric
    solver.rtol_NK = runtime_tolerance
    solver.time, solver.step_no = 0.2, 12
    solver.plasma_descriptor_function = lambda eq: np.array([eq.flux])
    solver.Iy = solver.profiles1.jtor.copy()
    solver.hatIy = solver.Iy / solver.Iy.sum()
    solver.blended_hatIy = np.array([0.5, 0.5])
    solver.limiter_handler = SimpleNamespace(
        Iy_from_jtor=lambda jtor: jtor.copy(),
        normalize_sum=lambda Iy: Iy / Iy.sum(),
    )
    solver.make_blended_hatIy = lambda hat: setattr(solver, "blended_hatIy", hat.copy())
    solver.handleMyy = SimpleNamespace(force_build_Myy=Mock(), dot=lambda hat: 10 * hat)
    solver.linearised_sol = SimpleNamespace(set_linearization_point=Mock())
    # This small residual belongs to an earlier solve, not the current base.
    solver.NK = SimpleNamespace(rng=np.random.default_rng(17), relative_change=1e-12)

    def forward(eq, profiles, **kwargs):
        solver.NK.rng.random()
        eq.flux = 1.0
        profiles.jtor = np.array([1.0, 2.0])
        solver.NK.relative_change = kwargs["target_relative_tolerance"] / 2

    solver.NK.forward_solve = Mock(side_effect=forward)

    def build(eq, profiles, **kwargs):
        # Exact source mapping is J(I) = [2 I - 1, 3 I - 1], at I=1.
        h = 1e-3
        perturbed = np.array([2 * (1 + h) - 1, 3 * (1 + h) - 1])
        solver.dIydI_ICs = ((perturbed - solver.Iy) / h)[:, None]
        solver.dIydtheta_ICs = np.zeros((2, 1))
        np.testing.assert_array_equal(solver.profiles2.jtor, profiles.jtor)
        assert solver.eq2.flux == eq.flux

    solver.build_linearization = Mock(side_effect=build)
    return solver


@pytest.mark.parametrize("tolerance", [1e-7, 1e-8, 3e-6])
@pytest.mark.parametrize("runtime_tolerance", [1e-4, 1e-12])
@pytest.mark.parametrize("symmetric", [False, True])
def test_relinearisation_uses_user_tolerance_and_refreshed_reference(
    tolerance, runtime_tolerance, symmetric
):
    solver = reference_solver(tolerance, runtime_tolerance, symmetric)
    rng_state = deepcopy(solver.NK.rng.bit_generator.state)

    solver.relinearise()

    assert solver.NK.forward_solve.call_count == 1
    assert solver.NK.forward_solve.call_args.kwargs == {
        "target_relative_tolerance": tolerance,
        "suppress": True,
        "force_up_down_symmetric": symmetric,
    }
    assert (
        solver.build_linearization.call_args.kwargs[
            "target_relative_tolerance_linearization"
        ]
        == tolerance
    )
    np.testing.assert_allclose(solver.dIydI_ICs[:, 0], [2.0, 3.0], atol=1e-12)
    np.testing.assert_array_equal(solver.Iy, [1.0, 2.0])
    np.testing.assert_allclose(solver.blended_hatIy, solver.hatIy)
    np.testing.assert_allclose(solver.Myy_hatIy0, 10 * solver.hatIy)
    assert solver.eq1.current == 1.0
    assert solver.profiles1.parameter == 3.0
    assert solver.eq1.flux == 1.0
    assert (solver.time, solver.step_no, solver.rtol_NK) == (
        0.2,
        12,
        runtime_tolerance,
    )
    assert solver.NK.rng.bit_generator.state == rng_state


@pytest.mark.parametrize("residual", [2e-7, np.nan, np.inf])
def test_failed_reference_is_rejected_before_building_or_installing(residual):
    solver = reference_solver()
    eq, profiles = solver.eq1, solver.profiles1
    rng_state = deepcopy(solver.NK.rng.bit_generator.state)

    def fail(trial, trial_profiles, **kwargs):
        solver.NK.rng.random()
        trial.flux = -99.0
        trial_profiles.jtor[:] = -99.0
        solver.NK.relative_change = residual

    solver.NK.forward_solve.side_effect = fail

    with pytest.raises(
        RuntimeError, match="Reference GS solve.*linearization rejected"
    ):
        solver.relinearise()

    solver.build_linearization.assert_not_called()
    solver.linearised_sol.set_linearization_point.assert_not_called()
    assert solver.eq1 is eq and solver.profiles1 is profiles
    assert solver.eq1.flux == 0.9
    np.testing.assert_array_equal(solver.profiles1.jtor, [0.9, 1.8])
    assert solver.NK.rng.bit_generator.state == rng_state
