from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke.nonlinear_solve import nl_solver


class _TokamakWithSeparateCurrentState:
    """Minimal stand-in for Machine's cache and per-coil current storage."""

    def __init__(self, size):
        self.current_vec = np.zeros(size)
        self.coil_currents = np.zeros(size)

    def set_all_coil_currents(self, currents):
        self.current_vec = np.asarray(currents, dtype=float).copy()
        self.coil_currents = np.asarray(currents, dtype=float).copy()


def test_assign_currents_synchronises_tokamak_current_state():
    solver = object.__new__(nl_solver)
    solver.plasma_norm_factor = 1.0e5
    solver.evol_metal_curr = SimpleNamespace(
        IdtoIvessel=lambda Id: 2.0 * np.asarray(Id, dtype=float)
    )

    tokamak = _TokamakWithSeparateCurrentState(size=3)
    eq = SimpleNamespace(tokamak=tokamak, _current=0.0)
    profiles = SimpleNamespace(Ip=0.0)
    currents = np.array([1.0, -2.0, 3.0, 4.0])

    solver.assign_currents(currents, eq, profiles)

    expected_metal_currents = np.array([2.0, -4.0, 6.0])
    np.testing.assert_array_equal(tokamak.current_vec, expected_metal_currents)
    np.testing.assert_array_equal(tokamak.coil_currents, expected_metal_currents)
    assert eq._current == 4.0e5
    assert profiles.Ip == 4.0e5


@pytest.mark.parametrize(
    "delta", [np.zeros((1, 2)), np.full((1, 2), 0.125), np.array([[0.0, 1e-4]])]
)
@pytest.mark.parametrize("from_linear", [False, True])
def test_step_completion_keeps_positive_gs_tolerance(delta, from_linear):
    solver = object.__new__(nl_solver)
    solver.time, solver.dt_step, solver.step_no = 0.0, 1e-4, 0
    solver.currents_vec = np.array([1.0, 2.0])
    solver.Iy = np.array([3.0, 4.0])
    solver.eq1 = SimpleNamespace(plasma_psi=np.array([[1.0, 2.0]]))
    solver.eq2 = SimpleNamespace(plasma_psi=solver.eq1.plasma_psi + delta)
    solver.rtol_NK = 1e-9
    assignments = []
    solver.assign_trial_solution_state = lambda **kwargs: assignments.append(kwargs)

    solver.step_complete_assign(working_relative_tol_GS=0.001, from_linear=from_linear)

    expected = 1e-9 if np.ptp(delta) == 0 else 0.001 * np.ptp(delta)
    assert solver.rtol_NK == pytest.approx(expected, rel=1e-9, abs=0)
    assert solver.rtol_NK > 0
    assert solver.time == solver.dt_step
    assert solver.step_no == 1
    np.testing.assert_array_equal(solver.currents_vec_m1, solver.currents_vec)
    np.testing.assert_array_equal(solver.Iy_m1, solver.Iy)
    assert assignments == [{"from_linear": from_linear}]
