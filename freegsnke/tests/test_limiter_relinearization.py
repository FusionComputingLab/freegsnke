"""Rebuild on diverted/limited transitions, independent of X-point ordering."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke.nonlinear_solve import nl_solver


class _State(SimpleNamespace):
    def copy(self):
        return deepcopy(self)

    def create_auxiliary_equilibrium(self):
        return self.copy()


@pytest.fixture()
def solver():
    """Use the real step/rebuild methods with cheap circuit and GS stand-ins."""
    obj = object.__new__(nl_solver)
    obj.eq1, obj.eq2 = _State(), _State()
    obj.profiles1 = _State(
        flag_limiter=False,
        jtor=np.array([1.0, 2.0]),
        xpt=np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0]]),
    )
    obj.profiles2 = obj.profiles1.copy()
    obj.jtor0 = obj.profiles1.jtor.copy()
    obj._linearization_limited = False
    obj._target_relative_tolerance_linearization = 1e-7
    obj._force_core_mask_linearization = False
    obj.starting_dI = np.ones(2)
    obj.current_at_last_linearization = np.ones(2)
    obj.final_dtheta_record = np.zeros(1)
    obj.plasma_descriptor_function = lambda _: np.zeros(1)
    obj.hatIy = obj.blended_hatIy = np.array([1 / 3, 2 / 3])
    obj.handleMyy = SimpleNamespace(
        cache_myy=True,
        force_build_Myy=lambda _: None,
        dot=lambda x: x.copy(),
        check_Myy=lambda _: False,
    )
    obj.installed = []
    obj.linearised_sol = SimpleNamespace(
        set_linearization_point=lambda **kwargs: obj.installed.append(kwargs)
    )
    obj.build_domains = []
    obj.events = []

    def build(eq, profiles, **kwargs):
        obj.events.append("rebuild")
        obj.build_domains.append(bool(profiles.flag_limiter))
        obj.dIydI_ICs = np.eye(2)
        obj.dIydtheta_ICs = np.zeros((2, 1))

    obj.build_linearization = build
    obj.profiles_type = "test"
    obj.profiles_parameters_vec = np.ones(1)
    obj.get_profiles_values = lambda _: None
    obj.check_and_change_profiles = lambda **kwargs: None
    obj.check_and_change_active_coil_resistances = lambda **kwargs: None
    obj.check_and_change_plasma_resistivity = lambda _: None
    obj.set_linear_solution = lambda **kwargs: obj.events.append("linear step")
    obj.step_complete_assign = lambda *args, **kwargs: None
    obj.dt_step = 1e-4
    obj.currents_vec = np.ones(2)
    obj.plasma_descriptors_vec = obj.initial_plasma_descriptors = np.zeros(1)
    obj.new_plasma_descriptors = lambda **kwargs: np.zeros(1)
    return obj


def advance(obj, threshold=0.05, no_GS=False):
    obj.nlstepper(
        np.zeros(1), linear_only=True, no_GS=no_GS, relinearise_threshold=threshold
    )


@pytest.mark.parametrize(
    "initial", [False, True], ids=["diverted_to_limited", "limited_to_diverted"]
)
def test_transition_rebuilds_once_even_without_current_density_change(solver, initial):
    solver._linearization_limited = initial
    solver.profiles1.flag_limiter = not initial

    advance(solver)
    advance(solver)

    assert solver.relinearise_criteria == 0
    assert solver.build_domains == [not initial]
    assert len(solver.installed) == 1
    assert solver._linearization_limited == (not initial)
    assert solver.events == ["rebuild", "linear step", "linear step"]


def test_return_transition_rebuilds_again(solver):
    for limited in [True, True, False, False]:
        solver.profiles1.flag_limiter = limited
        advance(solver)
    assert solver.build_domains == [True, False]
    assert solver._linearization_limited is False


@pytest.mark.parametrize("limited", [False, True])
def test_same_domain_ignores_xpoint_and_contact_changes(solver, limited):
    solver._linearization_limited = solver.profiles1.flag_limiter = limited
    solver.profiles1.xpt = solver.profiles1.xpt[::-1]
    solver.profiles1.psi_bndry = 0.123
    advance(solver)
    assert solver.build_domains == []


@pytest.mark.parametrize("threshold,no_GS", [(None, False), (0.05, True)])
def test_disabled_or_no_gs_relinearization_ignores_domain_flag(
    solver, threshold, no_GS
):
    solver.profiles1.flag_limiter = True
    advance(solver, threshold, no_GS)
    assert solver.build_domains == []


def test_current_density_trigger_is_preserved(solver):
    solver.profiles1.jtor = 1.1 * solver.jtor0
    advance(solver)
    advance(solver)
    assert solver.build_domains == [False]


def test_failed_rebuild_does_not_consume_transition(solver):
    solver.profiles1.flag_limiter = True
    build = solver.build_linearization

    def fail(*args, **kwargs):
        raise RuntimeError("failed rebuild")

    solver.build_linearization = fail
    with pytest.raises(RuntimeError, match="failed rebuild"):
        advance(solver)
    assert solver._linearization_limited is False
    solver.build_linearization = build
    advance(solver)
    assert solver.build_domains == [True]
