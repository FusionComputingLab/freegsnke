"""Convergence failures must not become accepted finite-difference columns."""

import concurrent.futures.process
import multiprocessing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from freegsnke import nonlinear_solve
from freegsnke.nonlinear_solve import nl_solver


def column_solver():
    """Provide distinct provisional and converged states for response checks."""
    solver = nl_solver.__new__(nl_solver)
    solver.force_up_down_symmetric = False
    solver.NK = SimpleNamespace(
        rng=np.random.default_rng(0),
        relative_change=1.0,
        initial_rel_residual=2.0,
        forward_solve=Mock(),
    )
    solver.eq2 = SimpleNamespace(r=0.0, z=0.0, field=np.array([-1.0, -2.0]))
    solver.eq2.psi = lambda: solver.eq2.field
    solver.eq2.Rcurrent = lambda: solver.eq2.r
    solver.eq2.Zcurrent = lambda: solver.eq2.z
    solver.profiles2 = SimpleNamespace(jtor=np.array([90.0, 90.0]))
    solver.approved_target_dIy = np.array([0.001])
    solver.starting_dI = np.array([1.0])
    solver.initial_starting_dI = np.array([1.0])
    solver.final_dI_record = np.array([1.0])
    solver.current_at_last_linearization = np.array([0.0])
    solver.currents_vec = np.array([1.0])
    solver.Iy = np.array([1.0, 2.0])
    solver.nIy = np.linalg.norm(solver.Iy)
    solver.R0, solver.Z0 = 1.0, 0.1
    solver.initial_plasma_descriptors = np.array([1.0, 0.1])
    solver._column_plasma_descriptor_function = lambda eq: np.array([eq.r, eq.z])
    solver.limiter_handler = SimpleNamespace(Iy_from_jtor=lambda j: np.asarray(j))
    solver.prepare_build_dIydI_j = lambda *args, **kwargs: (np.full(2, -99.0), 0.001)
    return solver


def converge(solver, eq, profiles, **kwargs):
    """Improve all observables, so stale responses are detectable."""
    solver.NK.relative_change = 1e-5
    profiles.jtor = np.array([3.0, 4.0])
    eq.r, eq.z = 1.2, 0.3
    eq.field = np.array([7.0, 8.0])


def test_converged_solve_needs_no_continuation():
    solver = column_solver()
    solver.NK.relative_change = 1e-4

    solver._accept_linearization_GS(1e-4, "current column 0")

    solver.NK.forward_solve.assert_not_called()


@pytest.mark.parametrize("residual", [0.1, np.nan, np.inf])
def test_unconverged_solve_retries_once_then_rejects(residual):
    solver = column_solver()
    solver.NK.relative_change = residual

    with pytest.raises(RuntimeError, match="current column 0.*linearization rejected"):
        solver._accept_linearization_GS(1e-4, "current column 0")

    solver.NK.forward_solve.assert_called_once()


def test_current_responses_use_the_converged_equilibrium():
    solver = column_solver()
    solver.force_up_down_symmetric = True
    solver._is_odd_passive_mode_column = lambda _: False
    solver.NK.forward_solve.side_effect = lambda eq, p, **kw: converge(
        solver, eq, p, **kw
    )

    result = solver._build_dIydI_column(0, 1e-4, False, False)

    solver.NK.forward_solve.assert_called_once_with(
        solver.eq2,
        solver.profiles2,
        target_relative_tolerance=1e-4,
        suppress=True,
        force_up_down_symmetric=True,
    )
    np.testing.assert_array_equal(result[1], [2.0, 2.0])
    np.testing.assert_array_equal(result[2], [7.0, 8.0])
    np.testing.assert_allclose(result[3], [0.2, 0.2])
    np.testing.assert_allclose(result[4], [0.2, 0.2])
    assert result[10] == 1e-5


def test_discarded_current_calibration_probe_does_not_abort():
    solver = column_solver()
    solver.final_dI_record[0] = 1e-4

    def final_solve(*args):
        converge(solver, solver.eq2, solver.profiles2)
        return np.zeros(2), 0.001

    solver.build_dIydI_j = final_solve
    result = solver._build_dIydI_column(0, 1e-4, False, False)

    solver.NK.forward_solve.assert_not_called()
    np.testing.assert_array_equal(result[1], [2e4, 2e4])


def test_continuation_cannot_bypass_requested_core_mask_matching():
    solver = column_solver()
    solver._core_mask_matches = Mock(side_effect=[True, False])
    solver.NK.forward_solve.side_effect = lambda eq, p, **kw: converge(
        solver, eq, p, **kw
    )

    with pytest.raises(
        RuntimeError, match="changed the core mask.*linearization rejected"
    ):
        solver._build_dIydI_column(0, 1e-4, True, False)


@pytest.mark.parametrize("workers", [1, 2])
def test_column_failure_propagates_and_dispatch_state_is_cleaned(workers, monkeypatch):
    if workers > 1 and "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("Parallel linearization requires fork")
    monkeypatch.setattr(
        concurrent.futures.process, "_check_system_limits", lambda: None
    )
    solver = column_solver()
    solver.n_linearization_workers = workers
    solver.arange_currents = np.array([0, 0])

    with pytest.raises(RuntimeError, match="current column 0.*linearization rejected"):
        solver._build_dIydI_columns(
            1e-4, False, np.array([False]), lambda _: np.zeros(2)
        )

    assert nonlinear_solve._parallel_linearization_solver is None
    assert not hasattr(solver, "_linearization_rng_state")
    assert not hasattr(solver, "_column_plasma_descriptor_function")


def test_profile_calibration_can_be_discarded_but_final_response_is_checked():
    solver = column_solver()
    solver._reset_linearization_solve_state = lambda: None
    solver.check_and_change_profiles = lambda _: None
    solver.assign_currents_solve_GS = lambda *args: None
    solver.profiles_param = "betap"
    solver._column_profiles = SimpleNamespace(alpha_m=1.0, alpha_n=1.0, betap=0.5)

    probe = solver._build_dIydtheta_column(0, 0.1, 1e-4, check_convergence=False)
    assert probe[5] == 1.0
    solver.NK.forward_solve.assert_not_called()

    solver.NK.forward_solve.side_effect = lambda eq, p, **kw: converge(
        solver, eq, p, **kw
    )
    final = solver._build_dIydtheta_column(0, 0.1, 1e-4)
    np.testing.assert_allclose(final[1], [20.0, 20.0])
    np.testing.assert_allclose(final[3], [2.0, 2.0])
    assert final[5] == 1e-5


@pytest.mark.parametrize("probe_residual", [1e-8, 1.0, np.nan])
@pytest.mark.parametrize("rescale", [False, True])
def test_profile_probe_is_only_reused_if_converged(probe_residual, rescale):
    solver = column_solver()
    solver.build_current_vec = lambda *args: None
    solver.n_metal_modes = 0
    solver.n_profiles_parameters = 1
    solver.profiles_param = None
    solver.n_profiles_parameters_alpha = 1
    solver.n_profiles_parameters_beta = 0
    solver.plasma_domain_size = 2
    solver.dIydtheta_ICs = None
    solver.starting_dtheta = np.array([0.1])
    solver.final_dtheta_record = np.zeros(1)
    solver.approved_target_dtheta = np.array([0.01])
    solver._build_dIydtheta_columns = Mock(
        side_effect=[
            [
                (
                    0,
                    np.ones(2),
                    0.0001 if rescale else 0.01,
                    np.zeros(2),
                    1.0,
                    probe_residual,
                )
            ],
            [(0, np.full(2, 2.0), 0.01, np.zeros(2), 1.0, 1e-8)],
        ]
    )
    profiles = SimpleNamespace(
        jtor=np.ones(2), alpha=np.array([1.0]), beta=np.array([]), copy=lambda: object()
    )

    solver.build_linearization(
        solver.eq2,
        profiles,
        np.ones((2, 1)),
        None,
        1e-4,
        False,
        False,
        lambda _: np.zeros(2),
    )

    repeat = rescale or not np.isfinite(probe_residual) or probe_residual > 1e-4
    assert solver._build_dIydtheta_columns.call_count == (2 if repeat else 1)
    np.testing.assert_array_equal(solver.dIydtheta_ICs[:, 0], 2.0 if repeat else 1.0)
    calls = solver._build_dIydtheta_columns.call_args_list
    assert calls[0].kwargs == {"check_convergence": False}
    if repeat:
        np.testing.assert_array_equal(calls[1].args[2], [10.0] if rescale else [0.1])
        assert calls[1].kwargs == {"columns": None if rescale else [0]}


@pytest.mark.parametrize("scaled_dI", [0.0, np.inf, np.nan])
def test_degenerate_current_scaled_step_does_not_bypass_convergence(scaled_dI):
    solver = column_solver()
    solver.final_dI_record[0] = scaled_dI
    solver.build_dIydI_j = Mock()

    with pytest.raises(RuntimeError, match="current column 0.*linearization rejected"):
        solver._build_dIydI_column(0, 1e-4, False, False)

    solver.build_dIydI_j.assert_not_called()
    assert solver.final_dI_record[0] == solver.starting_dI[0]


@pytest.mark.parametrize("bad_ndIy", [0.0, np.inf, np.nan])
@pytest.mark.parametrize("other_rescales", [False, True])
def test_degenerate_profile_probe_ndIy_falls_back_to_starting_dtheta(
    bad_ndIy, other_rescales
):
    solver = column_solver()
    solver.build_current_vec = lambda *args: None
    solver.n_metal_modes = 0
    solver.n_profiles_parameters = 2
    solver.profiles_param = None
    solver.n_profiles_parameters_alpha = 2
    solver.n_profiles_parameters_beta = 0
    solver.plasma_domain_size = 2
    solver.dIydtheta_ICs = None
    solver.starting_dtheta = np.array([0.1, 0.2])
    solver.final_dtheta_record = np.zeros(2)
    solver.approved_target_dtheta = np.array([0.01, 0.01])
    second_pass = (
        [
            (0, np.full(2, 2.0), 0.01, np.zeros(2), 1.0, 1e-8),
            (1, np.full(2, 3.0), 0.01, np.zeros(2), 1.0, 1e-8),
        ]
        if other_rescales
        else [(1, np.full(2, 3.0), 0.01, np.zeros(2), 1.0, 1e-8)]
    )
    solver._build_dIydtheta_columns = Mock(
        side_effect=[
            [
                (
                    0,
                    np.ones(2),
                    0.0001 if other_rescales else 0.01,
                    np.zeros(2),
                    1.0,
                    1e-8,
                ),
                (1, np.full(2, np.nan), bad_ndIy, np.zeros(2), 1.0, np.nan),
            ],
            second_pass,
        ]
    )
    profiles = SimpleNamespace(
        jtor=np.ones(2),
        alpha=np.array([1.0, 2.0]),
        beta=np.array([]),
        copy=lambda: object(),
    )

    solver.build_linearization(
        solver.eq2,
        profiles,
        np.ones((2, 1)),
        None,
        1e-4,
        False,
        False,
        lambda _: np.zeros(2),
    )

    calls = solver._build_dIydtheta_columns.call_args_list
    assert len(calls) == 2
    expected_steps = [10.0, 0.2] if other_rescales else [0.1, 0.2]
    np.testing.assert_allclose(calls[1].args[2], expected_steps)
    np.testing.assert_array_equal(solver.dIydtheta_ICs[:, 1], 3.0)


def test_rejected_profile_linearization_does_not_install_unconverged_probes():
    solver = column_solver()
    solver.build_current_vec = lambda *args: None
    solver.n_metal_modes = 0
    solver.n_profiles_parameters = 1
    solver.profiles_param = None
    solver.n_profiles_parameters_alpha = 1
    solver.n_profiles_parameters_beta = 0
    solver.plasma_domain_size = 2
    previous_dIydtheta = np.full((2, 1), -5.0)
    previous_dvdtheta = np.full((2, 1), -6.0)
    solver.dIydtheta = previous_dIydtheta.copy()
    solver.dvdtheta = previous_dvdtheta.copy()
    solver.dIydtheta_ICs = None
    solver.starting_dtheta = np.array([0.1])
    solver.final_dtheta_record = np.zeros(1)
    solver.approved_target_dtheta = np.array([0.01])
    solver._build_dIydtheta_columns = Mock(
        side_effect=[
            [(0, np.full(2, 99.0), 0.01, np.full(2, 88.0), 1.0, 1.0)],
            RuntimeError("profile column 0 rejected"),
        ]
    )
    profiles = SimpleNamespace(
        jtor=np.ones(2), alpha=np.array([1.0]), beta=np.array([]), copy=lambda: object()
    )

    with pytest.raises(RuntimeError, match="profile column 0 rejected"):
        solver.build_linearization(
            solver.eq2,
            profiles,
            np.ones((2, 1)),
            None,
            1e-4,
            False,
            False,
            lambda _: np.zeros(2),
        )

    np.testing.assert_array_equal(solver.dIydtheta, previous_dIydtheta)
    np.testing.assert_array_equal(solver.dvdtheta, previous_dvdtheta)
    assert solver.dIydtheta_ICs is None


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_failed_relinearise_restores_cached_linearization_and_state(error):
    solver = column_solver()
    saved_eq1, saved_eq2 = object(), object()
    saved_profiles1, saved_profiles2 = object(), object()
    solver.eq1 = SimpleNamespace(create_auxiliary_equilibrium=lambda: saved_eq1)
    solver.eq2 = SimpleNamespace(create_auxiliary_equilibrium=lambda: saved_eq2)
    solver.profiles1 = SimpleNamespace(copy=lambda: saved_profiles1)
    solver.profiles2 = SimpleNamespace(copy=lambda: saved_profiles2)
    cached_dIydI = np.array([[1.0]])
    cached_dRZdI = np.array([[2.0]])
    cached_dIydtheta = np.array([[3.0]])
    solver.dIydI_ICs = cached_dIydI
    solver.dRZdI_ICs = cached_dRZdI
    solver.dIydtheta_ICs = cached_dIydtheta
    solver.dIydI = cached_dIydI.copy()
    solver.dRZdI = cached_dRZdI.copy()
    solver.dIydtheta = cached_dIydtheta.copy()
    solver.dvdId = np.array([[4.0]])
    solver.dvdtheta = np.array([[5.0]])
    solver.initial_plasma_descriptors = np.array([6.0])
    solver.initial_currents_plasma_descriptor = np.array([0.5])
    solver.initial_profiles_plasma_descriptor = np.array([0.25])
    solver.final_dtheta_record = np.array([0.1])
    original_steps = solver.starting_dI.copy()
    original_currents = solver.current_at_last_linearization.copy()
    expected_descriptors = solver.new_plasma_descriptors(
        np.array([1.0]), np.array([1.0])
    )
    solver._target_relative_tolerance_linearization = 1e-4
    solver._force_core_mask_linearization = False
    solver.plasma_descriptor_function = lambda _: np.zeros(2)

    def failing_build(*args, **kwargs):
        solver.eq1 = object()
        solver.eq2 = object()
        solver.profiles1 = object()
        solver.profiles2 = object()
        solver.dIydI_ICs = np.array([[99.0]])
        solver.dIydI = np.array([[99.0]])
        solver.dRZdI = np.array([[99.0]])
        solver.dIydtheta = np.array([[99.0]])
        solver.dvdId = np.array([[99.0]])
        solver.dvdtheta = np.array([[99.0]])
        solver.initial_plasma_descriptors = np.array([99.0])
        solver.initial_currents_plasma_descriptor = np.array([99.0])
        solver.initial_profiles_plasma_descriptor = np.array([99.0])
        solver.starting_dI[:] = 99.0
        solver.current_at_last_linearization[:] = 99.0
        solver.final_dtheta_record[:] = 99.0
        raise error("linearization rejected")

    solver.build_linearization = failing_build

    with pytest.raises(error, match="linearization rejected"):
        solver.relinearise()

    assert solver.eq1 is saved_eq1
    assert solver.eq2 is saved_eq2
    assert solver.profiles1 is saved_profiles1
    assert solver.profiles2 is saved_profiles2
    assert solver.dIydI_ICs is cached_dIydI
    assert solver.dRZdI_ICs is cached_dRZdI
    assert solver.dIydtheta_ICs is cached_dIydtheta
    np.testing.assert_array_equal(solver.dIydI, cached_dIydI)
    np.testing.assert_array_equal(solver.dRZdI, cached_dRZdI)
    np.testing.assert_array_equal(solver.dIydtheta, cached_dIydtheta)
    np.testing.assert_array_equal(solver.starting_dI, original_steps)
    np.testing.assert_array_equal(
        solver.current_at_last_linearization, original_currents
    )
    np.testing.assert_array_equal(solver.final_dtheta_record, [0.1])
    np.testing.assert_array_equal(
        solver.new_plasma_descriptors(np.array([1.0]), np.array([1.0])),
        expected_descriptors,
    )


def test_unrescaled_profile_retry_only_resolves_unconverged_columns():
    solver = column_solver()
    solver.n_linearization_workers = 1
    solver.n_profiles_parameters = 3
    solver.profiles_param = "betap"
    solver.check_and_change_profiles = lambda _: None
    built = []
    solver._build_dIydtheta_column = lambda j, delta, rtol, check=True: (
        built.append((j, delta, check)) or (j,)
    )
    profiles = SimpleNamespace(
        alpha_m=1.0,
        alpha_n=2.0,
        betap=0.5,
        copy=lambda: SimpleNamespace(alpha_m=1.0, alpha_n=2.0, betap=0.5),
    )

    subset = solver._build_dIydtheta_columns(
        profiles,
        1e-4,
        np.array([0.1, 0.2, 0.3]),
        lambda _: np.zeros(2),
        columns=[1],
    )
    assert subset == [(1,)]
    assert built == [(1, 0.2, True)]

    solver2 = column_solver()
    solver2.build_current_vec = lambda *args: None
    solver2.n_metal_modes = 0
    solver2.n_profiles_parameters = 2
    solver2.profiles_param = None
    solver2.n_profiles_parameters_alpha = 2
    solver2.n_profiles_parameters_beta = 0
    solver2.plasma_domain_size = 2
    solver2.dIydtheta_ICs = None
    solver2.starting_dtheta = np.array([0.1, 0.2])
    solver2.final_dtheta_record = np.zeros(2)
    solver2.approved_target_dtheta = np.array([0.01, 0.01])
    solver2._build_dIydtheta_columns = Mock(
        side_effect=[
            [
                (0, np.full(2, 1.0), 0.01, np.full(2, 10.0), 1.0, 1e-8),
                (1, np.full(2, 99.0), 0.01, np.full(2, 88.0), 1.0, 1.0),
            ],
            [(1, np.full(2, 3.0), 0.01, np.full(2, 30.0), 1.0, 1e-8)],
        ]
    )
    lao_profiles = SimpleNamespace(
        jtor=np.ones(2),
        alpha=np.array([1.0, 2.0]),
        beta=np.array([]),
        copy=lambda: object(),
    )

    solver2.build_linearization(
        solver2.eq2,
        lao_profiles,
        np.ones((2, 1)),
        None,
        1e-4,
        False,
        False,
        lambda _: np.zeros(2),
    )

    calls = solver2._build_dIydtheta_columns.call_args_list
    assert len(calls) == 2
    assert calls[1].kwargs == {"columns": [1]}
    np.testing.assert_array_equal(solver2.dIydtheta_ICs[:, 0], 1.0)
    np.testing.assert_array_equal(solver2.dIydtheta_ICs[:, 1], 3.0)
    np.testing.assert_array_equal(solver2.dvdtheta[:, 0], 10.0)
    np.testing.assert_array_equal(solver2.dvdtheta[:, 1], 30.0)


@pytest.mark.parametrize(
    ("profiles_param", "column", "expected_name"),
    [("betap", 0, "alpha_m"), (None, 1, "beta_0")],
)
def test_profile_column_rejection_includes_parameter_name(
    profiles_param, column, expected_name
):
    solver = column_solver()
    solver._reset_linearization_solve_state = lambda: None
    solver.check_and_change_profiles = lambda _: None
    solver.assign_currents_solve_GS = lambda *args: None
    solver.profiles_param = profiles_param
    if profiles_param is not None:
        solver._column_profiles = SimpleNamespace(alpha_m=1.0, alpha_n=1.0, betap=0.5)
    else:
        solver.n_profiles_parameters_alpha = 1
        solver.n_profiles_parameters_beta = 1
        solver._column_profiles = SimpleNamespace(
            alpha=np.array([1.0]), beta=np.array([2.0])
        )

    expected = rf"profile column {column} \({expected_name}\).*linearization rejected"
    with pytest.raises(RuntimeError, match=expected):
        solver._build_dIydtheta_column(column, 0.1, 1e-4)
