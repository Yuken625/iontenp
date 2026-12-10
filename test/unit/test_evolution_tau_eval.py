from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import iontenp
from iontenp.evolution import evolve
from iontenp.evolution.numerics import TAU_EVAL_SAMPLING_SCHEME
from iontenp.evolution.solvers.coupled import (
    _merge_samples,
    _tau_eval_samples,
    resolve_tau_eval,
)


def _problem():
    return iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"), n_ion_cm3=1.0, v_shock_km_s=1000.0, beta=0.1
    )


@pytest.mark.parametrize(
    "values",
    [[], [[1.0]], [1.0, np.nan], [-1.0, 1.0], [2.0, 1.0], [1.0, 1.0]],
)
def test_resolve_tau_eval_rejects_invalid_grids(values):
    with pytest.raises(ValueError, match="tau_eval_cm3_s"):
        resolve_tau_eval(values)


def test_resolve_tau_eval_accepts_none_and_increasing_values():
    assert resolve_tau_eval(None) is None
    np.testing.assert_array_equal(resolve_tau_eval([0.0, 1.0, 3.0]), [0.0, 1.0, 3.0])


def test_tau_eval_samples_use_dense_output_roots():
    # tau' = 2 (scaled by 0.5 -> tau = t), x' = -x: the tau root is t = tau and
    # the sampled state carries dense-output accuracy, not linear interpolation.
    solution = solve_ivp(
        lambda _t, y: [-y[0], 2.0],
        (0.0, 5.0),
        [1.0, 0.0],
        method="Radau",
        rtol=1e-10,
        atol=1e-12,
        dense_output=True,
    )
    targets = np.asarray([0.0, 0.3, 1.7, 4.9])
    times, states = _tau_eval_samples(
        solution=solution,
        tau_eval_cm3_s=targets,
        tau_scale_cm3_s=0.5,
    )
    np.testing.assert_allclose(times, targets, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(states[-1] * 0.5, targets, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(states[0], np.exp(-times), rtol=1e-7)

    with pytest.raises(ValueError, match="does not reach the requested tau"):
        _tau_eval_samples(solution=solution, tau_eval_cm3_s=np.asarray([6.0]), tau_scale_cm3_s=0.5)


def test_merge_samples_inserts_sorted_and_replaces_coincident_times():
    t_hist = np.asarray([0.0, 1.0, 2.0])
    y_hist = np.asarray([[0.0, 10.0, 20.0]])
    t_new = np.asarray([1.5, 1.0 + 1e-14, 0.5])
    y_new = np.asarray([[15.0, 11.0, 5.0]])
    t_out, y_out = _merge_samples(t_hist=t_hist, y_hist=y_hist, t_new=t_new, y_new=y_new)
    np.testing.assert_array_equal(t_out, [0.0, 0.5, 1.0, 1.5, 2.0])
    np.testing.assert_array_equal(y_out, [[0.0, 5.0, 11.0, 15.0, 20.0]])


def test_evolve_samples_requested_tau_exactly_and_records_identity():
    problem = _problem()
    t_span_s = (0.0, 1.0e4)
    t_eval_s = [0.0, 1.0, 1.0e2, 1.0e4]
    baseline = evolve(problem, t_span_s=t_span_s, t_eval_s=t_eval_s)
    tau_targets = np.asarray([3.0e1, 7.0e2, 0.5 * float(baseline.tau_cm3_s[-1])])

    result = evolve(problem, t_span_s=t_span_s, t_eval_s=t_eval_s, tau_eval_cm3_s=tau_targets)

    assert result.t_s.size == len(t_eval_s) + tau_targets.size
    assert np.all(np.diff(result.t_s) > 0.0)
    for target in tau_targets:
        node = int(np.argmin(np.abs(result.tau_cm3_s - target)))
        assert result.tau_cm3_s[node] == pytest.approx(target, rel=1e-12)
    for element, fractions in result.ion_fractions.items():
        np.testing.assert_allclose(np.sum(fractions, axis=1), 1.0, atol=1e-8, err_msg=element)
    # Original t_eval samples are unchanged by the inserted tau samples.
    keep = np.isin(result.t_s, baseline.t_s)
    np.testing.assert_allclose(result.tau_cm3_s[keep], baseline.tau_cm3_s, rtol=1e-12)

    assert result.meta["tau_eval_cm3_s"] == pytest.approx(tau_targets.tolist())
    assert result.meta["scheme"]["tau_eval_sampling"] == TAU_EVAL_SAMPLING_SCHEME
    assert baseline.meta["tau_eval_cm3_s"] is None
    assert result.meta["result_id"] != baseline.meta["result_id"]
    again = evolve(problem, t_span_s=t_span_s, t_eval_s=t_eval_s)
    assert again.meta["result_id"] == baseline.meta["result_id"]


def test_evolve_rejects_unreached_tau():
    problem = _problem()
    with pytest.raises(ValueError, match="does not reach the requested tau"):
        evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], tau_eval_cm3_s=[1.0e12])
