from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import iontenp
from iontenp.core.constants import get_element
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution import evolve
from iontenp.evolution.numerics import TAU_INTEGRATION_SCHEME
from iontenp.evolution.solvers.coupled import (
    _append_terminal_event_sample,
    _AugmentedTauJacobian,
    _AugmentedTauRHS,
    _coupled_jac_sparsity,
    _tau_electron_density_weights,
    _tau_scale_cm3_s,
    _terminal_event_sample,
    _wrap_event_for_augmented_state,
    resolve_time_grid,
)
from iontenp.evolution.state_vector import build_state_vector_layout


def _prepare_shock_problem(*, active_elements):
    return iontenp.prepare_evolution_from_shock(
        elements=active_elements, n_ion_cm3=1.0, v_shock_km_s=1000.0, beta=0.1
    )


def _hydrogen_basis_and_layout(*, ion_density_cm3: float = 2.5):
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([ion_density_cm3], dtype=np.float64),
    )
    layout = build_state_vector_layout(composition, include_ion_fractions=True)
    return composition, layout


def test_augmented_tau_rhs_preserves_physical_prefix_and_uses_weighted_density():
    composition, layout = _hydrogen_basis_and_layout()
    weights = _tau_electron_density_weights(composition=composition, layout=layout)
    physical_derivative = np.arange(1.0, layout.n_state + 1.0)
    received: list[np.ndarray] = []

    def physical_rhs(_t_s, physical_y):
        received.append(np.asarray(physical_y).copy())
        return physical_derivative

    rhs = _AugmentedTauRHS(
        physical_rhs=physical_rhs,
        electron_density_weights_cm3=weights,
        tau_scale_cm3_s=25.0,
        n_physical_state=layout.n_state,
    )
    physical_y = np.asarray([1.0, 2.0, 0.7, 0.3], dtype=np.float64)
    derivative = rhs(3.0, np.concatenate((physical_y, [123.0])))

    np.testing.assert_array_equal(received[0], physical_y)
    np.testing.assert_array_equal(derivative[:-1], physical_derivative)
    assert derivative[-1] == pytest.approx((2.5 * 0.3) / 25.0)


@pytest.mark.parametrize("charged_fraction_slope_s", [0.0, 0.02])
def test_normalized_tau_matches_constant_and_linear_density_analytic_solution(
    charged_fraction_slope_s,
):
    composition, layout = _hydrogen_basis_and_layout()
    weights = _tau_electron_density_weights(composition=composition, layout=layout)
    duration_s = 10.0
    tau_scale = _tau_scale_cm3_s(composition=composition, t_span_s=(0.0, duration_s))
    charged_index = layout.ion_fraction_slices["H"].start + 1

    def physical_rhs(_t_s, _physical_y):
        derivative = np.zeros(layout.n_state, dtype=np.float64)
        derivative[charged_index] = charged_fraction_slope_s
        return derivative

    rhs = _AugmentedTauRHS(
        physical_rhs=physical_rhs,
        electron_density_weights_cm3=weights,
        tau_scale_cm3_s=tau_scale,
        n_physical_state=layout.n_state,
    )
    physical_y0 = np.asarray([1.0, 1.0, 0.7, 0.3], dtype=np.float64)
    solution = solve_ivp(
        rhs,
        (0.0, duration_s),
        np.concatenate((physical_y0, [0.0])),
        method="DOP853",
        rtol=1.0e-12,
        atol=1.0e-14,
        t_eval=[duration_s],
    )

    expected_u_tau = 0.3 + 0.5 * charged_fraction_slope_s * duration_s
    np.testing.assert_allclose(
        solution.y[-1, -1],
        expected_u_tau,
        rtol=1.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.parametrize(
    ("t_span_s", "t_eval_s"),
    [
        ((0.0, np.nan), None),
        ((0.0, np.inf), None),
        ((1.0, 1.0), None),
        ((-1.0, 1.0), None),
        ((0.0, 1.0), []),
        ((0.0, 1.0), 0.5),
        ((0.0, 1.0), [[0.0, 1.0]]),
        ((0.0, 1.0), [0.0, np.nan]),
        ((0.0, 1.0), [0.0, 0.0]),
        ((0.0, 1.0), [-0.1, 1.0]),
        ((0.0, 1.0), [0.0, 1.1]),
    ],
)
def test_resolve_time_grid_rejects_invalid_inputs(t_span_s, t_eval_s):
    with pytest.raises(ValueError):
        resolve_time_grid(t_span_s=t_span_s, t_eval_s=t_eval_s)


def test_tau_scale_rejects_nonfinite_or_nonpositive_values():
    composition, _ = _hydrogen_basis_and_layout()
    with pytest.raises(ValueError, match="tau_scale_cm3_s"):
        _tau_scale_cm3_s(composition=composition, t_span_s=(0.0, np.inf))
    with pytest.raises(ValueError, match="tau_scale_cm3_s"):
        _tau_scale_cm3_s(composition=composition, t_span_s=(1.0, 0.0))


def test_augmented_sparsity_and_private_jacobian_wrapper_have_passive_last_column():
    composition, layout = _hydrogen_basis_and_layout()
    weights = _tau_electron_density_weights(composition=composition, layout=layout)
    sparsity = _coupled_jac_sparsity(layout, composition.electron_index, weights)
    sparsity_array = sparsity.toarray()

    assert sparsity_array.shape == (layout.n_state + 1, layout.n_state + 1)
    np.testing.assert_array_equal(sparsity_array[:, -1], 0)
    np.testing.assert_array_equal(sparsity_array[-1, :-1], weights != 0.0)

    physical_jacobian = np.arange(layout.n_state**2, dtype=np.float64).reshape(
        layout.n_state,
        layout.n_state,
    )

    def physical_jac(_t_s, _physical_y):
        return physical_jacobian

    augmented_jacobian = _AugmentedTauJacobian(
        physical_jacobian=physical_jac,
        electron_density_weights_cm3=weights,
        tau_scale_cm3_s=25.0,
        n_physical_state=layout.n_state,
    )(0.0, np.ones(layout.n_state + 1, dtype=np.float64))

    np.testing.assert_array_equal(augmented_jacobian[:-1, :-1], physical_jacobian)
    np.testing.assert_array_equal(augmented_jacobian[:, -1], 0.0)
    np.testing.assert_allclose(augmented_jacobian[-1, :-1], weights / 25.0)


def test_event_wrapper_slices_physical_state_and_terminal_sample_keeps_tau_coordinate():
    received: list[np.ndarray] = []

    def physical_event(_t_s, physical_y):
        received.append(np.asarray(physical_y).copy())
        return float(physical_y[0] - 0.5)

    physical_event.terminal = True
    physical_event.direction = -1.0
    wrapped = _wrap_event_for_augmented_state(physical_event, n_physical_state=3)
    augmented_state = np.asarray([0.4, 2.0, 3.0, 0.125], dtype=np.float64)

    assert wrapped(1.0, augmented_state) == pytest.approx(-0.1)
    np.testing.assert_array_equal(received[0], augmented_state[:3])
    assert wrapped.terminal is True
    assert wrapped.direction == pytest.approx(-1.0)

    solution = SimpleNamespace(
        t_events=[np.asarray([1.0])],
        y_events=[augmented_state[np.newaxis, :]],
    )
    event_time_s, event_state = _terminal_event_sample(solution)
    t_hist, y_hist = _append_terminal_event_sample(
        t_hist=np.asarray([0.0, 0.5]),
        y_hist=np.column_stack((np.zeros(4), np.ones(4))),
        event_time_s=event_time_s,
        event_state=event_state,
    )
    assert t_hist[-1] == pytest.approx(1.0)
    assert y_hist[-1, -1] == pytest.approx(0.125)


def test_public_result_tau_includes_interval_before_first_requested_sample_and_hides_auxiliary(
    isolated_evolution_atomic_data,
):
    problem = _prepare_shock_problem(active_elements=("H",))
    result = evolve(
        problem,
        t_span_s=(0.0, 1.0e3),
        t_eval_s=[1.0, 1.0e3],
    )

    assert result.t_s[0] == pytest.approx(1.0)
    assert result.tau_cm3_s[0] > 0.99 * problem.initial.electron_density_cm3
    assert result.state_vector.shape == (2, result.state_layout["n_state"])
    assert result.meta["scheme"]["tau_integration"] == TAU_INTEGRATION_SCHEME
    assert result.meta["tau_origin_time_s"] == pytest.approx(0.0)
    assert result.meta["tau_scale_cm3_s"] == pytest.approx(1.0e3)
    assert result.meta["t_span_s"] == pytest.approx((0.0, 1.0e3))


def test_tau_endpoint_is_independent_of_requested_output_grid(isolated_evolution_atomic_data):
    problem = _prepare_shock_problem(active_elements=("H", "He", "O"))
    t_end_s = 1.0e4
    sparse = evolve(problem, t_span_s=(0.0, t_end_s), t_eval_s=[0.0, t_end_s])
    dense = evolve(
        problem,
        t_span_s=(0.0, t_end_s),
        t_eval_s=np.concatenate(([0.0], np.geomspace(1.0, t_end_s, 799))),
    )
    sparse_u_tau = sparse.tau_cm3_s[-1] / sparse.meta["tau_scale_cm3_s"]
    dense_u_tau = dense.tau_cm3_s[-1] / dense.meta["tau_scale_cm3_s"]

    np.testing.assert_allclose(sparse_u_tau, dense_u_tau, rtol=1.0e-12, atol=1.0e-14)
