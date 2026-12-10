from __future__ import annotations

import numpy as np
import pytest

from iontenp.core.constants import get_element
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution import jacobian as jacobian_module
from iontenp.evolution.cooling import NoCoolingModel
from iontenp.evolution.jacobian import (
    CoupledEvolutionJacobian,
    _energy_fd_stencil,
)
from iontenp.evolution.state import (
    RUNTIME_ENERGY_FLOOR_ERG_CM3,
    runtime_plasma_state_from_ion_fractions,
)
from iontenp.evolution.state_vector import build_state_vector_layout


class _ZeroRateProvider:
    d_ionization = 0.0

    def ionization_edges(self, _element):
        return np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.int64)

    def interpolate_many_flat_with_derivative(self, elements, _te_keV):
        zeros = np.zeros(1, dtype=np.float64)
        slope = np.full(1, self.d_ionization, dtype=np.float64)
        return [(zeros.copy(), zeros.copy(), slope, zeros.copy()) for _ in elements]

    def interpolate(self, _element, _te_keV):
        zeros = np.zeros(1, dtype=np.float64)
        return zeros.copy(), zeros.copy()

    def interpolate_with_derivative(self, _element, _te_keV):
        zeros = np.zeros(1, dtype=np.float64)
        return zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy()

    def interpolate_many(self, elements, te_keV):
        return {element: self.interpolate(element, te_keV) for element in elements}

    def interpolate_many_with_derivative(self, elements, te_keV):
        return {element: self.interpolate_with_derivative(element, te_keV) for element in elements}


class _TemperatureDependentRateProvider(_ZeroRateProvider):
    d_ionization = 1.0

    def interpolate_with_derivative(self, _element, _te_keV):
        zeros = np.zeros(1, dtype=np.float64)
        return zeros.copy(), zeros.copy(), np.ones(1, dtype=np.float64), zeros.copy()


def _fd_thermal_jacobian(**kwargs) -> CoupledEvolutionJacobian:
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    rate_provider = kwargs.pop("rate_provider", _ZeroRateProvider())
    kwargs.setdefault("thermal_derivative", "finite_difference")
    return CoupledEvolutionJacobian(
        composition=composition,
        layout=build_state_vector_layout(composition, include_ion_fractions=True),
        rate_provider=rate_provider,
        cooling_model=NoCoolingModel(),
        **kwargs,
    )


def _controlled_clipped_energy_rhs(*, y, **_kwargs):
    floor = RUNTIME_ENERGY_FLOOR_ERG_CM3
    eps = np.maximum(np.asarray(y[:2], dtype=np.float64), floor)
    fractions = np.asarray(y[2:], dtype=np.float64)
    return np.asarray(
        [
            eps[0] ** 2 / floor + 2.0 * eps[1] + 3.0 * floor * fractions[0],
            -eps[0] + eps[1] ** 2 / floor - 4.0 * floor * fractions[1],
        ],
        dtype=np.float64,
    )


def _five_point_central_reference(y, *, col: int, step: float) -> np.ndarray:
    samples = []
    for multiple in (-2.0, -1.0, 1.0, 2.0):
        y_sample = np.asarray(y, dtype=np.float64).copy()
        y_sample[col] += multiple * step
        samples.append(_controlled_clipped_energy_rhs(y=y_sample))
    return (samples[0] - 8.0 * samples[1] + 8.0 * samples[2] - samples[3]) / (12.0 * step)


def _five_point_forward_reference(y, *, col: int, step: float) -> np.ndarray:
    samples = []
    for multiple in range(5):
        y_sample = np.asarray(y, dtype=np.float64).copy()
        y_sample[col] += float(multiple) * step
        samples.append(_controlled_clipped_energy_rhs(y=y_sample))
    return (
        -25.0 * samples[0]
        + 48.0 * samples[1]
        - 36.0 * samples[2]
        + 16.0 * samples[3]
        - 3.0 * samples[4]
    ) / (12.0 * step)


def _scaled_column_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = max(float(np.linalg.norm(expected)), np.finfo(np.float64).tiny)
    return float(np.linalg.norm(actual - expected) / scale)


def test_runtime_energy_floor_is_shared_with_state_clipping():
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([0.0, -1.0], dtype=np.float64),
        ion_fractions={"H": np.asarray([0.0, 1.0], dtype=np.float64)},
    )

    np.testing.assert_array_equal(
        plasma.eps_erg_cm3,
        np.full(2, RUNTIME_ENERGY_FLOOR_ERG_CM3, dtype=np.float64),
    )


def test_energy_stencil_selects_interior_floor_and_below_floor_cases():
    floor = RUNTIME_ENERGY_FLOOR_ERG_CM3

    interior = _energy_fd_stencil(value=10.0 * floor, relstep=1e-5)
    at_floor = _energy_fd_stencil(value=floor, relstep=1e-5)
    near_floor = _energy_fd_stencil(value=floor * (1.0 + 0.5e-5), relstep=1e-5)
    below_floor = _energy_fd_stencil(value=0.5 * floor, relstep=1e-5)

    assert interior is not None
    assert interior.numerator_weights == (1.0, -1.0)
    assert interior.offsets[0] == pytest.approx(-interior.offsets[1])
    assert at_floor is not None
    assert at_floor.numerator_weights == (-3.0, 4.0, -1.0)
    assert at_floor.offsets[0] == 0.0
    assert near_floor is not None
    assert near_floor.numerator_weights == (-3.0, 4.0, -1.0)
    assert near_floor.offsets[0] == 0.0
    assert below_floor is None


@pytest.mark.parametrize("bad_step", [0.0, -1e-5, 1.0, np.inf, np.nan])
@pytest.mark.parametrize(
    "field_name",
    ["thermal_fd_relstep", "thermal_energy_fd_relstep"],
)
def test_jacobian_rejects_invalid_relative_steps(field_name, bad_step):
    with pytest.raises(ValueError, match=field_name):
        _fd_thermal_jacobian(**{field_name: bad_step})


@pytest.mark.parametrize("fraction", [0.0, 1e-20, 1e-8])
def test_thermal_derivative_of_nearly_empty_stage_avoids_cancellation(monkeypatch, fraction):
    # A small stage contribution sits on top of the other species' exchange.
    # Population-relative steps of 1e-13 lose this derivative to roundoff.
    def thermal_rhs(*, y, **_kwargs):
        exchange = 1.0 + 1e-3 * y[2]
        return np.array([exchange, -exchange])

    monkeypatch.setattr(jacobian_module, "_energy_rhs_from_state_vector", thermal_rhs)
    jacobian = _fd_thermal_jacobian()
    y = np.array([1e-9, 2e-9, fraction, 1.0 - fraction])
    actual = jacobian._thermal_block(t_s=0.0, y=y)
    np.testing.assert_allclose(actual[:, 2], [1e-3, -1e-3], rtol=2e-6, atol=0)


def test_thermal_block_matches_clipped_derivatives_for_all_column_types(monkeypatch):
    monkeypatch.setattr(
        jacobian_module,
        "_energy_rhs_from_state_vector",
        _controlled_clipped_energy_rhs,
    )
    jacobian = _fd_thermal_jacobian()
    floor = RUNTIME_ENERGY_FLOOR_ERG_CM3

    interior_y = np.asarray([10.0 * floor, 12.0 * floor, 0.25, 0.75])
    interior = jacobian._thermal_block(t_s=0.0, y=interior_y)
    np.testing.assert_allclose(interior[:, 0], [20.0, -1.0], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(interior[:, 1], [2.0, 24.0], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        interior[:, 2],
        [3.0 * floor, 0.0],
        rtol=1e-7,
        atol=np.finfo(np.float64).tiny,
    )
    np.testing.assert_allclose(
        interior[:, 3],
        [0.0, -4.0 * floor],
        rtol=1e-7,
        atol=np.finfo(np.float64).tiny,
    )

    floor_y = interior_y.copy()
    floor_y[0] = floor
    at_floor = jacobian._thermal_block(t_s=0.0, y=floor_y)
    np.testing.assert_allclose(at_floor[:, 0], [2.0, -1.0], rtol=1e-8, atol=1e-8)

    below_floor_y = interior_y.copy()
    below_floor_y[0] = 0.5 * floor
    below_floor = jacobian._thermal_block(t_s=0.0, y=below_floor_y)
    np.testing.assert_array_equal(below_floor[:, 0], 0.0)


def test_thermal_block_rejects_nonfinite_rhs_sample(monkeypatch):
    def nonfinite_rhs(**_kwargs):
        return np.asarray([np.nan, 0.0], dtype=np.float64)

    monkeypatch.setattr(
        jacobian_module,
        "_energy_rhs_from_state_vector",
        nonfinite_rhs,
    )
    jacobian = _fd_thermal_jacobian()
    y = np.asarray([1.0e-20, 2.0e-20, 0.25, 0.75], dtype=np.float64)

    with pytest.raises(ValueError, match="RHS sample must be finite"):
        jacobian._thermal_block(t_s=0.0, y=y)


def test_full_jacobian_uses_right_derivative_at_floor_and_zero_below(monkeypatch):
    monkeypatch.setattr(
        jacobian_module,
        "_energy_rhs_from_state_vector",
        _controlled_clipped_energy_rhs,
    )
    jacobian = _fd_thermal_jacobian(rate_provider=_TemperatureDependentRateProvider())
    floor = RUNTIME_ENERGY_FLOOR_ERG_CM3
    at_floor_y = np.asarray([floor, 12.0 * floor, 0.25, 0.75], dtype=np.float64)
    below_floor_y = at_floor_y.copy()
    below_floor_y[0] = 0.5 * floor

    at_floor = jacobian(0.0, at_floor_y)
    below_floor = jacobian(0.0, below_floor_y)

    assert np.any(at_floor[jacobian.layout.n_thermal :, 0] != 0.0)
    np.testing.assert_array_equal(below_floor[:, 0], 0.0)


def test_energy_columns_agree_with_independent_five_point_references(monkeypatch):
    monkeypatch.setattr(
        jacobian_module,
        "_energy_rhs_from_state_vector",
        _controlled_clipped_energy_rhs,
    )
    jacobian = _fd_thermal_jacobian()
    floor = RUNTIME_ENERGY_FLOOR_ERG_CM3

    interior_y = np.asarray([10.0 * floor, 12.0 * floor, 0.25, 0.75])
    interior_actual = jacobian._thermal_block(t_s=0.0, y=interior_y)[:, 0]
    interior_reference = _five_point_central_reference(
        interior_y,
        col=0,
        step=1e-6 * interior_y[0],
    )
    assert _scaled_column_error(interior_actual, interior_reference) <= 1e-3

    floor_y = interior_y.copy()
    floor_y[0] = floor
    floor_actual = jacobian._thermal_block(t_s=0.0, y=floor_y)[:, 0]
    floor_reference = _five_point_forward_reference(
        floor_y,
        col=0,
        step=1e-6 * floor,
    )
    assert _scaled_column_error(floor_actual, floor_reference) <= 1e-2
