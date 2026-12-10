from __future__ import annotations

import numpy as np
import pytest

from iontenp.atomic_data import ChargeStateRateTable
from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.evolution.charge_state_rates import ChargeStateRatePolicy, ChargeStateRateProvider


@pytest.mark.parametrize("mode", ["linear", "log"])
@pytest.mark.parametrize("te", [0.2, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
@pytest.mark.parametrize("with_derivative", [False, True])
def test_many_rates_share_temperature_lookup_and_match_expected(
    mode, te, with_derivative, monkeypatch
):
    from unittest.mock import Mock

    grid = np.array([1.0, 2.0, 5.0])
    ion = {
        "H": np.array([[1.0], [4.0], [25.0]]),
        "He": np.array([[2.0, 3.0], [8.0, 12.0], [50.0, 75.0]]),
    }
    rec = {element: values * 2.0 for element, values in ion.items()}
    provider = ChargeStateRateProvider(
        ChargeStateRateTable(grid * K_PER_KEV, ion, rec),
        policy=ChargeStateRatePolicy(interpolation=mode),
    )
    # Construct the independent scalar reference before counting shared work.
    expected = {}
    for element in ion:
        arrays = []
        for values in (ion[element], rec[element]):
            if mode == "linear":
                arrays.append(np.array([np.interp(te, grid, col) for col in values.T]))
            else:
                arrays.append(
                    np.exp([np.interp(np.log(te), np.log(grid), np.log(col)) for col in values.T])
                )
        expected[element] = arrays

    prepare = Mock(wraps=provider._prepare_interpolation)
    monkeypatch.setattr(ChargeStateRateProvider, "_prepare_interpolation", prepare)
    search = Mock(wraps=np.searchsorted)
    monkeypatch.setattr(np, "searchsorted", search)
    method = (
        provider.interpolate_many_with_derivative if with_derivative else provider.interpolate_many
    )
    actual = method((element for element in ion), te)
    assert prepare.call_count == 1
    assert search.call_count == int(grid[0] < te < grid[-1])
    for element, values in actual.items():
        for value, reference in zip(values[:2], expected[element], strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-14)
        if with_derivative:
            for derivative, rates in zip(values[2:], (ion[element], rec[element]), strict=True):
                if te <= grid[0] or te >= grid[-1]:
                    reference = np.zeros(rates.shape[1])
                elif mode == "log":
                    # All input rates are a constant times T**2.
                    reference = 2.0 * rates[0] * te
                else:
                    lower = 0 if te < 2.0 else 1
                    reference = (rates[lower + 1] - rates[lower]) / (grid[lower + 1] - grid[lower])
                np.testing.assert_allclose(derivative, reference, rtol=1e-14)


def test_many_rates_single_temperature_and_nan_policy():
    table = ChargeStateRateTable(
        np.array([1.0]) * K_PER_KEV,
        {"H": np.array([[np.nan]]), "He": np.array([[2.0, 3.0]])},
        {"H": np.array([[4.0]]), "He": np.array([[5.0, 6.0]])},
    )
    provider = ChargeStateRateProvider(table)
    for te in (0.5, 1.0, 3.0):
        actual = provider.interpolate_many_with_derivative(("H", "He"), te)
        np.testing.assert_array_equal(actual["H"][0], [0.0])
        np.testing.assert_array_equal(actual["He"][0], [2.0, 3.0])
        for _, _, dion, drec in actual.values():
            np.testing.assert_array_equal(dion, 0.0)
            np.testing.assert_array_equal(drec, 0.0)
    assert np.isnan(table.ionization_cm3_s["H"][0, 0])


def test_rate_provider_linear_interpolation_matches_expected_values():
    table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 3.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[2.0], [6.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[10.0], [14.0]], dtype=np.float64)},
    )
    provider = ChargeStateRateProvider(table=table)

    ion, rec = provider.interpolate("H", 2.0)

    assert np.allclose(ion, [4.0])
    assert np.allclose(rec, [12.0])


def test_rate_provider_log_interpolation_matches_geometric_mean():
    table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 4.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[1.0], [16.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[4.0], [64.0]], dtype=np.float64)},
    )
    provider = ChargeStateRateProvider(
        table=table,
        policy=ChargeStateRatePolicy(interpolation="log"),
    )

    ion, rec = provider.interpolate("H", 2.0)

    assert np.allclose(ion, [4.0])
    assert np.allclose(rec, [16.0])


def test_rate_provider_log_interpolation_rejects_nonpositive_table_values():
    table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[0.0], [1.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[1.0], [1.0]], dtype=np.float64)},
    )
    provider = ChargeStateRateProvider(
        table=table,
        policy=ChargeStateRatePolicy(interpolation="log"),
    )

    with pytest.raises(ValueError, match="strictly positive"):
        provider.interpolate("H", 1.5)


def test_rate_provider_applies_nan_policy_without_mutating_raw_table():
    table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[np.nan], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[3.0], [np.nan]], dtype=np.float64)},
    )

    provider = ChargeStateRateProvider(
        table=table,
        policy=ChargeStateRatePolicy(nan_policy="zero"),
    )

    assert np.isnan(table.ionization_cm3_s["H"][0, 0])
    assert np.isnan(table.recombination_cm3_s["H"][1, 0])
    assert np.allclose(provider.ionization_cm3_s["H"], [[0.0], [2.0]])
    assert np.allclose(provider.recombination_cm3_s["H"], [[3.0], [0.0]])


def test_rate_provider_uses_endpoint_values_outside_table_range():
    table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 3.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[2.0], [6.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[10.0], [14.0]], dtype=np.float64)},
    )
    provider = ChargeStateRateProvider(table=table)

    cold_ion, cold_rec = provider.interpolate("H", 0.2)
    hot_ion, hot_rec = provider.interpolate("H", 8.0)
    _, _, cold_dion, cold_drec = provider.interpolate_with_derivative("H", 0.2)
    _, _, hot_dion, hot_drec = provider.interpolate_with_derivative("H", 8.0)

    assert np.allclose(cold_ion, [2.0])
    assert np.allclose(cold_rec, [10.0])
    assert np.allclose(hot_ion, [6.0])
    assert np.allclose(hot_rec, [14.0])
    assert np.allclose(cold_dion, [0.0])
    assert np.allclose(cold_drec, [0.0])
    assert np.allclose(hot_dion, [0.0])
    assert np.allclose(hot_drec, [0.0])


@pytest.mark.parametrize("te_keV", [0.0, -1.0, np.nan, np.inf])
def test_rate_provider_rejects_nonpositive_or_nonfinite_temperature(te_keV):
    table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[1.0], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[3.0], [4.0]], dtype=np.float64)},
    )
    provider = ChargeStateRateProvider(table=table)

    with pytest.raises(ValueError, match="positive and finite"):
        provider.interpolate("H", te_keV)
