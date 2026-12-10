from __future__ import annotations

import numpy as np
import pytest

import iontenp.atomic_data.charge_state_rates as rate_generation
from iontenp.atomic_data import (
    ChargeStateRateTable,
    default_charge_state_rate_temperature_grid_K,
    load_charge_state_rate_table_npz,
    write_charge_state_rate_table_npz,
)


def test_default_rate_temperature_grid_uses_strict_kelvin_endpoints():
    grid = default_charge_state_rate_temperature_grid_K(5)

    assert grid[0] == 1.0e4
    assert grid[-1] == 1.0e9
    assert np.all(np.diff(grid) > 0.0)
    assert rate_generation.is_standard_charge_state_rate_temperature_grid_K(grid)


def test_rate_table_preserves_nan_and_converts_to_finite_table():
    raw = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0e4, 1.0e5], dtype=np.float64),
        ionization_cm3_s={"H": np.asarray([[1.0], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[np.nan], [4.0]], dtype=np.float64)},
        atomdb_version="3.1.3",
        metadata={"source": "unit-test"},
    )

    assert np.isnan(raw.recombination_cm3_s["H"][0, 0])
    assert raw.metadata["atomdb_version"] == "3.1.3"
    assert raw.metadata["elements"] == ["H"]
    assert raw.metadata["schema_kind"] == rate_generation.CHARGE_STATE_RATE_TABLE_KIND
    assert raw.metadata["schema_version"] == rate_generation.CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION
    assert raw.metadata["temperature_grid"]["unit"] == "K"
    assert raw.metadata["temperature_grid"]["kind"] == (
        rate_generation.CHARGE_STATE_RATE_TABLE_CUSTOM_TEMPERATURE_GRID_KIND
    )
    assert raw.metadata["generation_conditions"]["raw_nan_policy"] == "preserve"
    assert raw.metadata["generation_conditions"]["runtime_nan_policy_owner"] == (
        "iontenp.evolution.charge_state_rates.ChargeStateRateProvider"
    )

    finite = raw.to_finite(nan_policy="zero")

    assert finite.atomdb_version == "3.1.3"
    assert finite.metadata["nan_policy"] == "zero"
    assert np.allclose(finite.te_grid_keV, raw.te_grid_keV)
    assert np.allclose(finite.ionization_cm3_s["H"], [[1.0], [2.0]])
    assert np.allclose(finite.recombination_cm3_s["H"], [[0.0], [4.0]])


def test_rate_table_rejects_infinite_and_negative_rates():
    with pytest.raises(ValueError, match="infinite"):
        ChargeStateRateTable(
            te_grid_K=np.asarray([1.0e4], dtype=np.float64),
            ionization_cm3_s={"H": np.asarray([[np.inf]], dtype=np.float64)},
            recombination_cm3_s={"H": np.asarray([[1.0]], dtype=np.float64)},
        )

    with pytest.raises(ValueError, match="non-negative"):
        ChargeStateRateTable(
            te_grid_K=np.asarray([1.0e4], dtype=np.float64),
            ionization_cm3_s={"H": np.asarray([[1.0]], dtype=np.float64)},
            recombination_cm3_s={"H": np.asarray([[-1.0]], dtype=np.float64)},
        )


def test_rate_table_npz_round_trips_nan_without_ionization_potential(tmp_path):
    raw = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0e4, 1.0e5], dtype=np.float64),
        ionization_cm3_s={"H": np.asarray([[1.0], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[np.nan], [4.0]], dtype=np.float64)},
        atomdb_version="3.1.3",
        metadata={"source": "unit-test"},
    )

    path = write_charge_state_rate_table_npz(raw, tmp_path / "rates.npz")
    loaded = load_charge_state_rate_table_npz(path)
    with np.load(path, allow_pickle=False) as npz:
        keys = set(npz.files)

    assert loaded.atomdb_version == "3.1.3"
    assert loaded.metadata["source"] == "unit-test"
    assert loaded.metadata["atomdb_version"] == "3.1.3"
    assert loaded.metadata["elements"] == ["H"]
    assert loaded.metadata["schema_kind"] == rate_generation.CHARGE_STATE_RATE_TABLE_KIND
    assert (
        loaded.metadata["schema_version"] == rate_generation.CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION
    )
    assert loaded.metadata["generation_conditions"]["raw_nan_policy"] == "preserve"
    assert loaded.metadata["generation_conditions"]["temperature_out_of_bounds_policy"] == (
        "provider_endpoint"
    )
    assert np.allclose(loaded.te_grid_K, [1.0e4, 1.0e5])
    assert np.isnan(loaded.recombination_cm3_s["H"][0, 0])
    assert np.allclose(loaded.recombination_cm3_s["H"][1:], [[4.0]])
    assert not any(key.startswith("ip_") for key in keys)


def test_rate_table_writer_keeps_contract_metadata_authoritative(tmp_path):
    raw = ChargeStateRateTable(
        te_grid_K=default_charge_state_rate_temperature_grid_K(4),
        ionization_cm3_s={"H": np.ones((4, 1), dtype=np.float64)},
        recombination_cm3_s={"H": np.ones((4, 1), dtype=np.float64)},
        atomdb_version="3.1.3",
        metadata={"schema_version": -1, "temperature_grid": "bad"},
    )

    path = write_charge_state_rate_table_npz(
        raw,
        tmp_path / "rates.npz",
        metadata={"elements": ["bad"]},
    )
    loaded = load_charge_state_rate_table_npz(path)

    assert (
        loaded.metadata["schema_version"] == rate_generation.CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION
    )
    assert loaded.metadata["elements"] == ["H"]
    assert loaded.metadata["temperature_grid"]["kind"] == (
        rate_generation.CHARGE_STATE_RATE_TABLE_STANDARD_TEMPERATURE_GRID_KIND
    )
