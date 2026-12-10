from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

import iontenp.atomic_data.ionization_potential as ionpot_generation
from iontenp.atomic_data import (
    IonizationPotentialTable,
    build_atomdb_ionization_potential_table,
    load_ionization_potential_table_npz,
    write_ionization_potential_table_npz,
)
from iontenp.core import ERG_PER_EV


def test_ionization_potential_table_validates_shape_and_units():
    table = IonizationPotentialTable(
        ionization_potential_erg_by_element={
            "H": np.asarray([13.6 * ERG_PER_EV], dtype=np.float64),
            "He": np.asarray([24.6, 54.4], dtype=np.float64) * ERG_PER_EV,
        },
        atomdb_version="3.1.3",
        metadata={"source": "unit-test"},
    )

    assert table.element_symbols == ("H", "He")
    assert table.metadata["source"] == "unit-test"
    assert table.metadata["atomdb_version"] == "3.1.3"
    assert table.metadata["elements"] == ["H", "He"]
    assert table.metadata["schema_kind"] == ionpot_generation.IONIZATION_POTENTIAL_TABLE_KIND
    assert table.metadata["schema_version"] == (
        ionpot_generation.IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION
    )
    assert table.metadata["ionization_potential_unit"] == "erg"
    assert table.metadata["generation_conditions"]["fallback_policy"] == "none"
    assert np.allclose(table.get_ionization_potential_erg("H"), [13.6 * ERG_PER_EV])


def test_ionization_potential_table_rejects_wrong_shape_and_negative_values():
    with pytest.raises(ValueError, match="must have shape"):
        IonizationPotentialTable(
            ionization_potential_erg_by_element={"He": np.asarray([1.0], dtype=np.float64)}
        )

    with pytest.raises(ValueError, match="invalid"):
        IonizationPotentialTable(
            ionization_potential_erg_by_element={"H": np.asarray([-1.0], dtype=np.float64)}
        )


def test_ionization_potential_table_round_trips_npz(tmp_path):
    table = IonizationPotentialTable(
        ionization_potential_erg_by_element={
            "H": np.asarray([13.6 * ERG_PER_EV], dtype=np.float64),
        },
        atomdb_version="3.1.3",
        metadata={"source": "unit-test"},
    )

    path = write_ionization_potential_table_npz(table, tmp_path / "ionpot.npz")
    loaded = load_ionization_potential_table_npz(path)

    assert loaded.atomdb_version == "3.1.3"
    assert loaded.metadata["source"] == "unit-test"
    assert loaded.metadata["atomdb_version"] == "3.1.3"
    assert loaded.metadata["elements"] == ["H"]
    assert loaded.metadata["schema_kind"] == ionpot_generation.IONIZATION_POTENTIAL_TABLE_KIND
    assert loaded.metadata["schema_version"] == (
        ionpot_generation.IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION
    )
    assert loaded.metadata["generation_conditions"]["backend"] == "pyatomdb.atomdb.get_ionpot"
    assert loaded.element_symbols == ("H",)
    assert np.allclose(loaded.get_ionization_potential_erg("H"), [13.6 * ERG_PER_EV])


def test_ionization_potential_builder_calls_pyatomdb(monkeypatch):
    seen: list[tuple[int, int]] = []

    @contextmanager
    def fake_activation(atomdb_version, *, allow_download):
        assert atomdb_version == "3.1.3"
        assert allow_download is False
        seen.append((-1, -1))
        yield atomdb_version

    def fake_get_ionpot(Z, z1, datacache):
        del datacache
        seen.append((Z, z1))
        return float(10 * Z + z1)

    monkeypatch.setattr(ionpot_generation, "activated_atomdb_version", fake_activation)
    monkeypatch.setattr(ionpot_generation, "get_ionpot", fake_get_ionpot)

    table = build_atomdb_ionization_potential_table(
        atomdb_version="3.1.3",
        elements=("He",),
    )

    assert seen == [(-1, -1), (2, 1), (2, 2)]
    assert table.metadata["generation_conditions"]["input_unit"] == "eV"
    assert table.metadata["generation_conditions"]["output_unit"] == "erg"
    assert table.metadata["generation_conditions"]["fallback_policy"] == "none"
    assert np.allclose(
        table.get_ionization_potential_erg("He"),
        np.asarray([21.0, 22.0], dtype=np.float64) * ERG_PER_EV,
    )
