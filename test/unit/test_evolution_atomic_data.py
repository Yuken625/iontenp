from __future__ import annotations

import json

import numpy as np
import pytest

from iontenp.atomic_data import (
    AtomicDataSelection,
    ChargeStateRateTable,
    CoolingRateTable,
    IonizationPotentialTable,
    write_charge_state_rate_table_npz,
    write_cooling_rate_table_npz,
    write_ionization_potential_table_npz,
)
from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.atomic_data.charge_transitions import (
    ChargeTransitionRateTable,
    write_charge_transition_table,
)
from iontenp.atomic_data.registry import (
    ATOMIC_DATA_GENERATOR,
    ATOMIC_DATA_REGISTRY_SCHEMA_VERSION,
    atomic_data_version_dir,
    file_sha256,
)
from iontenp.evolution.atomic_data import (
    EvolutionAtomicData,
    load_evolution_atomic_data,
)


def _write_registry_entry(tmp_path, *, atomdb_version: str = "3.1.3"):
    timestamp = "2026-07-21T00:00:00+00:00"
    generation = {
        "requested_atomdb_version": atomdb_version,
        "resolved_atomdb_version": atomdb_version,
        "generator": ATOMIC_DATA_GENERATOR,
        "iontenp_version": "1.0.0",
        "pyatomdb_version": "1.1.0",
        "generation_started_at_utc": timestamp,
    }
    rate = ChargeTransitionRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        source_charge={"H": np.array([0])},
        destination_charge={"H": np.array([1])},
        ionization_cm3_s={"H": np.asarray([[1.0], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[3.0], [4.0]], dtype=np.float64)},
        metadata={
            **generation,
            "database": {"family": "atomdb", "release": atomdb_version},
            "atomdb_version": atomdb_version,
        },
    )
    ionpot = IonizationPotentialTable(
        ionization_potential_erg_by_element={"H": np.asarray([13.6], dtype=np.float64)},
        atomdb_version=atomdb_version,
        metadata=generation,
    )
    cooling = CoolingRateTable(
        te_grid_keV=np.asarray([1.0, 2.0], dtype=np.float64),
        energy_edges_keV=np.asarray([1.0e-5, 1.0e3], dtype=np.float64),
        components={"total": {"H": np.asarray([[1.0e-23, 2.0e-23], [3.0e-23, 4.0e-23]])}},
        metadata={
            **generation,
            "atomdb_version": atomdb_version,
            "energy_band_kind": "test",
        },
    )
    version_dir = atomic_data_version_dir(atomdb_version, data_dir=tmp_path)
    version_dir.mkdir(parents=True)
    paths = {
        "charge_state_rates": write_charge_transition_table(
            rate, version_dir / "charge_state_rates.npz"
        ),
        "ionization_potentials": write_ionization_potential_table_npz(
            ionpot, version_dir / "ionization_potentials.npz"
        ),
        "cooling_rates": write_cooling_rate_table_npz(cooling, version_dir / "cooling_rates.npz"),
    }
    manifest = {
        "schema_version": ATOMIC_DATA_REGISTRY_SCHEMA_VERSION,
        "database": {"family": "atomdb", "release": atomdb_version},
        "updated_at_utc": "2026-07-21T00:00:01+00:00",
        "components": [
            {
                "name": name,
                "filename": path.name,
                "sha256": file_sha256(path),
                "schema_version": 1,
                "generation": generation,
            }
            for name, path in paths.items()
        ],
    }
    manifest_path = version_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return paths, manifest_path


def test_load_evolution_atomic_data_reads_checksummed_user_registry_without_changing_values(
    tmp_path,
):
    atomdb_version = "3.1.3"
    paths, manifest_path = _write_registry_entry(tmp_path, atomdb_version=atomdb_version)
    atomic_data = load_evolution_atomic_data(
        atomdb_version, data_dir=tmp_path, require_cooling=True
    )

    assert atomic_data.atomdb_version == atomdb_version
    assert atomic_data.source == "installed_registry"
    assert atomic_data.metadata["atomic_data_source_format"] == "installed_registry_npz"
    assert atomic_data.ionization_potential_table is not None
    assert atomic_data.cooling_rate_table is not None
    assert atomic_data.metadata["atomic_data_cooling_rate_table_path"] == str(
        paths["cooling_rates"]
    )
    assert atomic_data.metadata["atomic_data_registry_schema_version"] == 3
    assert set(atomic_data.metadata["atomic_data_generation"]) == set(paths)
    assert atomic_data.metadata["atomic_data_manifest_sha256"] == file_sha256(manifest_path)
    assert (
        atomic_data.result_metadata()["atomic_data_content_digest"] == atomic_data.content_digest()
    )

    charge_state_rate_table = atomic_data.charge_state_rate_table
    ionization_potential_table = atomic_data.ionization_potential_table
    cooling_rate_table = atomic_data.cooling_rate_table
    with (
        paths["charge_state_rates"].open("rb") as handle,
        np.load(handle, allow_pickle=False) as raw,
    ):
        elements = tuple(str(element) for element in np.asarray(raw["elements"]))
        assert str(np.asarray(raw["kind"]).item()) == "electron_charge_transition_rate_table"
        assert tuple(charge_state_rate_table.ionization_cm3_s) == elements
        assert np.array_equal(charge_state_rate_table.te_grid_K, raw["te_K"])
        for element in elements:
            for key in (
                "source_charge",
                "destination_charge",
                "ionization_cm3_s",
                "recombination_cm3_s",
            ):
                assert np.array_equal(
                    getattr(charge_state_rate_table, key)[element], raw[f"{key}_{element}"]
                )

    with (
        paths["ionization_potentials"].open("rb") as handle,
        np.load(handle, allow_pickle=False) as raw,
    ):
        elements = tuple(str(element) for element in np.asarray(raw["elements"]))
        assert str(np.asarray(raw["kind"]).item()) == "atomdb_ionization_potential_table"
        assert ionization_potential_table.element_symbols == elements
        for element in elements:
            assert np.array_equal(
                ionization_potential_table.get_ionization_potential_erg(element),
                np.asarray(raw[f"ip_{element}_erg"], dtype=np.float64),
            )

    assert cooling_rate_table is not None
    with paths["cooling_rates"].open("rb") as handle, np.load(handle, allow_pickle=False) as raw:
        elements = tuple(str(element) for element in np.asarray(raw["elements"]))
        components = tuple(str(component) for component in np.asarray(raw["components"]))
        assert str(np.asarray(raw["kind"]).item()) == "atomdb_cooling_rate_table"
        assert cooling_rate_table.element_symbols == elements
        assert elements == tuple(charge_state_rate_table.ionization_cm3_s)
        assert set(components) == {"total"}
        assert cooling_rate_table.metadata["energy_band_kind"] == "test"
        for component in components:
            for element in ("H",):
                assert np.array_equal(
                    cooling_rate_table.components[component][element],
                    np.asarray(raw[f"{component}_{element}"], dtype=np.float64),
                    equal_nan=True,
                )


def test_load_evolution_atomic_data_rejects_unprepared_atomdb_version(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"atomic-data prepare atomdb:3\.0\.9`"):
        load_evolution_atomic_data("3.0.9", data_dir=tmp_path)


def test_evolution_atomic_data_from_paths_records_paths_but_digest_ignores_paths(tmp_path):
    rate = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[1.0], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[3.0], [4.0]], dtype=np.float64)},
        atomdb_version="test-atomdb",
    )
    ionpot = IonizationPotentialTable(
        ionization_potential_erg_by_element={"H": np.asarray([13.6], dtype=np.float64)},
        atomdb_version="test-atomdb",
    )
    cooling = CoolingRateTable(
        te_grid_keV=np.asarray([1.0, 2.0], dtype=np.float64),
        energy_edges_keV=np.asarray([1.0e-5, 1.0e3], dtype=np.float64),
        components={
            "total": {"H": np.asarray([[1.0e-23, 2.0e-23], [3.0e-23, 4.0e-23]], dtype=np.float64)}
        },
        metadata={"atomdb_version": "test-atomdb", "energy_band_kind": "bolometric_equivalent"},
    )

    first_rate_path = write_charge_state_rate_table_npz(rate, tmp_path / "a" / "rates.npz")
    first_ionpot_path = write_ionization_potential_table_npz(ionpot, tmp_path / "a" / "ionpot.npz")
    first_cooling_path = write_cooling_rate_table_npz(cooling, tmp_path / "a" / "cooling.npz")
    second_rate_path = write_charge_state_rate_table_npz(rate, tmp_path / "b" / "rates.npz")
    second_ionpot_path = write_ionization_potential_table_npz(ionpot, tmp_path / "b" / "ionpot.npz")
    second_cooling_path = write_cooling_rate_table_npz(
        cooling,
        tmp_path / "b" / "cooling.npz",
    )

    first = EvolutionAtomicData.from_paths(first_rate_path, first_ionpot_path, first_cooling_path)
    second = EvolutionAtomicData.from_paths(
        second_rate_path, second_ionpot_path, second_cooling_path
    )

    assert first.source == "path"
    assert first.metadata["atomic_data_charge_state_rate_table_path"] == str(first_rate_path)
    assert first.metadata["atomic_data_cooling_rate_table_path"] == str(first_cooling_path)
    assert first.content_digest() == second.content_digest()
    assert first.identity_metadata() == second.identity_metadata()
    assert first.identity_metadata()["atomic_data_has_cooling_rate_table"] is True
    assert (
        first.result_metadata()["atomic_data_charge_state_rate_table_path"]
        != second.result_metadata()["atomic_data_charge_state_rate_table_path"]
    )


def test_resolved_identity_contains_only_components_used_by_evolution(tmp_path):
    paths, _ = _write_registry_entry(tmp_path)
    atomic_data = EvolutionAtomicData.from_paths(
        paths["charge_state_rates"],
        paths["ionization_potentials"],
        paths["cooling_rates"],
    )

    rate_only = atomic_data.resolved_identity(
        AtomicDataSelection(family="atomdb"),
        include_ionization_potentials=False,
        include_cooling_rate_table=False,
    )
    with_all_components = atomic_data.resolved_identity(
        AtomicDataSelection(family="atomdb", release="3.1.3"),
    )

    assert tuple(component.name for component in rate_only.components) == ("charge_state_rates",)
    assert tuple(component.name for component in with_all_components.components) == (
        "charge_state_rates",
        "ionization_potentials",
        "radiative_cooling",
    )
    assert rate_only.calculation_content_sha256 != with_all_components.calculation_content_sha256


def test_resolved_identity_rejects_requested_release_mismatch(tmp_path):
    paths, _ = _write_registry_entry(tmp_path)
    atomic_data = EvolutionAtomicData.from_paths(
        paths["charge_state_rates"],
        paths["ionization_potentials"],
        paths["cooling_rates"],
    )

    with pytest.raises(ValueError, match="release does not match"):
        atomic_data.resolved_identity(AtomicDataSelection(family="atomdb", release="3.0.9"))


def test_ionization_potentials_are_optional_when_not_required(tmp_path):
    paths, manifest_path = _write_registry_entry(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["components"] = [
        c for c in manifest["components"] if c["name"] != "ionization_potentials"
    ]
    manifest_path.write_text(json.dumps(manifest))
    paths["ionization_potentials"].unlink()

    loaded = load_evolution_atomic_data(
        "3.1.3", data_dir=tmp_path, require_ionization_potentials=False
    )
    assert loaded.ionization_potential_table is None
    assert loaded.cooling_rate_table is not None
    with pytest.raises(FileNotFoundError, match="--ionpot`"):
        load_evolution_atomic_data("3.1.3", data_dir=tmp_path)
