from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from iontenp.atomic_data import (
    AtomicDatabaseIdentity,
    AtomicDataComponentIdentity,
    ChargeStateRateTable,
    CoolingRateTable,
    IonizationPotentialTable,
    ResolvedAtomicDataIdentity,
)


def _rate_table(*, metadata: dict[str, object] | None = None) -> ChargeStateRateTable:
    return ChargeStateRateTable(
        te_grid_K=np.asarray([1.0e6, 2.0e6], dtype=np.float64),
        ionization_cm3_s={"H": np.asarray([[1.0], [2.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[3.0], [4.0]], dtype=np.float64)},
        atomdb_version="3.1.3",
        metadata={} if metadata is None else metadata,
    )


def _ionization_potential_table() -> IonizationPotentialTable:
    return IonizationPotentialTable(
        ionization_potential_erg_by_element={"H": np.asarray([2.0e-11], dtype=np.float64)},
        atomdb_version="3.1.3",
    )


def _cooling_table() -> CoolingRateTable:
    return CoolingRateTable(
        te_grid_keV=np.asarray([0.1, 1.0], dtype=np.float64),
        energy_edges_keV=np.asarray([0.01, 0.1, 1.0], dtype=np.float64),
        components={
            "total": {
                "H": np.asarray(
                    [[1.0e-23, 2.0e-23], [3.0e-23, 4.0e-23]],
                    dtype=np.float64,
                )
            }
        },
        metadata={"atomdb_version": "3.1.3"},
    )


def test_component_identity_is_independent_of_non_scientific_metadata():
    first = _rate_table(metadata={"source_path": "/first/location/table.npz"})
    second = _rate_table(metadata={"source_path": "/other/location/table.npz"})

    assert first.component_identity() == second.component_identity()


def test_component_identity_changes_when_scientific_content_changes():
    table = _rate_table()
    changed_ionization = {"H": np.asarray(table.ionization_cm3_s["H"], dtype=np.float64).copy()}
    changed_ionization["H"][0, 0] *= 2.0
    changed = replace(table, ionization_cm3_s=changed_ionization)

    assert table.content_digest() != changed.content_digest()


def test_each_atomic_data_table_exposes_its_physical_component_identity():
    rate = _rate_table().component_identity()
    ionpot = _ionization_potential_table().component_identity()
    cooling = _cooling_table().component_identity()

    assert rate.name == "charge_state_rates"
    assert ionpot.name == "ionization_potentials"
    assert cooling.name == "radiative_cooling"
    assert {rate.database, ionpot.database, cooling.database} == {
        AtomicDatabaseIdentity(family="atomdb", release="3.1.3")
    }
    assert len({rate.content_sha256, ionpot.content_sha256, cooling.content_sha256}) == 3


def test_resolved_identity_round_trips_canonical_mapping():
    component = _rate_table().component_identity()
    identity = ResolvedAtomicDataIdentity(
        database=component.database,
        components=(component,),
        calculation_content_sha256="a" * 64,
    )

    restored = ResolvedAtomicDataIdentity.from_mapping(identity.to_mapping())

    assert restored == identity


def test_resolved_identity_rejects_component_from_another_database():
    component = _rate_table().component_identity()
    mismatched = AtomicDataComponentIdentity(
        name=component.name,
        kind=component.kind,
        schema_version=component.schema_version,
        database=AtomicDatabaseIdentity(family="atomdb", release="3.0.9"),
        content_sha256=component.content_sha256,
    )

    with pytest.raises(ValueError, match="does not match resolved database"):
        ResolvedAtomicDataIdentity(
            database=component.database,
            components=(mismatched,),
            calculation_content_sha256="b" * 64,
        )


def test_resolved_database_identity_rejects_latest_alias():
    with pytest.raises(ValueError, match="concrete"):
        AtomicDatabaseIdentity(family="atomdb", release="latest")
