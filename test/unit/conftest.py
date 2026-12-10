from __future__ import annotations

import numpy as np
import pytest

import iontenp.evolution.api as evolution_api
import iontenp.evolution.problem as evolution_problem
from iontenp.atomic_data import ChargeStateRateTable, IonizationPotentialTable
from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.core.constants import get_element
from iontenp.evolution import EvolutionAtomicData


@pytest.fixture
def isolated_evolution_atomic_data(monkeypatch):
    """Provide deterministic evolution data without a local AtomDB installation."""
    elements = ("H", "He", "O", "Fe")
    version = "3.1.3"
    rate_table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={
            element: np.full(
                (2, get_element(element).atomic_number),
                1.0e-10,
                dtype=np.float64,
            )
            for element in elements
        },
        recombination_cm3_s={
            element: np.full(
                (2, get_element(element).atomic_number),
                1.0e-10,
                dtype=np.float64,
            )
            for element in elements
        },
        atomdb_version=version,
        metadata={"source": "unit-test"},
    )
    ionization_potential_table = IonizationPotentialTable(
        ionization_potential_erg_by_element={
            element: np.full(
                get_element(element).atomic_number,
                1.0e-8,
                dtype=np.float64,
            )
            for element in elements
        },
        atomdb_version=version,
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=rate_table,
        ionization_potential_table=ionization_potential_table,
        atomdb_version=version,
        source="unit-test",
    )

    def fake_resolve(selector, *, allow_latest):
        assert allow_latest is False
        return selector, selector or version

    def fake_load(
        atomdb_version,
        *,
        family="atomdb",
        require_ionization_potentials=True,
        require_cooling=False,
        data_dir=None,
    ):
        del data_dir, require_ionization_potentials
        assert family == "atomdb"
        assert atomdb_version == version
        assert require_cooling is False
        return atomic_data

    monkeypatch.setattr(evolution_problem, "resolve_atomdb_version", fake_resolve)
    monkeypatch.setattr(evolution_api, "load_evolution_atomic_data", fake_load)
    return atomic_data
