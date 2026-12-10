"""Prepared plasma evolution problem helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from iontenp.atomic_data.identity import AtomicDatabaseIdentity
from iontenp.atomic_data.registry import resolve_atomdb_version
from iontenp.core.constants import ERG_PER_KEV
from iontenp.core.plasma import PlasmaComposition, PlasmaState
from iontenp.evolution.config import PhysicsOptions
from iontenp.evolution.initial import (
    SHOCK_JUMP_CONDITION,
    _make_plasma_state_from_shock_with_diagnostics,
)
from iontenp.evolution.initial_ionization import InitialIonization


def _json_compatible(value: object, *, field: str) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item, field=field) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_json_compatible(item, field=field) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item, field=field) for item in value]
    if isinstance(value, np.generic):
        return _json_compatible(value.item(), field=field)
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{field} must not contain non-finite values.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"{field} must contain only JSON-compatible values, got {type(value)!r}.")


@dataclass(frozen=True)
class EvolutionProblem:
    """Fully prepared one-zone problem ready for time integration.

    The initial condition is ``initial``.  How it was built (shock or
    temperatures) is recorded in ``metadata["initial_state"]``; it is not a
    solver input and is not part of the run identity.
    """

    initial: PlasmaState
    physics: PhysicsOptions
    atomic_database: AtomicDatabaseIdentity
    metadata: Mapping[str, object]

    @property
    def composition(self) -> PlasmaComposition:
        """Return the static composition owned by the initial state."""
        return self.initial.composition

    def summary(self) -> dict[str, object]:
        """Return a JSON-compatible summary of physics and initial state."""
        return {
            "state_variable": "internal_energy_density_and_ion_fractions",
            "element_symbols": list(self.composition.element_symbols),
            "element_names": list(self.composition.element_names),
            "atomic_numbers": list(self.composition.atomic_numbers),
            "species_symbols": list(self.composition.species_symbols),
            "ion_densities_cm3": self.composition.ion_densities_cm3.tolist(),
            "initial_eps_erg_cm3": self.initial.eps_erg_cm3.tolist(),
            "initial_ion_fractions": {
                symbol: fractions.tolist()
                for symbol, fractions in self.initial.ion_fractions.items()
            },
            "initial_kt_keV": {
                symbol: float(self.initial.kt_erg[i] / ERG_PER_KEV)
                for i, symbol in enumerate(self.composition.species_symbols)
            },
            "initial_electron_density_cm3": float(self.initial.electron_density_cm3),
            "physics": self.physics.to_mapping(),
            "atomic_database": self.atomic_database.to_mapping(),
            "initial_state": _json_compatible(
                self.metadata.get("initial_state", {}), field="initial_state"
            ),
        }


def _resolve_atomic_database(physics: PhysicsOptions) -> AtomicDatabaseIdentity:
    """Return the concrete database named by ``physics.atomic_data``."""
    selection = physics.atomic_data_selection
    if selection.family == "spex":
        return AtomicDatabaseIdentity(family="spex", release=selection.release)
    _, resolved_release = resolve_atomdb_version(selection.release, allow_latest=False)
    return AtomicDatabaseIdentity(family=selection.family, release=resolved_release)


def _prepare_problem(
    *,
    initial: PlasmaState,
    physics: PhysicsOptions,
    atomic_database: AtomicDatabaseIdentity | None = None,
    initial_state: Mapping[str, object] | None = None,
) -> EvolutionProblem:
    """Prepare a problem from a canonical initial state; the single internal path.

    ``atomic_database`` is resolved from ``physics.atomic_data`` when omitted.
    ``initial_state`` describes how the state was built; it is kept in
    ``problem.metadata["initial_state"]`` and is excluded from run identity.
    """
    if not isinstance(initial, PlasmaState):
        raise TypeError("initial must be a PlasmaState.")
    if not isinstance(physics, PhysicsOptions):
        raise TypeError("physics must be a PhysicsOptions.")
    if atomic_database is None:
        atomic_database = _resolve_atomic_database(physics)
    if atomic_database.family != physics.atomic_data_selection.family:
        raise ValueError("Resolved atomic database family does not match physics.atomic_data.")
    if initial_state is not None and not isinstance(initial_state, Mapping):
        raise TypeError("initial_state must be a mapping of JSON-compatible values.")
    record = {} if initial_state is None else _json_compatible(initial_state, field="initial_state")
    prepared_metadata: dict[str, object] = {
        "state_variable": "internal_energy_density_and_ion_fractions",
        "species_symbols": initial.composition.species_symbols,
        "ne_cm3": float(initial.electron_density_cm3),
        "physics": physics.to_mapping(),
        "atomic_database": atomic_database.to_mapping(),
        "initial_state": record,
    }
    return EvolutionProblem(
        initial=initial,
        physics=physics,
        atomic_database=atomic_database,
        metadata=prepared_metadata,
    )


def _composition_record(
    *,
    abundance_table: str,
    abundance: Mapping[str, float] | None,
    n_ion_cm3: float,
) -> dict[str, object]:
    """Return the composition arguments written to ``initial_state``."""
    return {
        "abundance_table": str(abundance_table),
        "abundance": None
        if abundance is None
        else {str(symbol): float(value) for symbol, value in abundance.items()},
        "n_ion_cm3": float(n_ion_cm3),
    }


def _prepare_shock_problem(
    *,
    composition: PlasmaComposition,
    ion_fractions: Mapping[str, object],
    initial_ionization: InitialIonization,
    physics: PhysicsOptions,
    atomic_database: AtomicDatabaseIdentity,
    v_shock_km_s: float,
    beta: float | str = "min",
    composition_record: Mapping[str, object] | None = None,
) -> EvolutionProblem:
    """Prepare the problem of the plasma immediately behind a strong shock.

    This is the one path for every shock-started problem: the public
    :func:`~iontenp.evolution.entry.prepare_evolution_from_shock` and every grid
    point of a table model.  ``ion_fractions`` are those resolved by
    ``initial_ionization``; ``composition_record`` holds the composition
    arguments (see :func:`_composition_record`).
    """
    initialization = _make_plasma_state_from_shock_with_diagnostics(
        composition=composition,
        ion_fractions=ion_fractions,
        v_shock_km_s=float(v_shock_km_s),
        beta=beta if beta == "min" else float(beta),
    )
    return _prepare_problem(
        initial=initialization.state,
        physics=physics,
        atomic_database=atomic_database,
        initial_state={
            "from": "shock",
            "shock_jump_condition": SHOCK_JUMP_CONDITION,
            "v_shock_km_s": float(v_shock_km_s),
            "beta_requested": beta if beta == "min" else float(beta),
            "beta_min": initialization.beta_min,
            "beta_used": initialization.beta_used,
            "mu_ion": initialization.mu_ion,
            **dict(composition_record or {}),
            **initial_ionization.record(),
        },
    )


__all__ = ["EvolutionProblem"]
