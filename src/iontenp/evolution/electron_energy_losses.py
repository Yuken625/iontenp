"""The ``electron_energy_losses`` choices: their cooling terms and atomic data.

This is the one place that maps a public ``electron_energy_losses`` value to
the built-in electron cooling models and to the optional atomic-data tables
they read. The solver, the evolution API, and the table-model workers ask
this module instead of branching on the value or on a model type.
"""

from __future__ import annotations

from dataclasses import dataclass

from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.atomic_data import EvolutionAtomicData
from iontenp.evolution.config import ELECTRON_ENERGY_LOSSES, ElectronEnergyLosses
from iontenp.evolution.cooling import (
    CompositeElectronCoolingModel,
    ElectronCoolingModel,
    IonizationPotentialCoolingModel,
    NoCoolingModel,
)
from iontenp.evolution.radiative_cooling import RadiativeCoolingModel

_IONIZATION_POTENTIAL = IonizationPotentialCoolingModel.name
_RADIATIVE = RadiativeCoolingModel.name

_TERMS: dict[str, tuple[str, ...]] = {
    "none": (),
    "ionization": (_IONIZATION_POTENTIAL,),
    "ionization_and_radiation": (_IONIZATION_POTENTIAL, _RADIATIVE),
}
if tuple(_TERMS) != ELECTRON_ENERGY_LOSSES:
    raise RuntimeError("Every electron_energy_losses value needs its cooling terms.")

BUILTIN_COOLING_TERM_NAMES: tuple[str, ...] = (_IONIZATION_POTENTIAL, _RADIATIVE)
"""Names of the built-in cooling terms, in diagnostics order.

Every evolution result carries the cooling-rate diagnostics of all of them,
zero for a term the run does not apply, so the result keys do not depend on
``electron_energy_losses``.
"""


@dataclass(frozen=True)
class AtomicDataNeeds:
    """Optional atomic-data tables the cooling terms of one run read."""

    ionization_potentials: bool
    cooling_rates: bool

    def load_arguments(self) -> dict[str, bool]:
        """Keyword arguments of :func:`~iontenp.evolution.atomic_data.load_evolution_atomic_data`."""
        return {
            "require_ionization_potentials": self.ionization_potentials,
            "require_cooling": self.cooling_rates,
        }

    def identity_arguments(self) -> dict[str, bool]:
        """Keyword arguments of :meth:`EvolutionAtomicData.resolved_identity`."""
        return {
            "include_ionization_potentials": self.ionization_potentials,
            "include_cooling_rate_table": self.cooling_rates,
        }


def cooling_term_names(electron_energy_losses: ElectronEnergyLosses) -> tuple[str, ...]:
    """Return the built-in cooling terms applied for one ``electron_energy_losses``."""
    try:
        return _TERMS[electron_energy_losses]
    except KeyError:
        raise ValueError(
            f"electron_energy_losses must be one of {ELECTRON_ENERGY_LOSSES}; "
            f"got {electron_energy_losses!r}."
        ) from None


def atomic_data_needs(electron_energy_losses: ElectronEnergyLosses) -> AtomicDataNeeds:
    """Return the optional tables read by the cooling terms of ``electron_energy_losses``."""
    terms = cooling_term_names(electron_energy_losses)
    return AtomicDataNeeds(
        ionization_potentials=_IONIZATION_POTENTIAL in terms,
        cooling_rates=_RADIATIVE in terms,
    )


def build_electron_cooling_model(
    electron_energy_losses: ElectronEnergyLosses,
    atomic_data: EvolutionAtomicData,
    composition: PlasmaComposition,
) -> ElectronCoolingModel:
    """Build the cooling model of ``electron_energy_losses`` from resolved atomic data.

    Raises
    ------
    ValueError
        If a table the terms read is missing, or the cooling-rate table does
        not cover every active element.
    """
    models: list[ElectronCoolingModel] = []
    for term in cooling_term_names(electron_energy_losses):
        if term == _IONIZATION_POTENTIAL:
            if atomic_data.ionization_potential_table is None:
                raise ValueError(
                    "Ionization cooling is enabled, but the resolved atomic data do not "
                    "include ionization potentials."
                )
            models.append(IonizationPotentialCoolingModel(on_missing_ionization_potential="raise"))
        elif term == _RADIATIVE:
            table = atomic_data.cooling_rate_table
            if table is None:
                raise ValueError(
                    "Radiative cooling is enabled, but the resolved atomic data do not include "
                    "a cooling-rate table."
                )
            missing = set(composition.element_symbols) - set(table.element_symbols)
            if missing:
                raise ValueError(
                    f"Radiative cooling-rate table is missing active elements: {sorted(missing)!r}."
                )
            models.append(RadiativeCoolingModel(cooling_rate_table=table))
    if not models:
        return NoCoolingModel()
    if len(models) == 1:
        return models[0]
    return CompositeElectronCoolingModel(tuple(models))


__all__ = [
    "AtomicDataNeeds",
    "BUILTIN_COOLING_TERM_NAMES",
    "atomic_data_needs",
    "build_electron_cooling_model",
    "cooling_term_names",
]
