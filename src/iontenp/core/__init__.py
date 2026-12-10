"""Core domain objects shared by iontenp workflows.

The core layer intentionally contains data definitions and lightweight helpers
only. Solver, spectrum, and XSPEC workflows should build on these objects
instead of importing each other directly.
"""

from iontenp.core.constants import (
    AMU_G,
    E_CHARGE_ESU,
    ERG_PER_EV,
    ERG_PER_KEV,
    M_E_G,
    M_P_G,
    Element,
    atomic_mass_amu,
    atomic_number,
    available_abundance_tables,
    element_name,
    get_element,
    get_element_table,
    get_solar_abundance_table,
    solar_abundance_dataset_metadata,
    validate_solar_abundance_release_provenance,
)
from iontenp.core.plasma import (
    PlasmaComposition,
    PlasmaState,
    make_plasma_state_from_temperatures,
    mean_ion_mass_mu,
)
from iontenp.core.result import EvolutionResult, PlasmaSnapshot

__all__ = [
    "AMU_G",
    "E_CHARGE_ESU",
    "ERG_PER_EV",
    "ERG_PER_KEV",
    "Element",
    "M_E_G",
    "M_P_G",
    "PlasmaComposition",
    "PlasmaState",
    "PlasmaSnapshot",
    "make_plasma_state_from_temperatures",
    "EvolutionResult",
    "atomic_mass_amu",
    "atomic_number",
    "element_name",
    "available_abundance_tables",
    "get_element",
    "get_element_table",
    "get_solar_abundance_table",
    "mean_ion_mass_mu",
    "solar_abundance_dataset_metadata",
    "validate_solar_abundance_release_provenance",
]
