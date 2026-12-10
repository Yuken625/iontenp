"""Reference constants and tables used by core iontenp models."""

from iontenp.core.constants.abundance import (
    available_abundance_tables,
    get_solar_abundance_table,
    solar_abundance_dataset_metadata,
    validate_solar_abundance_release_provenance,
)
from iontenp.core.constants.elements import (
    Element,
    atomic_mass_amu,
    atomic_number,
    element_name,
    get_element,
    get_element_table,
)
from iontenp.core.constants.physical import (
    AMU_G,
    E_CHARGE_ESU,
    ERG_PER_EV,
    ERG_PER_KEV,
    HBAR_ERG_S,
    M_E_G,
    M_P_G,
)

__all__ = [
    "AMU_G",
    "E_CHARGE_ESU",
    "HBAR_ERG_S",
    "ERG_PER_EV",
    "ERG_PER_KEV",
    "Element",
    "M_E_G",
    "M_P_G",
    "atomic_mass_amu",
    "atomic_number",
    "available_abundance_tables",
    "element_name",
    "get_element",
    "get_element_table",
    "get_solar_abundance_table",
    "solar_abundance_dataset_metadata",
    "validate_solar_abundance_release_provenance",
]
