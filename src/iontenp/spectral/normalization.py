"""Unit records of snapshot spectra.

Snapshot spectra are volume emissivities: each element's emissivity kernel
(photons cm^3 s^-1 per bin, per electron and per ion of the element) multiplied
by ``n_e n_Z``.  The dimensionless XSPEC/APEC ``1e14`` value scale is applied
only inside table models, to kernels.
"""

from __future__ import annotations

RAW_PYATOMDB_SPECTRUM_UNITS = "photons cm^3 s^-1 bin^-1"
ELEMENT_COMPONENT_UNITS = "photons cm^-3 s^-1 bin^-1"
PHYSICAL_VALUE_SCALE_CONVENTION = "physical"

VOLUME_EMISSIVITY_METADATA: dict[str, object] = {
    "raw_spectrum_units": RAW_PYATOMDB_SPECTRUM_UNITS,
    "spectrum_units": ELEMENT_COMPONENT_UNITS,
}
"""Unit record of every AtomDB snapshot spectrum."""

__all__ = [
    "ELEMENT_COMPONENT_UNITS",
    "PHYSICAL_VALUE_SCALE_CONVENTION",
    "RAW_PYATOMDB_SPECTRUM_UNITS",
    "VOLUME_EMISSIVITY_METADATA",
]
