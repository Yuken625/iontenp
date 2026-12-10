from __future__ import annotations

from iontenp.spectral.normalization import (
    ELEMENT_COMPONENT_UNITS,
    RAW_PYATOMDB_SPECTRUM_UNITS,
    VOLUME_EMISSIVITY_METADATA,
)


def test_volume_emissivity_metadata_records_units_only():
    assert VOLUME_EMISSIVITY_METADATA == {
        "raw_spectrum_units": RAW_PYATOMDB_SPECTRUM_UNITS,
        "spectrum_units": ELEMENT_COMPONENT_UNITS,
    }
    assert ELEMENT_COMPONENT_UNITS == "photons cm^-3 s^-1 bin^-1"
