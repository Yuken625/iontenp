"""Snapshot spectral synthesis.

The notebook-facing entry points are :func:`synthesize_snapshot_spectrum`, which
returns a :class:`SnapshotSpectrum` in volume-emissivity units, and
:func:`synthesize_snapshot_spectra`, which returns one per requested ``tau``.  The PyAtomDB
calls live in the submodules and are internal.
"""

from iontenp.spectral.api import synthesize_snapshot_spectra, synthesize_snapshot_spectrum
from iontenp.spectral.models import ElementSpectrum, SnapshotSpectrum

__all__ = [
    "ElementSpectrum",
    "SnapshotSpectrum",
    "synthesize_snapshot_spectra",
    "synthesize_snapshot_spectrum",
]
