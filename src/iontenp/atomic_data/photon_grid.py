"""Photon-count preserving overlap integration for bin-integrated arrays."""

from __future__ import annotations

import numpy as np

from iontenp.atomic_data.emissivity import _validated_energy_edges


def rebin_photons(values, source_edges, target_edges):
    """Integrate piecewise-constant photon density over arbitrary output bins.

    Values outside the source band are zero. Signed values are retained.
    Photon count is conserved over identical bands; energy need not be.
    """
    source = _validated_energy_edges(source_edges)
    target = _validated_energy_edges(target_edges)
    values = np.asarray(values, dtype=float)
    if values.shape != (source.size - 1,) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid bin-integrated photon values.")
    integral = np.r_[0.0, np.cumsum(values)]
    return np.diff(np.interp(target, source, integral, left=0.0, right=integral[-1]))
