"""Thermal broadening helpers for spectral synthesis, independent of the atomic database."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr

from iontenp.core import get_element

Array1D = npt.NDArray[np.float64]
AMU_C2_KEV = 931_494.10242
GAUSSIAN_TRUNCATION_SIGMA = 8.0
_MAX_KERNEL_CHUNK_ELEMENTS = 2_000_000


def thermal_sigma_ln_energy(*, element: str, ion_kt_keV: float) -> float:
    """Return the non-relativistic thermal Doppler width ``sigma_E / E``.

    The approximation is ``sigma_E / E = sqrt(kT_i / m_i c^2)``, which is also
    the width in ``ln(E)`` to first order. Non-positive or non-finite
    temperatures disable broadening by returning zero.
    """
    if ion_kt_keV <= 0.0 or not np.isfinite(ion_kt_keV):
        return 0.0
    mass_amu = float(get_element(element).atomic_mass_amu)
    return float(np.sqrt(float(ion_kt_keV) / (mass_amu * AMU_C2_KEV)))


def _validated_bin_edges(energy_edges_keV: npt.ArrayLike) -> Array1D:
    edges = np.asarray(energy_edges_keV, dtype=np.float64)
    if edges.ndim != 1 or edges.shape[0] < 2:
        raise ValueError("energy_edges_keV must be 1D with at least two edges.")
    if np.any(~np.isfinite(edges)):
        raise ValueError("energy_edges_keV contains non-finite values.")
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("energy_edges_keV must be strictly increasing.")
    return edges


def integrate_gaussian_lines_to_bins(
    *,
    line_energies_keV: npt.ArrayLike,
    line_photons: npt.ArrayLike,
    sigma_keV: npt.ArrayLike,
    energy_edges_keV: npt.ArrayLike,
) -> Array1D:
    """Integrate Gaussian line profiles exactly over target energy bins.

    Each line ``k`` contributes
    ``photons_k * [Phi((E_{j+1} - E_k) / sigma_k) - Phi((E_j - E_k) / sigma_k)]``
    to bin ``j``, where ``Phi`` is the standard normal CDF. Profiles are
    truncated at ``GAUSSIAN_TRUNCATION_SIGMA`` standard deviations (omitted
    tail fraction ``~1e-15``). Photons falling outside the target band are
    lost; nothing is renormalized. Lines with ``sigma_keV == 0`` are assigned
    to the bin containing their energy. Signed photon values stay signed, so
    the operation is linear in ``line_photons``.
    """
    edges = _validated_bin_edges(energy_edges_keV)
    energies = np.asarray(line_energies_keV, dtype=np.float64)
    photons = np.asarray(line_photons, dtype=np.float64)
    if energies.ndim != 1 or photons.shape != energies.shape:
        raise ValueError("line_energies_keV and line_photons must be 1D with equal shape.")
    sigma = np.broadcast_to(np.asarray(sigma_keV, dtype=np.float64), energies.shape)
    if np.any(~np.isfinite(energies)) or np.any(~np.isfinite(photons)):
        raise ValueError("line_energies_keV and line_photons must be finite.")
    if np.any(~np.isfinite(sigma)) or np.any(sigma < 0.0):
        raise ValueError("sigma_keV must be finite and non-negative.")

    n_bins = edges.shape[0] - 1
    out = np.zeros(n_bins, dtype=np.float64)
    active = photons != 0.0

    narrow = active & (sigma == 0.0)
    if np.any(narrow):
        index = np.searchsorted(edges, energies[narrow], side="right") - 1
        inside = (index >= 0) & (index < n_bins)
        np.add.at(out, index[inside], photons[narrow][inside])

    wide = active & (sigma > 0.0)
    if not np.any(wide):
        return out
    e_w = energies[wide]
    p_w = photons[wide]
    s_w = sigma[wide]
    reach = GAUSSIAN_TRUNCATION_SIGMA * s_w
    lo = np.maximum(np.searchsorted(edges, e_w - reach) - 1, 0)
    hi = np.minimum(np.searchsorted(edges, e_w + reach), n_bins)
    n_window = hi - lo
    keep = n_window > 0
    if not np.any(keep):
        return out
    e_w, p_w, s_w, lo, n_window = e_w[keep], p_w[keep], s_w[keep], lo[keep], n_window[keep]

    max_window = int(np.max(n_window))
    offsets = np.arange(max_window + 1, dtype=np.int64)
    chunk = max(1, _MAX_KERNEL_CHUNK_ELEMENTS // (max_window + 1))
    for start in range(0, e_w.shape[0], chunk):
        stop = start + chunk
        lo_c = lo[start:stop, None]
        edge_index = np.minimum(lo_c + offsets[None, :], n_bins)
        cdf = ndtr((edges[edge_index] - e_w[start:stop, None]) / s_w[start:stop, None])
        probability = np.diff(cdf, axis=1)
        valid = offsets[None, :-1] < n_window[start:stop, None]
        bins = lo_c + offsets[None, :-1]
        np.add.at(out, bins[valid], (p_w[start:stop, None] * probability)[valid])
    return out


def broaden_spectrum_per_bin_log_energy(
    *,
    spectrum_per_bin: Array1D,
    energy_edges_keV: Array1D,
    sigma_ln_energy: float,
) -> Array1D:
    """Apply thermal Doppler broadening to bin-integrated photon values.

    The photons of each source bin are treated as one line at the bin's
    arithmetic center ``E_c`` with Gaussian width ``sigma_E = sigma_ln_energy
    * E_c`` and are integrated exactly into the same bins with
    :func:`integrate_gaussian_lines_to_bins`. The input binning is the only
    positional uncertainty: no interpolation width is added, and a width far
    below the bin size reproduces the input. Photons broadened past the band
    edges are lost and the result is not renormalized. Bins whose center is
    non-positive are passed through unchanged.
    """
    spec = np.asarray(spectrum_per_bin, dtype=np.float64)
    if sigma_ln_energy <= 0.0:
        return spec.copy()
    if not np.isfinite(sigma_ln_energy):
        raise ValueError("sigma_ln_energy must be finite.")
    if spec.ndim != 1:
        raise ValueError("spectrum_per_bin must be 1D.")
    edges = _validated_bin_edges(energy_edges_keV)
    if edges.shape[0] != spec.shape[0] + 1:
        raise ValueError("energy_edges_keV shape is inconsistent with spectrum_per_bin.")
    if np.any(~np.isfinite(spec)):
        raise ValueError("spectrum_per_bin contains non-finite values.")

    centers = 0.5 * (edges[:-1] + edges[1:])
    positive = centers > 0.0
    out = np.where(positive, 0.0, spec)
    out += integrate_gaussian_lines_to_bins(
        line_energies_keV=centers[positive],
        line_photons=spec[positive],
        sigma_keV=float(sigma_ln_energy) * centers[positive],
        energy_edges_keV=edges,
    )
    return out


def broaden_line_photons_to_grid(values, source_edges, target_edges, sigma_relative):
    """Integrate Gaussian line profiles from a fine source grid into target bins.

    Each fine source bin is represented by its arithmetic center. The width
    is ``sigma_E / E = sigma_relative``. Escaped photons at the target band
    edges remain escaped and nothing is renormalized. This approximation
    requires source-grid refinement checks. Signed roundoff remains signed.
    """
    from iontenp.atomic_data.photon_grid import rebin_photons

    sigma_relative = float(sigma_relative)
    if not np.isfinite(sigma_relative) or sigma_relative < 0:
        raise ValueError("sigma_relative must be finite and nonnegative.")
    # Validate grids and values even on the broadened path.
    unbroadened = rebin_photons(values, source_edges, target_edges)
    if sigma_relative == 0:
        return unbroadened
    source = np.asarray(source_edges, dtype=np.float64)
    centers = 0.5 * (source[:-1] + source[1:])
    return integrate_gaussian_lines_to_bins(
        line_energies_keV=centers,
        line_photons=values,
        sigma_keV=sigma_relative * np.abs(centers),
        energy_edges_keV=target_edges,
    )


def thermal_broadening_record(
    apply_thermal_broadening: bool,
    thermal_broadening_ion_kt_keV_by_element: Mapping[str, float] | None,
) -> bool | dict[str, float]:
    """Return ``thermal_broadening`` in the form of the public argument, for metadata."""
    if apply_thermal_broadening and thermal_broadening_ion_kt_keV_by_element is not None:
        return {str(k): float(v) for k, v in thermal_broadening_ion_kt_keV_by_element.items()}
    return bool(apply_thermal_broadening)


__all__ = [
    "Array1D",
    "GAUSSIAN_TRUNCATION_SIGMA",
    "broaden_line_photons_to_grid",
    "broaden_spectrum_per_bin_log_energy",
    "integrate_gaussian_lines_to_bins",
    "thermal_broadening_record",
    "thermal_sigma_ln_energy",
]
