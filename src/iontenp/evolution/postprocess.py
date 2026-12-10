"""Post-processing helpers for evolution solver outputs."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import ERG_PER_KEV
from iontenp.core.plasma import PlasmaComposition
from iontenp.core.result import EvolutionResult
from iontenp.evolution.state import electron_density_cm3_from_ion_fractions

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]


def map_species_series(values: Array2D, species_names: tuple[str, ...]) -> dict[str, Array1D]:
    """Map ``(n_t, n_species)`` arrays to per-species dictionaries."""
    return {name: values[:, idx] for idx, name in enumerate(species_names)}


def temperature_history_keV(eps_hist: Array2D, density_hist: Array2D) -> Array2D:
    """Convert internal-energy-density history to kT history."""
    return ((2.0 / 3.0) * (eps_hist / np.maximum(density_hist, 1e-60)) / ERG_PER_KEV).astype(
        np.float64
    )


def density_history_from_ion_fractions(
    *,
    base_basis: PlasmaComposition,
    ion_hist: Mapping[str, Array2D],
) -> tuple[Array2D, Array1D]:
    """Compute species density and electron density histories."""
    first = next(iter(ion_hist.values()), None)
    n_t = 0 if first is None else int(first.shape[0])
    n_hist = np.zeros((n_t, len(base_basis.species_symbols)), dtype=np.float64)
    ne_hist = np.zeros(n_t, dtype=np.float64)
    for i in range(n_t):
        ion_i = {element: ion_hist[element][i] for element in base_basis.element_symbols}
        ne_hist[i] = electron_density_cm3_from_ion_fractions(base_basis, ion_i)
        n_hist[i] = np.concatenate(([ne_hist[i]], base_basis.ion_densities_cm3)).astype(np.float64)
    return n_hist, ne_hist


def build_evolution_result(
    *,
    t_s: Array1D,
    tau_cm3_s: Array1D,
    composition: PlasmaComposition,
    eps_hist: Array2D,
    density_hist: Array2D,
    species_names: tuple[str, ...],
    ion_fractions: Mapping[str, Array2D],
    state_vector: Array2D | None,
    state_layout: Mapping[str, object],
    meta: Mapping[str, object],
    diagnostics: Mapping[str, Array1D] | None = None,
) -> EvolutionResult:
    """Build and validate an :class:`EvolutionResult`."""
    kt_hist = temperature_history_keV(eps_hist, density_hist)
    result = EvolutionResult(
        t_s=np.asarray(t_s, dtype=np.float64),
        tau_cm3_s=np.asarray(tau_cm3_s, dtype=np.float64),
        composition=composition,
        density_cm3=map_species_series(np.asarray(density_hist, dtype=np.float64), species_names),
        kt_keV=map_species_series(kt_hist, species_names),
        eps_erg_cm3=map_species_series(np.asarray(eps_hist, dtype=np.float64), species_names),
        ion_fractions=ion_fractions,
        diagnostics={} if diagnostics is None else dict(diagnostics),
        state_vector=None if state_vector is None else np.asarray(state_vector, dtype=np.float64),
        state_layout=state_layout,
        meta=meta,
    )
    result.validate()
    return result


__all__ = [
    "Array1D",
    "Array2D",
    "build_evolution_result",
    "density_history_from_ion_fractions",
    "temperature_history_keV",
]
