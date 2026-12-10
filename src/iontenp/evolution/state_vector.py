"""Packed ODE state-vector helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.plasma import PlasmaComposition

Array1D = npt.NDArray[np.float64]


@dataclass(frozen=True)
class StateVectorLayout:
    """Flat-vector layout for thermal and ionization state variables."""

    species_names: tuple[str, ...]
    n_thermal: int
    ion_fraction_slices: Mapping[str, slice]
    n_state: int


def state_layout_info(layout: StateVectorLayout) -> dict[str, object]:
    """Return a serializable layout description."""
    return {
        "species_names": tuple(layout.species_names),
        "n_thermal": int(layout.n_thermal),
        "n_state": int(layout.n_state),
        "ion_fraction_slices": {
            element: (int(fraction_slice.start), int(fraction_slice.stop))
            for element, fraction_slice in layout.ion_fraction_slices.items()
        },
    }


def build_state_vector_layout(
    composition: PlasmaComposition,
    include_ion_fractions: bool,
) -> StateVectorLayout:
    """Build layout for thermal block plus optional ion-fraction blocks."""
    n_thermal = len(composition.species_symbols)
    index = n_thermal
    ion_slices: dict[str, slice] = {}
    if include_ion_fractions:
        for element in composition.elements:
            width = element.atomic_number + 1
            ion_slices[element.symbol] = slice(index, index + width)
            index += width
    return StateVectorLayout(
        species_names=tuple(composition.species_symbols),
        n_thermal=n_thermal,
        ion_fraction_slices=ion_slices,
        n_state=index,
    )


def pack_state_vector(
    eps_erg_cm3: Array1D,
    ion_fractions: Mapping[str, Array1D],
    layout: StateVectorLayout,
) -> Array1D:
    """Pack structured state into one flat vector."""
    eps = np.asarray(eps_erg_cm3, dtype=np.float64)
    if eps.shape[0] != layout.n_thermal:
        raise ValueError(f"eps_erg_cm3 must have length {layout.n_thermal}.")
    y = np.zeros(layout.n_state, dtype=np.float64)
    y[: layout.n_thermal] = eps
    for element, fraction_slice in layout.ion_fraction_slices.items():
        if element not in ion_fractions:
            raise ValueError(f"Missing ion fractions for element {element!r}.")
        frac = np.asarray(ion_fractions[element], dtype=np.float64)
        expected = fraction_slice.stop - fraction_slice.start
        if frac.shape != (expected,):
            raise ValueError(f"ion_fractions[{element!r}] must have shape {(expected,)}.")
        if np.any(~np.isfinite(frac)):
            raise ValueError(f"ion_fractions[{element!r}] contains non-finite values.")
        y[fraction_slice] = frac
    return y


def unpack_state_vector(
    y: Array1D,
    layout: StateVectorLayout,
) -> tuple[Array1D, dict[str, Array1D]]:
    """Unpack flat state vector into thermal and ion-fraction blocks."""
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.shape[0] != layout.n_state:
        raise ValueError(f"state vector must have length {layout.n_state}.")
    eps = y_arr[: layout.n_thermal].copy()
    ion_fractions = {
        element: y_arr[fraction_slice].copy()
        for element, fraction_slice in layout.ion_fraction_slices.items()
    }
    return eps, ion_fractions


__all__ = [
    "Array1D",
    "StateVectorLayout",
    "build_state_vector_layout",
    "pack_state_vector",
    "state_layout_info",
    "unpack_state_vector",
]
