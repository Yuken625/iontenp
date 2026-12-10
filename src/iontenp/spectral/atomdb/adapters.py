"""Conversion of plasma snapshots to the inputs PyAtomDB expects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from iontenp.core import PlasmaSnapshot

Array1D = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PyAtomDBSnapshotInput:
    """pyatomdb-native plasma payload for one sampled state."""

    elements: tuple[int, ...]
    init_pop_by_z: dict[int, Array1D]
    electron_temperature_keV: float
    electron_density_cm3: float
    element_density_cm3_by_z: dict[int, float]
    ion_temperature_keV_by_z: dict[int, float]


def _normalized_init_pop(snapshot: PlasmaSnapshot, *, symbol: str, z_nuclear: int) -> Array1D:
    frac = np.asarray(snapshot.ion_fractions[symbol], dtype=np.float64)
    if frac.ndim != 1:
        raise ValueError(f"ion_fraction for element {symbol!r} must be 1D.")
    if frac.shape[0] != z_nuclear + 1:
        raise ValueError(
            f"ion_fraction for element {symbol!r} has length {frac.shape[0]}, "
            f"expected {z_nuclear + 1}."
        )
    if np.any(~np.isfinite(frac)) or np.any(frac < 0.0):
        raise ValueError(f"ion_fraction for element {symbol!r} contains invalid values.")
    total = float(np.sum(frac))
    if total <= 0.0:
        raise ValueError(f"ion_fraction for element {symbol!r} has non-positive total.")
    return frac / total


def to_pyatomdb_snapshot_input(snapshot: PlasmaSnapshot) -> PyAtomDBSnapshotInput:
    """Convert one sampled plasma state into pyatomdb element/population payloads."""
    elements = tuple(element.atomic_number for element in snapshot.elements)
    init_pop_by_z = {
        element.atomic_number: _normalized_init_pop(
            snapshot,
            symbol=element.symbol,
            z_nuclear=element.atomic_number,
        )
        for element in snapshot.elements
    }
    electron_temperature_keV = float(snapshot.kt_keV["e"])
    electron_density_cm3 = float(snapshot.ne_cm3)
    if not np.isfinite(electron_temperature_keV) or electron_temperature_keV <= 0.0:
        raise ValueError("snapshot.kt_keV['e'] must be positive and finite.")
    if not np.isfinite(electron_density_cm3) or electron_density_cm3 <= 0.0:
        raise ValueError("snapshot.ne_cm3 must be positive and finite.")

    element_density_cm3_by_z = {
        element.atomic_number: float(snapshot.density_cm3[element.symbol])
        for element in snapshot.elements
    }
    ion_temperature_keV_by_z = {
        element.atomic_number: float(snapshot.kt_keV[element.symbol])
        for element in snapshot.elements
    }
    for z_nuclear, n_i_cm3 in element_density_cm3_by_z.items():
        if not np.isfinite(n_i_cm3) or n_i_cm3 <= 0.0:
            raise ValueError(
                f"snapshot element density for Z={z_nuclear} must be positive and finite."
            )
    for z_nuclear, ion_temperature_keV in ion_temperature_keV_by_z.items():
        if not np.isfinite(ion_temperature_keV) or ion_temperature_keV <= 0.0:
            raise ValueError(
                f"snapshot ion temperature for Z={z_nuclear} must be positive and finite."
            )

    return PyAtomDBSnapshotInput(
        elements=elements,
        init_pop_by_z=init_pop_by_z,
        electron_temperature_keV=electron_temperature_keV,
        electron_density_cm3=electron_density_cm3,
        element_density_cm3_by_z=element_density_cm3_by_z,
        ion_temperature_keV_by_z=ion_temperature_keV_by_z,
    )


__all__ = [
    "PyAtomDBSnapshotInput",
    "to_pyatomdb_snapshot_input",
]
