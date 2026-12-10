"""Line-emissivity result models for AtomDB transitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from iontenp.core import get_element_table

RAW_PYATOMDB_LINE_UNITS = "photons cm^3 s^-1"
ELEMENT_LINE_KERNEL_NORMALIZED_UNITS = "photons cm^3 s^-1"
ELEMENT_LINE_COMPONENT_UNITS = "photons cm^-3 s^-1"


def _positive_int(name: str, value: int) -> int:
    resolved = int(value)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def _finite_nonnegative(name: str, value: float) -> float:
    resolved = float(value)
    if not np.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.")
    return resolved


def _finite_positive(name: str, value: float) -> float:
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.")
    return resolved


def _element_symbol_for_z(z_nuclear: int) -> str:
    for symbol, element in get_element_table().items():
        if int(element.atomic_number) == int(z_nuclear):
            return symbol
    raise KeyError(f"Unsupported atomic number Z={z_nuclear}.")


@dataclass(frozen=True)
class AtomDBLineTransition:
    """AtomDB line transition identified by pyatomdb level indices.

    Parameters
    ----------
    Z
        Nuclear charge of the element.
    z1
        AtomDB ion index, equal to ion charge plus one.
    upper_level, lower_level
        AtomDB upper and lower level indices for the transition.
    label
        Optional human-readable label used in plots and metadata.
    """

    Z: int
    z1: int
    upper_level: int
    lower_level: int
    label: str | None = None

    def validate(self) -> None:
        """Validate AtomDB ion and level indices for a supported element."""
        z_nuclear = _positive_int("Z", self.Z)
        z1 = _positive_int("z1", self.z1)
        upper = _positive_int("upper_level", self.upper_level)
        lower = _positive_int("lower_level", self.lower_level)
        if z1 > z_nuclear + 1:
            raise ValueError("z1 must be <= Z + 1.")
        if upper <= lower:
            raise ValueError("upper_level must be larger than lower_level.")
        _element_symbol_for_z(z_nuclear)
        if self.label is not None and not str(self.label).strip():
            raise ValueError("label must be non-empty when supplied.")

    @property
    def element_symbol(self) -> str:
        """Return the element symbol corresponding to ``Z``."""
        self.validate()
        return _element_symbol_for_z(int(self.Z))

    @property
    def display_label(self) -> str:
        """Return the supplied label or a deterministic transition label."""
        self.validate()
        if self.label is not None:
            return str(self.label)
        return (
            f"{self.element_symbol} z1={int(self.z1)} "
            f"{int(self.upper_level)}->{int(self.lower_level)}"
        )

    def metadata(self) -> dict[str, object]:
        """Return serializable transition identity metadata."""
        self.validate()
        return {
            "line_element": self.element_symbol,
            "line_Z": int(self.Z),
            "line_z1": int(self.z1),
            "line_upper_level": int(self.upper_level),
            "line_lower_level": int(self.lower_level),
            "line_label": self.display_label,
            "line_identifier": "atomdb_Z_z1_upper_lower",
        }


@dataclass(frozen=True)
class SnapshotLineEmissivity:
    """Line emissivity evaluated for one plasma snapshot."""

    transition: AtomDBLineTransition
    wavelength_A: float
    energy_keV: float
    kernel_photons_cm3_s: float
    emissivity_photons_cm3_s: float
    metadata: Mapping[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate transition identity, energy, wavelength, and emissivities."""
        self.transition.validate()
        _finite_positive("wavelength_A", self.wavelength_A)
        _finite_positive("energy_keV", self.energy_keV)
        _finite_nonnegative("kernel_photons_cm3_s", self.kernel_photons_cm3_s)
        _finite_nonnegative(
            "emissivity_photons_cm3_s",
            self.emissivity_photons_cm3_s,
        )


__all__ = [
    "AtomDBLineTransition",
    "ELEMENT_LINE_COMPONENT_UNITS",
    "ELEMENT_LINE_KERNEL_NORMALIZED_UNITS",
    "RAW_PYATOMDB_LINE_UNITS",
    "SnapshotLineEmissivity",
]
