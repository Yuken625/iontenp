"""Elemental photon-emissivity interface, independent of the atomic database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np
import numpy.typing as npt

from iontenp.core import get_element

Array1D = npt.NDArray[np.float64]
ION_FRACTION_RTOL = 1.0e-8
ION_FRACTION_ATOL = 1.0e-12
PHOTON_EMISSIVITY_KERNEL_UNITS = "photons cm^3 s^-1 bin^-1"


class AtomicDataCapabilityError(RuntimeError):
    """Raised when an atomic-data provider lacks a required physical component."""


def _validated_energy_edges(energy_edges_keV: npt.ArrayLike) -> Array1D:
    edges = np.asarray(energy_edges_keV, dtype=np.float64)
    if edges.ndim != 1:
        raise ValueError("energy_edges_keV must be 1D.")
    if edges.size < 2:
        raise ValueError("energy_edges_keV must contain at least 2 edges.")
    if np.any(~np.isfinite(edges)):
        raise ValueError("energy_edges_keV contains non-finite values.")
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("energy_edges_keV must be strictly increasing.")
    return edges.copy()


@dataclass(frozen=True)
class ElementPhotonEmissivityRequest:
    """Physical inputs for one abundance-free elemental emissivity kernel."""

    element_symbol: str
    electron_temperature_keV: float
    ion_fractions: Array1D
    energy_edges_keV: Array1D

    def __post_init__(self) -> None:
        """Validate the physical input without clipping or renormalizing it."""
        element = get_element(str(self.element_symbol))
        te_keV = float(self.electron_temperature_keV)
        if not np.isfinite(te_keV) or te_keV <= 0.0:
            raise ValueError("electron_temperature_keV must be positive and finite.")

        fractions = np.asarray(self.ion_fractions, dtype=np.float64)
        expected_shape = (int(element.atomic_number) + 1,)
        if fractions.shape != expected_shape:
            raise ValueError(
                f"ion_fractions for {element.symbol} must have shape {expected_shape}, "
                f"got {fractions.shape}."
            )
        if np.any(~np.isfinite(fractions)) or np.any(fractions < 0.0):
            raise ValueError("ion_fractions must contain non-negative finite values.")
        total = float(np.sum(fractions))
        if not np.isclose(
            total,
            1.0,
            rtol=ION_FRACTION_RTOL,
            atol=ION_FRACTION_ATOL,
        ):
            raise ValueError(f"ion_fractions must sum to 1.0, got {total}.")

        object.__setattr__(self, "element_symbol", element.symbol)
        object.__setattr__(self, "electron_temperature_keV", te_keV)
        object.__setattr__(self, "ion_fractions", fractions.copy())
        object.__setattr__(
            self,
            "energy_edges_keV",
            _validated_energy_edges(self.energy_edges_keV),
        )


@dataclass(frozen=True)
class ElementPhotonEmissivityKernel:
    """Abundance-free elemental photon-emissivity coefficients per energy bin."""

    element_symbol: str
    energy_edges_keV: Array1D
    total: Array1D
    continuum: Array1D | None = None
    line: Array1D | None = None
    pseudocontinuum: Array1D | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate component arrays without imposing backend decomposition."""
        element = get_element(str(self.element_symbol))
        edges = _validated_energy_edges(self.energy_edges_keV)
        n_bin = edges.size - 1

        if self.total is None:
            raise ValueError("total photon-emissivity kernel is required.")
        validated: dict[str, Array1D | None] = {}
        for name in ("total", "continuum", "line", "pseudocontinuum"):
            value = getattr(self, name)
            if value is None:
                validated[name] = None
                continue
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (n_bin,):
                raise ValueError(f"{name} must have shape {(n_bin,)}, got {array.shape}.")
            if np.any(~np.isfinite(array)):
                raise ValueError(f"{name} contains non-finite values.")
            validated[name] = array.copy()

        object.__setattr__(self, "element_symbol", element.symbol)
        object.__setattr__(self, "energy_edges_keV", edges)
        for name, value in validated.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def require_components(self) -> tuple[Array1D, Array1D, Array1D]:
        """Return the three decomposed components or raise a capability error."""
        if self.continuum is None or self.line is None or self.pseudocontinuum is None:
            raise AtomicDataCapabilityError(
                "The selected atomic-data provider does not expose continuum, "
                "line, and pseudocontinuum components required by this workflow."
            )
        return self.continuum, self.line, self.pseudocontinuum


class ElementPhotonEmissivityProvider(Protocol):
    """Return one elemental photon-emissivity kernel from any atomic database."""

    def evaluate_element_photon_emissivity(
        self,
        request: ElementPhotonEmissivityRequest,
    ) -> ElementPhotonEmissivityKernel:
        """Evaluate one elemental photon-emissivity request."""
        ...


__all__ = [
    "Array1D",
    "AtomicDataCapabilityError",
    "ElementPhotonEmissivityKernel",
    "ElementPhotonEmissivityProvider",
    "ElementPhotonEmissivityRequest",
    "PHOTON_EMISSIVITY_KERNEL_UNITS",
]
