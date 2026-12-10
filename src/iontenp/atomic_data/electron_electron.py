"""Electron-electron bremsstrahlung interface, independent of the atomic database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.emissivity import _validated_energy_edges

Array1D = npt.NDArray[np.float64]
ELECTRON_ELECTRON_BREMSSTRAHLUNG_KERNEL_UNITS = "photons cm^3 s^-1 bin^-1"


@dataclass(frozen=True)
class ElectronElectronBremsstrahlungRequest:
    """Electron temperature and energy grid for a density-free e-e kernel."""

    electron_temperature_keV: float
    energy_edges_keV: Array1D

    def __post_init__(self) -> None:
        temperature = float(self.electron_temperature_keV)
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("electron_temperature_keV must be positive and finite.")
        object.__setattr__(self, "electron_temperature_keV", temperature)
        object.__setattr__(
            self,
            "energy_edges_keV",
            _validated_energy_edges(self.energy_edges_keV),
        )


@dataclass(frozen=True)
class ElectronElectronBremsstrahlungKernel:
    """Per-bin photon coefficient before multiplication by electron density squared."""

    energy_edges_keV: Array1D
    photon_emissivity_coefficient: Array1D
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        edges = _validated_energy_edges(self.energy_edges_keV)
        values = np.asarray(self.photon_emissivity_coefficient, dtype=np.float64)
        expected = (edges.size - 1,)
        if values.shape != expected:
            raise ValueError(
                f"photon_emissivity_coefficient must have shape {expected}, got {values.shape}."
            )
        if np.any(~np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(
                "photon_emissivity_coefficient must contain non-negative finite values."
            )
        object.__setattr__(self, "energy_edges_keV", edges)
        object.__setattr__(self, "photon_emissivity_coefficient", values.copy())
        object.__setattr__(self, "metadata", dict(self.metadata))


class ElectronElectronBremsstrahlungProvider(Protocol):
    """Return a density-free electron-electron bremsstrahlung kernel."""

    def evaluate_electron_electron_bremsstrahlung(
        self,
        request: ElectronElectronBremsstrahlungRequest,
    ) -> ElectronElectronBremsstrahlungKernel:
        """Evaluate one e-e bremsstrahlung request."""
        ...


__all__ = [
    "ELECTRON_ELECTRON_BREMSSTRAHLUNG_KERNEL_UNITS",
    "ElectronElectronBremsstrahlungKernel",
    "ElectronElectronBremsstrahlungProvider",
    "ElectronElectronBremsstrahlungRequest",
]
