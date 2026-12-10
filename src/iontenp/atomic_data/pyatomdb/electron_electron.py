"""Electron-electron bremsstrahlung from PyAtomDB."""

from __future__ import annotations

import numpy as np

from iontenp.atomic_data.electron_electron import (
    ELECTRON_ELECTRON_BREMSSTRAHLUNG_KERNEL_UNITS,
    ElectronElectronBremsstrahlungKernel,
    ElectronElectronBremsstrahlungRequest,
)
from iontenp.atomic_data.pyatomdb.session import PyAtomDBSessionManager


def calc_ee_brems_spec(*args, **kwargs):
    """Call the PyAtomDB per-bin e-e kernel through a narrow test seam."""
    from pyatomdb.spectrum import calc_ee_brems_spec as pyatomdb_calc_ee_brems_spec

    return pyatomdb_calc_ee_brems_spec(*args, **kwargs)


class PyAtomDBElectronElectronBremsstrahlungProvider:
    """Evaluate ``calc_ee_brems_spec`` at unit electron density."""

    def __init__(self, session_manager: PyAtomDBSessionManager):
        self.session_manager = session_manager

    def evaluate_electron_electron_bremsstrahlung(
        self,
        request: ElectronElectronBremsstrahlungRequest,
    ) -> ElectronElectronBremsstrahlungKernel:
        with self.session_manager.activation_context():
            return self.evaluate_electron_electron_bremsstrahlung_activated(request)

    def evaluate_electron_electron_bremsstrahlung_activated(
        self,
        request: ElectronElectronBremsstrahlungRequest,
    ) -> ElectronElectronBremsstrahlungKernel:
        """Evaluate while the caller holds the matching AtomDB activation."""
        values = calc_ee_brems_spec(
            np.asarray(request.energy_edges_keV, dtype=np.float64),
            float(request.electron_temperature_keV),
            1.0,
            teunit="keV",
        )
        return ElectronElectronBremsstrahlungKernel(
            energy_edges_keV=request.energy_edges_keV,
            photon_emissivity_coefficient=np.asarray(values, dtype=np.float64),
            metadata={
                "backend": "pyatomdb",
                "atomdb_version_requested": self.session_manager.atomdb_version,
                "atomdb_version_active": self.session_manager.switched_version,
                "kernel_units": ELECTRON_ELECTRON_BREMSSTRAHLUNG_KERNEL_UNITS,
                "density_scaling": "none",
                "pyatomdb_density_cm3": 1.0,
            },
        )


__all__ = [
    "PyAtomDBElectronElectronBremsstrahlungProvider",
    "calc_ee_brems_spec",
]
