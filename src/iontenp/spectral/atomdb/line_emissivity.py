"""pyatomdb line-emissivity helpers for single plasma snapshots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pyatomdb.spectrum import NEISession

from iontenp.atomic_data.pyatomdb import PyAtomDBSessionManager
from iontenp.core import PlasmaSnapshot
from iontenp.spectral.atomdb.adapters import to_pyatomdb_snapshot_input
from iontenp.spectral.lines import (
    ELEMENT_LINE_COMPONENT_UNITS,
    RAW_PYATOMDB_LINE_UNITS,
    AtomDBLineTransition,
    SnapshotLineEmissivity,
)
from iontenp.spectral.normalization import PHYSICAL_VALUE_SCALE_CONVENTION

Array1D = npt.NDArray[np.float64]


def _scalar_from_pyatomdb(name: str, value: object) -> float:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != ():
        raise RuntimeError(f"pyatomdb returned non-scalar {name}: shape={arr.shape}.")
    resolved = float(arr)
    if not np.isfinite(resolved):
        raise RuntimeError(f"pyatomdb returned non-finite {name}.")
    return resolved


@dataclass
class PyAtomDBLineEmissivityEngine:
    """Evaluate AtomDB line emissivities for one plasma snapshot."""

    session_manager: PyAtomDBSessionManager

    def _session_for_transition(self, transition: AtomDBLineTransition) -> object:
        transition.validate()
        self.session_manager.ensure_version()
        z_nuclear = int(transition.Z)
        if self.session_manager.session is None or self.session_manager.session_supported_z != (
            z_nuclear,
        ):
            self.session_manager.session = NEISession(elements=[z_nuclear])
            self.session_manager.session_grid_key = None
            self.session_manager.session_supported_z = (z_nuclear,)
            self.session_manager.abund_norm_cache.clear()
        session = self.session_manager.session
        session.elements = [z_nuclear]
        return session

    def synthesize_snapshot_line_emissivity(
        self,
        *,
        snapshot: PlasmaSnapshot,
        transition: AtomDBLineTransition,
    ) -> SnapshotLineEmissivity:
        """Evaluate one AtomDB line for a frozen-ion-population snapshot."""
        with self.session_manager.activation_context():
            return self._synthesize_snapshot_line_emissivity_activated(
                snapshot=snapshot,
                transition=transition,
            )

    def _synthesize_snapshot_line_emissivity_activated(
        self,
        *,
        snapshot: PlasmaSnapshot,
        transition: AtomDBLineTransition,
    ) -> SnapshotLineEmissivity:
        transition.validate()
        payload = to_pyatomdb_snapshot_input(snapshot)
        z_nuclear = int(transition.Z)
        if z_nuclear not in payload.init_pop_by_z:
            raise ValueError(
                f"snapshot does not contain element {transition.element_symbol} (Z={z_nuclear})."
            )

        session = self._session_for_transition(transition)
        ret = session.return_line_emissivity(
            float(payload.electron_temperature_keV),
            0.0,
            z_nuclear,
            int(transition.z1),
            int(transition.upper_level),
            int(transition.lower_level),
            specunit="keV",
            teunit="keV",
            apply_aeff=False,
            apply_abund=False,
            log_interp=True,
            init_pop={z_nuclear: np.asarray(payload.init_pop_by_z[z_nuclear], dtype=np.float64)},
            freeze_ion_pop=True,
        )
        wavelength_A = _scalar_from_pyatomdb("wavelength", ret.get("wavelength"))
        energy_keV = _scalar_from_pyatomdb("energy", ret.get("energy"))
        kernel = _scalar_from_pyatomdb("epsilon", ret.get("epsilon"))
        if kernel < 0.0:
            raise RuntimeError("pyatomdb returned a negative line emissivity.")

        n_e_cm3 = float(payload.electron_density_cm3)
        n_element_cm3 = float(payload.element_density_cm3_by_z[z_nuclear])
        emissivity = float(kernel * n_e_cm3 * n_element_cm3)
        metadata = {
            "backend": "pyatomdb",
            "atomdb_version_requested": self.session_manager.atomdb_version,
            "atomdb_version_active": self.session_manager.switched_version,
            "raw_line_units": RAW_PYATOMDB_LINE_UNITS,
            "line_units": ELEMENT_LINE_COMPONENT_UNITS,
            "line_value_scale": 1.0,
            "line_value_scale_convention": PHYSICAL_VALUE_SCALE_CONVENTION,
            "density_scaling": "n_e_cm3*n_element_cm3",
            "abundance_reference_removed": True,
            "pyatomdb_apply_abund": False,
            "pyatomdb_freeze_ion_pop": True,
            "pyatomdb_tau_cm3_s": 0.0,
            "t_s": float(snapshot.t_s),
            "tau_cm3_s": float(snapshot.tau_cm3_s),
            "te_keV": float(payload.electron_temperature_keV),
            "ne_cm3": n_e_cm3,
            "n_element_cm3": n_element_cm3,
            **transition.metadata(),
        }
        out = SnapshotLineEmissivity(
            transition=transition,
            wavelength_A=wavelength_A,
            energy_keV=energy_keV,
            kernel_photons_cm3_s=kernel,
            emissivity_photons_cm3_s=emissivity,
            metadata=metadata,
        )
        out.validate()
        return out


__all__ = [
    "Array1D",
    "PyAtomDBLineEmissivityEngine",
]
