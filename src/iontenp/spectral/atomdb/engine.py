"""pyatomdb engine for single-snapshot spectral synthesis in iontenp.spectral."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.electron_electron import (
    ElectronElectronBremsstrahlungProvider,
    ElectronElectronBremsstrahlungRequest,
)
from iontenp.atomic_data.emissivity import ElementPhotonEmissivityRequest
from iontenp.atomic_data.pyatomdb import (
    PyAtomDBElectronElectronBremsstrahlungProvider,
    PyAtomDBPhotonEmissivityProvider,
    PyAtomDBSessionManager,
)
from iontenp.core import PlasmaSnapshot
from iontenp.spectral.atomdb.adapters import PyAtomDBSnapshotInput, to_pyatomdb_snapshot_input
from iontenp.spectral.broadening import (
    broaden_spectrum_per_bin_log_energy,
    thermal_broadening_record,
    thermal_sigma_ln_energy,
)
from iontenp.spectral.models import ElementSpectrum, SnapshotSpectrum
from iontenp.spectral.normalization import VOLUME_EMISSIVITY_METADATA

Array1D = npt.NDArray[np.float64]


@dataclass
class PyAtomDBSnapshotSpectrumEngine:
    """Compute single-snapshot decomposed spectra using a shared NEISession."""

    session_manager: PyAtomDBSessionManager
    electron_electron_provider: ElectronElectronBremsstrahlungProvider | None = None

    @staticmethod
    def validate_energy_edges(energy_edges_keV: npt.ArrayLike) -> Array1D:
        """Return a finite, strictly increasing one-dimensional keV grid."""
        edges = np.asarray(energy_edges_keV, dtype=np.float64)
        if edges.ndim != 1:
            raise ValueError("energy_edges_keV must be 1D.")
        if edges.shape[0] < 2:
            raise ValueError("energy_edges_keV must contain at least 2 edges.")
        if np.any(~np.isfinite(edges)):
            raise ValueError("energy_edges_keV contains non-finite values.")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("energy_edges_keV must be strictly increasing.")
        return edges

    def _element_components_per_bin(
        self,
        *,
        payload: PyAtomDBSnapshotInput,
        element,
        energy_edges_keV: Array1D,
    ) -> tuple[Array1D, Array1D, Array1D]:
        z_nuclear = int(element.atomic_number)
        n_e_cm3 = float(payload.electron_density_cm3)
        n_element_cm3 = float(payload.element_density_cm3_by_z[z_nuclear])
        if not np.isfinite(n_element_cm3) or n_element_cm3 <= 0.0:
            raise ValueError(
                f"payload.element_density_cm3_by_z[{z_nuclear}] must be positive and finite."
            )

        request = ElementPhotonEmissivityRequest(
            element_symbol=element.symbol,
            electron_temperature_keV=float(payload.electron_temperature_keV),
            ion_fractions=np.asarray(payload.init_pop_by_z[z_nuclear], dtype=np.float64),
            energy_edges_keV=energy_edges_keV,
        )
        kernel = PyAtomDBPhotonEmissivityProvider(
            self.session_manager
        ).evaluate_element_photon_emissivity_activated(request)
        continuum, line_per_bin, pseudo_per_bin = kernel.require_components()

        ion_kt_keV = float(payload.ion_temperature_keV_by_z[z_nuclear])
        if ion_kt_keV > 0.0:
            sigma_ln = thermal_sigma_ln_energy(
                element=element.symbol,
                ion_kt_keV=ion_kt_keV,
            )
            if sigma_ln > 0.0:
                line_per_bin = broaden_spectrum_per_bin_log_energy(
                    spectrum_per_bin=line_per_bin,
                    energy_edges_keV=energy_edges_keV,
                    sigma_ln_energy=sigma_ln,
                )
                pseudo_per_bin = broaden_spectrum_per_bin_log_energy(
                    spectrum_per_bin=pseudo_per_bin,
                    energy_edges_keV=energy_edges_keV,
                    sigma_ln_energy=sigma_ln,
                )

        # Volume emissivity: the per-ion kernel times n_e n_Z.
        density_product = n_e_cm3 * n_element_cm3
        components = []
        for values in (continuum, line_per_bin, pseudo_per_bin):
            arr = np.asarray(values, dtype=np.float64)
            if np.any(~np.isfinite(arr)):
                raise ValueError("pyatomdb returned non-finite spectral values.")
            components.append(arr * density_product)
        return components[0], components[1], components[2]

    @staticmethod
    def _payload_with_broadening_override(
        payload: PyAtomDBSnapshotInput,
        *,
        apply_thermal_broadening: bool,
        thermal_broadening_ion_kt_keV_by_element: Mapping[str, float] | None,
        snapshot: PlasmaSnapshot,
    ) -> PyAtomDBSnapshotInput:
        if not apply_thermal_broadening:
            return replace(
                payload,
                ion_temperature_keV_by_z={z_nuclear: 0.0 for z_nuclear in payload.elements},
            )
        if thermal_broadening_ion_kt_keV_by_element is None:
            return payload

        ion_temperature_keV_by_z = dict(payload.ion_temperature_keV_by_z)
        symbol_to_z = {element.symbol: int(element.atomic_number) for element in snapshot.elements}
        for symbol, ion_kt_keV in thermal_broadening_ion_kt_keV_by_element.items():
            if symbol not in symbol_to_z:
                raise ValueError(
                    f"thermal_broadening_ion_kt_keV_by_element contains unknown element {symbol!r}."
                )
            value = float(ion_kt_keV)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"thermal_broadening_ion_kt_keV_by_element[{symbol!r}] must be finite and >= 0."
                )
            ion_temperature_keV_by_z[symbol_to_z[symbol]] = value
        return replace(payload, ion_temperature_keV_by_z=ion_temperature_keV_by_z)

    def synthesize_snapshot_spectrum(
        self,
        *,
        snapshot: PlasmaSnapshot,
        energy_edges_keV: npt.ArrayLike,
        include_eebrems: bool = False,
        apply_thermal_broadening: bool = False,
        thermal_broadening_ion_kt_keV_by_element: Mapping[str, float] | None = None,
    ) -> SnapshotSpectrum:
        """Synthesize one decomposed snapshot spectrum under one AtomDB activation."""
        provider = PyAtomDBPhotonEmissivityProvider(self.session_manager)
        with provider.activation_context():
            return self._synthesize_snapshot_spectrum_activated(
                snapshot=snapshot,
                energy_edges_keV=energy_edges_keV,
                include_eebrems=include_eebrems,
                apply_thermal_broadening=apply_thermal_broadening,
                thermal_broadening_ion_kt_keV_by_element=(thermal_broadening_ion_kt_keV_by_element),
            )

    def _synthesize_snapshot_spectrum_activated(
        self,
        *,
        snapshot: PlasmaSnapshot,
        energy_edges_keV: npt.ArrayLike,
        include_eebrems: bool = False,
        apply_thermal_broadening: bool = False,
        thermal_broadening_ion_kt_keV_by_element: Mapping[str, float] | None = None,
    ) -> SnapshotSpectrum:
        edges = self.validate_energy_edges(energy_edges_keV)
        payload = self._payload_with_broadening_override(
            to_pyatomdb_snapshot_input(snapshot),
            apply_thermal_broadening=apply_thermal_broadening,
            thermal_broadening_ion_kt_keV_by_element=thermal_broadening_ion_kt_keV_by_element,
            snapshot=snapshot,
        )
        by_element: dict[str, ElementSpectrum] = {}

        for element in snapshot.elements:
            continuum, line, pseudocontinuum = self._element_components_per_bin(
                payload=payload,
                element=element,
                energy_edges_keV=edges,
            )
            by_element[element.symbol] = ElementSpectrum(
                element=element,
                energy_edges_keV=edges,
                continuum=continuum,
                line=line,
                pseudocontinuum=pseudocontinuum,
            )

        electron_electron_bremsstrahlung = None
        if include_eebrems:
            provider = self.electron_electron_provider
            if provider is None:
                provider = PyAtomDBElectronElectronBremsstrahlungProvider(self.session_manager)
            request = ElectronElectronBremsstrahlungRequest(
                electron_temperature_keV=float(payload.electron_temperature_keV),
                energy_edges_keV=edges,
            )
            if isinstance(
                provider,
                PyAtomDBElectronElectronBremsstrahlungProvider,
            ):
                kernel = provider.evaluate_electron_electron_bremsstrahlung_activated(request)
            else:
                kernel = provider.evaluate_electron_electron_bremsstrahlung(request)
            electron_electron_bremsstrahlung = np.asarray(
                kernel.photon_emissivity_coefficient * float(payload.electron_density_cm3) ** 2,
                dtype=np.float64,
            )

        out = SnapshotSpectrum(
            composition=snapshot.composition,
            energy_edges_keV=edges,
            by_element=by_element,
            electron_electron_bremsstrahlung=electron_electron_bremsstrahlung,
            ne_cm3=float(payload.electron_density_cm3),
            metadata={
                "backend": "pyatomdb",
                "atomic_data": f"atomdb:{self.session_manager.switched_version}",
                "include_eebrems": bool(include_eebrems),
                "thermal_broadening": thermal_broadening_record(
                    apply_thermal_broadening, thermal_broadening_ion_kt_keV_by_element
                ),
                **VOLUME_EMISSIVITY_METADATA,
                "t_s": float(snapshot.t_s),
                "tau_cm3_s": float(snapshot.tau_cm3_s),
                "te_keV": float(payload.electron_temperature_keV),
                "ne_cm3": float(payload.electron_density_cm3),
            },
        )
        out.validate()
        return out


__all__ = ["Array1D", "PyAtomDBSnapshotSpectrumEngine"]
