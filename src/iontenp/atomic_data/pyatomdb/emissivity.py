"""Elemental photon-emissivity kernels from PyAtomDB."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from iontenp.atomic_data.emissivity import (
    PHOTON_EMISSIVITY_KERNEL_UNITS,
    AtomicDataCapabilityError,
    ElementPhotonEmissivityKernel,
    ElementPhotonEmissivityRequest,
)
from iontenp.atomic_data.pyatomdb.session import PyAtomDBSessionManager
from iontenp.core import get_element


@dataclass
class PyAtomDBPhotonEmissivityProvider:
    """Convert PyAtomDB raw spectra into abundance-free elemental kernels."""

    session_manager: PyAtomDBSessionManager

    @contextmanager
    def activation_context(self) -> Iterator[None]:
        """Hold one concrete AtomDB version active for a batch of requests."""
        with self.session_manager.activation_context():
            yield

    @staticmethod
    def _run_component(
        *,
        session: object,
        flag_name: str,
        te_keV: float,
        init_pop: Mapping[int, np.ndarray],
    ) -> np.ndarray:
        setattr(session, flag_name, True)
        try:
            return np.asarray(
                session.return_spectrum(
                    Te=float(te_keV),
                    tau=0.0,
                    init_pop=init_pop,
                    teunit="keV",
                    freeze_ion_pop=True,
                ),
                dtype=np.float64,
            )
        finally:
            setattr(session, flag_name, False)

    def evaluate_element_photon_emissivity(
        self,
        request: ElementPhotonEmissivityRequest,
    ) -> ElementPhotonEmissivityKernel:
        """Evaluate one request while holding the selected AtomDB version active."""
        with self.activation_context():
            return self.evaluate_element_photon_emissivity_activated(request)

    def evaluate_element_photon_emissivity_activated(
        self,
        request: ElementPhotonEmissivityRequest,
    ) -> ElementPhotonEmissivityKernel:
        """Evaluate one request inside an existing activation context."""
        if self.session_manager.include_eebrems:
            raise AtomicDataCapabilityError(
                "include_eebrems=True is not supported for an element-decomposed "
                "photon-emissivity kernel."
            )

        element = get_element(request.element_symbol)
        z_nuclear = int(element.atomic_number)
        edges = request.energy_edges_keV
        session = self.session_manager.session_for(edges)
        self.session_manager.activate_single_element(session, z_nuclear=z_nuclear)

        previous_flags = {
            "do_eebrems": bool(getattr(session, "do_eebrems", False)),
            "docont": bool(getattr(session, "docont", False)),
            "dolines": bool(getattr(session, "dolines", False)),
            "dopseudo": bool(getattr(session, "dopseudo", False)),
        }
        init_pop = {z_nuclear: np.asarray(request.ion_fractions, dtype=np.float64)}
        try:
            session.do_eebrems = False
            session.docont = False
            session.dolines = False
            session.dopseudo = False
            continuum = self._run_component(
                session=session,
                flag_name="docont",
                te_keV=request.electron_temperature_keV,
                init_pop=init_pop,
            )
            line = self._run_component(
                session=session,
                flag_name="dolines",
                te_keV=request.electron_temperature_keV,
                init_pop=init_pop,
            )
            pseudocontinuum = self._run_component(
                session=session,
                flag_name="dopseudo",
                te_keV=request.electron_temperature_keV,
                init_pop=init_pop,
            )
        finally:
            for name, value in previous_flags.items():
                setattr(session, name, value)

        n_bin = edges.size - 1
        for name, values in (
            ("continuum", continuum),
            ("line", line),
            ("pseudocontinuum", pseudocontinuum),
        ):
            if values.shape != (n_bin,):
                raise RuntimeError(
                    f"pyatomdb returned invalid shape for {element.symbol} {name}: "
                    f"expected {(n_bin,)}, got {values.shape}."
                )
            if np.any(~np.isfinite(values)):
                raise RuntimeError(
                    f"pyatomdb returned non-finite values for {element.symbol} {name}."
                )

        abundance = self.session_manager.abundance_norm(
            z_nuclear=z_nuclear,
            energy_edges_keV=edges,
        )
        continuum = np.asarray(continuum / abundance, dtype=np.float64)
        line = np.asarray(line / abundance, dtype=np.float64)
        pseudocontinuum = np.asarray(pseudocontinuum / abundance, dtype=np.float64)
        total = continuum + line + pseudocontinuum
        return ElementPhotonEmissivityKernel(
            element_symbol=element.symbol,
            energy_edges_keV=edges,
            total=total,
            continuum=continuum,
            line=line,
            pseudocontinuum=pseudocontinuum,
            metadata={
                "backend": "pyatomdb",
                "atomdb_version_requested": self.session_manager.atomdb_version,
                "atomdb_version_active": self.session_manager.switched_version,
                "kernel_units": PHOTON_EMISSIVITY_KERNEL_UNITS,
                "abundance_reference_removed": True,
                "density_scaling": "none",
            },
        )


__all__ = ["PyAtomDBPhotonEmissivityProvider"]
