"""Snapshot spectral synthesis."""

from __future__ import annotations

from typing import Iterable, Iterator, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data import SpectralAtomicData
from iontenp.core import EvolutionResult, PlasmaSnapshot
from iontenp.spectral.atomdb.engine import PyAtomDBSnapshotSpectrumEngine
from iontenp.spectral.models import SnapshotSpectrum

ThermalBroadening = bool | Mapping[str, float]


def thermal_broadening_settings(
    thermal_broadening: ThermalBroadening,
) -> tuple[bool, dict[str, float] | None]:
    """Translate the public ``thermal_broadening`` argument.

    ``False`` leaves lines unbroadened, ``True`` broadens them with each
    element's ion temperature of the sampled state, and a mapping
    ``{element: kT_keV}`` broadens them with those temperatures for the listed
    elements and the sampled ion temperature for the others.
    """
    if isinstance(thermal_broadening, bool):
        return thermal_broadening, None
    if isinstance(thermal_broadening, Mapping):
        return True, {str(symbol): float(value) for symbol, value in thermal_broadening.items()}
    raise TypeError("thermal_broadening must be True, False, or a mapping {element: kT_keV}.")


def _engine(atomic_data: SpectralAtomicData):
    if not isinstance(atomic_data, SpectralAtomicData):
        raise TypeError("atomic_data must be a SpectralAtomicData.")
    family = atomic_data.database.family
    if family == "spex":
        from iontenp.atomic_data.optional_backends import import_spex_module

        SpexSnapshotSpectrumEngine = import_spex_module(
            "iontenp.spectral.spex"
        ).SpexSnapshotSpectrumEngine
        provider = atomic_data.element_photon_emissivity_provider
        if getattr(provider, "release", None) != atomic_data.database.release:
            raise ValueError("SPEX provider and context release differ.")
        return SpexSnapshotSpectrumEngine(provider=provider)
    if family != "atomdb":
        raise NotImplementedError(f"No spectral adapter is implemented for {family!r}.")
    return PyAtomDBSnapshotSpectrumEngine(
        session_manager=atomic_data.require_pyatomdb_session_manager(),
        electron_electron_provider=atomic_data.electron_electron_bremsstrahlung_provider,
    )


def _synthesize_spectra(
    snapshots: Iterable[PlasmaSnapshot],
    energy_edges_keV: npt.ArrayLike,
    *,
    atomic_data: SpectralAtomicData,
    include_eebrems: bool = False,
    thermal_broadening: ThermalBroadening = False,
) -> Iterator[SnapshotSpectrum]:
    """Yield the volume-emissivity spectrum of each snapshot; the single internal path.

    One engine is used for every snapshot, so a backend session is reused.
    Close the iterator when stopping early.
    """
    if not isinstance(include_eebrems, bool):
        raise TypeError("include_eebrems must be True or False.")
    apply_broadening, overrides = thermal_broadening_settings(thermal_broadening)
    engine = _engine(atomic_data)
    for snapshot in snapshots:
        yield engine.synthesize_snapshot_spectrum(
            snapshot=snapshot,
            energy_edges_keV=energy_edges_keV,
            include_eebrems=include_eebrems,
            apply_thermal_broadening=apply_broadening,
            thermal_broadening_ion_kt_keV_by_element=overrides,
        )


def synthesize_snapshot_spectrum(
    result: EvolutionResult,
    tau_cm3_s: float,
    energy_edges_keV: npt.ArrayLike,
    *,
    include_eebrems: bool = False,
    thermal_broadening: ThermalBroadening = False,
) -> SnapshotSpectrum:
    """Synthesize the optically thin spectrum of an evolution result at one ``tau``.

    Parameters
    ----------
    result
        Result of :func:`iontenp.evolve`.  Its atomic-data selection is reused.
    tau_cm3_s
        Ionization age in ``cm^-3 s`` within the result.  Ages requested as
        ``tau_eval_cm3_s`` in :func:`iontenp.evolve` are sampled exactly;
        others are interpolated linearly in ``tau`` between stored samples.
    energy_edges_keV
        Strictly increasing energy-bin edges in keV.
    include_eebrems
        Add electron-electron bremsstrahlung as a plasma-wide component.  It is
        not part of the APEC/``vnei`` emissivities.
    thermal_broadening
        ``False`` (default), ``True`` (sampled ion temperatures), or a mapping
        ``{element: kT_keV}`` that overrides the ion temperature of listed
        elements for broadening only.

    Returns
    -------
    SnapshotSpectrum
        Volume emissivity of the sampled plasma in photons cm^-3 s^-1 per bin,
        with line, continuum, and pseudocontinuum components per element.
        :meth:`SnapshotSpectrum.kernel` gives the emissivity per ``n_e n_Z``.

    See Also
    --------
    synthesize_snapshot_spectra : Several ages with one atomic-data session.
    """
    tau = float(tau_cm3_s)
    spectra = _result_spectra(
        result,
        {tau: result.snapshot_at_tau(tau)},
        energy_edges_keV,
        include_eebrems=include_eebrems,
        thermal_broadening=thermal_broadening,
    )
    return spectra[tau]


def synthesize_snapshot_spectra(
    result: EvolutionResult,
    tau_cm3_s: float | npt.ArrayLike,
    energy_edges_keV: npt.ArrayLike,
    *,
    include_eebrems: bool = False,
    thermal_broadening: ThermalBroadening = False,
) -> dict[float, SnapshotSpectrum]:
    """Synthesize the optically thin spectra of an evolution result at several ``tau``.

    The spectra share one atomic-data session, so the backend setup is paid
    once per call instead of once per spectrum.  Each spectrum equals the one
    :func:`synthesize_snapshot_spectrum` returns for the same ``tau``.

    Parameters
    ----------
    result
        Result of :func:`iontenp.evolve`.  Its atomic-data selection is reused.
    tau_cm3_s
        One ionization age or a one-dimensional sequence of distinct ages in
        ``cm^-3 s`` within the result.  Ages requested as ``tau_eval_cm3_s`` in
        :func:`iontenp.evolve` are sampled exactly; others are interpolated
        linearly in ``tau`` between stored samples.
    energy_edges_keV
        Strictly increasing energy-bin edges in keV, shared by every spectrum.
    include_eebrems
        Add electron-electron bremsstrahlung as a plasma-wide component.  It is
        not part of the APEC/``vnei`` emissivities.
    thermal_broadening
        ``False`` (default), ``True`` (sampled ion temperatures), or a mapping
        ``{element: kT_keV}`` that overrides the ion temperature of listed
        elements for broadening only.

    Returns
    -------
    dict[float, SnapshotSpectrum]
        Spectra keyed by the requested ``tau`` as ``float``, in the requested
        order, as in :meth:`EvolutionResult.snapshots_at_tau`.  A scalar
        ``tau_cm3_s`` gives a one-entry dictionary.  Iterate with ``.items()``
        rather than looking up a computed ``tau``, which may differ by roundoff.

    Raises
    ------
    ValueError
        If ``tau_cm3_s`` is empty, not one-dimensional, or repeats a value.
    """
    taus = _distinct_tau_values(tau_cm3_s)
    return _result_spectra(
        result,
        result.snapshots_at_tau(taus),
        energy_edges_keV,
        include_eebrems=include_eebrems,
        thermal_broadening=thermal_broadening,
    )


def _distinct_tau_values(tau_cm3_s: float | npt.ArrayLike) -> list[float]:
    """Return the requested ages as floats, rejecting empty, 2D, and repeated input."""
    values = np.asarray(tau_cm3_s, dtype=np.float64)
    if values.ndim > 1:
        raise ValueError("tau_cm3_s must be a scalar or a one-dimensional sequence.")
    taus = [float(value) for value in np.atleast_1d(values)]
    if not taus:
        raise ValueError("tau_cm3_s must contain at least one ionization age.")
    if len(set(taus)) != len(taus):
        raise ValueError("tau_cm3_s must not repeat an ionization age.")
    return taus


def _result_spectra(
    result: EvolutionResult,
    snapshots: Mapping[float, PlasmaSnapshot],
    energy_edges_keV: npt.ArrayLike,
    *,
    include_eebrems: bool,
    thermal_broadening: ThermalBroadening,
) -> dict[float, SnapshotSpectrum]:
    """Synthesize result snapshots keyed by ``tau`` within one atomic-data context."""
    with SpectralAtomicData.from_result_metadata(result.meta) as atomic_data:
        # Materialize inside the context so a SPEX worker closes after the last spectrum.
        spectra = list(
            _synthesize_spectra(
                snapshots.values(),
                energy_edges_keV,
                atomic_data=atomic_data,
                include_eebrems=include_eebrems,
                thermal_broadening=thermal_broadening,
            )
        )
    out: dict[float, SnapshotSpectrum] = {}
    for tau, spectrum in zip(snapshots, spectra, strict=True):
        spectrum.metadata["evolution_result_id"] = result.meta.get("result_id")
        out[tau] = spectrum
    return out


__all__ = [
    "ThermalBroadening",
    "synthesize_snapshot_spectra",
    "synthesize_snapshot_spectrum",
    "thermal_broadening_settings",
]
