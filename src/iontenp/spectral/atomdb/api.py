"""AtomDB-specific emissivity of one explicitly identified line."""

from __future__ import annotations

from typing import Iterable, Iterator

from iontenp.atomic_data import SpectralAtomicData
from iontenp.atomic_data.pyatomdb import PyAtomDBSessionManager
from iontenp.core import EvolutionResult, PlasmaSnapshot
from iontenp.spectral.atomdb.line_emissivity import PyAtomDBLineEmissivityEngine
from iontenp.spectral.lines import AtomDBLineTransition, SnapshotLineEmissivity


def _synthesize_line_emissivities(
    snapshots: Iterable[PlasmaSnapshot],
    transition: AtomDBLineTransition,
    *,
    atomic_data: SpectralAtomicData,
) -> Iterator[SnapshotLineEmissivity]:
    """Yield the emissivity of one transition for each snapshot; the single internal path."""
    if atomic_data.database.family != "atomdb":
        raise ValueError("Explicit AtomDB lines require AtomDB atomic data.")
    # A fresh manager: the line engine replaces manager.session with a
    # one-element session, which must not touch the shared spectral session.
    engine = PyAtomDBLineEmissivityEngine(
        session_manager=PyAtomDBSessionManager(atomdb_version=atomic_data.database.release)
    )
    for snapshot in snapshots:
        yield engine.synthesize_snapshot_line_emissivity(snapshot=snapshot, transition=transition)


def synthesize_line_emissivity(
    result: EvolutionResult,
    tau_cm3_s: float,
    transition: AtomDBLineTransition,
) -> SnapshotLineEmissivity:
    """Evaluate one AtomDB transition of an evolution result at one ``tau``.

    The transition is identified by AtomDB indices (element ``Z``,
    spectroscopic charge ``z1``, upper and lower level).  The result's atomic
    data selection is reused.  The returned record holds both the volume
    emissivity (photons cm^-3 s^-1) and the emissivity per ``n_e n_Z``
    (photons cm^3 s^-1), with the line wavelength and energy.
    """
    snapshot = result.snapshot_at_tau(float(tau_cm3_s))
    atomic_data = SpectralAtomicData.from_result_metadata(result.meta)
    return next(_synthesize_line_emissivities([snapshot], transition, atomic_data=atomic_data))


__all__ = ["synthesize_line_emissivity"]
