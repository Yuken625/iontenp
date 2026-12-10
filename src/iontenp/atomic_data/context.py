"""Resolved runtime providers for one atomic database."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from iontenp.atomic_data.electron_electron import (
    ElectronElectronBremsstrahlungProvider,
)
from iontenp.atomic_data.emissivity import ElementPhotonEmissivityProvider
from iontenp.atomic_data.identity import (
    AtomicDatabaseIdentity,
    ResolvedAtomicDataIdentity,
)


@dataclass(frozen=True)
class SpectralAtomicData:
    """Spectral-synthesis atomic data: the resolved database and its emissivity providers."""

    database: AtomicDatabaseIdentity
    element_photon_emissivity_provider: ElementPhotonEmissivityProvider
    electron_electron_bremsstrahlung_provider: ElectronElectronBremsstrahlungProvider
    _backend_runtime: object = field(repr=False)

    def __enter__(self) -> "SpectralAtomicData":
        """Scope sequential SPEX requests to one native process."""
        if self.database.family == "spex":
            self._backend_runtime.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self.database.family == "spex":
            self._backend_runtime.__exit__(*exc)

    def close(self) -> None:
        """Release owned native resources; AtomDB has no child process."""
        if self.database.family == "spex":
            self._backend_runtime.close()

    @classmethod
    def from_database(cls, database: AtomicDatabaseIdentity) -> "SpectralAtomicData":
        """Construct providers for one concrete supported database."""
        if database.family == "spex":
            return cls.from_spex(release=database.release)
        if database.family != "atomdb":
            raise NotImplementedError(
                f"Atomic-data family {database.family!r} has no installed runtime adapter."
            )
        from iontenp.atomic_data.pyatomdb import (
            PyAtomDBElectronElectronBremsstrahlungProvider,
            PyAtomDBPhotonEmissivityProvider,
            shared_session_manager,
        )

        # One NEISession per release for the process; see shared_session_manager.
        manager = shared_session_manager(database.release)
        return cls(
            database=database,
            element_photon_emissivity_provider=PyAtomDBPhotonEmissivityProvider(manager),
            electron_electron_bremsstrahlung_provider=(
                PyAtomDBElectronElectronBremsstrahlungProvider(manager)
            ),
            _backend_runtime=manager,
        )

    @classmethod
    def from_spex(cls, *, release="3.08.03", **runtime_options) -> "SpectralAtomicData":
        """Construct a fixed-release SPEX context with explicit runtime options.

        Options are passed to ``SpexPhotonProvider``. Result-derived contexts
        resolve the installation from SPEX90; no installation path is stored
        in a generic synthesis configuration.
        """
        from iontenp.atomic_data.optional_backends import import_spex_module

        spex_photons = import_spex_module("iontenp.atomic_data.spex_photons")
        provider = spex_photons.SpexPhotonProvider(release=release, **runtime_options)
        return cls(
            database=AtomicDatabaseIdentity("spex", release),
            element_photon_emissivity_provider=provider,
            electron_electron_bremsstrahlung_provider=provider,
            _backend_runtime=provider,
        )

    @classmethod
    def from_resolved_identity(
        cls,
        identity: ResolvedAtomicDataIdentity,
    ) -> "SpectralAtomicData":
        """Construct runtime providers from a validated resolved identity."""
        return cls.from_database(identity.database)

    @classmethod
    def from_result_metadata(cls, meta: Mapping[str, object]) -> "SpectralAtomicData":
        """Construct runtime providers from ``EvolutionResult.meta``."""
        value = meta.get("atomic_data_identity")
        if not isinstance(value, Mapping):
            raise ValueError(
                "EvolutionResult.meta must contain a nested atomic_data_identity mapping."
            )
        identity = ResolvedAtomicDataIdentity.from_mapping(value)
        return cls.from_resolved_identity(identity)

    def require_pyatomdb_session_manager(self):
        """Return the internal PyAtomDB runtime or reject another database family."""
        if self.database.family != "atomdb":
            raise ValueError("This operation requires an AtomDB atomic-data context.")
        from iontenp.atomic_data.pyatomdb import PyAtomDBSessionManager

        if not isinstance(self._backend_runtime, PyAtomDBSessionManager):
            raise ValueError("SpectralAtomicData contains an invalid AtomDB runtime adapter.")
        return self._backend_runtime


__all__ = ["SpectralAtomicData"]
