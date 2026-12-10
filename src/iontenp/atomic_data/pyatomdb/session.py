"""PyAtomDB NEISession lifecycle management."""

from __future__ import annotations

import contextlib
import hashlib
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.registry import (
    activated_atomdb_version,
    ensure_atomdb_version_active,
    resolve_atomdb_version,
)
from iontenp.core import get_element_table

Array1D = npt.NDArray[np.float64]


@dataclass
class PyAtomDBSessionManager:
    """Manage one shared pyatomdb NEISession for one energy grid at a time."""

    atomdb_version: str | None = None
    include_eebrems: bool = False
    session: object | None = field(default=None, init=False, repr=False)
    session_grid_key: str | None = field(default=None, init=False, repr=False)
    session_supported_z: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    abund_norm_cache: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    resolved_atomdb_version: str | None = field(default=None, init=False)
    switched_version: str | None = field(default=None, init=False, repr=False)
    # Set only for process-shared managers (see shared_session_manager).
    _lock: threading.RLock | None = field(default=None, init=False, repr=False, compare=False)

    @staticmethod
    def grid_key(energy_edges_keV: Array1D) -> str:
        """Return a stable in-process key for an exact energy grid."""
        return hashlib.sha1(np.asarray(energy_edges_keV, dtype=np.float64).tobytes()).hexdigest()

    @staticmethod
    def all_supported_z() -> tuple[int, ...]:
        """Return all nuclear charges supported by the package element table."""
        return tuple(sorted(element.atomic_number for element in get_element_table().values()))

    def resolve_version(self) -> str:
        """Resolve the selector once for this manager's complete lifetime."""
        if self.resolved_atomdb_version is None:
            _, self.resolved_atomdb_version = resolve_atomdb_version(
                self.atomdb_version,
                allow_latest=True,
            )
        return self.resolved_atomdb_version

    def ensure_version(self) -> None:
        """Activate the resolved AtomDB version and invalidate stale sessions."""
        resolved_version = self.resolve_version()
        if self.switched_version == resolved_version:
            return
        ensure_atomdb_version_active(resolved_version, allow_download=False)
        self.switched_version = resolved_version
        self.session = None
        self.session_grid_key = None
        self.session_supported_z = None
        self.abund_norm_cache.clear()

    @contextmanager
    def activation_context(self) -> Iterator[None]:
        """Keep one AtomDB version active for one complete PyAtomDB calculation.

        A process-shared manager also holds the shared-session lock, so one
        calculation (and the global AtomDB activation) runs at a time.
        """
        resolved_version = self.resolve_version()
        with self._lock if self._lock is not None else _NO_LOCK:
            with activated_atomdb_version(resolved_version, allow_download=False):
                if self.switched_version != resolved_version:
                    self.switched_version = resolved_version
                    self.session = None
                    self.session_grid_key = None
                    self.session_supported_z = None
                    self.abund_norm_cache.clear()
                yield

    def session_for(self, energy_edges_keV: Array1D) -> object:
        """Return the NEI session, reset to its initial state on the exact energy grid.

        Every call restores the elements, unit abundances, and component flags
        of a newly constructed session, so a reused session cannot carry state
        from an earlier (possibly failed) calculation.
        """
        self.ensure_version()
        grid_key = self.grid_key(energy_edges_keV)
        supported_z = self.all_supported_z()

        if self.session is None:
            from pyatomdb.spectrum import NEISession

            self.session = NEISession(elements=list(supported_z))
            self.session_grid_key = None
            self.session_supported_z = supported_z
            self.abund_norm_cache.clear()

        session = self.session
        if self.session_grid_key != grid_key:
            # Invalidate first: a failed set_response must not leave a stale key.
            self.session_grid_key = None
            session.set_response(rmf=np.asarray(energy_edges_keV, dtype=np.float64), raw=True)
            self.session_grid_key = grid_key
        session.elements = list(supported_z)
        session.set_abund(list(supported_z), 1.0)
        session.dolines = True
        session.docont = True
        session.dopseudo = True
        session.do_eebrems = bool(self.include_eebrems)
        return session

    @staticmethod
    def activate_single_element(session: object, *, z_nuclear: int) -> None:
        """Restrict a pyatomdb session to one unit-abundance element."""
        session.elements = [int(z_nuclear)]
        session.set_abund(int(z_nuclear), 1.0)

    def abundance_norm(self, *, z_nuclear: int, energy_edges_keV: Array1D) -> float:
        """Return pyatomdb's abundance reference for one element.

        The first call reads pyatomdb's whole abundance set and caches every
        element, because each ``get_abundance`` call rereads the AtomDB filemap.
        The cache is cleared with the session (version switch or new session).
        """
        z = int(z_nuclear)
        if z not in self.abund_norm_cache:
            session = self.session_for(energy_edges_keV)
            self.activate_single_element(session, z_nuclear=z)
            abundset = str(session.abundset)
            from pyatomdb.atomdb import get_abundance

            table = get_abundance(abundset=abundset)
            if not isinstance(table, Mapping):
                raise RuntimeError(f"pyatomdb has no abundance set {abundset!r}: {table!r}")
            self.abund_norm_cache.update({int(key): float(value) for key, value in table.items()})

        norm = self.abund_norm_cache.get(z, float("nan"))
        if not np.isfinite(norm) or norm <= 0.0:
            raise RuntimeError(f"Invalid pyatomdb abundance normalization for Z={z}: {norm!r}")
        return norm


_NO_LOCK = contextlib.nullcontext()
_SHARED_LOCK = threading.RLock()
_SHARED_MANAGERS: dict[str, PyAtomDBSessionManager] = {}


def shared_session_manager(atomdb_version: str) -> PyAtomDBSessionManager:
    """Return the process-shared manager for one concrete (resolved) AtomDB release.

    A ``NEISession`` loads the AtomDB emissivity data (about 0.9 GB for
    Z = 1-30) in about 0.4 s, so spectral synthesis reuses one per release for
    the life of the process.  The manager and its session are created on first
    use, not on import.  The key is the resolved release only; per-call
    settings such as electron-electron bremsstrahlung are set on each use.
    Only the snapshot-spectrum path uses it: the line-emissivity engine
    replaces ``manager.session`` and takes a fresh manager instead.
    """
    resolved = str(atomdb_version).strip()
    if atomdb_version is None or resolved in {"", "latest"}:
        raise ValueError("A shared PyAtomDB session needs a concrete AtomDB release.")
    with _SHARED_LOCK:
        manager = _SHARED_MANAGERS.get(resolved)
        if manager is None:
            manager = PyAtomDBSessionManager(atomdb_version=resolved)
            manager._lock = _SHARED_LOCK
            _SHARED_MANAGERS[resolved] = manager
        return manager


__all__ = [
    "Array1D",
    "PyAtomDBSessionManager",
    "shared_session_manager",
]
