"""Select the atomic-data tables for evolution calculations.

The evolution solver needs several atomic-data tables that share an AtomDB
version, but those tables remain physically distinct.  This module groups
charge-state rate tables and ionization-potential tables into an
:class:`EvolutionAtomicData` container, records their sources in the result metadata,
and computes path-independent content identity for reproducible run IDs.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.charge_state_rates import (
    CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION,
    ChargeStateRateTable,
    load_charge_state_rate_table_npz,
)
from iontenp.atomic_data.charge_transitions import (
    CHARGE_TRANSITION_TABLE_KIND,
    ChargeTransitionRateTable,
    load_charge_transition_table,
)
from iontenp.atomic_data.cooling_rates import (
    COOLING_RATE_TABLE_SCHEMA_VERSION,
    CoolingRateTable,
    load_cooling_rate_table,
)
from iontenp.atomic_data.identity import (
    AtomicDatabaseIdentity,
    AtomicDataSelection,
    ResolvedAtomicDataIdentity,
)
from iontenp.atomic_data.ionization_potential import (
    IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
    IonizationPotentialTable,
    load_ionization_potential_table_npz,
)


def _update_digest_with_array(digest: Any, name: str, values: npt.ArrayLike) -> None:
    arr = np.asarray(values)
    digest.update(name.encode("utf-8"))
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(str(arr.dtype).encode("ascii"))
    if arr.dtype.kind in {"f", "i", "u"}:
        little_endian = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        digest.update(np.ascontiguousarray(little_endian).tobytes())
    else:
        digest.update(np.ascontiguousarray(arr).tobytes())


@dataclass(frozen=True)
class EvolutionAtomicData:
    """Atomic-data set used by evolution solvers.

    Parameters
    ----------
    charge_state_rate_table
        Raw charge-state transition rate table.  This table preserves AtomDB
        NaNs; finite-value runtime handling is performed by
        :class:`iontenp.evolution.charge_state_rates.ChargeStateRateProvider`.
    ionization_potential_table
        Optional ionization-potential table in erg.  It is required when the
        evolution physics includes ionization-potential cooling.
    atomdb_version
        AtomDB version shared by the component tables.  If omitted, the
        charge-state rate-table version is used.
    source
        Human-readable source label such as ``"installed_registry"``,
        ``"path"``, or ``"object"``.
    metadata
        Metadata on the table sources, recorded in the result metadata.  Paths may be stored
        here, but they are intentionally excluded from run identity.

    Notes
    -----
    ``EvolutionAtomicData`` is a convenience container, not a new physical
    data product.  Its content digest is derived from table contents and
    schema metadata so that identical tables loaded from different paths
    produce the same evolution run identity.
    """

    charge_state_rate_table: ChargeStateRateTable | ChargeTransitionRateTable
    ionization_potential_table: IonizationPotentialTable | None = None
    cooling_rate_table: CoolingRateTable | None = None
    atomdb_version: str | None = None
    source: str = "object"
    metadata: Mapping[str, object] = field(default_factory=dict)
    _content_digest: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate component compatibility and cache a path-independent digest.

        Supplied artefacts must describe one database family and release. Each physically
        distinct table retains its own schema and units; this container only
        checks compatibility and records their combined content identity.
        """
        database = self.charge_state_rate_table.database
        if self.atomdb_version is not None and (
            database.family != "atomdb" or self.atomdb_version != database.release
        ):
            raise ValueError("atomdb_version does not match the atomic-data database.")
        if self.ionization_potential_table is not None:
            if self.ionization_potential_table.database != database:
                raise ValueError("ionization_potential_table database does not match rate table.")
            missing = set(self.charge_state_rate_table.ionization_cm3_s) - set(
                self.ionization_potential_table.ionization_potential_erg_by_element
            )
            if missing:
                raise ValueError(
                    f"ionization_potential_table is missing elements: {sorted(missing)}"
                )
        if self.cooling_rate_table is not None:
            if self.cooling_rate_table.component_identity().database != database:
                raise ValueError("cooling_rate_table database does not match EvolutionAtomicData.")
        object.__setattr__(
            self, "atomdb_version", database.release if database.family == "atomdb" else None
        )
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "_content_digest", self._calculate_content_digest())

    @property
    def database(self) -> AtomicDatabaseIdentity:
        """Return the shared, validated database identity of the components."""
        return self.charge_state_rate_table.database

    @classmethod
    def from_paths(
        cls,
        charge_state_rate_table_path: str | Path,
        ionization_potential_path: str | Path | None = None,
        cooling_rate_table_path: str | Path | None = None,
    ) -> "EvolutionAtomicData":
        """Load atomic-data tables generated elsewhere.

        Parameters
        ----------
        charge_state_rate_table_path
            Path to a ``ChargeTransitionRateTable`` or ``ChargeStateRateTable``
            ``.npz`` file.
        ionization_potential_path
            Optional path to an ``IonizationPotentialTable`` ``.npz`` file.
        cooling_rate_table_path
            Optional path to a ``CoolingRateTable`` ``.npz`` file.

        Returns
        -------
        EvolutionAtomicData
            Container with ``source="path"`` and the paths recorded in
            result metadata.

        Raises
        ------
        FileNotFoundError
            If a given path is missing.
        ValueError
            If schemas are unsupported or component AtomDB versions do not
            match.

        Notes
        -----
        The paths are recorded for reference only.  They do not enter
        ``identity_metadata``; run identity is based on content digest.
        """
        rate_path = Path(charge_state_rate_table_path)
        with np.load(rate_path, allow_pickle=False) as arrays:
            full_transitions = str(arrays["kind"].item()) == CHARGE_TRANSITION_TABLE_KIND
        charge_state_rate_table = (
            load_charge_transition_table(rate_path)
            if full_transitions
            else load_charge_state_rate_table_npz(rate_path)
        )
        ionpot_table = None
        cooling_rate_table = None
        metadata = {
            "atomic_data_charge_state_rate_table_path": str(rate_path),
            "atomic_data_source_format": "external_npz",
        }
        if ionization_potential_path is not None:
            ionpot_path = Path(ionization_potential_path)
            ionpot_table = load_ionization_potential_table_npz(ionpot_path)
            metadata["atomic_data_ionization_potential_table_path"] = str(ionpot_path)
        if cooling_rate_table_path is not None:
            cooling_path = Path(cooling_rate_table_path)
            cooling_rate_table = load_cooling_rate_table(cooling_path)
            metadata["atomic_data_cooling_rate_table_path"] = str(cooling_path)
        return cls(
            charge_state_rate_table=charge_state_rate_table,
            ionization_potential_table=ionpot_table,
            cooling_rate_table=cooling_rate_table,
            atomdb_version=charge_state_rate_table.atomdb_version or None,
            source="path",
            metadata=metadata,
        )

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in charge-state rate-table order.

        Returns
        -------
        tuple[str, ...]
            Element symbols available in the charge-state rate table.
        """
        return tuple(self.charge_state_rate_table.ionization_cm3_s)

    def _calculate_content_digest(
        self,
        *,
        include_ionization_potentials: bool = True,
        include_cooling_rate_table: bool = True,
    ) -> str:
        """Return a content-derived digest independent of file paths."""
        digest = hashlib.sha256()
        if isinstance(self.charge_state_rate_table, ChargeTransitionRateTable):
            digest.update(self.charge_state_rate_table.content_digest().encode("ascii"))
        if self.database.family != "atomdb":
            digest.update(self.database.family.encode("utf-8"))
            digest.update(self.database.release.encode("utf-8"))
        else:
            digest.update(str(self.atomdb_version).encode("utf-8"))
        digest.update(self.charge_state_rate_table.kind.encode("utf-8"))
        digest.update(str(CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION).encode("ascii"))
        _update_digest_with_array(digest, "te_K", self.charge_state_rate_table.te_grid_K)
        for element in self.element_symbols:
            if isinstance(self.charge_state_rate_table, ChargeTransitionRateTable):
                for edge_axis in ("source_charge", "destination_charge"):
                    _update_digest_with_array(
                        digest,
                        f"{edge_axis}_{element}",
                        getattr(self.charge_state_rate_table, edge_axis)[element],
                    )
            _update_digest_with_array(
                digest,
                f"ion_{element}",
                self.charge_state_rate_table.ionization_cm3_s[element],
            )
            _update_digest_with_array(
                digest,
                f"rec_{element}",
                self.charge_state_rate_table.recombination_cm3_s[element],
            )
        if not include_ionization_potentials:
            digest.update(b"unused_ionization_potential_table")
        elif self.ionization_potential_table is None:
            digest.update(b"no_ionization_potential_table")
        else:
            digest.update(self.ionization_potential_table.kind.encode("utf-8"))
            digest.update(str(IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION).encode("ascii"))
            for element in self.ionization_potential_table.element_symbols:
                _update_digest_with_array(
                    digest,
                    f"ip_{element}_erg",
                    self.ionization_potential_table.get_ionization_potential_erg(element),
                )
        if not include_cooling_rate_table:
            digest.update(b"unused_cooling_table")
        elif self.cooling_rate_table is None:
            digest.update(b"no_cooling_table")
        else:
            digest.update(self.cooling_rate_table.component_identity().kind.encode("utf-8"))
            digest.update(str(COOLING_RATE_TABLE_SCHEMA_VERSION).encode("ascii"))
            _update_digest_with_array(digest, "cooling_te_keV", self.cooling_rate_table.te_grid_keV)
            _update_digest_with_array(
                digest,
                "cooling_energy_edges_keV",
                self.cooling_rate_table.energy_edges_keV,
            )
            for component in sorted(self.cooling_rate_table.components):
                for element in self.cooling_rate_table.element_symbols:
                    _update_digest_with_array(
                        digest,
                        f"cooling_{component}_{element}",
                        self.cooling_rate_table.components[component][element],
                    )
        return digest.hexdigest()

    def content_digest(self) -> str:
        """Return a content-derived digest independent of file paths.

        Returns
        -------
        str
            SHA-256 hexadecimal digest over atomic-data content and schema
            metadata.
        """
        return self._content_digest

    def resolved_identity(
        self,
        requested: AtomicDataSelection,
        *,
        include_ionization_potentials: bool = True,
        include_cooling_rate_table: bool = True,
    ) -> ResolvedAtomicDataIdentity:
        """Return the resolved and actually used atomic-data identity.

        ``requested`` must name this database; it is checked, not stored.
        """
        if requested.family != self.database.family:
            raise ValueError("Requested atomic-data family does not match EvolutionAtomicData.")
        if requested.release is not None and requested.release != self.database.release:
            raise ValueError(
                "Requested atomic-data release does not match EvolutionAtomicData: "
                f"{requested.release!r} != {self.database.release!r}."
            )
        components = [self.charge_state_rate_table.component_identity()]
        if include_ionization_potentials:
            if self.ionization_potential_table is None:
                raise ValueError(
                    "Ionization-potential identity was requested, but the table is unavailable."
                )
            components.append(self.ionization_potential_table.component_identity())
        if include_cooling_rate_table:
            if self.cooling_rate_table is None:
                raise ValueError(
                    "Cooling-rate identity was requested, but the table is unavailable."
                )
            components.append(self.cooling_rate_table.component_identity())
        return ResolvedAtomicDataIdentity(
            database=self.database,
            components=tuple(components),
            calculation_content_sha256=self._calculate_content_digest(
                include_ionization_potentials=include_ionization_potentials,
                include_cooling_rate_table=include_cooling_rate_table,
            ),
        )

    def identity_metadata(
        self,
        *,
        include_ionization_potentials: bool = True,
        include_cooling_rate_table: bool = True,
    ) -> dict[str, object]:
        """Return path-independent metadata for evolution run identity.

        Parameters
        ----------
        include_ionization_potentials
            Include ionization-potential table content in the run identity.
            Evolution should set this only when ionization-potential cooling is
            enabled.
        include_cooling_rate_table
            Include cooling-rate table content in the run identity.  Evolution
            should set this only when radiative cooling is enabled.

        Returns
        -------
        dict[str, object]
            AtomDB version, schema identifiers, element order, selected
            table flags, and content digest.  File paths and source labels
            are intentionally omitted.
        """
        uses_ionpot = include_ionization_potentials and self.ionization_potential_table is not None
        uses_cooling = include_cooling_rate_table and self.cooling_rate_table is not None
        return {
            "atomic_data_atomdb_version": self.atomdb_version,
            **(
                {"atomic_database": self.database.to_mapping()}
                if self.database.family != "atomdb"
                else {}
            ),
            "atomic_data_charge_state_rate_table_kind": self.charge_state_rate_table.kind,
            "atomic_data_charge_state_rate_table_schema_version": (
                CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION
            ),
            "atomic_data_has_ionization_potentials": uses_ionpot,
            "atomic_data_has_cooling_rate_table": uses_cooling,
            "atomic_data_uses_ionization_potentials": uses_ionpot,
            "atomic_data_uses_cooling_rate_table": uses_cooling,
            "atomic_data_ionization_potential_table_kind": (
                self.ionization_potential_table.kind if uses_ionpot else None
            ),
            "atomic_data_ionization_potential_table_schema_version": (
                IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION if uses_ionpot else None
            ),
            "atomic_data_elements": self.element_symbols,
            "atomic_data_cooling_rate_table_kind": (
                self.cooling_rate_table.component_identity().kind if uses_cooling else None
            ),
            "atomic_data_cooling_rate_table_schema_version": (
                COOLING_RATE_TABLE_SCHEMA_VERSION if uses_cooling else None
            ),
            "atomic_data_content_digest": self._calculate_content_digest(
                include_ionization_potentials=include_ionization_potentials,
                include_cooling_rate_table=include_cooling_rate_table,
            ),
        }

    def result_metadata(self) -> dict[str, object]:
        """Return metadata on the table sources for ``EvolutionResult.meta``.

        Returns
        -------
        dict[str, object]
            Human-readable source label, AtomDB version, schema identifiers,
            content digest, and any path/source metadata supplied at load time.
        """
        return {
            "atomic_data_source": self.source,
            "atomic_data_atomdb_version": self.atomdb_version,
            **(
                {"atomic_database": self.database.to_mapping()}
                if self.database.family != "atomdb"
                else {}
            ),
            "atomic_data_charge_state_rate_table_kind": self.charge_state_rate_table.kind,
            "atomic_data_charge_state_rate_table_schema_version": (
                CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION
            ),
            "atomic_data_has_ionization_potentials": self.ionization_potential_table is not None,
            "atomic_data_has_cooling_rate_table": self.cooling_rate_table is not None,
            "atomic_data_ionization_potential_table_kind": (
                self.ionization_potential_table.kind
                if self.ionization_potential_table is not None
                else None
            ),
            "atomic_data_ionization_potential_table_schema_version": (
                IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION
                if self.ionization_potential_table is not None
                else None
            ),
            "atomic_data_cooling_rate_table_kind": (
                self.cooling_rate_table.component_identity().kind
                if self.cooling_rate_table is not None
                else None
            ),
            "atomic_data_cooling_rate_table_schema_version": (
                COOLING_RATE_TABLE_SCHEMA_VERSION if self.cooling_rate_table is not None else None
            ),
            "atomic_data_content_digest": self.content_digest(),
            **dict(self.metadata),
        }


def load_evolution_atomic_data(
    release: str,
    *,
    family: str = "atomdb",
    data_dir: str | Path | None = None,
    require_ionization_potentials: bool = True,
    require_cooling: bool = False,
) -> EvolutionAtomicData:
    """Load the checked tables that ``iontenp atomic-data prepare`` wrote for one release.

    Parameters
    ----------
    release
        Concrete database release, such as ``"3.1.3"`` for AtomDB.  ``"latest"``
        is not accepted here; it is resolved once by ``prepare``.
    family
        Database family, ``"atomdb"`` or ``"spex"``.
    data_dir
        Atomic-data directory.  Otherwise ``$IONTENP_DATA_DIR``, then
        ``~/iontenp-data``.
    require_ionization_potentials, require_cooling
        Fail, with the ``prepare`` command that adds them, if these tables are
        not prepared.  Tables that are prepared but not required are loaded too.

    Returns
    -------
    EvolutionAtomicData
        Validated evolution atomic-data container.
    """
    from iontenp.atomic_data.registry import (
        atomic_data_version_dir,
        file_sha256,
        read_atomic_data_manifest,
        validate_concrete_atomdb_version,
    )

    if family == "spex":
        from iontenp.atomic_data.optional_backends import import_spex_module

        spex = import_spex_module("iontenp.atomic_data.spex")
        data = spex.load_spex_evolution_atomic_data(release, data_dir=data_dir)
        if require_cooling and data.cooling_rate_table is None:
            raise ValueError("Resolved atomic data do not include a cooling-rate table.")
        return data
    if family != "atomdb":
        raise ValueError(f"Unsupported atomic-data family: {family!r}.")
    if release == "latest":
        raise ValueError(
            "atomdb:latest is resolved only when the tables are prepared. Run "
            "`iontenp atomic-data prepare atomdb:latest`, then use the release it prints."
        )
    version = validate_concrete_atomdb_version(release)
    require = ["charge_state_rates"]
    if require_ionization_potentials:
        require.append("ionization_potentials")
    if require_cooling:
        require.append("cooling_rates")
    manifest = read_atomic_data_manifest(version, data_dir=data_dir, require=require)
    version_dir = atomic_data_version_dir(version, data_dir=data_dir)
    components = {
        str(item["name"]): version_dir / str(item["filename"]) for item in manifest["components"]
    }
    # Loading and checking the tables takes about 1 s (Z = 1-30), so one
    # process keeps the last loaded sets. The key holds the size and mtime of
    # the manifest and every table file: a re-prepared release is reloaded.
    cache_key = (
        version,
        _file_stamp(version_dir / "manifest.json"),
        tuple(sorted((name, _file_stamp(path)) for name, path in components.items())),
    )
    with _LOADED_LOCK:
        cached = _LOADED_ATOMIC_DATA.get(cache_key)
        if cached is not None:
            _LOADED_ATOMIC_DATA.move_to_end(cache_key)
            return cached
    atomic_data = EvolutionAtomicData.from_paths(
        components["charge_state_rates"],
        components.get("ionization_potentials"),
        components.get("cooling_rates"),
    )
    metadata = dict(atomic_data.metadata)
    metadata.update(
        {
            "atomic_data_source_format": "installed_registry_npz",
            "atomic_data_directory": str(version_dir),
            "atomic_data_registry_schema_version": manifest["schema_version"],
            "atomic_data_manifest_sha256": file_sha256(version_dir / "manifest.json"),
            "atomic_data_updated_at_utc": manifest["updated_at_utc"],
            "atomic_data_generation": {
                str(item["name"]): dict(item["generation"]) for item in manifest["components"]
            },
        }
    )
    loaded = EvolutionAtomicData(
        charge_state_rate_table=atomic_data.charge_state_rate_table,
        ionization_potential_table=atomic_data.ionization_potential_table,
        cooling_rate_table=atomic_data.cooling_rate_table,
        atomdb_version=atomic_data.atomdb_version,
        source="installed_registry",
        metadata=metadata,
    )
    with _LOADED_LOCK:
        _LOADED_ATOMIC_DATA[cache_key] = loaded
        while len(_LOADED_ATOMIC_DATA) > _LOADED_ATOMIC_DATA_MAX:
            _LOADED_ATOMIC_DATA.popitem(last=False)
    return loaded


_LOADED_ATOMIC_DATA_MAX = 2
_LOADED_ATOMIC_DATA: OrderedDict[tuple, EvolutionAtomicData] = OrderedDict()
_LOADED_LOCK = threading.Lock()


def _file_stamp(path: Path) -> tuple[str, int, int]:
    """Return the path, size, and modification time that key the loaded-table cache."""
    stat = Path(path).stat()
    return (str(path), int(stat.st_size), int(stat.st_mtime_ns))


__all__ = [
    "EvolutionAtomicData",
    "load_evolution_atomic_data",
]
