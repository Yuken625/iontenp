"""Atomic-data selection and content-checksum records, independent of the database."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

ATOMIC_DATA_IDENTITY_SCHEMA_VERSION = 2
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _nonempty_text(value: object, *, field: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field} must not be empty.")
    return text


def _sha256_text(value: object, *, field: str) -> str:
    text = str(value).strip().lower()
    if _SHA256_PATTERN.fullmatch(text) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 hexadecimal digest.")
    return text


def update_digest_with_array(digest: Any, name: str, values: npt.ArrayLike) -> None:
    """Update one content digest with an explicitly named NumPy array."""
    arr = np.asarray(values)
    digest.update(str(name).encode("utf-8"))
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(str(arr.dtype).encode("ascii"))
    if arr.dtype.kind in {"f", "i", "u"}:
        little_endian = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        digest.update(np.ascontiguousarray(little_endian).tobytes())
    else:
        digest.update(np.ascontiguousarray(arr).tobytes())


def new_component_digest(
    *,
    database_family: str,
    database_release: str,
    kind: str,
    schema_version: int,
) -> Any:
    """Return a SHA-256 digest initialized with one component's kind and schema."""
    digest = hashlib.sha256()
    for label, value in (
        ("database_family", database_family),
        ("database_release", database_release),
        ("kind", kind),
        ("schema_version", int(schema_version)),
    ):
        digest.update(label.encode("utf-8"))
        digest.update(str(value).encode("utf-8"))
    return digest


DEFAULT_ATOMIC_DATA = "atomdb:3.1.3"
"""Default ``atomic_data`` selection of this release."""


@dataclass(frozen=True)
class AtomicDataSelection:
    """Requested database family and release for one physical workflow."""

    family: str = "atomdb"
    release: str | None = None

    def __post_init__(self) -> None:
        family = _nonempty_text(self.family, field="family").lower()
        release = None if self.release is None else _nonempty_text(self.release, field="release")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "release", release)

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON-compatible requested-selection mapping."""
        return {"family": self.family, "release": self.release}

    @property
    def identifier(self) -> str:
        """Return the ``"family:release"`` form of a concrete selection."""
        if self.release is None:
            raise ValueError("Only a selection with a concrete release has an identifier.")
        return f"{self.family}:{self.release}"

    @classmethod
    def parse(cls, value: str) -> "AtomicDataSelection":
        """Parse a concrete ``"family:release"`` selection such as ``"atomdb:3.1.3"``.

        The family must be given explicitly, and the release must be a concrete
        version; ``"latest"`` and an omitted release are rejected so that a
        calculation always names the data it uses.
        """
        if not isinstance(value, str):
            raise TypeError('atomic_data must be a string such as "atomdb:3.1.3".')
        family, separator, release = value.partition(":")
        family = family.strip().lower()
        release = release.strip()
        if not separator or not family or not release:
            raise ValueError(
                f'atomic_data must have the form "family:release", for example '
                f'"atomdb:3.1.3"; got {value!r}.'
            )
        if family not in {"atomdb", "spex"}:
            raise ValueError(f"Unknown atomic-data family {family!r}; use 'atomdb'.")
        if release.lower() == "latest":
            raise ValueError(
                "atomic_data requires a concrete release; 'latest' is resolved only by "
                "`iontenp atomic-data prepare atomdb:latest`."
            )
        if family == "atomdb":
            from iontenp.atomic_data.registry import validate_concrete_atomdb_version

            release = validate_concrete_atomdb_version(release)
        return cls(family=family, release=release)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "AtomicDataSelection":
        """Construct a selection from its JSON-compatible mapping."""
        return cls(
            family=str(value.get("family", "")),
            release=None if value.get("release") is None else str(value["release"]),
        )


@dataclass(frozen=True)
class AtomicDatabaseIdentity:
    """Resolved concrete database family and release."""

    family: str
    release: str

    def __post_init__(self) -> None:
        family = _nonempty_text(self.family, field="family").lower()
        release = _nonempty_text(self.release, field="release")
        if release == "latest":
            raise ValueError("AtomicDatabaseIdentity.release must be concrete, not 'latest'.")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "release", release)

    def to_mapping(self) -> dict[str, str]:
        """Return a JSON-compatible resolved-database mapping."""
        return {"family": self.family, "release": self.release}

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "AtomicDatabaseIdentity":
        """Construct a resolved database identity from a mapping."""
        return cls(
            family=str(value.get("family", "")),
            release=str(value.get("release", "")),
        )


@dataclass(frozen=True)
class AtomicDataComponentIdentity:
    """Path-independent scientific identity for one atomic-data component."""

    name: str
    kind: str
    schema_version: int
    database: AtomicDatabaseIdentity
    content_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _nonempty_text(self.name, field="name"))
        object.__setattr__(self, "kind", _nonempty_text(self.kind, field="kind"))
        if isinstance(self.schema_version, bool) or int(self.schema_version) < 1:
            raise ValueError("schema_version must be a positive integer.")
        object.__setattr__(self, "schema_version", int(self.schema_version))
        if not isinstance(self.database, AtomicDatabaseIdentity):
            raise ValueError("database must be an AtomicDatabaseIdentity.")
        object.__setattr__(
            self,
            "content_sha256",
            _sha256_text(self.content_sha256, field="content_sha256"),
        )

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON-compatible component identity."""
        return {
            "name": self.name,
            "kind": self.kind,
            "schema_version": self.schema_version,
            "database": self.database.to_mapping(),
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "AtomicDataComponentIdentity":
        """Construct a component identity from a mapping."""
        database = value.get("database")
        if not isinstance(database, Mapping):
            raise ValueError("component database must be a mapping.")
        return cls(
            name=str(value.get("name", "")),
            kind=str(value.get("kind", "")),
            schema_version=int(value.get("schema_version", 0)),
            database=AtomicDatabaseIdentity.from_mapping(database),
            content_sha256=str(value.get("content_sha256", "")),
        )


@dataclass(frozen=True)
class ResolvedAtomicDataIdentity:
    """Resolved database and used component identities for one calculation.

    The calculation layer takes only a concrete release, so the selection is
    the database itself; schema version 2 no longer stores a separate
    ``requested`` selection.
    """

    database: AtomicDatabaseIdentity
    components: tuple[AtomicDataComponentIdentity, ...]
    calculation_content_sha256: str
    schema_version: int = ATOMIC_DATA_IDENTITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ATOMIC_DATA_IDENTITY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported resolved atomic-data identity schema: {self.schema_version!r}."
            )
        if not isinstance(self.database, AtomicDatabaseIdentity):
            raise ValueError("database must be an AtomicDatabaseIdentity.")
        components = tuple(sorted(self.components, key=lambda component: component.name))
        names = tuple(component.name for component in components)
        if len(set(names)) != len(names):
            raise ValueError("components must not contain duplicate names.")
        for component in components:
            if component.database != self.database:
                raise ValueError(
                    f"component {component.name!r} database does not match resolved database."
                )
        object.__setattr__(self, "components", components)
        object.__setattr__(
            self,
            "calculation_content_sha256",
            _sha256_text(
                self.calculation_content_sha256,
                field="calculation_content_sha256",
            ),
        )

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON-compatible identity mapping with a fixed key order."""
        return {
            "schema_version": self.schema_version,
            "database": self.database.to_mapping(),
            "components": [component.to_mapping() for component in self.components],
            "calculation_content_sha256": self.calculation_content_sha256,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "ResolvedAtomicDataIdentity":
        """Validate and construct a resolved identity from result metadata."""
        database = value.get("database")
        components = value.get("components")
        if not isinstance(database, Mapping):
            raise ValueError("resolved identity database field must be a mapping.")
        if not isinstance(components, list):
            raise ValueError("resolved identity components field must be a list.")
        component_records = []
        for component in components:
            if not isinstance(component, Mapping):
                raise ValueError("resolved identity component entries must be mappings.")
            component_records.append(AtomicDataComponentIdentity.from_mapping(component))
        return cls(
            database=AtomicDatabaseIdentity.from_mapping(database),
            components=tuple(component_records),
            calculation_content_sha256=str(value.get("calculation_content_sha256", "")),
            schema_version=int(value.get("schema_version", 0)),
        )


__all__ = [
    "ATOMIC_DATA_IDENTITY_SCHEMA_VERSION",
    "AtomicDataComponentIdentity",
    "AtomicDatabaseIdentity",
    "AtomicDataSelection",
    "ResolvedAtomicDataIdentity",
    "new_component_digest",
    "update_digest_with_array",
]
