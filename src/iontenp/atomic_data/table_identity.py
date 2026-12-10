"""Database identity for legacy AtomDB and explicitly identified SPEX tables."""

from collections.abc import Mapping

from iontenp.atomic_data.identity import AtomicDatabaseIdentity


def table_database(atomdb_version: str, metadata: Mapping[str, object]) -> AtomicDatabaseIdentity:
    """Resolve a component database without labelling SPEX as AtomDB."""
    value = metadata.get("database")
    if value is None:
        return AtomicDatabaseIdentity(family="atomdb", release=atomdb_version)
    if not isinstance(value, Mapping):
        raise ValueError("Table metadata.database must be a database identity mapping.")
    database = AtomicDatabaseIdentity.from_mapping(value)
    if database.family not in {"atomdb", "spex"}:
        raise ValueError(f"Unsupported table database family: {database.family!r}.")
    if database.family == "spex" and atomdb_version:
        raise ValueError("SPEX tables must not specify atomdb_version.")
    if database.family == "atomdb" and database.release != atomdb_version:
        raise ValueError("Table database does not match atomdb_version.")
    return database
