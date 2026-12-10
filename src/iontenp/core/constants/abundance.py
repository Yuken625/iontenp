"""Checked solar-abundance tables and their literature sources."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from importlib.resources import files
from typing import Mapping

_DATA_RESOURCE = files("iontenp.data").joinpath("solar_abundance_tables_xspec.json")
_SCHEMA_VERSION = 1
_DATASET_ID = "iontenp.xspec_solar_abundance_tables"


def _canonical_tables_sha256(tables: object) -> str:
    payload = json.dumps(
        tables,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def _load_solar_abundance_dataset() -> dict[str, object]:
    data = json.loads(_DATA_RESOURCE.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid abundance dataset format: {_DATA_RESOURCE}")
    if data.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(
            "Unsupported solar-abundance schema_version "
            f"{data.get('schema_version')!r}; expected {_SCHEMA_VERSION}."
        )
    if data.get("dataset_id") != _DATASET_ID:
        raise ValueError(
            f"Invalid solar-abundance dataset_id {data.get('dataset_id')!r}; "
            f"expected {_DATASET_ID!r}."
        )
    if not isinstance(data.get("dataset_version"), str) or not data["dataset_version"]:
        raise ValueError("Solar-abundance dataset_version must be a non-empty string.")

    tables = data.get("tables")
    provenance = data.get("table_provenance")
    source = data.get("source")
    if not isinstance(tables, dict) or not tables:
        raise ValueError(f"Invalid abundance tables in {_DATA_RESOURCE}.")
    if not isinstance(provenance, dict) or set(provenance) != set(tables):
        raise ValueError("Solar-abundance provenance keys must match table keys exactly.")
    if not isinstance(source, dict):
        raise ValueError("Solar-abundance source metadata must be an object.")

    expected_hash = data.get("tables_sha256")
    actual_hash = _canonical_tables_sha256(tables)
    if expected_hash != actual_hash:
        raise ValueError(
            "Solar-abundance tables checksum mismatch: "
            f"expected {expected_hash!r}, calculated {actual_hash!r}."
        )

    validated_tables: dict[str, dict[str, float]] = {}
    element_order: tuple[str, ...] | None = None
    for table_name, values in tables.items():
        if not isinstance(table_name, str) or not isinstance(values, dict) or not values:
            raise ValueError(f"Invalid abundance table format for {table_name!r}.")
        symbols = tuple(str(symbol) for symbol in values)
        if element_order is None:
            element_order = symbols
        elif symbols != element_order:
            raise ValueError("All solar-abundance tables must use the same element order.")
        converted = {str(symbol): float(value) for symbol, value in values.items()}
        if converted.get("H") != 1.0:
            raise ValueError(f"Solar-abundance table {table_name!r} must define H = 1.0.")
        if any(not math.isfinite(value) or value < 0.0 for value in converted.values()):
            raise ValueError(
                f"Solar-abundance table {table_name!r} contains a non-finite or negative value."
            )
        validated_tables[table_name] = converted

        entry = provenance[table_name]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid provenance for solar-abundance table {table_name!r}.")
        if not isinstance(entry.get("primary_source_location_verified"), bool):
            raise ValueError(
                "Solar-abundance provenance must explicitly record "
                f"primary_source_location_verified for {table_name!r}."
            )

    return {
        **data,
        "tables": validated_tables,
        "tables_sha256": actual_hash,
    }


def _load_solar_abundance_tables() -> dict[str, dict[str, float]]:
    tables = _load_solar_abundance_dataset()["tables"]
    assert isinstance(tables, dict)
    return tables


def available_abundance_tables() -> tuple[str, ...]:
    """Return the names of the bundled abundance tables accepted as ``abundance_table``."""
    return tuple(sorted(_load_solar_abundance_tables().keys()))


def get_solar_abundance_table(name: str) -> Mapping[str, float]:
    """Return a copy of a solar-abundance table by name."""
    tables = _load_solar_abundance_tables()
    if name not in tables:
        raise KeyError(
            f"Unknown solar abundance table {name!r}. Available: {available_abundance_tables()}"
        )
    return dict(tables[name])


def solar_abundance_dataset_metadata(name: str | None = None) -> dict[str, object]:
    """Return a copy of the dataset metadata and, optionally, the source of one table."""
    data = _load_solar_abundance_dataset()
    source = data["source"]
    assert isinstance(source, dict)
    metadata: dict[str, object] = {
        "solar_abundance_dataset_id": data["dataset_id"],
        "solar_abundance_dataset_version": data["dataset_version"],
        "solar_abundance_tables_sha256": data["tables_sha256"],
        "solar_abundance_primary_source_verification": source.get("primary_source_verification"),
    }
    if name is not None:
        provenance = data["table_provenance"]
        assert isinstance(provenance, dict)
        if name not in provenance:
            raise KeyError(
                f"Unknown solar abundance table {name!r}. Available: {available_abundance_tables()}"
            )
        entry = provenance[name]
        assert isinstance(entry, dict)
        metadata.update(
            {
                "solar_abundance_citation": entry.get("citation"),
                "solar_abundance_bibcode": entry.get("bibcode"),
                "solar_abundance_source_location": entry.get("source_location"),
                "solar_abundance_primary_source_location_verified": entry.get(
                    "primary_source_location_verified"
                ),
            }
        )
        for key in (
            "normalization_rule",
            "missing_value_rule",
            "composition_rule",
            "verification_note",
        ):
            if key in entry:
                metadata[f"solar_abundance_{key}"] = entry[key]
    return metadata


def validate_solar_abundance_release_provenance() -> None:
    """Raise unless every table has been checked against the table and column of its paper."""
    data = _load_solar_abundance_dataset()
    provenance = data["table_provenance"]
    assert isinstance(provenance, dict)
    unresolved = sorted(
        name
        for name, entry in provenance.items()
        if not isinstance(entry, dict) or entry.get("primary_source_location_verified") is not True
    )
    if unresolved:
        raise RuntimeError(
            "Solar-abundance provenance check failed: primary-source table/column provenance is "
            f"unverified for {', '.join(unresolved)}."
        )


__all__ = [
    "available_abundance_tables",
    "get_solar_abundance_table",
    "solar_abundance_dataset_metadata",
    "validate_solar_abundance_release_provenance",
]
