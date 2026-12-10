"""Electron-ionization transitions and adjacent RR+DR, independent of the ODE treatment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from iontenp.atomic_data.charge_state_rates import K_PER_KEV, ChargeStateRateTable
from iontenp.atomic_data.identity import (
    AtomicDatabaseIdentity,
    AtomicDataComponentIdentity,
    new_component_digest,
    update_digest_with_array,
)
from iontenp.core import atomic_number

CHARGE_TRANSITION_TABLE_KIND = "electron_charge_transition_rate_table"
CHARGE_TRANSITION_TABLE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ChargeTransitionRateTable:
    """Finite electron rates with explicit ionization source/destination charges.

    For each element, ``ionization_cm3_s`` has axes (temperature, edge).
    ``source_charge`` and ``destination_charge`` identify each upward edge;
    recombination has axes (temperature, q), with q+1 -> q as in the legacy
    adjacent table. Units are K and cm^3/s. Diagonal loss terms are not stored.
    """

    te_grid_K: np.ndarray
    source_charge: Mapping[str, np.ndarray]
    destination_charge: Mapping[str, np.ndarray]
    ionization_cm3_s: Mapping[str, np.ndarray]
    recombination_cm3_s: Mapping[str, np.ndarray]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        grid = np.array(self.te_grid_K, dtype=float, copy=True)
        if (
            grid.ndim != 1
            or not grid.size
            or not np.all(np.isfinite(grid))
            or np.any(grid <= 0)
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError("Require a positive finite increasing temperature grid.")
        symbols = tuple(self.ionization_cm3_s)
        if not symbols or any(
            set(m) != set(symbols)
            for m in (self.source_charge, self.destination_charge, self.recombination_cm3_s)
        ):
            raise ValueError("Transition table element keys must match and be nonempty.")
        database = AtomicDatabaseIdentity.from_mapping(self.metadata["database"])
        if database.family not in {"spex", "atomdb"}:
            raise ValueError("Unsupported electron transition table database family.")
        copies = {
            key: {}
            for key in (
                "source_charge",
                "destination_charge",
                "ionization_cm3_s",
                "recombination_cm3_s",
            )
        }
        for e in symbols:
            z = atomic_number(e)
            src_raw, dst_raw = (
                np.asarray(self.source_charge[e]),
                np.asarray(self.destination_charge[e]),
            )
            src, dst = src_raw.astype(np.int64), dst_raw.astype(np.int64)
            if (
                src.ndim != 1
                or dst.shape != src.shape
                or not np.array_equal(src, src_raw)
                or not np.array_equal(dst, dst_raw)
                or np.any(src < 0)
                or np.any(dst > z)
                or np.any(dst <= src)
            ):
                raise ValueError("Invalid upward transition source/destination charges.")
            edges = list(zip(src.tolist(), dst.tolist(), strict=True))
            if len(set(edges)) != len(edges) or edges != sorted(edges):
                raise ValueError("Require unique, sorted ionization edges.")
            ion = np.array(self.ionization_cm3_s[e], dtype=float, copy=True)
            rec = np.array(self.recombination_cm3_s[e], dtype=float, copy=True)
            if ion.shape != (grid.size, src.size) or rec.shape != (grid.size, z):
                raise ValueError("Transition rate array shapes do not match grid/edges/element.")
            if any(np.any(~np.isfinite(a)) or np.any(a < 0) for a in (ion, rec)):
                raise ValueError("Transition rates must be finite and nonnegative.")
            for key, a in zip(copies, (src, dst, ion, rec), strict=True):
                a.setflags(write=False)
                copies[key][e] = a
        grid.setflags(write=False)
        object.__setattr__(self, "te_grid_K", grid)
        for key, value in copies.items():
            object.__setattr__(self, key, MappingProxyType(value))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def database(self):
        return AtomicDatabaseIdentity.from_mapping(self.metadata["database"])

    @property
    def atomdb_version(self):
        return self.database.release if self.database.family == "atomdb" else ""

    @property
    def kind(self):
        return CHARGE_TRANSITION_TABLE_KIND

    @property
    def te_grid_keV(self):
        return self.te_grid_K / K_PER_KEV

    def to_finite(self, *, nan_policy="zero"):
        """Return this validated finite table; no NaNs are silently replaced."""
        if nan_policy != "zero":
            raise ValueError("nan_policy must be 'zero'.")
        return self

    def single_ionization_table(self):
        """Project exact q -> q+1 edges without redistributing multi-electron rates."""
        ion = {}
        for e, values in self.ionization_cm3_s.items():
            ion[e] = np.zeros((len(self.te_grid_K), atomic_number(e)))
            mask = self.destination_charge[e] == self.source_charge[e] + 1
            ion[e][:, self.source_charge[e][mask]] = values[:, mask]
        return ChargeStateRateTable(
            te_grid_K=self.te_grid_K,
            atomdb_version=self.atomdb_version,
            ionization_cm3_s=ion,
            recombination_cm3_s=self.recombination_cm3_s,
            metadata={**self.metadata, "multiple_ionization": False},
        )

    def content_digest(self):
        digest = new_component_digest(
            database_family=self.database.family,
            database_release=self.database.release,
            kind=self.kind,
            schema_version=CHARGE_TRANSITION_TABLE_SCHEMA_VERSION,
        )
        update_digest_with_array(digest, "te_K", self.te_grid_K)
        for e in self.ionization_cm3_s:
            for key in (
                "source_charge",
                "destination_charge",
                "ionization_cm3_s",
                "recombination_cm3_s",
            ):
                update_digest_with_array(digest, f"{key}_{e}", getattr(self, key)[e])
        return digest.hexdigest()

    def component_identity(self):
        return AtomicDataComponentIdentity(
            name="charge_state_rates",
            kind=self.kind,
            schema_version=CHARGE_TRANSITION_TABLE_SCHEMA_VERSION,
            database=self.database,
            content_sha256=self.content_digest(),
        )


def write_charge_transition_table(table: ChargeTransitionRateTable, path: str | Path):
    """Write the explicit-edge schema, refusing to overwrite an existing file."""
    path = Path(path)
    arrays = {
        "kind": table.kind,
        "schema_version": CHARGE_TRANSITION_TABLE_SCHEMA_VERSION,
        "te_K": table.te_grid_K,
        "elements": np.array(tuple(table.ionization_cm3_s)),
        "metadata": json.dumps(dict(table.metadata), sort_keys=True),
    }
    for e in table.ionization_cm3_s:
        for key in (
            "source_charge",
            "destination_charge",
            "ionization_cm3_s",
            "recombination_cm3_s",
        ):
            arrays[f"{key}_{e}"] = getattr(table, key)[e]
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


def load_charge_transition_table(path: str | Path):
    """Load only the explicit-edge schema, with full structural validation."""
    with np.load(path, allow_pickle=False) as a:
        if (
            str(a["kind"].item()) != CHARGE_TRANSITION_TABLE_KIND
            or int(a["schema_version"].item()) != 1
        ):
            raise ValueError("Unsupported charge transition table schema.")
        elements = a["elements"].tolist()
        if len(set(elements)) != len(elements):
            raise ValueError("Duplicate transition table elements.")
        kwargs = {
            key: {e: a[f"{key}_{e}"].copy() for e in elements}
            for key in (
                "source_charge",
                "destination_charge",
                "ionization_cm3_s",
                "recombination_cm3_s",
            )
        }
        return ChargeTransitionRateTable(
            te_grid_K=a["te_K"].copy(), metadata=json.loads(a["metadata"].item()), **kwargs
        )
