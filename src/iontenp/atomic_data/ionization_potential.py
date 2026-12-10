"""Generate AtomDB ionization-potential tables.

Ionization potentials are static atomic data for transitions from charge
state ``q`` to ``q + 1``.  They are stored separately from rate tables because
they are not rates and are used by different physical source terms.  Values in
this module are stored in erg.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.identity import (
    AtomicDatabaseIdentity,
    AtomicDataComponentIdentity,
    new_component_digest,
    update_digest_with_array,
)
from iontenp.atomic_data.registry import activated_atomdb_version
from iontenp.atomic_data.table_identity import table_database
from iontenp.core import ERG_PER_EV, atomic_number, get_element_table

Array1D = npt.NDArray[np.float64]
IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION = 1
IONIZATION_POTENTIAL_TABLE_KIND = "atomdb_ionization_potential_table"


def get_ionpot(*args, **kwargs):
    """Call pyatomdb lazily; kept as a narrow test seam."""
    from pyatomdb.atomdb import get_ionpot as pyatomdb_get_ionpot

    return pyatomdb_get_ionpot(*args, **kwargs)


def _normalize_elements(elements: Iterable[str]) -> tuple[str, ...]:
    table = get_element_table()
    out = tuple(str(element) for element in elements)
    if not out:
        raise ValueError("elements must not be empty.")
    if len(set(out)) != len(out):
        raise ValueError("elements must not contain duplicates.")
    unsupported = [element for element in out if element not in table]
    if unsupported:
        raise ValueError(f"Unsupported element symbols: {unsupported!r}.")
    return out


def _read_npz_scalar_str(value: npt.ArrayLike) -> str:
    return str(np.asarray(value).item())


def _generation_conditions_metadata(metadata: Mapping[str, Any]) -> dict[str, object]:
    conditions = {
        "backend": "pyatomdb.atomdb.get_ionpot",
        "input_unit": "eV",
        "output_unit": "erg",
        "z1_convention": "charge_state + 1",
        "charge_state_range": "0 <= charge_state <= Z - 1",
        "fallback_policy": "none",
    }
    supplied = metadata.get("generation_conditions")
    if isinstance(supplied, Mapping):
        conditions.update(dict(supplied))
    return conditions


def _complete_ionization_potential_metadata(
    metadata: Mapping[str, Any],
    *,
    atomdb_version: str,
    elements: Iterable[str],
) -> dict[str, object]:
    database = table_database(atomdb_version, metadata) if "database" in metadata else None
    if database is not None and database.family == "spex":
        return {
            **dict(metadata),
            "database": database.to_mapping(),
            "elements": list(elements),
            "schema_kind": "spex_ionization_potential_table",
            "schema_version": IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
            "ionization_potential_unit": "erg",
        }
    completed = dict(metadata)
    completed["atomdb_version"] = str(atomdb_version)
    completed["elements"] = list(elements)
    completed["schema_kind"] = IONIZATION_POTENTIAL_TABLE_KIND
    completed["schema_version"] = IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION
    completed["ionization_potential_unit"] = "erg"
    completed["generation_conditions"] = _generation_conditions_metadata(completed)
    return completed


@dataclass(frozen=True)
class IonizationPotentialTable:
    """Ionization potentials for transitions ``q -> q + 1``.

    Parameters
    ----------
    ionization_potential_erg_by_element
        Mapping from element symbol to ionization potentials in erg.  For an
        element with nuclear charge ``Z``, the array shape must be ``(Z,)``.
        Entry ``q`` is the potential for the transition from charge state
        ``q`` to ``q + 1``.
    atomdb_version
        AtomDB version used to generate the table.
    metadata
        JSON-serializable metadata recording how the table was made.

    Notes
    -----
    Ionization potentials are deliberately not stored in
    :class:`iontenp.atomic_data.charge_state_rates.ChargeStateRateTable`.
    Evolution code combines the separate tables through
    :class:`iontenp.evolution.atomic_data.EvolutionAtomicData`.
    """

    ionization_potential_erg_by_element: Mapping[str, Array1D]
    atomdb_version: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate element coverage and successive ionization energies.

        For nuclear charge ``Z``, the stored ``Z`` non-negative finite values
        describe the ``q -> q + 1`` ionization potentials in erg.
        """
        clean: dict[str, Array1D] = {}
        for element, values_raw in self.ionization_potential_erg_by_element.items():
            if element not in get_element_table():
                raise ValueError(
                    f"Unsupported element symbol in ionization potentials: {element!r}."
                )
            z_nuclear = atomic_number(element)
            values = np.asarray(values_raw, dtype=np.float64)
            if values.shape != (z_nuclear,):
                raise ValueError(
                    f"ionization potentials for {element!r} must have shape {(z_nuclear,)}."
                )
            if np.any(~np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"ionization potentials for {element!r} contain invalid values.")
            clean[str(element)] = values
        if not clean:
            raise ValueError("ionization_potential_erg_by_element must not be empty.")
        object.__setattr__(self, "ionization_potential_erg_by_element", clean)
        object.__setattr__(
            self,
            "metadata",
            _complete_ionization_potential_metadata(
                self.metadata,
                atomdb_version=str(self.atomdb_version),
                elements=clean,
            ),
        )

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in table order.

        Returns
        -------
        tuple[str, ...]
            Element symbols matching the keys of
            ``ionization_potential_erg_by_element``.
        """
        return tuple(self.ionization_potential_erg_by_element.keys())

    def get_ionization_potential_erg(self, element: str) -> Array1D:
        """Return ionization potentials for one element.

        Parameters
        ----------
        element
            Element symbol.

        Returns
        -------
        numpy.ndarray
            Copy of the ionization-potential array in erg.  Entry ``q`` is
            the transition ``q -> q + 1``.

        Raises
        ------
        KeyError
            If the table does not contain ``element``.
        """
        if element not in self.ionization_potential_erg_by_element:
            raise KeyError(f"Ionization potentials are unavailable for element {element!r}.")
        return np.asarray(
            self.ionization_potential_erg_by_element[element], dtype=np.float64
        ).copy()

    @property
    def database(self) -> AtomicDatabaseIdentity:
        """Return the actual database identity of this component."""
        return table_database(self.atomdb_version, self.metadata)

    @property
    def kind(self) -> str:
        """Return a family-specific storage kind, preserving legacy AtomDB files."""
        return (
            IONIZATION_POTENTIAL_TABLE_KIND
            if self.metadata.get("database", {}).get("family", "atomdb") == "atomdb"
            else "spex_ionization_potential_table"
        )

    def content_digest(self) -> str:
        """Return the path-independent scientific content digest."""
        digest = new_component_digest(
            database_family=self.metadata.get("database", {}).get("family", "atomdb"),
            database_release=self.metadata.get("database", {}).get("release", self.atomdb_version),
            kind=self.kind,
            schema_version=IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
        )
        for element in self.element_symbols:
            update_digest_with_array(
                digest,
                f"ip_{element}_erg",
                self.ionization_potential_erg_by_element[element],
            )
        return digest.hexdigest()

    def component_identity(self) -> AtomicDataComponentIdentity:
        """Return the database and content identity of this table."""
        return AtomicDataComponentIdentity(
            name="ionization_potentials",
            kind=self.kind,
            schema_version=IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
            database=self.database,
            content_sha256=self.content_digest(),
        )


def build_atomdb_ionization_potential_table(
    *,
    atomdb_version: str,
    elements: Iterable[str],
    datacache: Mapping[str, object] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> IonizationPotentialTable:
    """Build an AtomDB ionization-potential table.

    Parameters
    ----------
    atomdb_version
        AtomDB version passed to pyatomdb before evaluating ionization
        potentials.
    elements
        Element symbols to include.
    datacache
        Optional pyatomdb data cache.  A copy is used internally.
    metadata
        Optional metadata, recording how the table was made, attached to it.

    Returns
    -------
    IonizationPotentialTable
        Ionization potentials in erg.

    Raises
    ------
    ValueError
        If an element symbol is invalid or the generated arrays fail table
        validation.

    Notes
    -----
    pyatomdb returns ionization potentials in eV.  This function converts them
    to erg using the package CGS constants before constructing the table.
    """
    element_symbols = _normalize_elements(elements)
    cache: dict[str, object] = {} if datacache is None else dict(datacache)

    data: dict[str, Array1D] = {}
    with activated_atomdb_version(str(atomdb_version), allow_download=False):
        for element in element_symbols:
            z_nuclear = atomic_number(element)
            ionpot_eV = np.zeros(z_nuclear, dtype=np.float64)
            for charge_state in range(z_nuclear):
                z1 = charge_state + 1
                ionpot_eV[charge_state] = float(get_ionpot(z_nuclear, z1, datacache=cache))
            data[element] = ionpot_eV * ERG_PER_EV

    generation_conditions: dict[str, object] = {
        "backend": "pyatomdb.atomdb.get_ionpot",
        "input_unit": "eV",
        "output_unit": "erg",
        "z1_convention": "charge_state + 1",
        "charge_state_range": "0 <= charge_state <= Z - 1",
        "fallback_policy": "none",
    }
    generation_metadata: dict[str, object] = {}
    if metadata is not None:
        generation_metadata.update(dict(metadata))
        supplied_conditions = generation_metadata.pop("generation_conditions", None)
        if isinstance(supplied_conditions, Mapping):
            generation_conditions.update(dict(supplied_conditions))
    generation_metadata["generation_conditions"] = generation_conditions

    return IonizationPotentialTable(
        ionization_potential_erg_by_element=data,
        atomdb_version=str(atomdb_version),
        metadata=generation_metadata,
    )


def write_ionization_potential_table_npz(
    table: IonizationPotentialTable,
    path: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Write an AtomDB ionization-potential table to ``.npz``.

    Parameters
    ----------
    table
        Ionization-potential table to serialize.
    path
        Output path.  Parent directories are created if needed.
    metadata
        Optional metadata merged into ``table.metadata`` for this file.

    Returns
    -------
    pathlib.Path
        Path to the written ``.npz`` file.

    Notes
    -----
    The file records schema ``kind`` and ``schema_version`` fields, AtomDB
    version, element order, metadata JSON, and one ``ip_<element>_erg`` array
    per element.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_metadata = dict(table.metadata)
    if metadata is not None:
        merged_metadata.update(dict(metadata))
    merged_metadata = _complete_ionization_potential_metadata(
        merged_metadata,
        atomdb_version=str(table.atomdb_version),
        elements=table.element_symbols,
    )
    arrays: dict[str, object] = {
        "schema_version": np.asarray(IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION, dtype=np.int64),
        "kind": np.asarray(table.kind),
        "atomdb_version": np.asarray(str(table.atomdb_version)),
        "elements": np.asarray(table.element_symbols),
        "metadata_json": np.asarray(json.dumps(merged_metadata, sort_keys=True)),
    }
    for element, values in table.ionization_potential_erg_by_element.items():
        arrays[f"ip_{element}_erg"] = np.asarray(values, dtype=np.float64)
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_ionization_potential_table_npz(path: str | Path) -> IonizationPotentialTable:
    """Load an AtomDB ionization-potential table from ``.npz``.

    Parameters
    ----------
    path
        Input ``.npz`` path.

    Returns
    -------
    IonizationPotentialTable
        Validated ionization-potential table.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file schema kind or schema version is unsupported, if an
        expected element array is missing, or if table validation fails.
    """
    npz_source = Path(path)
    if not npz_source.is_file():
        raise FileNotFoundError(f"Ionization-potential table file not found: {npz_source}")
    with np.load(npz_source, allow_pickle=False) as npz:
        kind = _read_npz_scalar_str(npz["kind"])
        if kind not in {IONIZATION_POTENTIAL_TABLE_KIND, "spex_ionization_potential_table"}:
            raise ValueError(f"Unsupported ionization-potential table kind: {kind!r}.")
        version = int(np.asarray(npz["schema_version"]).item())
        if version != IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported ionization-potential table schema version: {version}.")
        elements = tuple(str(x) for x in np.asarray(npz["elements"]))
        atomdb_version = _read_npz_scalar_str(npz["atomdb_version"])
        metadata = {}
        if "metadata_json" in npz:
            metadata = json.loads(_read_npz_scalar_str(npz["metadata_json"]))
        data: dict[str, Array1D] = {}
        for element in elements:
            key = f"ip_{element}_erg"
            if key not in npz:
                raise ValueError(f"Missing ionization-potential table array {key!r}.")
            data[element] = np.asarray(npz[key], dtype=np.float64)
    table = IonizationPotentialTable(
        ionization_potential_erg_by_element=data,
        atomdb_version=atomdb_version,
        metadata=metadata,
    )

    if table.kind != kind:
        raise ValueError("Stored table kind does not match database identity.")
    return table


__all__ = [
    "IONIZATION_POTENTIAL_TABLE_KIND",
    "IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION",
    "IonizationPotentialTable",
    "build_atomdb_ionization_potential_table",
    "load_ionization_potential_table_npz",
    "write_ionization_potential_table_npz",
]
