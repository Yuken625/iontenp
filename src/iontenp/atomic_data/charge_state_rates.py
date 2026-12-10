"""Single-ionization charge-state rate tables (q -> q+1 and q+1 -> q).

:meth:`ChargeTransitionRateTable.single_ionization_table` projects the prepared
transition table to this form. The temperature axis is electron temperature in
Kelvin, and the stored rates have units of ``cm^3 s^-1``. NaNs are allowed so
that user-supplied tables can mark temperatures without data; runtime
finite-value handling belongs to the evolution layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.identity import (
    AtomicDatabaseIdentity,
    AtomicDataComponentIdentity,
    new_component_digest,
    update_digest_with_array,
)
from iontenp.atomic_data.table_identity import table_database
from iontenp.core import atomic_number, get_element_table

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]
K_PER_KEV = 1.160451812e7
CHARGE_STATE_RATE_TABLE_TE_MIN_K = 1.0e4
CHARGE_STATE_RATE_TABLE_TE_MAX_K = 1.0e9
DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE = 10_000
ChargeStateRateNanPolicy = Literal["zero"]
CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION = 1
CHARGE_STATE_RATE_TABLE_KIND = "atomdb_charge_state_rate_table"
CHARGE_STATE_RATE_TABLE_STANDARD_TEMPERATURE_GRID_KIND = "standard_1e4_1e9_K_logspace"
CHARGE_STATE_RATE_TABLE_CUSTOM_TEMPERATURE_GRID_KIND = "custom_strictly_increasing_K"


def _as_temperature_grid_K(te_grid_K: npt.ArrayLike) -> Array1D:
    te = np.asarray(te_grid_K, dtype=np.float64)
    if te.ndim != 1 or te.size == 0:
        raise ValueError("te_grid_K must be a non-empty 1D array.")
    if np.any(~np.isfinite(te)) or np.any(te <= 0.0):
        raise ValueError("te_grid_K must contain positive finite values.")
    if te.size > 1 and np.any(np.diff(te) <= 0.0):
        raise ValueError("te_grid_K must be strictly increasing.")
    return te


def default_charge_state_rate_temperature_grid_K(
    n_temperature: int = DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE,
) -> Array1D:
    """Return the standard AtomDB charge-state rate-table temperature grid.

    Parameters
    ----------
    n_temperature
        Number of logarithmically spaced grid points.  The value must be at
        least two.

    Returns
    -------
    numpy.ndarray
        Strictly increasing one-dimensional electron-temperature grid in
        Kelvin.  The first and last values are explicitly set to
        ``1.0e4`` and ``1.0e9`` K.

    Notes
    -----
    Kelvin is the axis passed to AtomDB.  A keV grid should not be
    generated first and converted back to Kelvin, because endpoint roundoff can
    move the upper bound outside AtomDB's nominal rate range.
    """
    if int(n_temperature) < 2:
        raise ValueError("n_temperature must be at least 2.")
    te = np.logspace(
        np.log10(CHARGE_STATE_RATE_TABLE_TE_MIN_K),
        np.log10(CHARGE_STATE_RATE_TABLE_TE_MAX_K),
        int(n_temperature),
        dtype=np.float64,
    )
    te[0] = CHARGE_STATE_RATE_TABLE_TE_MIN_K
    te[-1] = CHARGE_STATE_RATE_TABLE_TE_MAX_K
    return te


def is_standard_charge_state_rate_temperature_grid_K(te_grid_K: npt.ArrayLike) -> bool:
    """Return whether a grid matches the standard charge-state rate-table grid.

    Parameters
    ----------
    te_grid_K
        Candidate electron-temperature grid in Kelvin.

    Returns
    -------
    bool
        ``True`` when the grid is the standard logarithmic
        ``1.0e4``--``1.0e9`` K grid with the same number of points.
    """
    te = _as_temperature_grid_K(te_grid_K)
    if te.size < 2:
        return False
    reference = default_charge_state_rate_temperature_grid_K(te.size)
    return bool(np.array_equal(te, reference))


def _temperature_grid_metadata(te_grid_K: Array1D) -> dict[str, object]:
    grid_kind = (
        CHARGE_STATE_RATE_TABLE_STANDARD_TEMPERATURE_GRID_KIND
        if is_standard_charge_state_rate_temperature_grid_K(te_grid_K)
        else CHARGE_STATE_RATE_TABLE_CUSTOM_TEMPERATURE_GRID_KIND
    )
    return {
        "unit": "K",
        "kind": grid_kind,
        "n_temperature": int(te_grid_K.size),
        "min_K": float(te_grid_K[0]),
        "max_K": float(te_grid_K[-1]),
        "standard_min_K": CHARGE_STATE_RATE_TABLE_TE_MIN_K,
        "standard_max_K": CHARGE_STATE_RATE_TABLE_TE_MAX_K,
    }


def _generation_conditions_metadata(metadata: Mapping[str, Any]) -> dict[str, object]:
    conditions = {
        "rate_unit": "cm^3 s^-1",
        "temperature_unit": "K",
        "raw_nan_policy": "preserve",
        "runtime_nan_policy_owner": "iontenp.evolution.charge_state_rates.ChargeStateRateProvider",
        "interpolation_policy_owner": "iontenp.evolution.charge_state_rates.ChargeStateRateProvider",
        "temperature_out_of_bounds_policy": "provider_endpoint",
    }
    supplied = metadata.get("generation_conditions")
    if isinstance(supplied, Mapping):
        conditions.update(dict(supplied))
    return conditions


def _complete_rate_table_metadata(
    metadata: Mapping[str, Any],
    *,
    atomdb_version: str,
    te_grid_K: Array1D,
    elements: Iterable[str],
) -> dict[str, object]:
    database = table_database(atomdb_version, metadata) if "database" in metadata else None
    if database is not None and database.family == "spex":
        return {
            **dict(metadata),
            "database": database.to_mapping(),
            "elements": list(elements),
            "schema_kind": "spex_charge_state_rate_table",
            "schema_version": CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION,
            "temperature_grid": _temperature_grid_metadata(te_grid_K),
        }
    completed = dict(metadata)
    completed["atomdb_version"] = str(atomdb_version)
    completed["elements"] = list(elements)
    completed["schema_kind"] = CHARGE_STATE_RATE_TABLE_KIND
    completed["schema_version"] = CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION
    completed["temperature_grid"] = _temperature_grid_metadata(te_grid_K)
    completed["generation_conditions"] = _generation_conditions_metadata(completed)
    return completed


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


@dataclass(frozen=True)
class ChargeStateRateTable:
    """AtomDB ionization/recombination rates with domain NaNs preserved.

    Parameters
    ----------
    te_grid_K
        One-dimensional electron-temperature grid in Kelvin.
    ionization_cm3_s
        Mapping from element symbol to ionization rates in ``cm^3 s^-1``.
        For an element with nuclear charge ``Z``, each array must have shape
        ``(n_temperature, Z)``.  Column ``q`` is the transition from charge
        state ``q`` to ``q + 1``.
    recombination_cm3_s
        Mapping from element symbol to recombination rates in ``cm^3 s^-1``.
        Shapes match ``ionization_cm3_s``; column ``q`` is ``q + 1 -> q``.
    atomdb_version
        AtomDB version used to generate the table.
    metadata
        JSON-serializable metadata recording how the table was made.  The table
        adds the metadata needed to reproduce and interpret it: AtomDB version, schema, element order, temperature grid, and
        generation conditions.

    Notes
    -----
    Finite non-negative values and NaNs are allowed; infinities and negative
    rates are rejected.  NaNs mark temperatures without data.  Interpolation,
    endpoint handling, and the treatment of NaNs are deliberately not applied here;
    they belong to ``ChargeStateRateProvider``.
    """

    te_grid_K: Array1D
    ionization_cm3_s: Mapping[str, Array2D]
    recombination_cm3_s: Mapping[str, Array2D]
    atomdb_version: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate shapes, values, element coverage, and artefact metadata.

        Raw finite-domain ``NaN`` values are retained as provenance; negative
        values and infinities are rejected. Runtime interpolation policy is
        intentionally not applied to this storage object.
        """
        te_K = _as_temperature_grid_K(self.te_grid_K)
        ion_keys = set(self.ionization_cm3_s)
        rec_keys = set(self.recombination_cm3_s)
        if ion_keys != rec_keys:
            raise ValueError(
                "ionization_cm3_s and recombination_cm3_s must contain the same elements."
            )

        ion_clean: dict[str, Array2D] = {}
        rec_clean: dict[str, Array2D] = {}
        for element in self.ionization_cm3_s:
            if element not in get_element_table():
                raise ValueError(f"Unsupported element symbol in rates: {element!r}.")
            z_nuclear = atomic_number(element)
            expected_shape = (te_K.size, z_nuclear)
            ion = np.asarray(self.ionization_cm3_s[element], dtype=np.float64)
            rec = np.asarray(self.recombination_cm3_s[element], dtype=np.float64)
            if ion.shape != expected_shape:
                raise ValueError(f"ionization_cm3_s[{element!r}] must have shape {expected_shape}.")
            if rec.shape != expected_shape:
                raise ValueError(
                    f"recombination_cm3_s[{element!r}] must have shape {expected_shape}."
                )
            for label, arr in (("ionization", ion), ("recombination", rec)):
                if np.any(np.isinf(arr)):
                    raise ValueError(f"{label} rates for {element!r} contain infinite values.")
                if np.any(arr < 0.0):
                    raise ValueError(f"{label} rates for {element!r} must be non-negative.")
            ion_clean[element] = ion
            rec_clean[element] = rec

        object.__setattr__(self, "te_grid_K", te_K)
        object.__setattr__(self, "ionization_cm3_s", ion_clean)
        object.__setattr__(self, "recombination_cm3_s", rec_clean)
        object.__setattr__(
            self,
            "metadata",
            _complete_rate_table_metadata(
                self.metadata,
                atomdb_version=str(self.atomdb_version),
                te_grid_K=te_K,
                elements=ion_clean,
            ),
        )

    @property
    def te_grid_keV(self) -> Array1D:
        """Return the temperature grid converted to keV.

        Returns
        -------
        numpy.ndarray
            Derived electron-temperature grid in keV.  The Kelvin grid remains
            the authoritative axis used for AtomDB table generation.
        """
        return np.asarray(self.te_grid_K, dtype=np.float64) / K_PER_KEV

    @property
    def database(self) -> AtomicDatabaseIdentity:
        """Return the actual database identity of this component."""
        return table_database(self.atomdb_version, self.metadata)

    @property
    def kind(self) -> str:
        """Return a family-specific storage kind, preserving legacy AtomDB files."""
        return (
            CHARGE_STATE_RATE_TABLE_KIND
            if self.metadata.get("database", {}).get("family", "atomdb") == "atomdb"
            else "spex_charge_state_rate_table"
        )

    def content_digest(self) -> str:
        """Return the path-independent scientific content digest."""
        digest = new_component_digest(
            database_family=self.metadata.get("database", {}).get("family", "atomdb"),
            database_release=self.metadata.get("database", {}).get("release", self.atomdb_version),
            kind=self.kind,
            schema_version=CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION,
        )
        update_digest_with_array(digest, "te_K", self.te_grid_K)
        for element in self.ionization_cm3_s:
            update_digest_with_array(
                digest,
                f"ion_{element}",
                self.ionization_cm3_s[element],
            )
            update_digest_with_array(
                digest,
                f"rec_{element}",
                self.recombination_cm3_s[element],
            )
        return digest.hexdigest()

    def component_identity(self) -> AtomicDataComponentIdentity:
        """Return the database and content identity of this rate table."""
        return AtomicDataComponentIdentity(
            name="charge_state_rates",
            kind=self.kind,
            schema_version=CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION,
            database=self.database,
            content_sha256=self.content_digest(),
        )

    def to_finite(self, *, nan_policy: ChargeStateRateNanPolicy = "zero") -> "ChargeStateRateTable":
        """Return a derived finite-valued table with an explicit NaN treatment.

        Parameters
        ----------
        nan_policy
            Treatment of raw NaNs.  The only supported value is ``"zero"``,
            which replaces NaNs by ``0.0``.

        Returns
        -------
        ChargeStateRateTable
            New table with the same axes and metadata plus the selected
            ``nan_policy`` recorded in metadata.

        Raises
        ------
        ValueError
            If ``nan_policy`` is not supported.

        Notes
        -----
        This method creates a derived finite table for
        ``ChargeStateRateProvider``.  It does not change the stored-table rule
        that AtomDB NaNs are preserved at generation time.
        """
        if nan_policy != "zero":
            raise ValueError("nan_policy must be 'zero'.")
        return ChargeStateRateTable(
            te_grid_K=self.te_grid_K,
            ionization_cm3_s={
                element: np.nan_to_num(values, nan=0.0)
                for element, values in self.ionization_cm3_s.items()
            },
            recombination_cm3_s={
                element: np.nan_to_num(values, nan=0.0)
                for element, values in self.recombination_cm3_s.items()
            },
            atomdb_version=self.atomdb_version,
            metadata={**dict(self.metadata), "nan_policy": nan_policy},
        )


def write_charge_state_rate_table_npz(
    table: ChargeStateRateTable,
    path: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Write an AtomDB charge-state rate table to ``.npz``.

    Parameters
    ----------
    table
        Charge-state rate table to serialize.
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
    The file contains schema ``kind`` and ``schema_version`` fields, the
    Kelvin grid, a derived keV grid, element order, metadata JSON,
    and one ionization/recombination array per element.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    elements = tuple(table.ionization_cm3_s.keys())
    merged_metadata = dict(table.metadata)
    if metadata is not None:
        merged_metadata.update(dict(metadata))
    merged_metadata = _complete_rate_table_metadata(
        merged_metadata,
        atomdb_version=str(table.atomdb_version),
        te_grid_K=np.asarray(table.te_grid_K, dtype=np.float64),
        elements=elements,
    )
    arrays: dict[str, object] = {
        "schema_version": np.asarray(CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION, dtype=np.int64),
        "kind": np.asarray(table.kind),
        "atomdb_version": np.asarray(str(table.atomdb_version)),
        "te_K": np.asarray(table.te_grid_K, dtype=np.float64),
        "te_keV": np.asarray(table.te_grid_keV, dtype=np.float64),
        "elements": np.asarray(elements),
        "metadata_json": np.asarray(json.dumps(merged_metadata, sort_keys=True)),
    }
    for element in elements:
        arrays[f"ion_{element}"] = np.asarray(table.ionization_cm3_s[element], dtype=np.float64)
        arrays[f"rec_{element}"] = np.asarray(table.recombination_cm3_s[element], dtype=np.float64)
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_charge_state_rate_table_npz(path: str | Path) -> ChargeStateRateTable:
    """Load an AtomDB charge-state rate table from ``.npz``.

    Parameters
    ----------
    path
        Input ``.npz`` path.

    Returns
    -------
        ChargeStateRateTable
        Validated charge-state rate table with raw NaNs preserved.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file schema kind or schema version is unsupported, or if the
        stored arrays fail table validation.
    """
    npz_source = Path(path)
    if not npz_source.is_file():
        raise FileNotFoundError(f"Charge-state rate table file not found: {npz_source}")
    with np.load(npz_source, allow_pickle=False) as npz:
        kind = _read_npz_scalar_str(npz["kind"])
        if kind not in {CHARGE_STATE_RATE_TABLE_KIND, "spex_charge_state_rate_table"}:
            raise ValueError(f"Unsupported charge-state rate table kind: {kind!r}.")
        version = int(np.asarray(npz["schema_version"]).item())
        if version != CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported charge-state rate table schema version: {version}.")
        te_K = np.asarray(npz["te_K"], dtype=np.float64)
        elements = tuple(str(x) for x in np.asarray(npz["elements"]))
        atomdb_version = _read_npz_scalar_str(npz["atomdb_version"])
        metadata = {}
        if "metadata_json" in npz:
            metadata = json.loads(_read_npz_scalar_str(npz["metadata_json"]))
        ion: dict[str, Array2D] = {}
        rec: dict[str, Array2D] = {}
        for element in elements:
            ion[element] = np.asarray(npz[f"ion_{element}"], dtype=np.float64)
            rec[element] = np.asarray(npz[f"rec_{element}"], dtype=np.float64)
    table = ChargeStateRateTable(
        te_grid_K=te_K,
        ionization_cm3_s=ion,
        recombination_cm3_s=rec,
        atomdb_version=atomdb_version,
        metadata=metadata,
    )

    if table.kind != kind:
        raise ValueError("Stored table kind does not match database identity.")
    return table


__all__ = [
    "DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE",
    "ChargeStateRateTable",
    "CHARGE_STATE_RATE_TABLE_KIND",
    "CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION",
    "CHARGE_STATE_RATE_TABLE_CUSTOM_TEMPERATURE_GRID_KIND",
    "CHARGE_STATE_RATE_TABLE_STANDARD_TEMPERATURE_GRID_KIND",
    "CHARGE_STATE_RATE_TABLE_TE_MAX_K",
    "CHARGE_STATE_RATE_TABLE_TE_MIN_K",
    "default_charge_state_rate_temperature_grid_K",
    "is_standard_charge_state_rate_temperature_grid_K",
    "load_charge_state_rate_table_npz",
    "write_charge_state_rate_table_npz",
]
