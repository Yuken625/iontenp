"""Generate ion-state-resolved AtomDB cooling-rate tables.

Cooling-rate tables store band-limited radiative cooling kernels for each
element, charge state, and electron temperature.  Kernels are normalized per
``n_e * n_ion_q`` and have units of ``erg cm^3 s^-1``.  They are stored as
separate tables, distinct from ionization/recombination rate tables.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.emissivity import ElementPhotonEmissivityRequest
from iontenp.atomic_data.identity import (
    AtomicDatabaseIdentity,
    AtomicDataComponentIdentity,
    new_component_digest,
    update_digest_with_array,
)
from iontenp.atomic_data.pyatomdb import (
    PyAtomDBPhotonEmissivityProvider,
    PyAtomDBSessionManager,
)
from iontenp.core import ERG_PER_KEV, get_element, get_element_table

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]
CoolingRateComponent = str
CoolingRateInterpolationMode = Literal["linear"]
CoolingRateTemperaturePolicy = Literal["raise", "endpoint"]
COOLING_COMPONENTS = ("total", "line", "continuum", "pseudocontinuum")
COOLING_RATE_TABLE_SCHEMA_VERSION = 1
COOLING_RATE_TABLE_KIND = "atomdb_cooling_rate_table"
SPEX_COOLING_RATE_TABLE_KIND = "spex_cooling_rate_table"
COOLING_KERNEL_UNITS = "erg cm^3 s^-1"
K_PER_KEV = 1.160451812e7
COOLING_RATE_TABLE_TE_MIN_K = 1.0e4
COOLING_RATE_TABLE_TE_MAX_K = 1.0e9
DEFAULT_BOLOMETRIC_COOLING_N_TEMPERATURE = 121
DEFAULT_BOLOMETRIC_COOLING_N_ENERGY_EDGES = 512
BOLOMETRIC_COOLING_ENERGY_MIN_KEV = 1.0e-5
BOLOMETRIC_COOLING_ENERGY_MAX_KEV = 1.0e3
DEFAULT_BOLOMETRIC_COOLING_MAX_ATOMIC_NUMBER = 30


def _read_npz_scalar_str(value: npt.ArrayLike) -> str:
    return str(np.asarray(value).item())


def _as_1d_positive_grid(name: str, values: npt.ArrayLike, *, min_size: int = 1) -> Array1D:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < min_size:
        raise ValueError(f"{name} must be a 1D array with at least {min_size} values.")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain positive finite values.")
    if arr.size > 1 and np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    return arr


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


def default_bolometric_cooling_elements(
    max_atomic_number: int = DEFAULT_BOLOMETRIC_COOLING_MAX_ATOMIC_NUMBER,
) -> tuple[str, ...]:
    """Return standard elements for user-generated bolometric cooling-rate tables.

    Parameters
    ----------
    max_atomic_number
        Largest atomic number to include.

    Returns
    -------
    tuple[str, ...]
        Element symbols ordered by atomic number.
    """
    max_z = int(max_atomic_number)
    if max_z <= 0:
        raise ValueError("max_atomic_number must be positive.")
    table = get_element_table()
    selected = [element for element in table.values() if int(element.atomic_number) <= max_z]
    if not selected:
        raise ValueError(f"No elements found for max_atomic_number={max_z}.")
    return tuple(
        element.symbol for element in sorted(selected, key=lambda item: item.atomic_number)
    )


def default_bolometric_cooling_temperature_grid_keV(
    n_temperature: int = DEFAULT_BOLOMETRIC_COOLING_N_TEMPERATURE,
) -> Array1D:
    """Return the standard bolometric cooling temperature grid in keV.

    The grid is generated from the standard ``1.0e4``--``1.0e9`` K range and
    converted to keV for spectral synthesis.  Endpoints are set explicitly in
    Kelvin before conversion so the table range is reproducible.
    """
    if int(n_temperature) < 2:
        raise ValueError("n_temperature must be at least 2.")
    grid_K = np.logspace(
        np.log10(COOLING_RATE_TABLE_TE_MIN_K),
        np.log10(COOLING_RATE_TABLE_TE_MAX_K),
        int(n_temperature),
        dtype=np.float64,
    )
    grid_K[0] = COOLING_RATE_TABLE_TE_MIN_K
    grid_K[-1] = COOLING_RATE_TABLE_TE_MAX_K
    return np.asarray(grid_K / K_PER_KEV, dtype=np.float64)


def default_bolometric_cooling_energy_edges_keV(
    n_energy_edges: int = DEFAULT_BOLOMETRIC_COOLING_N_ENERGY_EDGES,
) -> Array1D:
    """Return the standard wide-band energy grid for bolometric-equivalent cooling.

    Parameters
    ----------
    n_energy_edges
        Number of logarithmically spaced energy edges.

    Returns
    -------
    numpy.ndarray
        Energy-bin edges in keV covering the broad band used to approximate
        bolometric cooling.
    """
    if int(n_energy_edges) < 2:
        raise ValueError("n_energy_edges must be at least 2.")
    edges = np.geomspace(
        BOLOMETRIC_COOLING_ENERGY_MIN_KEV,
        BOLOMETRIC_COOLING_ENERGY_MAX_KEV,
        int(n_energy_edges),
        dtype=np.float64,
    )
    edges[0] = BOLOMETRIC_COOLING_ENERGY_MIN_KEV
    edges[-1] = BOLOMETRIC_COOLING_ENERGY_MAX_KEV
    return edges


def _complete_cooling_table_metadata(
    metadata: Mapping[str, object],
    *,
    te_grid_keV: Array1D,
    energy_edges_keV: Array1D,
    components: Mapping[CoolingRateComponent, Mapping[str, Array2D]],
) -> dict[str, object]:
    completed = dict(metadata)
    completed.setdefault("units", COOLING_KERNEL_UNITS)
    completed["kind"] = _cooling_table_kind(completed)
    completed["schema_version"] = COOLING_RATE_TABLE_SCHEMA_VERSION
    completed["elements"] = list(components["total"].keys())
    completed["component_names"] = list(components.keys())
    completed["kernel_units"] = COOLING_KERNEL_UNITS
    completed["temperature_grid"] = {
        "unit": "keV",
        "n_temperature": int(te_grid_keV.size),
        "min_keV": float(te_grid_keV[0]),
        "max_keV": float(te_grid_keV[-1]),
    }
    completed["energy_grid"] = {
        "unit": "keV",
        "n_edges": int(energy_edges_keV.size),
        "n_bins": int(energy_edges_keV.size - 1),
        "min_keV": float(energy_edges_keV[0]),
        "max_keV": float(energy_edges_keV[-1]),
    }
    completed.setdefault("normalization", "per_ne_n_ion_q")
    completed.setdefault(
        "charge_state_axis",
        "row q is charge state q, shape is (Z + 1, n_temperature)",
    )
    completed.setdefault("raw_nan_policy", "preserve")
    completed.setdefault("runtime_missing_kernel_policy", "raise_if_contributing")
    return completed


def _cooling_table_kind(metadata: Mapping[str, object]) -> str:
    database = metadata.get("database")
    if database is None:
        return COOLING_RATE_TABLE_KIND  # Legacy AtomDB schema v1.
    identity = AtomicDatabaseIdentity.from_mapping(database)
    if identity.family == "spex":
        if "atomdb_version" in metadata:
            raise ValueError("SPEX cooling data must not declare atomdb_version.")
        return SPEX_COOLING_RATE_TABLE_KIND
    if identity.family != "atomdb":
        raise ValueError("Unsupported cooling-table database family.")
    if str(metadata.get("atomdb_version", identity.release)) != identity.release:
        raise ValueError("Cooling-table database release differs from atomdb_version.")
    return COOLING_RATE_TABLE_KIND


@dataclass(frozen=True)
class CoolingRatePolicy:
    """Interpolation and out-of-range rules for evaluating cooling-rate kernels."""

    interpolation: CoolingRateInterpolationMode = "linear"
    temperature_policy: CoolingRateTemperaturePolicy = "endpoint"

    def validate(self) -> None:
        """Validate the supported interpolation and out-of-range rules."""
        if self.interpolation != "linear":
            raise ValueError("interpolation must be 'linear'.")
        if self.temperature_policy not in {"raise", "endpoint"}:
            raise ValueError("temperature_policy must be 'raise' or 'endpoint'.")


def _energy_integral_erg_per_cm3_s(values_per_bin: Array1D, energy_edges_keV: Array1D) -> float:
    centers = 0.5 * (energy_edges_keV[:-1] + energy_edges_keV[1:])
    return float(np.sum(np.asarray(values_per_bin, dtype=np.float64) * centers) * ERG_PER_KEV)


@dataclass(frozen=True)
class CoolingRateTable:
    """Cooling emissivity kernels by element, charge state, and electron temperature.

    Parameters
    ----------
    te_grid_keV
        One-dimensional electron-temperature grid in keV.
    energy_edges_keV
        Spectrum energy-bin edges in keV.  Cooling kernels represent the
        energy integral over this band.
    components
        Mapping from component name to element arrays.  Supported components
        are ``"total"``, ``"line"``, ``"continuum"``, and
        ``"pseudocontinuum"``.  Each element array has shape
        ``(Z + 1, n_temperature)``.  Row ``q`` is charge state ``q``.
    metadata
        JSON-serializable metadata recording how the table was made.

    Notes
    -----
    Stored values are parent-charge kernels in ``erg cm^3 s^-1``,
    normalized per ``n_e * n_ion_q``.  Finite values must be non-negative, and
    NaNs are preserved where AtomDB returned missing or invalid values.  How
    NaNs are made finite is decided by the provider or the energy equation,
    not by this table.
    """

    te_grid_keV: Array1D
    energy_edges_keV: Array1D
    components: Mapping[CoolingRateComponent, Mapping[str, Array2D]]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate axes and charge-resolved cooling kernels.

        Kernel values represent ``erg cm^3 s^-1`` per ``n_e * n_ion_q``.
        Generation metadata is normalized without changing the tabulated
        physical values, including raw ``NaN`` entries.
        """
        te = _as_1d_positive_grid("te_grid_keV", self.te_grid_keV)
        edges = _as_1d_positive_grid("energy_edges_keV", self.energy_edges_keV, min_size=2)
        if edges.size < 2:
            raise ValueError("energy_edges_keV must contain at least 2 edges.")
        clean: dict[str, dict[str, Array2D]] = {}
        component_keys = set(self.components)
        if "total" not in component_keys:
            raise ValueError("components must include 'total'.")
        for component, by_element in self.components.items():
            if component not in COOLING_COMPONENTS:
                raise ValueError(f"Unsupported cooling component: {component!r}.")
            clean[component] = {}
            for symbol, values_raw in by_element.items():
                element = get_element(str(symbol))
                values = np.asarray(values_raw, dtype=np.float64)
                expected = (int(element.atomic_number) + 1, te.size)
                if values.shape != expected:
                    raise ValueError(
                        f"components[{component!r}][{symbol!r}] must have shape {expected}, "
                        f"got {values.shape}."
                    )
                if np.any(np.isinf(values)):
                    raise ValueError(
                        f"components[{component!r}][{symbol!r}] must not contain infinite values."
                    )
                finite = np.isfinite(values)
                if np.any(values[finite] < 0.0):
                    raise ValueError(
                        f"components[{component!r}][{symbol!r}] finite values must be non-negative."
                    )
                clean[component][str(symbol)] = values
        total_elements = set(clean["total"])
        for component, by_element in clean.items():
            if set(by_element) != total_elements:
                raise ValueError(
                    f"components[{component!r}] elements must match total component elements."
                )
        object.__setattr__(self, "te_grid_keV", te)
        object.__setattr__(self, "energy_edges_keV", edges)
        object.__setattr__(self, "components", clean)
        object.__setattr__(
            self,
            "metadata",
            _complete_cooling_table_metadata(
                self.metadata,
                te_grid_keV=te,
                energy_edges_keV=edges,
                components=clean,
            ),
        )

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in table order.

        Returns
        -------
        tuple[str, ...]
            Element symbols present in the total cooling component.
        """
        return tuple(self.components["total"].keys())

    @property
    def atomdb_version(self) -> str:
        """Return the concrete AtomDB release recorded in the table."""
        return str(self.metadata.get("atomdb_version", ""))

    @property
    def database(self) -> AtomicDatabaseIdentity:
        """Return the database family and release recorded in the table metadata."""
        if "database" in self.metadata:
            return AtomicDatabaseIdentity.from_mapping(self.metadata["database"])
        return AtomicDatabaseIdentity(family="atomdb", release=self.atomdb_version)

    def content_digest(self) -> str:
        """Return the path-independent scientific content digest."""
        digest = new_component_digest(
            database_family=self.database.family,
            database_release=self.database.release,
            kind=_cooling_table_kind(self.metadata),
            schema_version=COOLING_RATE_TABLE_SCHEMA_VERSION,
        )
        update_digest_with_array(digest, "te_keV", self.te_grid_keV)
        update_digest_with_array(digest, "energy_edges_keV", self.energy_edges_keV)
        for component in sorted(self.components):
            for element in self.element_symbols:
                update_digest_with_array(
                    digest,
                    f"cooling_{component}_{element}",
                    self.components[component][element],
                )
        return digest.hexdigest()

    def component_identity(self) -> AtomicDataComponentIdentity:
        """Return the database and content identity of this cooling table."""
        return AtomicDataComponentIdentity(
            name="radiative_cooling",
            kind=_cooling_table_kind(self.metadata),
            schema_version=COOLING_RATE_TABLE_SCHEMA_VERSION,
            database=self.database,
            content_sha256=self.content_digest(),
        )

    def component(self, name: CoolingRateComponent = "total") -> Mapping[str, Array2D]:
        """Return one cooling component by element.

        Parameters
        ----------
        name
            Cooling component name.  Supported names are listed in
            ``COOLING_COMPONENTS``.

        Returns
        -------
        Mapping[str, numpy.ndarray]
            Element-symbol keyed arrays with shape ``(Z + 1, n_temperature)``.

        Raises
        ------
        KeyError
            If the requested component is not available.
        """
        if name not in self.components:
            raise KeyError(f"Cooling component {name!r} is unavailable.")
        return self.components[name]

    def interpolate_element(
        self,
        element: str,
        te_keV: float,
        *,
        component: CoolingRateComponent = "total",
        temperature_policy: CoolingRateTemperaturePolicy = "raise",
    ) -> Array1D:
        """Interpolate charge-state kernels for one element.

        Parameters
        ----------
        element
            Element symbol.
        te_keV
            Electron temperature in keV.
        component
            Cooling component to interpolate.
        temperature_policy
            Rule for temperatures outside the tabulated grid.  ``"raise"``
            reports the out-of-range request; ``"endpoint"`` explicitly uses
            the nearest endpoint.

        Returns
        -------
        numpy.ndarray
            One-dimensional array with shape ``(Z + 1,)`` containing cooling
            kernels in ``erg cm^3 s^-1`` for all charge states.

        Raises
        ------
        ValueError
            If ``te_keV`` is not positive or finite, if ``temperature_policy``
            is unsupported, or if the temperature is outside the table and the
            rule is ``"raise"``.
        KeyError
            If the component or element is unavailable.
        """
        te_raw = float(te_keV)
        if not np.isfinite(te_raw) or te_raw <= 0.0:
            raise ValueError("te_keV must be positive and finite.")
        if temperature_policy not in ("raise", "endpoint"):
            raise ValueError("temperature_policy must be 'raise' or 'endpoint'.")
        by_element = self.component(component)
        if element not in by_element:
            raise KeyError(f"Cooling-rate table does not contain element {element!r}.")
        grid = np.asarray(self.te_grid_keV, dtype=np.float64)
        values = np.asarray(by_element[element], dtype=np.float64)
        if te_raw < grid[0] or te_raw > grid[-1]:
            if temperature_policy == "raise":
                raise ValueError(
                    f"te_keV={te_raw} is outside the cooling-rate table grid "
                    f"[{float(grid[0])}, {float(grid[-1])}] keV."
                )
            te_eval = float(np.clip(te_raw, grid[0], grid[-1]))
        else:
            te_eval = te_raw
        if grid.size == 1 or te_eval <= grid[0]:
            return values[:, 0].copy()
        if te_eval >= grid[-1]:
            return values[:, -1].copy()
        upper = int(np.searchsorted(grid, te_eval, side="right"))
        lower = upper - 1
        weight = (te_eval - grid[lower]) / (grid[upper] - grid[lower])
        return np.asarray(values[:, lower] + weight * (values[:, upper] - values[:, lower]))

    def to_npz(self, path: str | Path) -> Path:
        """Write the cooling-rate table to ``.npz``.

        Parameters
        ----------
        path
            Output path.  Parent directories are created if needed.

        Returns
        -------
        pathlib.Path
            Path to the written ``.npz`` file.

        Notes
        -----
        The file records schema version, kind, temperature grid, energy-bin
        edges, element order, component order, metadata JSON, and one array per
        ``component`` / ``element`` pair.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, object] = {
            "schema_version": np.asarray(COOLING_RATE_TABLE_SCHEMA_VERSION, dtype=np.int64),
            "kind": np.asarray(_cooling_table_kind(self.metadata)),
            "te_keV": np.asarray(self.te_grid_keV, dtype=np.float64),
            "energy_edges_keV": np.asarray(self.energy_edges_keV, dtype=np.float64),
            "elements": np.asarray(self.element_symbols),
            "components": np.asarray(tuple(self.components.keys())),
            "metadata_json": np.asarray(json.dumps(dict(self.metadata), sort_keys=True)),
        }
        for component, by_element in self.components.items():
            for element, values in by_element.items():
                arrays[f"{component}_{element}"] = np.asarray(values, dtype=np.float64)
        np.savez_compressed(out_path, **arrays)
        return out_path

    @classmethod
    def from_npz(cls, path: str | Path) -> "CoolingRateTable":
        """Load a cooling-rate table from ``.npz``.

        Parameters
        ----------
        path
            Input ``.npz`` path.

        Returns
        -------
        CoolingRateTable
            Validated cooling-rate table.

        Raises
        ------
        ValueError
            If the schema version is unsupported, an expected array is
            missing, or table validation fails.
        """
        with np.load(Path(path), allow_pickle=False) as npz:
            required = (
                "schema_version",
                "kind",
                "te_keV",
                "energy_edges_keV",
                "elements",
                "components",
                "metadata_json",
            )
            missing = [key for key in required if key not in npz]
            if missing:
                raise ValueError(f"Missing cooling-rate table arrays: {missing!r}.")
            version = int(np.asarray(npz["schema_version"]).item())
            if version != COOLING_RATE_TABLE_SCHEMA_VERSION:
                raise ValueError(f"Unsupported cooling-rate table schema version: {version}.")
            kind = _read_npz_scalar_str(npz["kind"])
            if kind not in {COOLING_RATE_TABLE_KIND, SPEX_COOLING_RATE_TABLE_KIND}:
                raise ValueError(f"Unsupported cooling-rate table kind: {kind!r}.")
            te = np.asarray(npz["te_keV"], dtype=np.float64)
            edges = np.asarray(npz["energy_edges_keV"], dtype=np.float64)
            elements = tuple(str(x) for x in np.asarray(npz["elements"]))
            components = tuple(str(x) for x in np.asarray(npz["components"]))
            metadata = json.loads(_read_npz_scalar_str(npz["metadata_json"]))
            if kind != _cooling_table_kind(metadata):
                raise ValueError("Cooling-table kind differs from its database metadata.")
            data: dict[str, dict[str, Array2D]] = {}
            for component in components:
                data[component] = {}
                for element in elements:
                    key = f"{component}_{element}"
                    if key not in npz:
                        raise ValueError(f"Missing cooling-rate table array {key!r}.")
                    data[component][element] = np.asarray(npz[key], dtype=np.float64)
        return cls(
            te_grid_keV=te,
            energy_edges_keV=edges,
            components=data,
            metadata=metadata,
        )


@dataclass(frozen=True)
class CoolingRateProvider:
    """Reconstruct cooling rates from a cooling-rate table.

    The provider is intentionally not an evolution energy-source model.  It
    returns positive optically thin radiative cooling rates reconstructed from
    composition, electron density, and ion fractions.  Downstream code decides
    how that rate enters an electron energy equation, including sign,
    timestep limiting, and any coupling to other source terms.
    """

    table: CoolingRateTable
    component: CoolingRateComponent = "total"
    policy: CoolingRatePolicy = field(default_factory=CoolingRatePolicy)

    def __post_init__(self) -> None:
        """Validate the runtime interpolation policy."""
        self.policy.validate()

    @property
    def interpolation(self) -> CoolingRateInterpolationMode:
        """Return the configured interpolation mode."""
        return self.policy.interpolation

    @property
    def temperature_policy(self) -> CoolingRateTemperaturePolicy:
        """Return the rule used outside the tabulated temperature range."""
        return self.policy.temperature_policy

    def cooling_kernel(self, element: str, te_keV: float) -> Array1D:
        """Return interpolated kernels for one element and component."""
        return self.table.interpolate_element(
            element,
            te_keV,
            component=self.component,
            temperature_policy=self.temperature_policy,
        )

    def cooling_rate_erg_cm3_s(
        self,
        *,
        te_keV: float,
        electron_density_cm3: float,
        ion_densities_cm3: Mapping[str, float],
        ion_fractions: Mapping[str, npt.ArrayLike],
    ) -> float:
        """Return the positive volumetric cooling rate in ``erg cm^-3 s^-1``.

        NaNs in the raw table are accepted only for charge states with exactly
        zero supplied ion fraction.  If a contributing charge state has a
        non-finite kernel, the provider raises instead of silently filling or
        extrapolating the missing data.
        """
        ne = float(electron_density_cm3)
        if not np.isfinite(ne) or ne < 0.0:
            raise ValueError("electron_density_cm3 must be finite and >= 0.")

        total = 0.0
        table_elements = set(self.table.element_symbols)
        for element, n_element_raw in ion_densities_cm3.items():
            n_element = float(n_element_raw)
            if not np.isfinite(n_element) or n_element < 0.0:
                raise ValueError(f"ion_densities_cm3[{element!r}] must be finite and >= 0.")
            if n_element == 0.0:
                continue
            if element not in table_elements:
                raise KeyError(f"Cooling-rate table does not contain element {element!r}.")
            if element not in ion_fractions:
                raise KeyError(f"Missing ion fractions for element {element!r}.")

            kernel = self.cooling_kernel(str(element), float(te_keV))
            fractions = np.asarray(ion_fractions[element], dtype=np.float64)
            if fractions.shape != kernel.shape:
                raise ValueError(
                    f"ion_fractions[{element!r}] must have shape {kernel.shape}, "
                    f"got {fractions.shape}."
                )
            if np.any(~np.isfinite(fractions)) or np.any(fractions < 0.0):
                raise ValueError(f"ion_fractions[{element!r}] must be finite and non-negative.")

            contributing_missing = (fractions > 0.0) & ~np.isfinite(kernel)
            if np.any(contributing_missing):
                charge_states = np.flatnonzero(contributing_missing).astype(int).tolist()
                raise ValueError(
                    f"Cooling kernel for element {element!r}, component {self.component!r}, "
                    f"te_keV={float(te_keV)} contains non-finite values for contributing "
                    f"charge states {charge_states}."
                )
            weighted_kernel = float(np.dot(fractions, np.where(np.isfinite(kernel), kernel, 0.0)))
            if not np.isfinite(weighted_kernel) or weighted_kernel < 0.0:
                raise ValueError(
                    f"Reconstructed cooling kernel for element {element!r} is invalid: "
                    f"{weighted_kernel}."
                )
            total += ne * n_element * weighted_kernel
        return float(total)


def build_cooling_rate_table(
    *,
    atomdb_version: str,
    elements: Iterable[str],
    te_grid_keV: npt.ArrayLike,
    energy_edges_keV: npt.ArrayLike,
    include_eebrems: bool = False,
    metadata: Mapping[str, object] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> CoolingRateTable:
    """Build ion-state-resolved band-limited cooling kernels from pyatomdb.

    Parameters
    ----------
    atomdb_version
        AtomDB version passed to PyAtomDB's spectrum calculation.
    elements
        Element symbols to include.
    te_grid_keV
        Electron-temperature grid in keV.
    energy_edges_keV
        Spectrum energy-bin edges in keV.  The cooling kernel is computed as
        the energy-weighted integral over this band.
    include_eebrems
        Must remain false. Electron-electron bremsstrahlung is not
        decomposed into the element and charge-state kernels stored here.
    metadata
        Optional metadata, recording how the table was made, attached to it.
    progress_callback
        Optional callback called after each element as
        ``progress_callback(symbol, one_based_index, n_element)``.

    Returns
    -------
    CoolingRateTable
        Cooling kernels for every requested element, charge state, and
        temperature.

    Raises
    ------
    ValueError
        If grids or elements are invalid, or if the generated table fails
        validation.

    Notes
    -----
    The pyatomdb kernel is evaluated for one element and one charge state at a
    time with ion fraction one. The abundance-free result is a coefficient per
    ``n_e * n_ion_q`` so that a volumetric cooling rate can later be
    reconstructed by weighting with ion fractions and densities.
    """
    te = _as_1d_positive_grid("te_grid_keV", te_grid_keV)
    edges = _as_1d_positive_grid("energy_edges_keV", energy_edges_keV, min_size=2)
    element_symbols = _normalize_elements(elements)
    if include_eebrems:
        raise ValueError(
            "include_eebrems=True is not supported for element-decomposed cooling kernels."
        )
    provider = PyAtomDBPhotonEmissivityProvider(
        session_manager=PyAtomDBSessionManager(
            atomdb_version=str(atomdb_version),
            include_eebrems=include_eebrems,
        )
    )
    data: dict[str, dict[str, Array2D]] = {
        "total": {},
        "line": {},
        "continuum": {},
        "pseudocontinuum": {},
    }
    with provider.activation_context():
        for element_index, symbol in enumerate(element_symbols, start=1):
            z_nuclear = int(get_element(symbol).atomic_number)
            arrays = {
                component: np.zeros((z_nuclear + 1, te.size), dtype=np.float64)
                for component in data
            }
            for charge_state in range(z_nuclear + 1):
                ion_fractions = np.zeros(z_nuclear + 1, dtype=np.float64)
                ion_fractions[charge_state] = 1.0
                for idx, te_value in enumerate(te):
                    request = ElementPhotonEmissivityRequest(
                        element_symbol=symbol,
                        electron_temperature_keV=float(te_value),
                        ion_fractions=ion_fractions,
                        energy_edges_keV=edges,
                    )
                    kernel = provider.evaluate_element_photon_emissivity_activated(request)
                    continuum, line, pseudocontinuum = kernel.require_components()
                    arrays["line"][charge_state, idx] = _energy_integral_erg_per_cm3_s(
                        line,
                        edges,
                    )
                    arrays["continuum"][charge_state, idx] = _energy_integral_erg_per_cm3_s(
                        continuum,
                        edges,
                    )
                    arrays["pseudocontinuum"][charge_state, idx] = _energy_integral_erg_per_cm3_s(
                        pseudocontinuum,
                        edges,
                    )
                    arrays["total"][charge_state, idx] = (
                        arrays["line"][charge_state, idx]
                        + arrays["continuum"][charge_state, idx]
                        + arrays["pseudocontinuum"][charge_state, idx]
                    )
            for component, values in arrays.items():
                data[component][symbol] = values
            if progress_callback is not None:
                progress_callback(symbol, element_index, len(element_symbols))

    merged_metadata = {
        "kind": COOLING_RATE_TABLE_KIND,
        "schema_version": COOLING_RATE_TABLE_SCHEMA_VERSION,
        "atomdb_version": str(atomdb_version),
        "backend": "pyatomdb",
        "elements": list(element_symbols),
        "component_names": list(COOLING_COMPONENTS),
        "temperature_grid_unit": "keV",
        "temperature_grid_keV_min": float(te[0]),
        "temperature_grid_keV_max": float(te[-1]),
        "n_temperature": int(te.size),
        "energy_grid_unit": "keV",
        "energy_grid_keV_min": float(edges[0]),
        "energy_grid_keV_max": float(edges[-1]),
        "n_energy_edges": int(edges.size),
        "n_energy_bins": int(edges.size - 1),
        "kernel_units": COOLING_KERNEL_UNITS,
        "normalization": "per_ne_n_ion_q",
        "charge_state_axis": "row q is charge state q, shape is (Z + 1, n_temperature)",
        "raw_nan_policy": "preserve",
        "runtime_missing_kernel_policy": "raise_if_contributing",
        "generation_conditions": {
            "include_eebrems": bool(include_eebrems),
            "apply_thermal_broadening": False,
            "normalization_policy": "element_kernel_normalized",
            "include_xspec_apec_factor": False,
        },
    }
    if metadata:
        merged_metadata.update(dict(metadata))
    return CoolingRateTable(
        te_grid_keV=te,
        energy_edges_keV=edges,
        components=data,
        metadata=merged_metadata,
    )


def build_default_bolometric_cooling_table(
    *,
    atomdb_version: str,
    elements: Iterable[str] | None = None,
    n_temperature: int = DEFAULT_BOLOMETRIC_COOLING_N_TEMPERATURE,
    n_energy_edges: int = DEFAULT_BOLOMETRIC_COOLING_N_ENERGY_EDGES,
    include_eebrems: bool = False,
    metadata: Mapping[str, object] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> CoolingRateTable:
    """Build the standard bolometric-equivalent cooling-rate table for evolution.

    The default element set is Z=1--30.  The returned table is intended as the
    atomic-data table used by the one-zone evolution radiative-cooling
    source term, not as an X-ray-band diagnostic table.
    """
    element_symbols = (
        default_bolometric_cooling_elements() if elements is None else _normalize_elements(elements)
    )
    merged_metadata = {
        "artefact_role": "evolution_radiative_cooling_source",
        "energy_band_kind": "bolometric_equivalent",
        "temperature_grid_kind": "standard_1e4_1e9_K",
        "energy_grid_kind": "wide_1e-5_1e3_keV",
        "default_max_atomic_number": DEFAULT_BOLOMETRIC_COOLING_MAX_ATOMIC_NUMBER,
    }
    if metadata:
        merged_metadata.update(dict(metadata))
    return build_cooling_rate_table(
        atomdb_version=atomdb_version,
        elements=element_symbols,
        te_grid_keV=default_bolometric_cooling_temperature_grid_keV(n_temperature),
        energy_edges_keV=default_bolometric_cooling_energy_edges_keV(n_energy_edges),
        include_eebrems=include_eebrems,
        metadata=merged_metadata,
        progress_callback=progress_callback,
    )


def evaluate_cooling_rate(
    table: CoolingRateTable,
    *,
    te_keV: float,
    electron_density_cm3: float,
    ion_densities_cm3: Mapping[str, float],
    ion_fractions: Mapping[str, npt.ArrayLike],
    component: CoolingRateComponent = "total",
) -> float:
    """Evaluate a volumetric cooling rate from an ion-state table.

    Parameters
    ----------
    table
        Cooling-rate table.
    te_keV
        Electron temperature in keV.
    electron_density_cm3
        Electron density in ``cm^-3``.
    ion_densities_cm3
        Mapping from element symbol to total element ion density in ``cm^-3``.
    ion_fractions
        Mapping from element symbol to ion fractions.  Each fraction array must
        have shape ``(Z + 1,)`` matching the table kernel.
    component
        Cooling component used for reconstruction.

    Returns
    -------
    float
        Volumetric cooling rate in ``erg cm^-3 s^-1``.

    Raises
    ------
    ValueError
        If densities or ion fractions are invalid, or if fraction shapes do
        not match the table.
    KeyError
        If ion fractions are missing for a requested element, or if the table
        does not contain the requested component or element.

    Notes
    -----
    This convenience wrapper uses :class:`CoolingRateProvider` with its
    explicit default rules.  It does not choose the sign of the energy
    equation source term and it uses endpoint values outside the table range
    only through ``CoolingRateProvider``'s explicit out-of-range rule.
    """
    provider = CoolingRateProvider(table=table, component=component)
    return provider.cooling_rate_erg_cm3_s(
        te_keV=te_keV,
        electron_density_cm3=electron_density_cm3,
        ion_densities_cm3=ion_densities_cm3,
        ion_fractions=ion_fractions,
    )


def write_cooling_rate_table_npz(table: CoolingRateTable, path: str | Path) -> Path:
    """Write a cooling-rate table to ``.npz``.

    Parameters
    ----------
    table
        Cooling-rate table to serialize.
    path
        Output path.

    Returns
    -------
    pathlib.Path
        Path to the written ``.npz`` file.
    """
    return table.to_npz(path)


def load_cooling_rate_table(path: str | Path) -> CoolingRateTable:
    """Load a cooling-rate table from ``.npz``.

    Parameters
    ----------
    path
        Input ``.npz`` path.

    Returns
    -------
    CoolingRateTable
        Validated cooling-rate table.
    """
    return CoolingRateTable.from_npz(path)


__all__ = [
    "BOLOMETRIC_COOLING_ENERGY_MAX_KEV",
    "BOLOMETRIC_COOLING_ENERGY_MIN_KEV",
    "COOLING_COMPONENTS",
    "COOLING_KERNEL_UNITS",
    "COOLING_RATE_TABLE_TE_MAX_K",
    "COOLING_RATE_TABLE_TE_MIN_K",
    "COOLING_RATE_TABLE_SCHEMA_VERSION",
    "COOLING_RATE_TABLE_KIND",
    "DEFAULT_BOLOMETRIC_COOLING_MAX_ATOMIC_NUMBER",
    "DEFAULT_BOLOMETRIC_COOLING_N_ENERGY_EDGES",
    "DEFAULT_BOLOMETRIC_COOLING_N_TEMPERATURE",
    "CoolingRatePolicy",
    "CoolingRateProvider",
    "CoolingRateTable",
    "build_default_bolometric_cooling_table",
    "build_cooling_rate_table",
    "default_bolometric_cooling_elements",
    "default_bolometric_cooling_energy_edges_keV",
    "default_bolometric_cooling_temperature_grid_keV",
    "evaluate_cooling_rate",
    "load_cooling_rate_table",
    "write_cooling_rate_table_npz",
]
