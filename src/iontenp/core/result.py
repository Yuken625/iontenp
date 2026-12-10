"""Evolution result containers and interpolation helpers."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import Element, get_element
from iontenp.core.plasma import PlasmaComposition

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]
_RESULT_NPZ_SCHEMA_VERSION = 7
_ION_FRACTION_ATOL = 1.0e-7


def _json_text(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _string_scalar(value: object) -> str:
    return str(np.asarray(value).item())


def _interp_scalar_from_axis(
    *,
    x_axis: npt.ArrayLike,
    y_axis: npt.ArrayLike,
    x: float,
    axis_name: str,
) -> float:
    x_arr = np.asarray(x_axis, dtype=np.float64)
    y_arr = np.asarray(y_axis, dtype=np.float64)
    x_val = float(x)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("Interpolation axes must be 1D arrays.")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Interpolation axes must have identical length.")
    if x_arr.shape[0] < 2:
        raise ValueError("Interpolation axis requires at least 2 points.")
    if np.any(np.diff(x_arr) < 0.0):
        raise ValueError(f"{axis_name} axis must be monotonic non-decreasing.")
    if not np.isfinite(x_val):
        raise ValueError(f"{axis_name} query must be finite, got {x_val}.")
    x_min = float(x_arr[0])
    x_max = float(x_arr[-1])
    if x_val < x_min or x_val > x_max:
        raise ValueError(f"{axis_name}={x_val:.6e} is outside [{x_min:.6e}, {x_max:.6e}].")
    return float(np.interp(x_val, x_arr, y_arr))


def _interp_vector_from_axis(
    *,
    x_axis: npt.ArrayLike,
    y_matrix: npt.ArrayLike,
    x: float,
    axis_name: str,
) -> Array1D:
    arr = np.asarray(y_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Interpolation input must be a 2D array.")
    return np.asarray(
        [
            _interp_scalar_from_axis(
                x_axis=x_axis,
                y_axis=arr[:, j],
                x=x,
                axis_name=axis_name,
            )
            for j in range(arr.shape[1])
        ],
        dtype=np.float64,
    )


def _project_ion_fraction_row(values: npt.ArrayLike) -> Array1D:
    frac = np.asarray(values, dtype=np.float64)
    if frac.ndim != 1:
        raise ValueError("Interpolated ion fractions must be a 1D array.")
    if np.any(~np.isfinite(frac)):
        raise ValueError("Interpolated ion fractions contain non-finite values.")
    projected = np.maximum(frac, 0.0)
    total = float(np.sum(projected))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Interpolated ion fractions have a non-positive total.")
    return projected / total


def _normalize_tau_query_values(tau_cm3_s_values: float | npt.ArrayLike) -> Array1D:
    arr = np.asarray(tau_cm3_s_values, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.asarray([float(arr)], dtype=np.float64)
    elif arr.ndim != 1:
        raise ValueError("tau_cm3_s_values must be scalar or 1D.")
    if np.any(~np.isfinite(arr)):
        raise ValueError("tau_cm3_s_values contains non-finite values.")
    return arr


def _validate_species_history_map(
    *,
    name: str,
    values: Mapping[str, npt.ArrayLike],
    expected_species: set[str],
    n_time: int,
    positive: bool,
) -> None:
    if set(values) != expected_species:
        raise ValueError(f"{name} must contain exactly species {sorted(expected_species)}.")
    for species_name, raw in values.items():
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != n_time:
            raise ValueError(f"{name}[{species_name!r}] must be a 1D array of length {n_time}.")
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"{name}[{species_name!r}] contains non-finite values.")
        if positive and np.any(arr <= 0.0):
            raise ValueError(f"{name}[{species_name!r}] must contain positive values.")


def _validate_diagnostics_map(
    *,
    values: Mapping[str, npt.ArrayLike],
    n_time: int,
) -> None:
    for diagnostic_name, raw in values.items():
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != n_time:
            raise ValueError(
                f"diagnostics[{diagnostic_name!r}] must be a 1D array of length {n_time}."
            )
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"diagnostics[{diagnostic_name!r}] contains non-finite values.")


@dataclass(frozen=True)
class PlasmaSnapshot:
    """Interpolated plasma state at one time or ionization-age point.

    Parameters
    ----------
    t_s
        Physical time in seconds.
    tau_cm3_s
        Ionization age ``integral n_e dt`` in ``cm^-3 s``.
    composition
        Static composition metadata shared with the source result.
    kt_keV, eps_erg_cm3, density_cm3
        Species-keyed maps using ``composition.species_symbols``.  Temperatures are
        in keV, internal-energy densities in ``erg cm^-3``, and number
        densities in ``cm^-3``.
    ion_fractions
        Element-keyed charge-state fractions.  Electrons are not included.
    ne_cm3
        Electron density in ``cm^-3``.
    state_vector
        Optional solver-facing state-vector sample for debugging or exact
        reconstruction.  User-facing analysis should prefer the structured
        fields above.

    Notes
    -----
    ``PlasmaSnapshot`` is the standard bridge from evolution to spectral
    synthesis.  It is an interpolated diagnostic view, not a new ODE state
    variable.
    """

    t_s: float
    tau_cm3_s: float
    composition: PlasmaComposition
    kt_keV: Mapping[str, float]
    eps_erg_cm3: Mapping[str, float]
    density_cm3: Mapping[str, float]
    ion_fractions: Mapping[str, Array1D]
    ne_cm3: float
    state_vector: Array1D | None = None

    @property
    def elements(self) -> tuple[Element, ...]:
        """Return element metadata in the source composition order."""
        return self.composition.elements

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in the source composition order."""
        return self.composition.element_symbols

    @property
    def element_names(self) -> tuple[str, ...]:
        """Return element names in the source composition order."""
        return self.composition.element_names

    @property
    def species_symbols(self) -> tuple[str, ...]:
        """Return species symbols with the electron entry first."""
        return self.composition.species_symbols

    @property
    def species_names(self) -> tuple[str, ...]:
        """Return species names with the electron entry first."""
        return self.composition.species_names

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        """Return atomic numbers in the source composition order."""
        return tuple(element.atomic_number for element in self.elements)


@dataclass
class EvolutionResult:
    """Time-evolution output shared by diagnostics, spectra, and table models.

    Parameters
    ----------
    t_s
        Strictly increasing time grid in seconds.
    tau_cm3_s
        Monotonic ionization-age history in ``cm^-3 s``.
    composition
        Static plasma composition used by every history array.
    density_cm3, kt_keV, eps_erg_cm3
        Species-keyed histories using ``composition.species_symbols``.
    ion_fractions
        Element-keyed charge-state fraction histories.  For each element the
        first axis follows ``t_s``.
    diagnostics
        Optional solver or physics diagnostics, also sampled on ``t_s``.
    state_vector, state_layout
        Optional solver-facing reconstruction data.  These are retained for
        reproducibility and debugging, but public workflows should use the
        structured histories and ``snapshot_at_tau``.
    runtime_s
        Optional wall-clock runtime diagnostic in seconds.
    meta
        Reproducibility metadata such as result identity, solver settings, and
        the atomic-data release and checksums.

    Notes
    -----
    The result stores derived histories, not the RHS implementation.  Saving
    and loading through ``.npz`` preserves metadata and optional state-vector
    content without making file paths part of the physical run identity.
    """

    t_s: Array1D
    tau_cm3_s: Array1D
    composition: PlasmaComposition
    density_cm3: Mapping[str, Array1D]
    kt_keV: Mapping[str, Array1D]
    eps_erg_cm3: Mapping[str, Array1D]
    ion_fractions: Mapping[str, Array2D] = field(default_factory=dict)
    diagnostics: Mapping[str, Array1D] = field(default_factory=dict)
    state_vector: Array2D | None = field(default=None, repr=False)
    state_layout: Mapping[str, object] = field(default_factory=dict, repr=False)
    runtime_s: float | None = None
    meta: Mapping[str, object] = field(default_factory=dict)

    def save_npz(self, path: str | Path) -> Path:
        """Write this result to a compressed ``.npz`` file.

        Parameters
        ----------
        path
            Output path.  An existing file is replaced in one step, so a
            concurrent reader sees the old or the new file, never a partial one.

        Returns
        -------
        pathlib.Path
            Path to the written file.
        """
        self.validate()
        out_path = Path(path)
        arrays: dict[str, object] = {
            "__evolution_result_schema_version__": np.asarray(
                _RESULT_NPZ_SCHEMA_VERSION,
                dtype=np.int64,
            ),
            "t_s": np.asarray(self.t_s, dtype=np.float64),
            "tau_cm3_s": np.asarray(self.tau_cm3_s, dtype=np.float64),
            "basis_elements": np.asarray(
                tuple(element.symbol for element in self.composition.elements)
            ),
            "basis_ion_densities_cm3": np.asarray(
                self.composition.ion_densities_cm3, dtype=np.float64
            ),
            "density_keys": np.asarray(tuple(self.density_cm3.keys())),
            "kt_keys": np.asarray(tuple(self.kt_keV.keys())),
            "eps_keys": np.asarray(tuple(self.eps_erg_cm3.keys())),
            "ion_keys": np.asarray(tuple(self.ion_fractions.keys())),
            "diagnostic_keys": np.asarray(tuple(self.diagnostics.keys())),
            "state_layout_json": np.asarray(_json_text(dict(self.state_layout))),
            "meta_json": np.asarray(_json_text(dict(self.meta))),
            "runtime_s": np.asarray(
                np.nan if self.runtime_s is None else float(self.runtime_s),
                dtype=np.float64,
            ),
            "state_vector_present": np.asarray(
                0 if self.state_vector is None else 1, dtype=np.int64
            ),
        }
        for key, values in self.density_cm3.items():
            arrays[f"density__{key}"] = np.asarray(values, dtype=np.float64)
        for key, values in self.kt_keV.items():
            arrays[f"kt__{key}"] = np.asarray(values, dtype=np.float64)
        for key, values in self.eps_erg_cm3.items():
            arrays[f"eps__{key}"] = np.asarray(values, dtype=np.float64)
        for key, values in self.ion_fractions.items():
            arrays[f"ion__{key}"] = np.asarray(values, dtype=np.float64)
        for key, values in self.diagnostics.items():
            arrays[f"diagnostic__{key}"] = np.asarray(values, dtype=np.float64)
        if self.state_vector is not None:
            arrays["state_vector"] = np.asarray(self.state_vector, dtype=np.float64)

        # numpy appends ".npz" to a path without it; keep that file name.
        final_path = out_path if out_path.name.endswith(".npz") else Path(f"{out_path}.npz")
        # Write a temporary file in the same directory and rename it, so a
        # concurrent reader or an interrupted write never sees a partial file.
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{final_path.name}.", suffix=".tmp", dir=final_path.parent
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(handle, **arrays)
            # mkstemp creates the file 0600; give it the usual umask-based mode.
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp_name, 0o666 & ~umask)
            os.replace(tmp_name, final_path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return out_path

    @classmethod
    def load_npz(cls, path: str | Path) -> "EvolutionResult":
        """Read an :class:`EvolutionResult` from a ``.npz`` file.

        Parameters
        ----------
        path
            Input file written by :meth:`save_npz`.

        Returns
        -------
        EvolutionResult
            Validated result with composition, histories, diagnostics, and metadata
            restored.
        """
        in_path = Path(path)
        with np.load(in_path, allow_pickle=False) as npz:
            if "__evolution_result_schema_version__" not in npz:
                raise ValueError(
                    "EvolutionResult npz schema version is missing; regenerate the result "
                    "with the current iontenp version."
                )
            version = int(np.asarray(npz["__evolution_result_schema_version__"]).item())
            if version != _RESULT_NPZ_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported EvolutionResult npz schema version: {version}; regenerate "
                    "the result with the current iontenp version."
                )

            t_s = np.asarray(npz["t_s"], dtype=np.float64)
            tau_cm3_s = np.asarray(npz["tau_cm3_s"], dtype=np.float64)
            basis_elements = tuple(get_element(str(x)) for x in np.asarray(npz["basis_elements"]))
            basis_ion_densities_cm3 = np.asarray(npz["basis_ion_densities_cm3"], dtype=np.float64)
            composition = PlasmaComposition(
                elements=basis_elements,
                ion_densities_cm3=basis_ion_densities_cm3,
            )
            density_keys = tuple(str(x) for x in np.asarray(npz["density_keys"]))
            kt_keys = tuple(str(x) for x in np.asarray(npz["kt_keys"]))
            eps_keys = tuple(str(x) for x in np.asarray(npz["eps_keys"]))
            ion_keys = tuple(str(x) for x in np.asarray(npz["ion_keys"]))
            diagnostic_keys = tuple(str(x) for x in np.asarray(npz["diagnostic_keys"]))

            density_cm3 = {
                key: np.asarray(npz[f"density__{key}"], dtype=np.float64) for key in density_keys
            }
            kt_keV = {key: np.asarray(npz[f"kt__{key}"], dtype=np.float64) for key in kt_keys}
            eps_erg_cm3 = {
                key: np.asarray(npz[f"eps__{key}"], dtype=np.float64) for key in eps_keys
            }
            ion_fractions = {
                key: np.asarray(npz[f"ion__{key}"], dtype=np.float64) for key in ion_keys
            }
            diagnostics = {
                key: np.asarray(npz[f"diagnostic__{key}"], dtype=np.float64)
                for key in diagnostic_keys
            }

            state_vector = None
            if int(np.asarray(npz["state_vector_present"]).item()) != 0:
                state_vector = np.asarray(npz["state_vector"], dtype=np.float64)

            runtime_raw = float(np.asarray(npz["runtime_s"], dtype=np.float64).item())
            runtime_s = None if np.isnan(runtime_raw) else runtime_raw
            state_layout = json.loads(_string_scalar(npz["state_layout_json"]))
            meta = json.loads(_string_scalar(npz["meta_json"]))

        result = cls(
            t_s=t_s,
            tau_cm3_s=tau_cm3_s,
            composition=composition,
            density_cm3=density_cm3,
            kt_keV=kt_keV,
            eps_erg_cm3=eps_erg_cm3,
            ion_fractions=ion_fractions,
            diagnostics=diagnostics,
            state_vector=state_vector,
            state_layout=state_layout,
            runtime_s=runtime_s,
            meta=meta,
        )
        result.validate()
        return result

    def validate(self) -> None:
        """Validate history shapes, physical domains, and mandatory keys."""
        t_arr = np.asarray(self.t_s, dtype=np.float64)
        tau_arr = np.asarray(self.tau_cm3_s, dtype=np.float64)
        if t_arr.ndim != 1 or tau_arr.ndim != 1:
            raise ValueError("t_s and tau_cm3_s must be 1D arrays.")
        n = t_arr.shape[0]
        if n == 0:
            raise ValueError("t_s must not be empty.")
        if tau_arr.shape[0] != n:
            raise ValueError("t_s and tau_cm3_s must have equal length.")
        if np.any(~np.isfinite(t_arr)) or np.any(~np.isfinite(tau_arr)):
            raise ValueError("t_s/tau_cm3_s contain non-finite values.")
        if np.any(tau_arr < 0.0):
            raise ValueError("tau_cm3_s must contain non-negative values.")
        if np.any(np.diff(t_arr) <= 0.0):
            raise ValueError("t_s must be strictly increasing.")
        if np.any(np.diff(tau_arr) < 0.0):
            raise ValueError("tau_cm3_s must be monotonic non-decreasing.")

        if not isinstance(self.composition, PlasmaComposition):
            raise ValueError("composition must be a PlasmaComposition instance.")
        expected_species = set(self.species_symbols)

        _validate_species_history_map(
            name="density_cm3",
            values=self.density_cm3,
            expected_species=expected_species,
            n_time=n,
            positive=True,
        )
        _validate_species_history_map(
            name="kt_keV",
            values=self.kt_keV,
            expected_species=expected_species,
            n_time=n,
            positive=True,
        )
        _validate_species_history_map(
            name="eps_erg_cm3",
            values=self.eps_erg_cm3,
            expected_species=expected_species,
            n_time=n,
            positive=True,
        )
        self._validate_ion_fractions(n_time=n)
        _validate_diagnostics_map(values=self.diagnostics, n_time=n)
        if self.state_vector is not None:
            state = np.asarray(self.state_vector, dtype=np.float64)
            if state.ndim != 2 or state.shape[0] != n:
                raise ValueError("state_vector must be a 2D array with first axis matching t_s.")
            if np.any(~np.isfinite(state)):
                raise ValueError("state_vector contains non-finite values.")
        if self.runtime_s is not None:
            if not np.isfinite(self.runtime_s) or self.runtime_s < 0.0:
                raise ValueError("runtime_s must be finite and >= 0 when provided.")

    def _validate_ion_fractions(self, n_time: int) -> None:
        expected_elements = set(self.element_symbols)
        actual_elements = set(self.ion_fractions)
        if actual_elements != expected_elements:
            raise ValueError(
                "ion_fractions must contain exactly the non-electron elements "
                f"{sorted(expected_elements)}."
            )
        element_by_symbol = {element.symbol: element for element in self.composition.elements}
        for element, values in self.ion_fractions.items():
            arr = np.asarray(values, dtype=np.float64)
            expected_shape = (n_time, element_by_symbol[element].atomic_number + 1)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"ion_fractions[{element!r}] must have shape {expected_shape}, got {arr.shape}."
                )
            non_finite = np.argwhere(~np.isfinite(arr))
            if non_finite.size:
                time_index, charge_index = (int(value) for value in non_finite[0])
                observed = float(arr[time_index, charge_index])
                raise ValueError(
                    f"ion_fractions[{element!r}] contains non-finite value {observed} "
                    f"at time index {time_index}, charge-stage index {charge_index}."
                )

            outside = np.argwhere((arr < -_ION_FRACTION_ATOL) | (arr > 1.0 + _ION_FRACTION_ATOL))
            if outside.size:
                time_index, charge_index = (int(value) for value in outside[0])
                observed = float(arr[time_index, charge_index])
                raise ValueError(
                    f"ion_fractions[{element!r}] value {observed:.16e} at time index "
                    f"{time_index}, charge-stage index {charge_index} is outside "
                    f"[-{_ION_FRACTION_ATOL:.1e}, {1.0 + _ION_FRACTION_ATOL:.16e}]."
                )

            negative_mass = np.sum(np.maximum(-arr, 0.0), axis=1)
            excessive_negative_mass = np.flatnonzero(negative_mass > _ION_FRACTION_ATOL)
            if excessive_negative_mass.size:
                time_index = int(excessive_negative_mass[0])
                raise ValueError(
                    f"ion_fractions[{element!r}] negative mass "
                    f"{float(negative_mass[time_index]):.16e} at time index {time_index} "
                    f"exceeds tolerance {_ION_FRACTION_ATOL:.1e}."
                )

            row_sum = np.sum(arr, axis=1)
            sum_error = np.abs(row_sum - 1.0)
            invalid_sum = np.flatnonzero(sum_error > _ION_FRACTION_ATOL)
            if invalid_sum.size:
                time_index = int(invalid_sum[0])
                raise ValueError(
                    f"ion_fractions[{element!r}] sum {float(row_sum[time_index]):.16e} "
                    f"at time index {time_index} differs from 1 by "
                    f"{float(sum_error[time_index]):.16e}, exceeding absolute tolerance "
                    f"{_ION_FRACTION_ATOL:.1e}."
                )

    @property
    def te_keV(self) -> Array1D:
        """Return the electron-temperature history ``kT_e`` in keV."""
        return self.kt_keV["e"]

    @property
    def y(self) -> Array2D | None:
        """Return the optional solver state-vector history."""
        return self.state_vector

    @property
    def has_internal_state(self) -> bool:
        """Return whether solver-facing internal state was retained."""
        return self.state_vector is not None

    @property
    def internal_state_vector(self) -> Array2D | None:
        """Return the optional solver-facing state-vector history."""
        return self.state_vector

    @property
    def internal_state_layout(self) -> Mapping[str, object]:
        """Return metadata describing the internal state-vector layout."""
        return self.state_layout

    @property
    def ne_cm3(self) -> Array1D:
        """Return the electron-density history in ``cm^-3``."""
        return self.species_density_cm3("e")

    @property
    def ne(self) -> Array1D:
        """Return the electron-density history in ``cm^-3``."""
        return self.ne_cm3

    @property
    def species(self) -> tuple[str, ...]:
        """Return species symbols in the result order."""
        return self.species_symbols

    @property
    def elements(self) -> tuple[Element, ...]:
        """Return element metadata in the result composition order."""
        return self.composition.elements

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in the result composition order."""
        return self.composition.element_symbols

    @property
    def element_names(self) -> tuple[str, ...]:
        """Return element names in the result composition order."""
        return self.composition.element_names

    @property
    def species_symbols(self) -> tuple[str, ...]:
        """Return species symbols with the electron entry first."""
        return self.composition.species_symbols

    @property
    def species_names(self) -> tuple[str, ...]:
        """Return species names with the electron entry first."""
        return self.composition.species_names

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        """Return atomic numbers in the result composition order."""
        return tuple(element.atomic_number for element in self.elements)

    def species_density_cm3(self, species_name: str) -> Array1D:
        """Return species number-density history."""
        if species_name not in self.density_cm3:
            raise ValueError(f"density_cm3 does not contain species {species_name!r}.")
        return np.asarray(self.density_cm3[species_name], dtype=np.float64)

    def time_at_tau(self, tau_cm3_s: float) -> float:
        """Interpolate physical time at a target ionization age.

        Parameters
        ----------
        tau_cm3_s
            Target ionization age in ``cm^-3 s``.

        Returns
        -------
        float
            Interpolated time in seconds.
        """
        return _interp_scalar_from_axis(
            x_axis=self.tau_cm3_s,
            y_axis=self.t_s,
            x=float(tau_cm3_s),
            axis_name="tau_cm3_s",
        )

    def snapshot_at_tau(self, tau_cm3_s: float) -> PlasmaSnapshot:
        """Interpolate plasma state at a target ionization age.

        Parameters
        ----------
        tau_cm3_s
            Target ionization age in ``cm^-3 s``.  The value must lie inside
            the stored ``tau_cm3_s`` range.

        Returns
        -------
        PlasmaSnapshot
            Structured plasma snapshot suitable for spectral synthesis.

        Notes
        -----
        Charge-state fractions are interpolated component-wise and normalized
        after interpolation so that each element remains a valid fraction
        vector for downstream diagnostics and spectra.
        """
        self.validate()
        return self._snapshot_at_tau_validated(float(tau_cm3_s))

    def _snapshot_at_tau_validated(self, tau_cm3_s: float) -> PlasmaSnapshot:
        """Interpolate one snapshot after the complete result has been validated."""
        tau_axis = np.asarray(self.tau_cm3_s, dtype=np.float64)
        tau_target = float(tau_cm3_s)
        t_target = _interp_scalar_from_axis(
            x_axis=tau_axis,
            y_axis=np.asarray(self.t_s, dtype=np.float64),
            x=tau_target,
            axis_name="tau_cm3_s",
        )
        kt = {
            name: _interp_scalar_from_axis(
                x_axis=tau_axis,
                y_axis=np.asarray(series, dtype=np.float64),
                x=tau_target,
                axis_name="tau_cm3_s",
            )
            for name, series in self.kt_keV.items()
        }
        eps = {
            name: _interp_scalar_from_axis(
                x_axis=tau_axis,
                y_axis=np.asarray(series, dtype=np.float64),
                x=tau_target,
                axis_name="tau_cm3_s",
            )
            for name, series in self.eps_erg_cm3.items()
        }
        density = {
            name: _interp_scalar_from_axis(
                x_axis=tau_axis,
                y_axis=np.asarray(series, dtype=np.float64),
                x=tau_target,
                axis_name="tau_cm3_s",
            )
            for name, series in self.density_cm3.items()
        }
        ion_frac: dict[str, Array1D] = {}
        for element, frac_hist_raw in self.ion_fractions.items():
            frac_hist = np.asarray(frac_hist_raw, dtype=np.float64)
            ion_frac[element] = _project_ion_fraction_row(
                _interp_vector_from_axis(
                    x_axis=tau_axis,
                    y_matrix=frac_hist,
                    x=tau_target,
                    axis_name="tau_cm3_s",
                )
            )
        state_sample = None
        if self.state_vector is not None:
            state_sample = _interp_vector_from_axis(
                x_axis=tau_axis,
                y_matrix=np.asarray(self.state_vector, dtype=np.float64),
                x=tau_target,
                axis_name="tau_cm3_s",
            )
        return PlasmaSnapshot(
            t_s=t_target,
            tau_cm3_s=tau_target,
            composition=self.composition,
            kt_keV=kt,
            eps_erg_cm3=eps,
            density_cm3=density,
            ion_fractions=ion_frac,
            ne_cm3=float(density["e"]),
            state_vector=state_sample,
        )

    def snapshots_at_tau(
        self,
        tau_cm3_s_values: float | npt.ArrayLike,
    ) -> dict[float, PlasmaSnapshot]:
        """Interpolate multiple plasma snapshots keyed by requested ``tau``.

        Parameters
        ----------
        tau_cm3_s_values
            Scalar or one-dimensional sequence of ionization ages in
            ``cm^-3 s``.

        Returns
        -------
        dict[float, PlasmaSnapshot]
            Mapping from requested ``tau`` value to interpolated snapshot.
        """
        tau_values = _normalize_tau_query_values(tau_cm3_s_values)
        self.validate()
        out: dict[float, PlasmaSnapshot] = {}
        for tau in tau_values:
            tau_f = float(tau)
            out[tau_f] = self._snapshot_at_tau_validated(tau_f)
        return out


__all__ = [
    "Array1D",
    "Array2D",
    "EvolutionResult",
    "PlasmaSnapshot",
]
