"""User-facing entry point for snapshot table-model generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import solar_abundance_dataset_metadata
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.api import solver_options_from_mapping
from iontenp.evolution.entry import (
    DEFAULT_ATOMIC_DATA,
    ElectronEnergyLosses,
    composition_beta_min,
    composition_from_arguments,
    physics_from_arguments,
)
from iontenp.evolution.identity import software_versions
from iontenp.evolution.initial import SHOCK_JUMP_CONDITION
from iontenp.evolution.initial_ionization import InitialIonization
from iontenp.evolution.problem import _composition_record
from iontenp.spectral.api import thermal_broadening_settings
from iontenp.table_model.builder import TableModelBuilder
from iontenp.table_model.grid import ParameterAxis, SnapshotParameterGrid
from iontenp.table_model.models import (
    EmissionMeasureConvention,
    TableModelTemplate,
    emission_measure_metadata,
    validate_emission_measure_convention,
)
from iontenp.table_model.parallel_settings import parallel_workers_from_argument

Array1D = npt.NDArray[np.float64]
ArrayLike = npt.ArrayLike


@dataclass(frozen=True)
class SnapshotTableModel:
    """The written snapshot table model.

    Parameters
    ----------
    output_paths
        Paths of the two written files, keyed ``"line"`` (lines plus
        pseudocontinuum) and ``"continuum"``.
    grid
        Snapshot parameter grid of the table.
    template
        Table template: energy grid, element order, and metadata.
    """

    output_paths: Mapping[str, Path]
    grid: SnapshotParameterGrid
    template: TableModelTemplate

    @property
    def beta_min(self) -> float:
        """Return the composition-dependent minimum beta stored in metadata."""
        return float(self.template.metadata["beta_min"])


def _as_1d_float_array(name: str, values: ArrayLike) -> Array1D:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty.")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


_GRID_KEYS = ("v_shock", "beta", "tau")
_DEFAULT_INTERPOLATION = {"v_shock": "linear", "beta": "log", "tau": "log"}
_INTERPOLATION_CODES = {"linear": 0, "log": 1}


def _grid_axis(name: str, spec: object) -> tuple[ParameterAxis, str]:
    if isinstance(spec, Mapping):
        unknown = sorted(set(spec) - {"values", "interpolation"})
        if unknown or "values" not in spec:
            raise ValueError(
                f'grid[{name!r}] as a mapping must be {{"values": array, '
                f'"interpolation": "linear" | "log"}}; got keys {sorted(spec)}.'
            )
        interpolation = str(spec.get("interpolation", _DEFAULT_INTERPOLATION[name]))
        values = spec["values"]
    else:
        interpolation = _DEFAULT_INTERPOLATION[name]
        values = spec
    if interpolation not in _INTERPOLATION_CODES:
        raise ValueError(f"grid[{name!r}] interpolation must be 'linear' or 'log'.")
    axis = ParameterAxis(name, _as_1d_float_array(f"grid[{name!r}]", values))
    axis.validate()
    if interpolation == "log" and np.any(axis.values <= 0.0):
        # XSPEC interpolates a log axis in log(value); a node at or below zero
        # gives NaN between it and the next node.
        raise ValueError(
            f"grid[{name!r}] is interpolated in log and must be positive; got "
            f"{float(np.min(axis.values))!r}. Start at a small positive value or pass "
            f'{{"values": ..., "interpolation": "linear"}}.'
        )
    return axis, interpolation


def _parameter_grid(
    *,
    grid: Mapping[str, object],
    beta: float | Literal["min"] | None,
    beta_min: float,
) -> tuple[SnapshotParameterGrid, dict[str, str], dict[str, object]]:
    """Validate the public ``grid`` and ``beta`` and return the parameter grid."""
    if not isinstance(grid, Mapping):
        raise TypeError('grid must be a mapping such as {"v_shock": array, "tau": array}.')
    unknown = sorted(set(grid) - set(_GRID_KEYS))
    if unknown:
        raise ValueError(f"Unknown grid keys {unknown}; allowed keys are {list(_GRID_KEYS)}.")
    for required in ("v_shock", "tau"):
        if required not in grid:
            raise ValueError(f"grid must contain {required!r}.")
    axes: dict[str, ParameterAxis] = {}
    interpolation: dict[str, str] = {}
    for name in _GRID_KEYS:
        if name in grid:
            axes[name], interpolation[name] = _grid_axis(name, grid[name])
    beta_metadata: dict[str, object] = {}
    if "beta" in axes:
        if beta is not None:
            raise ValueError("Give beta either as a grid axis or as the fixed beta, not both.")
        fixed_beta = None
        values = np.asarray(axes["beta"].values, dtype=np.float64)
    else:
        requested = "min" if beta is None else beta
        fixed_beta = beta_min if requested == "min" else float(requested)
        beta_metadata = {"beta_requested": requested, "beta_used": float(fixed_beta)}
        values = np.asarray([fixed_beta], dtype=np.float64)
    if np.any(values < beta_min * (1.0 - 1e-10)) or np.any(values > 1.0 + 1e-10):
        raise ValueError(f"beta must lie in [{beta_min:.6e}, 1.0] for this composition.")
    parameter_grid = SnapshotParameterGrid(
        v_shock=axes["v_shock"],
        beta=axes.get("beta"),
        tau=axes["tau"],
        fixed_beta=fixed_beta,
    )
    parameter_grid.validate()
    return parameter_grid, interpolation, beta_metadata


def _template_metadata(
    *,
    composition: PlasmaComposition,
    abundance_table: str,
    abundance: Mapping[str, float] | None,
    n_ion_cm3: float,
    ionization: InitialIonization,
    beta_min: float,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "beta_min": beta_min,
        "abundance_table": abundance_table,
        "abundance": _composition_record(
            abundance_table=abundance_table, abundance=abundance, n_ion_cm3=n_ion_cm3
        )["abundance"],
        **solar_abundance_dataset_metadata(abundance_table),
        "n_ion_cm3": float(n_ion_cm3),
        "elements": list(composition.element_symbols),
        "ion_densities_cm3": composition.ion_densities_cm3.tolist(),
        **ionization.record(),
    }
    return metadata


def write_snapshot_table_model(
    *,
    model_name: str,
    output_dir: str | Path,
    elements: tuple[str, ...] | list[str],
    n_ion_cm3: float,
    grid: Mapping[str, object],
    energy_edges_keV: ArrayLike,
    t_span_s: tuple[float, float],
    beta: float | Literal["min"] | None = None,
    abundance_table: str = "angr",
    abundance: Mapping[str, float] | None = None,
    initial_ionization: str | Mapping[str, ArrayLike] = "singly_ionized",
    initial_cie_kt_keV: float | None = None,
    atomic_data: str = DEFAULT_ATOMIC_DATA,
    electron_energy_losses: ElectronEnergyLosses = "ionization",
    coulomb_exchange: str | float = "stage_resolved",
    multiple_ionization: bool = False,
    cache_dir: str | Path | None = None,
    solver_options: Mapping[str, object] | None = None,
    emission_measure_convention: EmissionMeasureConvention = "apec_hydrogen",
    include_eebrems: bool = False,
    thermal_broadening: bool | Mapping[str, float] = False,
    overwrite: bool = False,
    metadata: Mapping[str, object] | None = None,
    workers: int | Mapping[str, int] | None = None,
) -> SnapshotTableModel:
    """Build and write a snapshot XSPEC additive table model.

    Each row is the optically thin spectrum of the one-zone evolution of the
    shocked plasma at one tabulated ionization age.  Two files are written,
    line plus pseudocontinuum and continuum, which are used together in XSPEC
    with every parameter linked.

    Parameters
    ----------
    model_name, output_dir
        Base file name and output directory of the two ``.mod`` files.
    elements, n_ion_cm3, abundance_table, abundance, initial_ionization, initial_cie_kt_keV
        Plasma composition, post-shock ion density, and initial charge states,
        as in :func:`iontenp.prepare_evolution_from_shock`.
    grid
        Table axes as arrays: ``"v_shock"`` (km s^-1, required), ``"tau"``
        (cm^-3 s, required), and optionally ``"beta"``.  XSPEC interpolates
        ``v_shock`` linearly and ``beta`` and ``tau`` logarithmically; give
        ``{"values": array, "interpolation": "linear" | "log"}`` to change it.
        Use :func:`iontenp.beta_min` to place a beta axis.
    energy_edges_keV
        Energy-bin edges in keV.  An ``atable`` is zero outside this range.
    t_span_s
        Evolution time span; it must reach the largest ``tau``.
    beta
        Fixed beta for every row when ``grid`` has no ``"beta"`` axis; ``None``
        means ``"min"``.  The table then has only ``v_shock`` and ``tau``.
    atomic_data, electron_energy_losses, coulomb_exchange, multiple_ionization
        Physics choices, as in :func:`iontenp.prepare_evolution_from_shock`.
    cache_dir, solver_options
        Optional evolution cache directory and solver settings, as in
        :func:`iontenp.evolve`; stop conditions are not allowed.
    emission_measure_convention
        ``"apec_hydrogen"`` (default; ``norm`` as in XSPEC ``apec``/``vnei``) or
        ``"total_ion_squared"``.  A plasma without hydrogen needs the latter.
    include_eebrems, thermal_broadening
        Spectral options, as in :func:`iontenp.synthesize_snapshot_spectrum`.
    overwrite
        Replace existing output files instead of raising.
    metadata
        Extra key-value pairs stored in the table metadata.
    workers
        ``None`` (default) builds serially.  An integer ``N`` runs ``N``
        evolution worker processes and one spectrum worker process at the same
        time; ``{"evolution": N, "spectra": M}`` sets both.  The workers run BLAS
        on one thread, so the tables equal a serial build only when it also runs
        BLAS on one thread (set ``OMP_NUM_THREADS=1`` and the like before Python
        starts); otherwise they differ by solver roundoff.  Each spectrum worker holds about 0.9 GB of
        AtomDB emissivity data (Z = 1-30).  AtomDB atomic data only.
    """
    convention = validate_emission_measure_convention(str(emission_measure_convention))
    composition = composition_from_arguments(
        elements=elements,
        abundance_table=abundance_table,
        abundance=abundance,
        n_ion_cm3=n_ion_cm3,
    )
    if convention == "apec_hydrogen" and "H" not in composition.element_symbols:
        raise ValueError(
            "emission_measure_convention='apec_hydrogen' defines norm with n_H, but the "
            "plasma contains no hydrogen; use emission_measure_convention='total_ion_squared'."
        )
    ionization = InitialIonization.from_arguments(initial_ionization, initial_cie_kt_keV)
    physics = physics_from_arguments(
        atomic_data=atomic_data,
        electron_energy_losses=electron_energy_losses,
        coulomb_exchange=coulomb_exchange,
        multiple_ionization=multiple_ionization,
    )
    solver = solver_options_from_mapping(solver_options, allow_stop_conditions=False)
    beta_min = composition_beta_min(composition)
    parameter_grid, interpolation, beta_metadata = _parameter_grid(
        grid=grid, beta=beta, beta_min=beta_min
    )
    thermal_broadening_settings(thermal_broadening)  # validate before any evolution
    parallel_workers = parallel_workers_from_argument(workers)
    table_metadata: dict[str, object] = {
        **dict(metadata or {}),
        **_template_metadata(
            composition=composition,
            abundance_table=abundance_table,
            abundance=abundance,
            n_ion_cm3=n_ion_cm3,
            ionization=ionization,
            beta_min=beta_min,
        ),
        **beta_metadata,
        "parameter_interpolation_method": {
            name: _INTERPOLATION_CODES[value] for name, value in interpolation.items()
        },
        "physics": physics.to_mapping(),
        "solver_options": solver.to_mapping(),
        "shock_jump_condition": SHOCK_JUMP_CONDITION,
        **emission_measure_metadata(convention),
    }
    table_metadata.setdefault("software_versions", software_versions())
    template = TableModelTemplate(
        grid=parameter_grid,
        energy_edges_keV=_as_1d_float_array("energy_edges_keV", energy_edges_keV),
        elements=composition.elements,
        metadata=table_metadata,
    )
    builder = TableModelBuilder(
        template=template,
        composition=composition,
        t_span_s=t_span_s,
        initial_ionization=ionization,
        composition_record=_composition_record(
            abundance_table=abundance_table, abundance=abundance, n_ion_cm3=n_ion_cm3
        ),
        physics=physics,
        solver=solver,
        cache_dir=cache_dir,
        emission_measure_convention=convention,
        include_eebrems=include_eebrems,
        thermal_broadening=thermal_broadening,
    )
    output_paths = builder.write_tables(
        output_dir=output_dir,
        model_name=model_name,
        overwrite=overwrite,
        workers=parallel_workers,
    )
    return SnapshotTableModel(
        output_paths=output_paths,
        grid=parameter_grid,
        template=builder.output_template(),
    )


__all__ = [
    "EmissionMeasureConvention",
    "SnapshotTableModel",
    "write_snapshot_table_model",
]
