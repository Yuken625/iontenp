"""Construction of snapshot table models from a parameter grid."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data import SpectralAtomicData
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.api import _evolve
from iontenp.evolution.config import PhysicsOptions, SolverOptions
from iontenp.evolution.extrapolation import (
    describe_transition,
    extrapolation_warning_text,
    flagged_transitions,
)
from iontenp.evolution.initial_ionization import InitialIonization
from iontenp.evolution.problem import _prepare_shock_problem, _resolve_atomic_database
from iontenp.spectral import SnapshotSpectrum
from iontenp.spectral.api import ThermalBroadening, _synthesize_spectra, thermal_broadening_settings
from iontenp.spectral.broadening import thermal_broadening_record
from iontenp.table_model.models import (
    TABLE_MODEL_VALUE_SCALE,
    EmissionMeasureConvention,
    GridPointSpectrumRecord,
    TableModelTemplate,
    emission_measure_metadata,
    table_model_name_with_emission_measure_convention,
    validate_emission_measure_convention,
)
from iontenp.table_model.parallel_settings import ParallelWorkers

Array1D = npt.NDArray[np.float64]


def _warn_extrapolated_rows(exposures) -> None:
    """Warn once for a table, listing each flagged transition at its worst grid row."""
    worst: dict[tuple, tuple[dict, float, float, int]] = {}
    for v_shock, beta, record in exposures:
        for item in flagged_transitions(
            record["ions"], warning_fraction=float(record["warning_fraction"])
        ):
            key = (
                item["element"],
                item["process"],
                item["source_charge"],
                item["destination_charge"],
            )
            previous = worst.get(key)
            rows = 1 if previous is None else previous[3] + 1
            if previous is None or item["max_impact_estimate"] > previous[0]["max_impact_estimate"]:
                worst[key] = (item, v_shock, beta, rows)
            else:
                worst[key] = (*previous[:3], rows)
    if not worst:
        return
    ordered = sorted(worst.values(), key=lambda w: -float(w[0]["max_impact_estimate"]))
    lines = [
        f"{describe_transition(item)}; in {rows} of {len(exposures)} (v_shock, beta) rows, "
        f"largest at v_shock={v_shock:g} km/s, beta={beta:g}"
        for item, v_shock, beta, rows in ordered
    ]
    warnings.warn(
        extrapolation_warning_text(
            lines,
            count=len(lines),
            warning_fraction=float(exposures[0][2]["warning_fraction"]),
            scope="this table model",
        ),
        UserWarning,
        stacklevel=4,
    )


@dataclass
class TableModelBuilder:
    """Build snapshot table-model records from a parameter grid.

    This function carries out the physics steps:

    - prepare one `(v_shock, beta)` evolution problem
    - evolve it once over `t_span_s`
    - snapshot at each tabulated `tau`
    - synthesize one decomposed spectrum
    - emit table-model records without any HEASP dependency

    The key numerical choice is to evolve once per `(v_shock, beta)` pair and
    reuse that trajectory for every `tau` on the same pair. This matches the
    physical structure of the snapshot grid and avoids redundant ODE solves.
    """

    template: TableModelTemplate
    composition: PlasmaComposition
    t_span_s: tuple[float, float]
    initial_ionization: InitialIonization = field(
        default_factory=lambda: InitialIonization(mode="singly_ionized")
    )
    composition_record: Mapping[str, object] = field(default_factory=dict)
    physics: PhysicsOptions = field(default_factory=PhysicsOptions)
    solver: SolverOptions = field(default_factory=SolverOptions)
    cache_dir: str | Path | None = None
    emission_measure_convention: EmissionMeasureConvention = "apec_hydrogen"
    include_eebrems: bool = False
    thermal_broadening: ThermalBroadening = False

    def validate(self) -> None:
        """Validate physical inputs, grids, execution range, and normalization."""
        self.template.validate()
        validate_emission_measure_convention(str(self.emission_measure_convention))
        t0, t1 = (float(self.t_span_s[0]), float(self.t_span_s[1]))
        if not np.isfinite(t0) or not np.isfinite(t1):
            raise ValueError("t_span_s must contain finite values.")
        if t1 <= t0:
            raise ValueError("t_span_s must satisfy t_span_s[1] > t_span_s[0].")
        if tuple(self.template.elements) != tuple(self.composition.elements):
            raise ValueError("template.elements must match composition.elements.")
        if (
            self.emission_measure_convention == "apec_hydrogen"
            and "H" not in self.template.element_symbols
        ):
            raise ValueError(
                "emission_measure_convention='apec_hydrogen' requires H in template.elements."
            )
        self.solver.validate()
        if (
            self.solver.stop_below_electron_temperature_keV is not None
            or self.solver.stop_require_thermal_equilibrium_rtol is not None
        ):
            raise ValueError(
                "Table models do not accept stop conditions: a stopped evolution would not "
                "reach every tabulated tau."
            )

    @cached_property
    def _resolved_plasma_setup(self):
        atomic_database = _resolve_atomic_database(self.physics)
        ion_fractions = self.initial_ionization.resolve(self.composition, atomic_database)
        return ion_fractions, atomic_database

    def _prepare_problem(self, *, v_shock: float, beta: float):
        ion_fractions, atomic_database = self._resolved_plasma_setup
        return _prepare_shock_problem(
            composition=self.composition,
            ion_fractions=ion_fractions,
            initial_ionization=self.initial_ionization,
            physics=self.physics,
            atomic_database=atomic_database,
            v_shock_km_s=float(v_shock),
            beta=float(beta),
            composition_record=self.composition_record,
        )

    def _evolve_pair(self, *, v_shock: float, beta: float):
        problem = self._prepare_problem(v_shock=v_shock, beta=beta)
        # Sample every tabulated tau on the solver dense output so the table
        # does not inherit linear interpolation error from the t_eval history.
        result = _evolve(
            problem,
            self.t_span_s,
            tau_eval_cm3_s=np.asarray(self.template.grid.tau.values, dtype=np.float64),
            solver=self.solver,
            cache_dir=self.cache_dir,
            # One aggregated warning for the whole table is issued by iter_record_pairs.
            warn_extrapolation=False,
        )
        tau_max = float(np.max(np.asarray(result.tau_cm3_s, dtype=np.float64)))
        target_tau_max = float(np.max(np.asarray(self.template.grid.tau.values, dtype=np.float64)))
        if tau_max < target_tau_max:
            raise ValueError(
                "evolution result does not reach the maximum tabulated tau: "
                f"tau_max={tau_max:.6e} < target={target_tau_max:.6e}. "
                "Increase t_span_s or reduce the tau grid."
            )
        return result

    @staticmethod
    def _atomic_data_identity_key(result_meta: Mapping[str, object]) -> str:
        identity = result_meta.get("atomic_data_identity")
        if not isinstance(identity, Mapping):
            raise ValueError("Evolution result is missing atomic_data_identity metadata.")
        return json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)

    def _synthesize(self, *, snapshot, context: SpectralAtomicData) -> SnapshotSpectrum:
        return next(
            _synthesize_spectra(
                [snapshot],
                np.asarray(self.template.energy_edges_keV, dtype=np.float64),
                atomic_data=context,
                include_eebrems=bool(self.include_eebrems),
                thermal_broadening=self.thermal_broadening,
            )
        )

    def _snapshot_electron_density_cm3(
        self,
        *,
        snapshot,
        spectrum: SnapshotSpectrum,
    ) -> float:
        ne_cm3 = float(snapshot.ne_cm3)
        if not np.isfinite(ne_cm3) or ne_cm3 <= 0.0:
            raise ValueError("snapshot.ne_cm3 must be positive and finite.")
        return ne_cm3

    def _snapshot_element_density_cm3(
        self,
        *,
        snapshot,
        spectrum: SnapshotSpectrum,
        symbol: str,
    ) -> float:
        if symbol not in snapshot.density_cm3:
            raise ValueError(f"The snapshot does not contain element {symbol!r}.")
        value = float(snapshot.density_cm3[symbol])
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"element density for {symbol!r} must be positive and finite.")
        return value

    def _table_value_scale_by_element(
        self,
        *,
        snapshot,
        spectrum: SnapshotSpectrum,
    ) -> Array1D:
        element_densities = np.asarray(
            [
                self._snapshot_element_density_cm3(
                    snapshot=snapshot,
                    spectrum=spectrum,
                    symbol=symbol,
                )
                for symbol in self.template.element_symbols
            ],
            dtype=np.float64,
        )
        if self.emission_measure_convention == "total_ion_squared":
            ne_cm3 = self._snapshot_electron_density_cm3(snapshot=snapshot, spectrum=spectrum)
            n_ion_total_cm3 = float(np.sum(element_densities))
            if not np.isfinite(n_ion_total_cm3) or n_ion_total_cm3 <= 0.0:
                raise ValueError("total ion density must be positive and finite.")
            return (
                TABLE_MODEL_VALUE_SCALE
                * (ne_cm3 / n_ion_total_cm3)
                * (element_densities / n_ion_total_cm3)
            )
        if self.emission_measure_convention == "apec_hydrogen":
            if "H" not in self.template.element_symbols:
                raise ValueError(
                    "emission_measure_convention='apec_hydrogen' requires H in template.elements."
                )
            h_index = self.template.element_symbols.index("H")
            n_h_cm3 = float(element_densities[h_index])
            if not np.isfinite(n_h_cm3) or n_h_cm3 <= 0.0:
                raise ValueError("emission_measure_convention='apec_hydrogen' requires n_H > 0.")
            return TABLE_MODEL_VALUE_SCALE * (element_densities / n_h_cm3)
        raise ValueError(
            f"Unsupported emission_measure_convention: {self.emission_measure_convention!r}"
        )

    def _spectra_matrix(
        self,
        *,
        snapshot,
        spectrum: SnapshotSpectrum,
        spectrum_kind: str,
    ) -> npt.NDArray[np.float64]:
        # Table values are element kernels (per n_e n_Z) times the
        # emission-measure factor of each element, including the 1e14 scale.
        if spectrum_kind == "line":
            rows = [
                spectrum.kernel(symbol, "line") + spectrum.kernel(symbol, "pseudocontinuum")
                for symbol in self.template.element_symbols
            ]
        elif spectrum_kind == "continuum":
            rows = [
                spectrum.kernel(symbol, "continuum") for symbol in self.template.element_symbols
            ]
        else:
            raise ValueError("spectrum_kind must be 'line' or 'continuum'.")
        kernel = np.stack(rows, axis=0)
        scale = self._table_value_scale_by_element(snapshot=snapshot, spectrum=spectrum)
        return np.asarray(kernel * scale[:, np.newaxis], dtype=np.float64)

    def _base_spectrum(
        self,
        *,
        snapshot,
        spectrum: SnapshotSpectrum,
        spectrum_kind: str,
    ) -> Array1D:
        if spectrum_kind == "line" or spectrum.electron_electron_bremsstrahlung is None:
            return np.zeros(self.template.n_energy_bin, dtype=np.float64)
        ne_cm3 = self._snapshot_electron_density_cm3(snapshot=snapshot, spectrum=spectrum)
        if self.emission_measure_convention == "total_ion_squared":
            n_reference_cm3 = float(np.sum(spectrum.composition.ion_densities_cm3))
            density_factor = (ne_cm3 / n_reference_cm3) ** 2
        elif self.emission_measure_convention == "apec_hydrogen":
            n_h_cm3 = self._snapshot_element_density_cm3(
                snapshot=snapshot,
                spectrum=spectrum,
                symbol="H",
            )
            density_factor = ne_cm3 / n_h_cm3
        else:
            raise ValueError(
                f"Unsupported emission_measure_convention: {self.emission_measure_convention!r}"
            )
        # The table needs the kernel per n_e^2 times the emission-measure factor.
        ee_kernel = spectrum.electron_electron_kernel()
        return np.asarray(TABLE_MODEL_VALUE_SCALE * density_factor * ee_kernel, dtype=np.float64)

    def _record_from_spectrum(
        self,
        *,
        parameter_values: Mapping[str, float],
        snapshot,
        spectrum: SnapshotSpectrum,
        spectrum_kind: str,
    ) -> GridPointSpectrumRecord:
        metadata = {
            "spectral_backend": spectrum.metadata.get("backend"),
            "atomic_data": spectrum.metadata.get("atomic_data"),
            "thermal_broadening": spectrum.metadata.get("thermal_broadening"),
            "beta": float(parameter_values["beta"]),
            "snapshot_t_s": spectrum.metadata.get("t_s"),
            "snapshot_tau_cm3_s": spectrum.metadata.get("tau_cm3_s"),
            "evolution_result_id": spectrum.metadata.get("evolution_result_id"),
            "evolution_loaded_from": spectrum.metadata.get("evolution_loaded_from"),
            "evolution_atomic_data_content_digest": spectrum.metadata.get(
                "evolution_atomic_data_content_digest"
            ),
            "evolution_iontenp_source": spectrum.metadata.get("evolution_iontenp_source"),
        }
        metadata.update(self._table_normalization_metadata())
        if spectrum.metadata.get("backend") == "spex":
            for key in (
                "database",
                "runtime",
                "source_file_sha256",
                "SPEX_executable_sha256",
                "native_job",
                "element_decomposition_method",
            ):
                metadata[key] = spectrum.metadata.get(key)
        return GridPointSpectrumRecord(
            parameter_values={
                name: float(parameter_values[name]) for name in self.template.parameter_names
            },
            spectrum_kind=spectrum_kind,  # type: ignore[arg-type]
            spectra_by_element=self._spectra_matrix(
                snapshot=snapshot,
                spectrum=spectrum,
                spectrum_kind=spectrum_kind,
            ),
            base_spectrum=self._base_spectrum(
                snapshot=snapshot,
                spectrum=spectrum,
                spectrum_kind=spectrum_kind,
            ),
            metadata=metadata,
        )

    def _table_normalization_metadata(self) -> dict[str, object]:
        return emission_measure_metadata(self.emission_measure_convention)

    def output_template(self) -> TableModelTemplate:
        """Return the template written to both tables, with the spectral settings."""
        metadata = dict(self.template.metadata)
        is_spex = self.physics.atomic_data_selection.family == "spex"
        metadata.update(self._table_normalization_metadata())
        metadata["spectral_backend"] = "spex" if is_spex else "pyatomdb"
        metadata["thermal_broadening"] = thermal_broadening_record(
            *thermal_broadening_settings(self.thermal_broadening)
        )
        metadata["include_eebrems"] = bool(self.include_eebrems)
        return replace(self.template, metadata=metadata)

    def _grid_pairs(self) -> list[tuple[float, float]]:
        """Return the ``(v_shock, beta)`` pairs in the written row order."""
        return [
            (float(v_shock), float(beta))
            for v_shock in np.asarray(self.template.grid.v_shock.values, dtype=np.float64)
            for beta in self.template.grid.beta_values
        ]

    def iter_record_pairs(
        self,
        *,
        workers: ParallelWorkers | None = None,
    ) -> Iterator[tuple[GridPointSpectrumRecord, GridPointSpectrumRecord]]:
        """Yield line-like and continuum records from each shared spectrum solve.

        With ``workers``, the evolutions and the spectra run in worker
        processes (see :mod:`iontenp.table_model.parallel`); the records are
        the same, in the same order.
        """
        self.validate()
        self.__dict__.pop("_resolved_plasma_setup", None)
        exposures: list[tuple[int, float, float, Mapping[str, object]]] = []
        if workers is not None:
            from iontenp.table_model.parallel import iter_parallel_pair_records

            for records in iter_parallel_pair_records(self, workers, exposures=exposures):
                yield from records
        else:
            # One runtime scope per atomic-data identity for the whole build: SPEX
            # source hashing, scratch setup, and the native worker are paid once
            # instead of once per (v_shock, beta, tau) grid point.
            contexts: dict[str, SpectralAtomicData] = {}
            with ExitStack() as stack:
                for index, (v_shock, beta) in enumerate(self._grid_pairs()):
                    result = self._evolve_pair(v_shock=v_shock, beta=beta)
                    self._record_exposure(exposures, index, v_shock, beta, result)
                    context = self._context_for(result, contexts=contexts, stack=stack)
                    yield from self._pair_records(
                        result=result, v_shock=v_shock, beta=beta, context=context
                    )
        _warn_extrapolated_rows(
            (v_shock, beta, record)
            for _, v_shock, beta, record in sorted(exposures, key=lambda item: item[0])
        )

    @staticmethod
    def _record_exposure(exposures: list, index: int, v_shock: float, beta: float, result) -> None:
        result_meta = getattr(result, "meta", {}) or {}
        if "extrapolated_rates" in result_meta:
            exposures.append((index, v_shock, beta, result_meta["extrapolated_rates"]))

    def _context_for(
        self, result, *, contexts: dict[str, SpectralAtomicData], stack: ExitStack
    ) -> SpectralAtomicData:
        """Return the spectral context of a result's atomic data, opened once per build."""
        result_meta = dict(getattr(result, "meta", {}) or {})
        key = self._atomic_data_identity_key(result_meta)
        context = contexts.get(key)
        if context is None:
            context = stack.enter_context(SpectralAtomicData.from_result_metadata(result_meta))
            contexts[key] = context
        return context

    def _pair_records(
        self,
        *,
        result,
        v_shock: float,
        beta: float,
        context: SpectralAtomicData,
    ) -> Iterator[tuple[GridPointSpectrumRecord, GridPointSpectrumRecord]]:
        """Yield the line and continuum records of each tabulated ``tau`` of one pair.

        Lazy, so a serial build that stops early synthesizes no further spectra.
        """
        result_meta = dict(getattr(result, "meta", {}) or {})
        for tau in np.asarray(self.template.grid.tau.values, dtype=np.float64):
            snapshot = result.snapshot_at_tau(float(tau))
            spectrum = self._synthesize(snapshot=snapshot, context=context)
            spectrum.metadata.setdefault("evolution_result_id", result_meta.get("result_id"))
            spectrum.metadata.setdefault("evolution_loaded_from", result_meta.get("loaded_from"))
            spectrum.metadata.setdefault(
                "evolution_atomic_data_content_digest",
                result_meta.get("atomic_data_content_digest"),
            )
            spectrum.metadata.setdefault(
                "evolution_iontenp_source",
                dict(result_meta.get("software_versions") or {}).get("iontenp_source"),
            )
            parameter_values = {"v_shock": v_shock, "beta": beta, "tau": float(tau)}
            yield (
                self._record_from_spectrum(
                    parameter_values=parameter_values,
                    snapshot=snapshot,
                    spectrum=spectrum,
                    spectrum_kind="line",
                ),
                self._record_from_spectrum(
                    parameter_values=parameter_values,
                    snapshot=snapshot,
                    spectrum=spectrum,
                    spectrum_kind="continuum",
                ),
            )

    def write_tables(
        self,
        *,
        output_dir: str | Path,
        model_name: str,
        writer=None,
        model_units: str = " ",
        overwrite: bool = False,
        workers: ParallelWorkers | None = None,
    ) -> dict[str, Path]:
        """Write the phase-1 line-like and continuum tables.

        This is the smallest end-to-end public entry point for snapshot table
        generation.

        Numerical choice:
        - evolve and synthesize each grid point exactly once
        - split the resulting spectra into line-like and continuum records
        - write each table in one shot

        This avoids both redundant ODE solves and O(N^2) FITS table growth.
        """
        self.validate()
        if writer is None:
            from iontenp.table_model.astropy import AstropyTableWriter

            writer = AstropyTableWriter()

        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        table_model_name = table_model_name_with_emission_measure_convention(
            model_name,
            self.emission_measure_convention,
        )
        # Refuse existing outputs before any evolution is computed.
        default_output_path = getattr(writer, "default_output_path", None)
        if not overwrite and default_output_path is not None:
            for spectrum_kind in ("line", "continuum"):
                existing = Path(
                    default_output_path(
                        output_dir=output_root,
                        model_name=table_model_name,
                        spectrum_kind=spectrum_kind,
                    )
                )
                if existing.exists():
                    raise FileExistsError(f"Output file already exists: {existing}")

        line_records: list[GridPointSpectrumRecord] = []
        continuum_records: list[GridPointSpectrumRecord] = []
        for line_record, continuum_record in self.iter_record_pairs(workers=workers):
            line_records.append(line_record)
            continuum_records.append(continuum_record)

        output_template = self.output_template()
        # Both tables are written and validated in a staging directory and then
        # moved into place, so a failure never leaves a new line table next to
        # an old continuum table (XSPEC sums the pair).
        staging = Path(tempfile.mkdtemp(prefix=".iontenp-table-", dir=output_root))
        try:
            staged = {
                key: Path(
                    writer.write_table(
                        template=output_template,
                        records=records,
                        output_dir=staging,
                        model_name=table_model_name,
                        spectrum_kind=spectrum_kind,
                        model_units=model_units,
                        overwrite=True,
                    )
                )
                for key, spectrum_kind, records in (
                    ("line", "line", line_records),
                    ("continuum", "continuum", continuum_records),
                )
            }
            final = {key: output_root / path.name for key, path in staged.items()}
            if not overwrite:
                for path in final.values():
                    if path.exists():
                        raise FileExistsError(f"Output file already exists: {path}")
            for key, path in staged.items():
                if path.exists():
                    os.replace(path, final[key])
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return final
