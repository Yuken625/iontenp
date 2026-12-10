"""Astropy-based XSPEC additive table-model export layer."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from astropy.io import fits

from iontenp.table_model.grid import ParameterAxis
from iontenp.table_model.models import (
    GridPointSpectrumRecord,
    TableModelTemplate,
    table_model_name_with_emission_measure_convention,
)


def _element_value_card(values: Mapping[str, object]) -> str:
    """Return ``{"O": 2.0, "Fe": 0.5}`` as ``"O=2,Fe=0.5"`` for a header card."""
    return ",".join(f"{symbol}={float(value):g}" for symbol, value in values.items())


def initial_ionization_keyword(value: object) -> str:
    """Return the FITS ``INITION`` value of an ``initial_ionization`` record.

    Element-keyed fractions cannot be written to a header card; they are kept in
    the template metadata and the card says ``"element_fractions"``.
    """
    return "element_fractions" if isinstance(value, Mapping) else str(value)


@dataclass
class AstropyTableWriter:
    """Write the iontenp snapshot model as an OGIP/XSPEC FITS table."""

    redshift_enabled: bool = True
    additive_model: bool = True
    include_error_table: bool = False

    def __post_init__(self) -> None:
        """Reject flux-error column output, which is not implemented."""
        if self.include_error_table:
            raise NotImplementedError(
                "AstropyTableWriter does not write table-model flux-error columns; "
                "include_error_table must remain False."
            )

    @staticmethod
    def _validate_spectrum_kind(spectrum_kind: str) -> None:
        if spectrum_kind not in {"line", "continuum"}:
            raise ValueError("spectrum_kind must be 'line' or 'continuum'.")

    @staticmethod
    def _spectrum_kind_suffix(spectrum_kind: str) -> str:
        if spectrum_kind == "line":
            return "line"
        if spectrum_kind == "continuum":
            return "cont"
        raise ValueError("spectrum_kind must be 'line' or 'continuum'.")

    def default_output_path(
        self,
        *,
        output_dir: str | Path,
        model_name: str,
        spectrum_kind: str,
    ) -> Path:
        """Return the conventional output path for one spectrum kind."""
        self._validate_spectrum_kind(spectrum_kind)
        return Path(output_dir) / f"{model_name}_{self._spectrum_kind_suffix(spectrum_kind)}.mod"

    @staticmethod
    def _model_name_for_template(
        *,
        template: TableModelTemplate,
        model_name: str,
    ) -> str:
        convention = dict(template.metadata or {}).get("emission_measure_convention")
        if convention is None:
            return str(model_name)
        return table_model_name_with_emission_measure_convention(
            str(model_name),
            str(convention),
        )

    def _interpolation_method(self, template: TableModelTemplate, axis_name: str) -> int:
        methods = template.metadata.get("parameter_interpolation_method", {})
        if isinstance(methods, dict) and axis_name in methods:
            return int(methods[axis_name])
        # phase-1 defaults: linear in v_shock, logarithmic-style for beta/tau
        if axis_name == "v_shock":
            return 0
        return 1

    def _parameter_delta(self, axis: ParameterAxis) -> float:
        values = np.asarray(axis.values, dtype=np.float64)
        if values.shape[0] < 2:
            return 0.0
        return float(values[1] - values[0])

    @staticmethod
    def _as_finite_float32(values: object, *, label: str) -> np.ndarray:
        original = np.asarray(values)
        with np.errstate(over="ignore", invalid="ignore"):
            stored = np.asarray(values, dtype=np.float32)
        non_finite = np.flatnonzero(~np.isfinite(stored))
        if non_finite.size:
            index = np.unravel_index(int(non_finite[0]), stored.shape)
            raise ValueError(
                f"{label} contains a non-finite value after float32 conversion "
                f"at index {index}: original={original[index]!r}, stored={stored[index]!r}."
            )
        return stored

    def _validate_float32_parameter_axes(self, template: TableModelTemplate) -> None:
        for axis in template.grid.axes:
            original = np.asarray(axis.values, dtype=np.float64)
            stored = self._as_finite_float32(
                original,
                label=f"Parameter axis {axis.name!r}",
            )
            collapsed = np.flatnonzero(~(stored[1:] > stored[:-1]))
            if collapsed.size:
                left = int(collapsed[0])
                right = left + 1
                raise ValueError(
                    f"Parameter axis {axis.name!r} must remain strictly increasing after "
                    f"float32 conversion: indices {left} and {right}, "
                    f"original=({original[left]!r}, {original[right]!r}), "
                    f"stored=({stored[left]!r}, {stored[right]!r})."
                )

    @staticmethod
    def _extension_header(hdu: fits.BinTableHDU, hduclas2: str) -> None:
        hdu.header["HDUCLASS"] = "OGIP"
        hdu.header["HDUCLAS1"] = "XSPEC TABLE MODEL"
        hdu.header["HDUCLAS2"] = hduclas2
        hdu.header["HDUVERS"] = "1.0.0"

    def _parameters_hdu(self, template: TableModelTemplate) -> fits.BinTableHDU:
        axes = template.grid.axes
        n_rows = len(axes) + len(template.elements)
        max_values = max(len(axis.values) for axis in axes)
        names = [axis.name for axis in axes] + list(template.element_scale_parameter_names)
        methods = [self._interpolation_method(template, axis.name) for axis in axes]
        methods.extend([-1] * len(template.elements))
        initial = [float(axis.values[0]) for axis in axes] + [1.0] * len(template.elements)
        delta = [self._parameter_delta(axis) for axis in axes] + [-1.0] * len(template.elements)
        minimum = [float(axis.values[0]) for axis in axes] + [0.0] * len(template.elements)
        maximum = [float(axis.values[-1]) for axis in axes] + [10.0] * len(template.elements)
        values = np.zeros((n_rows, max_values), dtype=np.float32)
        for row, axis in enumerate(axes):
            values[row, : len(axis.values)] = np.asarray(axis.values, dtype=np.float32)
        columns = [
            fits.Column(name="NAME", format="12A", unit=" ", array=np.asarray(names, dtype="S12")),
            fits.Column(
                name="UNITS", format="12A", unit=" ", array=np.asarray([""] * n_rows, dtype="S12")
            ),
            fits.Column(name="METHOD", format="J", array=np.asarray(methods, dtype=np.int32)),
            fits.Column(name="INITIAL", format="E", array=np.asarray(initial, dtype=np.float32)),
            fits.Column(name="DELTA", format="E", array=np.asarray(delta, dtype=np.float32)),
            fits.Column(name="MINIMUM", format="E", array=np.asarray(minimum, dtype=np.float32)),
            fits.Column(name="BOTTOM", format="E", array=np.asarray(minimum, dtype=np.float32)),
            fits.Column(name="TOP", format="E", array=np.asarray(maximum, dtype=np.float32)),
            fits.Column(name="MAXIMUM", format="E", array=np.asarray(maximum, dtype=np.float32)),
            fits.Column(
                name="NUMBVALS",
                format="J",
                array=np.asarray(
                    [len(a.values) for a in axes] + [0] * len(template.elements), dtype=np.int32
                ),
            ),
            fits.Column(
                name="VALUE",
                format=f"PE({max_values})",
                array=[np.asarray(a.values, dtype=np.float32) for a in axes]
                + [np.asarray([], dtype=np.float32) for _ in template.elements],
            ),
        ]
        hdu = fits.BinTableHDU.from_columns(columns, name="PARAMETERS")
        self._extension_header(hdu, "PARAMETERS")
        hdu.header["NINTPARM"] = len(axes)
        hdu.header["NADDPARM"] = len(template.elements)
        return hdu

    def _energies_hdu(self, template: TableModelTemplate) -> fits.BinTableHDU:
        edges = np.asarray(template.energy_edges_keV, dtype=np.float64)
        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="ENERG_LO", format="D", unit=" ", array=edges[:-1]),
                fits.Column(name="ENERG_HI", format="D", unit=" ", array=edges[1:]),
            ],
            name="ENERGIES",
        )
        self._extension_header(hdu, "ENERGIES")
        return hdu

    def _spectra_hdu(self, template: TableModelTemplate) -> fits.BinTableHDU:
        n_rows = template.grid.size()
        n_energy = template.n_energy_bin
        n_param = len(template.grid.axes)
        columns = [
            fits.Column(
                name="PARAMVAL",
                format=f"{n_param}E",
                dim=f"({n_param})",
                array=np.zeros((n_rows, n_param), dtype=np.float32),
            ),
            fits.Column(
                name="INTPSPEC",
                format=f"{n_energy}E",
                dim=f"({n_energy})",
                array=np.zeros((n_rows, n_energy), dtype=np.float32),
            ),
        ]
        columns.extend(
            fits.Column(
                name=f"ADDSP{i:03d}",
                format=f"{n_energy}E",
                dim=f"({n_energy})",
                array=np.zeros((n_rows, n_energy), dtype=np.float32),
            )
            for i in range(1, len(template.elements) + 1)
        )
        hdu = fits.BinTableHDU.from_columns(columns, name="SPECTRA")
        self._extension_header(hdu, "MODEL SPECTRA")
        return hdu

    def build_template(
        self,
        *,
        template: TableModelTemplate,
        spectrum_kind: str,
        model_name: str,
        model_units: str = " ",
    ) -> fits.HDUList:
        """Build an in-memory OGIP/XSPEC table-model HDU list."""
        template.validate()
        self._validate_float32_parameter_axes(template)
        self._validate_spectrum_kind(spectrum_kind)
        resolved_model_name = self._model_name_for_template(
            template=template,
            model_name=model_name,
        )

        primary = fits.PrimaryHDU()
        primary.header["HDUCLASS"] = "OGIP"
        primary.header["HDUCLAS1"] = "XSPEC TABLE MODEL"
        primary.header["HDUVERS"] = "1.1.0"
        primary.header["MODLNAME"] = resolved_model_name
        primary.header["MODLUNIT"] = str(model_units)
        primary.header["REDSHIFT"] = bool(self.redshift_enabled)
        primary.header["ADDMODEL"] = bool(self.additive_model)
        primary.header["LOELIMIT"] = 0.0
        primary.header["HIELIMIT"] = 0.0
        return fits.HDUList(
            [
                primary,
                self._parameters_hdu(template),
                self._energies_hdu(template),
                self._spectra_hdu(template),
            ]
        )

    def write_empty_template(
        self,
        *,
        template: TableModelTemplate,
        spectrum_kind: str,
        path: str | Path,
        model_name: str,
        model_units: str = " ",
        overwrite: bool = False,
    ) -> Path:
        """Write an empty table with extension-only FITS checksums."""
        resolved_model_name = self._model_name_for_template(
            template=template,
            model_name=model_name,
        )
        hdul = self.build_template(
            template=template,
            spectrum_kind=spectrum_kind,
            model_name=resolved_model_name,
            model_units=model_units,
        )
        out_path = Path(path)
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists: {out_path}")
        hdul[0].header["SPCKIND"] = (
            str(spectrum_kind),
            "line (lines + pseudocontinuum) or continuum",
        )
        hdul[0].header["IONTENP"] = (True, "written by iontenp")
        self._write_normalization_metadata(hdul[0].header, metadata=template.metadata)
        self._write_template_metadata(hdul[0].header, template=template)
        hdul.writeto(out_path, overwrite=overwrite, checksum=False)
        hdul.close()
        with fits.open(out_path, mode="update") as written_hdul:
            # Preserve the HEASP-compatible extension-only checksum contract
            # using Astropy's public HDU API. A checksum-enabled HDUList write
            # would also add CHECKSUM/DATASUM to the primary HDU.
            for extension in written_hdul[1:]:
                extension.add_checksum()
            written_hdul.flush()
        return out_path

    @staticmethod
    def _write_normalization_metadata(
        header: fits.Header,
        *,
        metadata: Mapping[str, object],
    ) -> None:
        metadata = dict(metadata or {})
        table_model_keyword_map = {
            "emission_measure_convention": (
                "EMCONV",
                "emission-measure convention",
            ),
            "emission_measure_family": ("EMFAM", "emission-measure family"),
            "emission_measure_reference": ("EMREF", "emission-measure reference"),
            "norm_definition": ("NORMDEF", "XSPEC norm"),
            "source_kernel_units": ("SRCUNIT", "source kernel units"),
            "table_value_scale": ("TVSCALE", "table value scale factor"),
            "table_value_scale_convention": (
                "TVSCONV",
                "table value scale convention",
            ),
            "density_factor_definition": (
                "DENDEF",
                "density factor in ADDSP values",
            ),
            "additive_parameter_role": (
                "ADDROLE",
                "additive parameter role",
            ),
            "additive_parameter_reference": (
                "ADDREF",
                "additive parameter reference",
            ),
            "element_scale_parameter_convention": (
                "ELSCALE",
                "element scale parameter naming",
            ),
            "abundance_fit_exact": (
                "ABNDEXAC",
                "scale_Z is exact abundance fit",
            ),
        }
        for metadata_key, (fits_key, comment) in table_model_keyword_map.items():
            if metadata_key in metadata:
                header[fits_key] = (metadata[metadata_key], comment)

    @staticmethod
    def _write_template_metadata(
        header: fits.Header,
        *,
        template: TableModelTemplate,
    ) -> None:
        grid_shape = template.grid.shape()
        metadata = dict(template.metadata or {})
        header["GRIDSHAP"] = (
            ",".join(str(n) for n in grid_shape),
            "iontenp grid shape " + ",".join(f"n_{name}" for name in template.parameter_names),
        )
        if template.grid.fixed_beta is not None:
            header["BETAFIX"] = (float(template.grid.fixed_beta), "fixed beta for every row")
        header["NEBIN"] = (template.n_energy_bin, "number of energy bins")
        header["ELEMORD"] = (
            ",".join(template.element_symbols),
            "element order for ADDSP columns",
        )
        optional_keyword_map = {
            "spectral_backend": ("SPCBACK", "spectral synthesis backend"),
            "abundance_table": ("SOLABUND", "solar abundance table"),
            "solar_abundance_dataset_id": ("SOLADSID", "solar abundance dataset id"),
            "solar_abundance_dataset_version": ("SOLAVER", "solar abundance dataset version"),
            # A 64-character hash leaves no room for a comment on an 80-character card.
            "solar_abundance_tables_sha256": ("SOLAHASH", ""),
            "n_ion_cm3": ("NIONCM3", "ion density in cm^-3"),
            "beta_min": ("BETAMIN", "minimum allowed beta"),
        }
        for metadata_key, (fits_key, comment) in optional_keyword_map.items():
            if metadata.get(metadata_key) is not None:
                header[fits_key] = (metadata[metadata_key], comment)
        abundance = metadata.get("abundance")
        if "abundance" in metadata:
            # scale_Z is relative to this composition, so a file read without
            # the template metadata must still show non-solar factors.
            header["ABUNDOVR"] = (
                _element_value_card(abundance) if abundance else "none",
                "abundance factors relative to SOLABUND",
            )
        if metadata.get("include_eebrems") is not None:
            header["EEBREMS"] = (bool(metadata["include_eebrems"]), "include_eebrems")
        broadening = metadata.get("thermal_broadening")
        if broadening is not None:
            header["THBROAD"] = (
                _element_value_card(broadening)
                if isinstance(broadening, Mapping)
                else bool(broadening),
                "thermal_broadening (element: ion kT keV)",
            )
        if metadata.get("initial_ionization") is not None:
            header["INITION"] = (
                initial_ionization_keyword(metadata["initial_ionization"]),
                "initial ionization (fractions: metadata)",
            )
        physics = metadata.get("physics") or {}
        physics_keyword_map = {
            "electron_energy_losses": ("ELOSSES", "electron_energy_losses"),
            "coulomb_exchange": ("COULEXCH", "coulomb_exchange"),
            "multiple_ionization": ("MULTION", "multiple_ionization"),
        }
        for key, (fits_key, comment) in physics_keyword_map.items():
            if physics.get(key) is not None:
                header[fits_key] = (physics[key], comment)
        solver = metadata.get("solver_options") or {}
        solver_keyword_map = {
            "method": ("SOLVMETH", "solver_options method"),
            "rtol": ("RTOL", "solver_options rtol"),
            "atol": ("ATOL", "solver_options atol"),
            "max_step": ("MAXSTEP", "solver_options max_step"),
            "jacobian_mode": ("JACMODE", "solver_options jacobian_mode"),
            "use_jac_sparsity": ("JACSPARS", "solver_options use_jac_sparsity"),
        }
        for key, (fits_key, comment) in solver_keyword_map.items():
            if solver.get(key) is not None:
                header[fits_key] = (solver[key], comment)
        versions = metadata.get("software_versions") or {}
        version_keyword_map = {
            "iontenp_source": ("IONTSRC", "iontenp source commit"),
            "iontenp": ("IONTVER", "iontenp version"),
            "numpy": ("NUMPYVER", "NumPy version"),
            "scipy": ("SCIPYVER", "SciPy version"),
            "pyatomdb": ("PYADBVER", "PyAtomDB version"),
            "python": ("PYVER", "Python version"),
        }
        for package, (fits_key, comment) in version_keyword_map.items():
            if versions.get(package) is not None:
                header[fits_key] = (versions[package], comment)

    @staticmethod
    def _shared_record_metadata_value(
        records: Sequence[GridPointSpectrumRecord],
        key: str,
    ) -> object | None:
        values = [record.metadata.get(key) for record in records if key in record.metadata]
        values = [value for value in values if value is not None]
        if not values:
            return None
        first = values[0]
        if any(value != first for value in values[1:]):
            raise ValueError(f"Record metadata {key!r} must be uniform across one table.")
        return first

    def _write_record_provenance_metadata(
        self,
        header: fits.Header,
        *,
        records: Sequence[GridPointSpectrumRecord],
    ) -> None:
        keyword_map = {
            "atomic_data": ("ATOMDATA", "atomic data, family:release"),
            "spectral_backend": ("SPCBACK", "spectral synthesis backend"),
        }
        for metadata_key, (fits_key, comment) in keyword_map.items():
            value = self._shared_record_metadata_value(records, metadata_key)
            if value is not None:
                header[fits_key] = (value, comment)
        # ATOMDATA names only the release; the digest identifies the prepared
        # table contents. Rows built from different atomic data are refused.
        digest = self._shared_record_metadata_value(records, "evolution_atomic_data_content_digest")
        if digest is not None:
            header["ATOMDIG"] = (str(digest), "")
        result_ids = [record.metadata.get("evolution_result_id") for record in records]
        if result_ids and all(isinstance(value, str) for value in result_ids):
            ids_digest = hashlib.sha256("\n".join(result_ids).encode("utf-8")).hexdigest()
            header["EVOIDS"] = (ids_digest, "")
        header["EVOCACHE"] = (
            sum(1 for record in records if record.metadata.get("evolution_loaded_from")),
            "rows whose evolution was read from cache_dir",
        )
        sources = {
            record.metadata.get("evolution_iontenp_source")
            for record in records
            if record.metadata.get("evolution_iontenp_source") is not None
        }
        if sources:
            header["EVOSRC"] = (
                sources.pop() if len(sources) == 1 else "mixed",
                "iontenp source of the evolutions",
            )

    def validate_written_table(
        self,
        *,
        path: str | Path,
        template: TableModelTemplate,
        records: Sequence[GridPointSpectrumRecord],
        model_name: str,
        spectrum_kind: str,
        model_units: str = " ",
    ) -> None:
        """Validate the written FITS table-model structure against the template."""
        self._validate_record_grid_contract(
            template=template,
            records=records,
            spectrum_kind=spectrum_kind,
        )
        from iontenp.table_model._fits_validation import validate_fits_table

        validate_fits_table(
            path=path,
            template=template,
            records=records,
            model_name=self._model_name_for_template(
                template=template,
                model_name=model_name,
            ),
            spectrum_kind=spectrum_kind,
            model_units=model_units,
            interpolation_methods={
                axis.name: self._interpolation_method(template, axis.name)
                for axis in template.grid.axes
            },
            redshift_enabled=self.redshift_enabled,
            additive_model=self.additive_model,
        )

    def open_table(
        self,
        *,
        path: str | Path,
        mode: str = "update",
    ) -> fits.HDUList:
        """Open a generated table through Astropy using the requested mode."""
        return fits.open(Path(path), mode=mode)

    def _record_row(
        self,
        *,
        template: TableModelTemplate,
        record: GridPointSpectrumRecord,
    ) -> tuple[np.ndarray, ...]:
        record.validate_against(template)
        param_values = np.asarray(
            [record.parameter_values[name] for name in template.parameter_names],
            dtype=np.float32,
        )
        intp_spec = (
            np.zeros(template.n_energy_bin, dtype=np.float32)
            if record.base_spectrum is None
            else np.asarray(record.base_spectrum, dtype=np.float32)
        )
        spectra = np.asarray(record.spectra_by_element, dtype=np.float32)
        return (param_values, intp_spec, *tuple(spectra[i] for i in range(spectra.shape[0])))

    def _records_array(
        self,
        *,
        template: TableModelTemplate,
        records: Sequence[GridPointSpectrumRecord],
        spectrum_kind: str,
        dtype: np.dtype[Any],
    ) -> np.ndarray:
        out = np.empty(len(records), dtype=dtype)
        for i, record in enumerate(records):
            record.validate_against(template)
            if record.spectrum_kind != spectrum_kind:
                raise ValueError(
                    f"Record spectrum_kind={record.spectrum_kind!r} does not match "
                    f"requested spectrum_kind={spectrum_kind!r}."
                )
            out[i] = self._record_row(template=template, record=record)
        return out

    def _validate_record_grid_contract(
        self,
        *,
        template: TableModelTemplate,
        records: Sequence[GridPointSpectrumRecord],
        spectrum_kind: str,
    ) -> None:
        template.validate()
        self._validate_float32_parameter_axes(template)
        self._validate_spectrum_kind(spectrum_kind)
        expected_count = template.grid.size()
        if len(records) != expected_count:
            raise ValueError(
                "Record count must match template grid size: "
                f"expected {expected_count}, got {len(records)}."
            )
        for index, (record, expected_values) in enumerate(
            zip(records, template.grid.iter_parameter_values())
        ):
            record.validate_against(template)
            if record.spectrum_kind != spectrum_kind:
                raise ValueError(
                    f"Record {index} spectrum_kind={record.spectrum_kind!r} does not "
                    f"match requested spectrum_kind={spectrum_kind!r}."
                )
            actual = np.asarray(
                [float(record.parameter_values[name]) for name in template.parameter_names],
                dtype=np.float64,
            )
            expected = np.asarray(
                [float(expected_values[name]) for name in template.parameter_names],
                dtype=np.float64,
            )
            if not np.allclose(actual, expected, rtol=1.0e-12, atol=0.0):
                raise ValueError(
                    "Records must follow template.grid.iter_parameter_values() order "
                    "without missing, duplicate, or reordered parameter tuples: "
                    f"record {index} expected {expected.tolist()}, got {actual.tolist()}."
                )
            self._as_finite_float32(actual, label=f"Record {index} PARAMVAL")
            self._as_finite_float32(
                record.spectra_by_element,
                label=f"Record {index} spectra_by_element",
            )
            if record.base_spectrum is not None:
                self._as_finite_float32(
                    record.base_spectrum,
                    label=f"Record {index} base_spectrum",
                )

    def write_table(
        self,
        *,
        template: TableModelTemplate,
        records: Iterable[GridPointSpectrumRecord],
        output_dir: str | Path,
        model_name: str,
        spectrum_kind: str,
        model_units: str = " ",
        overwrite: bool = False,
    ) -> Path:
        """Write, populate, checksum, and validate one complete FITS table."""
        resolved_model_name = self._model_name_for_template(
            template=template,
            model_name=model_name,
        )
        out_path = self.default_output_path(
            output_dir=output_dir,
            model_name=resolved_model_name,
            spectrum_kind=spectrum_kind,
        )
        record_list = records if isinstance(records, list) else list(records)
        self._validate_record_grid_contract(
            template=template,
            records=record_list,
            spectrum_kind=spectrum_kind,
        )
        self.write_empty_template(
            template=template,
            spectrum_kind=spectrum_kind,
            path=out_path,
            model_name=resolved_model_name,
            model_units=model_units,
            overwrite=overwrite,
        )
        with self.open_table(path=out_path, mode="update") as hdul:
            spectra_hdu = hdul["SPECTRA"]
            data = spectra_hdu.data
            if data is None:
                raise ValueError("SPECTRA extension has no data table.")
            expected_columns = 2 + len(template.elements)
            if len(spectra_hdu.columns) != expected_columns:
                raise ValueError(
                    f"SPECTRA must contain {expected_columns} columns, got "
                    f"{len(spectra_hdu.columns)}."
                )
            spectra_hdu.data = self._records_array(
                template=template,
                records=record_list,
                spectrum_kind=spectrum_kind,
                dtype=data.dtype,
            )
            self._write_record_provenance_metadata(
                hdul[0].header,
                records=record_list,
            )
            for hdu in hdul[1:]:
                hdu.add_checksum(override_datasum=True)
            hdul.flush()
        self.validate_written_table(
            path=out_path,
            template=template,
            records=record_list,
            model_name=resolved_model_name,
            spectrum_kind=spectrum_kind,
            model_units=model_units,
        )
        return out_path
