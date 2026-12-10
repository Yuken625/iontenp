"""Independent structural validation for generated XSPEC table models."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from astropy.io import fits

from iontenp.table_model.astropy import initial_ionization_keyword
from iontenp.table_model.models import GridPointSpectrumRecord, TableModelTemplate


def _require_header(header: fits.Header, key: str, expected: object) -> None:
    if key not in header:
        raise ValueError(f"Required primary header keyword {key!r} is missing.")
    actual = header[key]
    if isinstance(expected, str):
        matches = str(actual).strip() == expected.strip()
    elif isinstance(expected, bool):
        matches = bool(actual) is expected
    elif isinstance(expected, (int, float)):
        matches = bool(np.isclose(float(actual), float(expected), rtol=1.0e-12, atol=0.0))
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"Primary header {key!r} mismatch: expected {expected!r}, got {actual!r}.")


def _require_columns(hdu: fits.BinTableHDU, expected: Sequence[str], name: str) -> None:
    actual = tuple(hdu.columns.names)
    if actual != tuple(expected):
        raise ValueError(f"{name} columns mismatch: expected {tuple(expected)}, got {actual}.")


def _require_array(actual: np.ndarray, expected: np.ndarray, message: str, *, exact: bool) -> None:
    if actual.shape != expected.shape:
        raise ValueError(
            f"{message} shape mismatch: expected {expected.shape}, got {actual.shape}."
        )
    matches = (
        np.array_equal(actual, expected)
        if exact
        else np.allclose(actual, expected, rtol=1.0e-12, atol=0.0)
    )
    if not matches:
        delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        raise ValueError(f"{message} max_abs_diff={float(np.max(delta)):.6e}.")


def _require_finite(actual: np.ndarray, message: str) -> None:
    values = np.asarray(actual)
    non_finite = np.flatnonzero(~np.isfinite(values))
    if non_finite.size:
        index = np.unravel_index(int(non_finite[0]), values.shape)
        raise ValueError(
            f"{message} contains a non-finite value at index {index}: {values[index]!r}."
        )


def _require_strictly_increasing(actual: np.ndarray, message: str) -> None:
    values = np.asarray(actual)
    collapsed = np.flatnonzero(~(values[1:] > values[:-1]))
    if collapsed.size:
        left = int(collapsed[0])
        right = left + 1
        raise ValueError(
            f"{message} must be strictly increasing: indices {left} and {right} "
            f"contain {values[left]!r} and {values[right]!r}."
        )


def validate_fits_table(
    *,
    path: str | Path,
    template: TableModelTemplate,
    records: Sequence[GridPointSpectrumRecord],
    model_name: str,
    spectrum_kind: str,
    model_units: str,
    interpolation_methods: Mapping[str, int],
    redshift_enabled: bool,
    additive_model: bool,
) -> None:
    """Validate file structure and values without using writer internals."""
    try:
        hdul_context = fits.open(Path(path), mode="readonly", checksum=True)
    except OSError as exc:
        raise ValueError(f"Unable to open FITS table {path!s}: {exc}") from exc
    with hdul_context as hdul:
        for name in ("PARAMETERS", "ENERGIES", "SPECTRA"):
            if name not in hdul:
                raise ValueError(f"Required HDU {name!r} is missing.")
        primary = hdul[0].header
        grid_shape = template.grid.shape()
        required = {
            "HDUCLASS": "OGIP",
            "HDUCLAS1": "XSPEC TABLE MODEL",
            "HDUVERS": "1.1.0",
            "MODLNAME": model_name,
            "MODLUNIT": model_units,
            "REDSHIFT": redshift_enabled,
            "ADDMODEL": additive_model,
            "LOELIMIT": 0.0,
            "HIELIMIT": 0.0,
            "SPCKIND": spectrum_kind,
            "IONTENP": True,
            "GRIDSHAP": ",".join(str(n) for n in grid_shape),
            "NEBIN": template.n_energy_bin,
            "ELEMORD": ",".join(template.element_symbols),
        }
        metadata_keys = {
            "emission_measure_convention": "EMCONV",
            "emission_measure_family": "EMFAM",
            "emission_measure_reference": "EMREF",
            "norm_definition": "NORMDEF",
            "source_kernel_units": "SRCUNIT",
            "table_value_scale": "TVSCALE",
            "table_value_scale_convention": "TVSCONV",
            "density_factor_definition": "DENDEF",
            "additive_parameter_role": "ADDROLE",
            "additive_parameter_reference": "ADDREF",
            "element_scale_parameter_convention": "ELSCALE",
            "abundance_fit_exact": "ABNDEXAC",
            "abundance_table": "SOLABUND",
            "solar_abundance_dataset_id": "SOLADSID",
            "solar_abundance_dataset_version": "SOLAVER",
            "solar_abundance_tables_sha256": "SOLAHASH",
            "n_ion_cm3": "NIONCM3",
            "beta_min": "BETAMIN",
        }
        for metadata_key, fits_key in metadata_keys.items():
            if metadata_key in template.metadata:
                required[fits_key] = template.metadata[metadata_key]
        if "initial_ionization" in template.metadata:
            required["INITION"] = initial_ionization_keyword(
                template.metadata["initial_ionization"]
            )
        for key, expected in required.items():
            _require_header(primary, key, expected)

        parameters = hdul["PARAMETERS"]
        _require_columns(
            parameters,
            (
                "NAME",
                "UNITS",
                "METHOD",
                "INITIAL",
                "DELTA",
                "MINIMUM",
                "BOTTOM",
                "TOP",
                "MAXIMUM",
                "NUMBVALS",
                "VALUE",
            ),
            "PARAMETERS",
        )
        _require_header(parameters.header, "NINTPARM", len(template.grid.axes))
        _require_header(parameters.header, "NADDPARM", len(template.elements))
        expected_names = (*template.parameter_names, *template.element_scale_parameter_names)
        actual_names = tuple(str(value).strip() for value in parameters.data["NAME"])
        if actual_names != expected_names:
            raise ValueError(
                f"PARAMETERS names mismatch: expected {expected_names}, got {actual_names}."
            )
        axes = template.grid.axes
        for row, axis in enumerate(axes):
            if int(parameters.data["METHOD"][row]) != interpolation_methods[axis.name]:
                raise ValueError(f"PARAMETERS METHOD mismatch for {axis.name!r}.")
            if int(parameters.data["NUMBVALS"][row]) != len(axis.values):
                raise ValueError(f"PARAMETERS NUMBVALS mismatch for {axis.name!r}.")
            actual_axis = np.asarray(parameters.data["VALUE"][row], dtype=np.float32)
            _require_finite(actual_axis, f"PARAMETERS VALUE for {axis.name!r}")
            _require_strictly_increasing(
                actual_axis,
                f"PARAMETERS VALUE for {axis.name!r}",
            )
            _require_array(
                actual_axis,
                np.asarray(axis.values, dtype=np.float32),
                f"PARAMETERS VALUE mismatch for {axis.name!r}.",
                exact=True,
            )

        energies = hdul["ENERGIES"]
        _require_columns(energies, ("ENERG_LO", "ENERG_HI"), "ENERGIES")
        edges = np.asarray(template.energy_edges_keV, dtype=np.float64)
        _require_array(
            np.asarray(energies.data["ENERG_LO"]),
            edges[:-1],
            "ENERGIES ENERG_LO mismatch.",
            exact=True,
        )
        _require_array(
            np.asarray(energies.data["ENERG_HI"]),
            edges[1:],
            "ENERGIES ENERG_HI mismatch.",
            exact=True,
        )

        spectra = hdul["SPECTRA"]
        addsp_names = tuple(f"ADDSP{i:03d}" for i in range(1, len(template.elements) + 1))
        _require_columns(spectra, ("PARAMVAL", "INTPSPEC", *addsp_names), "SPECTRA")
        expected_paramval = np.asarray(
            [
                [record.parameter_values[name] for name in template.parameter_names]
                for record in records
            ],
            dtype=np.float32,
        )
        actual_paramval = np.asarray(spectra.data["PARAMVAL"])
        _require_finite(actual_paramval, "SPECTRA PARAMVAL")
        _require_array(
            actual_paramval,
            expected_paramval,
            "SPECTRA PARAMVAL mismatch.",
            exact=True,
        )
        actual_intpspec = np.asarray(spectra.data["INTPSPEC"])
        _require_finite(actual_intpspec, "SPECTRA INTPSPEC")
        _require_array(
            actual_intpspec,
            np.asarray(
                [
                    (
                        np.zeros(template.n_energy_bin, dtype=np.float64)
                        if record.base_spectrum is None
                        else record.base_spectrum
                    )
                    for record in records
                ],
                dtype=np.float32,
            ),
            "SPECTRA INTPSPEC mismatch.",
            exact=True,
        )
        for index, column in enumerate(addsp_names):
            actual = np.asarray(spectra.data[column])
            _require_finite(actual, f"SPECTRA {column}")
            expected = np.asarray(
                [record.spectra_by_element[index] for record in records], dtype=np.float32
            )
            _require_array(
                actual,
                expected,
                f"SPECTRA {column} mismatch.",
                exact=True,
            )
        for hdu in hdul[1:]:
            if hdu.verify_checksum() != 1 or hdu.verify_datasum() != 1:
                raise ValueError(f"{hdu.name} checksum validation failed.")
