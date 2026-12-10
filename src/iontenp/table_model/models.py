"""Intermediate containers for table-model construction, independent of the atomic database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core import Element
from iontenp.table_model.grid import SnapshotParameterGrid

Array1D = npt.NDArray[float]
Array2D = npt.NDArray[float]
EmissionMeasureConvention = Literal["total_ion_squared", "apec_hydrogen"]
EMISSION_MEASURE_CONVENTIONS: tuple[EmissionMeasureConvention, ...] = (
    "total_ion_squared",
    "apec_hydrogen",
)
TABLE_MODEL_VALUE_SCALE = 1.0e14
TABLE_MODEL_SOURCE_UNITS = "photons cm^3 s^-1 bin^-1"
ELEMENT_SCALE_PARAMETER_PREFIX = "scale_"
ELEMENT_SCALE_PARAMETER_CONVENTION = "scale_<symbol>"


def element_scale_parameter_name(symbol: str) -> str:
    """Return the XSPEC additive parameter name for one element scale."""
    resolved = str(symbol).strip()
    if not resolved:
        raise ValueError("element symbol must not be empty.")
    return f"{ELEMENT_SCALE_PARAMETER_PREFIX}{resolved}"


def validate_emission_measure_convention(
    value: str,
) -> EmissionMeasureConvention:
    """Validate and normalize an emission-measure convention name.

    Parameters
    ----------
    value
        Candidate convention.  Supported values are
        ``"total_ion_squared"`` and ``"apec_hydrogen"``.

    Returns
    -------
    EmissionMeasureConvention
        The validated convention string.

    Raises
    ------
    ValueError
        If ``value`` is not a supported convention.
    """
    if value not in EMISSION_MEASURE_CONVENTIONS:
        allowed = ", ".join(repr(item) for item in EMISSION_MEASURE_CONVENTIONS)
        raise ValueError(f"emission_measure_convention must be one of {allowed}, got {value!r}.")
    return value  # type: ignore[return-value]


def table_model_name_with_emission_measure_convention(
    model_name: str,
    convention: str,
) -> str:
    """Append the emission-measure convention suffix to a model name.

    Parameters
    ----------
    model_name
        Base XSPEC table model name.
    convention
        Emission-measure convention name.

    Returns
    -------
    str
        ``model_name`` with ``_<convention>`` appended unless it already has
        that suffix.
    """
    resolved = validate_emission_measure_convention(str(convention))
    suffix = f"_{resolved}"
    name = str(model_name)
    return name if name.endswith(suffix) else f"{name}{suffix}"


def emission_measure_metadata(convention: str) -> dict[str, object]:
    """Return the metadata that defines the normalization of table values.

    Defaults describe an abundance-free elemental kernel ``lambda_Z(E)``
    in ``photons cm^3 s^-1 bin^-1``. The builder overrides source units and
    density factors when using physical SPEX components instead. Both paths
    store XSPEC ADDSP values for the same emission-measure convention.
    """
    resolved = validate_emission_measure_convention(str(convention))
    base: dict[str, object] = {
        "emission_measure_convention": resolved,
        "source_kernel_units": TABLE_MODEL_SOURCE_UNITS,
        "table_value_scale": TABLE_MODEL_VALUE_SCALE,
        "table_value_scale_convention": "xspec_emission_measure_1e14",
        "additive_parameter_role": "element_emissivity_scale",
        "additive_parameter_reference": "baseline_plasma_composition",
        "element_scale_parameter_convention": ELEMENT_SCALE_PARAMETER_CONVENTION,
        "abundance_fit_exact": False,
    }
    if resolved == "total_ion_squared":
        base.update(
            {
                "emission_measure_family": "reference_squared",
                "emission_measure_reference": "total_ion",
                "norm_definition": ("1e-14/(4*pi*DA^2*(1+z)^2)*int n_ion_total^2 dV"),
                "density_factor_definition": "(n_e/n_ion_total)*(n_Z/n_ion_total)",
            }
        )
    elif resolved == "apec_hydrogen":
        base.update(
            {
                "emission_measure_family": "electron_reference",
                "emission_measure_reference": "hydrogen",
                "norm_definition": "1e-14/(4*pi*DA^2*(1+z)^2)*int n_e*n_H dV",
                "density_factor_definition": "n_Z/n_H",
            }
        )
    return base


@dataclass(frozen=True)
class TableModelTemplate:
    """Lightweight table-model structure shared by every grid point.

    Parameters
    ----------
    grid
        Snapshot parameter grid with axes ``v_shock``, ``beta``, and ``tau``.
    energy_edges_keV
        Strictly increasing energy-bin edges in keV.
    elements
        Elements included in the table, in additive-parameter order.
    metadata
        Table-level record of inputs such as AtomDB version, normalization
        convention, beta minimum, and generation settings.

    Notes
    -----
    The template contains only the axes and metadata.  Spectra for each
    grid point are provided separately as ``GridPointSpectrumRecord`` objects
    so large cubes do not need to be held twice in memory.
    """

    grid: SnapshotParameterGrid
    energy_edges_keV: Array1D
    elements: tuple[Element, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the parameter grid, energy bins, and element order."""
        self.grid.validate()
        edges = np.asarray(self.energy_edges_keV, dtype=np.float64)
        if edges.ndim != 1:
            raise ValueError("energy_edges_keV must be 1D.")
        if edges.shape[0] < 2:
            raise ValueError("energy_edges_keV must contain at least 2 edges.")
        if np.any(~np.isfinite(edges)):
            raise ValueError("energy_edges_keV contains non-finite values.")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("energy_edges_keV must be strictly increasing.")
        if len(self.elements) == 0:
            raise ValueError("elements must not be empty.")
        if not all(isinstance(element, Element) for element in self.elements):
            raise ValueError("elements must contain Element instances.")
        symbols = tuple(element.symbol for element in self.elements)
        if len(set(symbols)) != len(symbols):
            raise ValueError("elements must not contain duplicate symbols.")

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return interpolation-parameter names in table row order."""
        return self.grid.parameter_names

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in additive-parameter order."""
        return tuple(element.symbol for element in self.elements)

    @property
    def element_scale_parameter_names(self) -> tuple[str, ...]:
        """Return XSPEC additive scale-parameter names in element order."""
        return tuple(element_scale_parameter_name(symbol) for symbol in self.element_symbols)

    @property
    def n_energy_bin(self) -> int:
        """Return the number of energy bins represented by the edge grid."""
        return int(np.asarray(self.energy_edges_keV).shape[0] - 1)


@dataclass(frozen=True)
class GridPointSpectrumRecord:
    """One independent table entry at a single grid point.

    Parameters
    ----------
    parameter_values
        Mapping keyed by the template parameter names in order: ``v_shock``,
        ``beta``, and ``tau``, or ``v_shock`` and ``tau`` for a fixed-beta grid.
    spectrum_kind
        Either ``"line"`` (lines plus pseudocontinuum) or ``"continuum"``.
    spectra_by_element
        Two-dimensional array with shape ``(n_element, n_energy_bin)``.  Rows
        follow ``template.element_symbols``.
    base_spectrum
        Optional plasma-wide spectrum with shape ``(n_energy_bin,)``.  The
        Astropy writer maps this field to XSPEC ``INTPSPEC``; element scale
        parameters do not modify it.
    metadata
        Grid-point record of inputs such as the run identifier or spectrum-code
        metadata.
    """

    parameter_values: Mapping[str, float]
    spectrum_kind: Literal["line", "continuum"]
    spectra_by_element: Array2D
    base_spectrum: Array1D | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def validate_against(self, template: TableModelTemplate) -> None:
        """Validate row keys, values, spectrum kind, and matrix shape."""
        template.validate()
        expected_keys = template.parameter_names
        actual_keys = tuple(self.parameter_values.keys())
        if actual_keys != expected_keys:
            raise ValueError(f"parameter_values keys must be {expected_keys}, got {actual_keys}.")
        for name in expected_keys:
            value = float(self.parameter_values[name])
            if not np.isfinite(value):
                raise ValueError(f"parameter_values[{name!r}] must be finite.")
        spectra = np.asarray(self.spectra_by_element, dtype=np.float64)
        expected_shape = (len(template.elements), template.n_energy_bin)
        if spectra.shape != expected_shape:
            raise ValueError(
                f"spectra_by_element must have shape {expected_shape}, got {spectra.shape}."
            )
        if np.any(~np.isfinite(spectra)):
            raise ValueError("spectra_by_element contains non-finite values.")
        if self.base_spectrum is not None:
            base = np.asarray(self.base_spectrum, dtype=np.float64)
            expected_base_shape = (template.n_energy_bin,)
            if base.shape != expected_base_shape:
                raise ValueError(
                    f"base_spectrum must have shape {expected_base_shape}, got {base.shape}."
                )
            if np.any(~np.isfinite(base)):
                raise ValueError("base_spectrum contains non-finite values.")
            if np.any(base < 0.0):
                raise ValueError("base_spectrum contains negative values.")
        if self.spectrum_kind not in {"line", "continuum"}:
            raise ValueError("spectrum_kind must be 'line' or 'continuum'.")


__all__ = [
    "EMISSION_MEASURE_CONVENTIONS",
    "ELEMENT_SCALE_PARAMETER_CONVENTION",
    "ELEMENT_SCALE_PARAMETER_PREFIX",
    "EmissionMeasureConvention",
    "GridPointSpectrumRecord",
    "TABLE_MODEL_SOURCE_UNITS",
    "TABLE_MODEL_VALUE_SCALE",
    "TableModelTemplate",
    "element_scale_parameter_name",
    "emission_measure_metadata",
    "table_model_name_with_emission_measure_convention",
    "validate_emission_measure_convention",
]
