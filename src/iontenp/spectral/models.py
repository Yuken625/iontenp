"""Result containers for single-snapshot spectral synthesis, independent of the atomic database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core import Element, PlasmaComposition

Array1D = npt.NDArray[np.float64]


def _validate_energy_edges_keV(energy_edges_keV: npt.ArrayLike) -> Array1D:
    edges = np.asarray(energy_edges_keV, dtype=np.float64)
    if edges.ndim != 1:
        raise ValueError("energy_edges_keV must be 1D.")
    if edges.shape[0] < 2:
        raise ValueError("energy_edges_keV must contain at least 2 edges.")
    if np.any(~np.isfinite(edges)):
        raise ValueError("energy_edges_keV contains non-finite values.")
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("energy_edges_keV must be strictly increasing.")
    return edges


def _energy_centers_keV(energy_edges_keV: Array1D) -> Array1D:
    return 0.5 * (energy_edges_keV[:-1] + energy_edges_keV[1:])


@dataclass(frozen=True)
class ElementSpectrum:
    """Single-element decomposed spectrum on one energy grid.

    Parameters
    ----------
    element
        Element metadata associated with this component.
    energy_edges_keV
        Strictly increasing energy-bin edges in keV.
    continuum, line, pseudocontinuum
        Per-bin spectral components.  Units are determined by the
        normalization recorded in the parent ``SnapshotSpectrum``
        metadata.

    Notes
    -----
    The arrays are stored per energy bin, not per keV.  The class does not
    depend on the atomic database and is used both for diagnostics and table-model
    construction.
    """

    element: Element
    energy_edges_keV: Array1D
    continuum: Array1D
    line: Array1D
    pseudocontinuum: Array1D

    def validate(self) -> None:
        """Validate element identity, energy bins, and component arrays."""
        if not isinstance(self.element, Element):
            raise ValueError("element must be an Element instance.")
        edges = _validate_energy_edges_keV(self.energy_edges_keV)
        n_bin = edges.shape[0] - 1
        for name, arr_raw in (
            ("continuum", self.continuum),
            ("line", self.line),
            ("pseudocontinuum", self.pseudocontinuum),
        ):
            arr = np.asarray(arr_raw, dtype=np.float64)
            if arr.shape != (n_bin,):
                raise ValueError(f"{name} must have shape {(n_bin,)}, got {arr.shape}.")
            if np.any(~np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values.")

    @property
    def energy_centers_keV(self) -> Array1D:
        """Return arithmetic energy-bin centers in keV."""
        return _energy_centers_keV(np.asarray(self.energy_edges_keV, dtype=np.float64))

    @property
    def total(self) -> Array1D:
        """Return continuum, line, and pseudocontinuum summed per bin."""
        return (
            np.asarray(self.continuum, dtype=np.float64)
            + np.asarray(self.line, dtype=np.float64)
            + np.asarray(self.pseudocontinuum, dtype=np.float64)
        )


@dataclass(frozen=True)
class SnapshotSpectrum:
    """Single-snapshot spectrum on a fixed energy grid.

    Parameters
    ----------
    composition
        Plasma composition defining element order.
    energy_edges_keV
        Strictly increasing energy-bin edges in keV.
    by_element
        Element-symbol keyed spectra.  Key order must match
        ``composition.element_symbols`` exactly for decomposed spectra; empty for a
        direct mixed-composition spectrum.
    metadata
        Spectrum code, AtomDB release, normalization, and broadening settings.
    direct_components
        Optional full-plasma continuum, line and pseudocontinuum arrays.
        May accompany an elemental decomposition; total properties use these
        direct arrays. Mutually exclusive with a separate e-e component.

    Notes
    -----
    Element-decomposed photon spectra allow table model construction to apply
    emission-measure conventions without recomputing the spectrum.
    Direct arrays may retain an independently calculated total alongside them.
    """

    composition: PlasmaComposition
    energy_edges_keV: Array1D
    by_element: Mapping[str, ElementSpectrum]
    electron_electron_bremsstrahlung: Array1D | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    direct_components: Mapping[str, Array1D] | None = None
    ne_cm3: float | None = None

    def validate(self) -> None:
        """Validate either direct components or ordered elemental spectra."""
        if not isinstance(self.composition, PlasmaComposition):
            raise ValueError("composition must be a PlasmaComposition instance.")
        edges = _validate_energy_edges_keV(self.energy_edges_keV)
        if self.direct_components is not None:
            if self.electron_electron_bremsstrahlung is not None:
                raise ValueError(
                    "Direct components cannot be combined with a separate e-e component."
                )
            if set(self.direct_components) != {"continuum", "line", "pseudocontinuum"}:
                raise ValueError("Direct spectrum requires continuum, line and pseudocontinuum.")
            for values in self.direct_components.values():
                arr = np.asarray(values, dtype=float)
                if arr.shape != (edges.size - 1,) or not np.all(np.isfinite(arr)):
                    raise ValueError("Invalid direct spectrum component.")
            if not self.by_element:
                return
        expected_symbols = tuple(self.composition.element_symbols)
        actual_symbols = tuple(self.by_element.keys())
        if actual_symbols != expected_symbols:
            raise ValueError(
                "by_element must follow composition.element_symbols order exactly: "
                f"expected {expected_symbols}, got {actual_symbols}."
            )
        for symbol, element_spectrum in self.by_element.items():
            if not isinstance(element_spectrum, ElementSpectrum):
                raise ValueError(f"by_element[{symbol!r}] must be an ElementSpectrum.")
            element_spectrum.validate()
            if element_spectrum.element.symbol != symbol:
                raise ValueError(f"by_element[{symbol!r}] element.symbol must equal mapping key.")
            if not np.array_equal(
                np.asarray(element_spectrum.energy_edges_keV, dtype=np.float64),
                edges,
            ):
                raise ValueError(
                    f"by_element[{symbol!r}] energy_edges_keV must match snapshot grid."
                )
        if self.electron_electron_bremsstrahlung is not None:
            values = np.asarray(
                self.electron_electron_bremsstrahlung,
                dtype=np.float64,
            )
            expected = (edges.size - 1,)
            if values.shape != expected:
                raise ValueError(
                    "electron_electron_bremsstrahlung must have shape "
                    f"{expected}, got {values.shape}."
                )
            if np.any(~np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(
                    "electron_electron_bremsstrahlung must contain non-negative finite values."
                )

    @property
    def elements(self) -> tuple[Element, ...]:
        """Return element records in the composition order."""
        return self.composition.elements

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in the composition order."""
        return self.composition.element_symbols

    @property
    def element_names(self) -> tuple[str, ...]:
        """Return element names in the composition order."""
        return self.composition.element_names

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        """Return nuclear charges in the composition order."""
        return self.composition.atomic_numbers

    @property
    def energy_centers_keV(self) -> Array1D:
        """Return arithmetic energy-bin centers in keV."""
        return _energy_centers_keV(np.asarray(self.energy_edges_keV, dtype=np.float64))

    @property
    def total_continuum(self) -> Array1D:
        """Return elemental continuum plus the plasma-wide e-e component."""
        if self.direct_components is not None:
            return np.asarray(self.direct_components["continuum"], dtype=float)
        elemental = np.sum(
            np.stack(
                [np.asarray(spec.continuum, dtype=np.float64) for spec in self.by_element.values()],
                axis=0,
            ),
            axis=0,
        )
        if self.electron_electron_bremsstrahlung is None:
            return elemental
        return elemental + np.asarray(
            self.electron_electron_bremsstrahlung,
            dtype=np.float64,
        )

    @property
    def total_line(self) -> Array1D:
        """Return line emission summed over all elements per bin."""
        if self.direct_components is not None:
            return np.asarray(self.direct_components["line"], dtype=float)
        return np.sum(
            np.stack(
                [np.asarray(spec.line, dtype=np.float64) for spec in self.by_element.values()],
                axis=0,
            ),
            axis=0,
        )

    @property
    def total_pseudocontinuum(self) -> Array1D:
        """Return pseudocontinuum summed over all elements per bin."""
        if self.direct_components is not None:
            return np.asarray(self.direct_components["pseudocontinuum"], dtype=float)
        return np.sum(
            np.stack(
                [
                    np.asarray(spec.pseudocontinuum, dtype=np.float64)
                    for spec in self.by_element.values()
                ],
                axis=0,
            ),
            axis=0,
        )

    @property
    def total(self) -> Array1D:
        """Return all components and elements summed per energy bin."""
        return self.total_continuum + self.total_line + self.total_pseudocontinuum

    def kernel(self, element: str, component: str = "total") -> Array1D:
        """Return the emissivity per electron and per ion of one element.

        The volume emissivity of ``element`` is divided by ``n_e n_Z`` of the
        sampled state, giving photons cm^3 s^-1 per bin.  ``component`` is
        ``"total"``, ``"line"``, ``"continuum"``, or ``"pseudocontinuum"``.
        Electron-electron bremsstrahlung is plasma-wide and is not included;
        see :meth:`electron_electron_kernel`.
        """
        if self.ne_cm3 is None:
            raise ValueError("kernel() requires the sampled electron density ne_cm3.")
        if element not in self.by_element:
            raise KeyError(f"Element {element!r} is not in this spectrum.")
        element_spectrum = self.by_element[element]
        if component == "total":
            values = element_spectrum.total
        elif component in {"line", "continuum", "pseudocontinuum"}:
            values = np.asarray(getattr(element_spectrum, component), dtype=np.float64)
        else:
            raise ValueError(
                "component must be 'total', 'line', 'continuum', or 'pseudocontinuum'."
            )
        index = self.composition.element_symbols.index(element)
        n_element = float(self.composition.ion_densities_cm3[index])
        return np.asarray(values, dtype=np.float64) / (float(self.ne_cm3) * n_element)

    def electron_electron_kernel(self) -> Array1D:
        """Return electron-electron bremsstrahlung per electron pair.

        Electron-electron bremsstrahlung scales with ``n_e^2``, so its volume
        emissivity is divided by ``n_e^2`` of the sampled state, giving
        photons cm^3 s^-1 per bin.  The spectrum must have been synthesized
        with ``include_eebrems=True``.
        """
        if self.ne_cm3 is None:
            raise ValueError(
                "electron_electron_kernel() requires the sampled electron density ne_cm3."
            )
        if self.electron_electron_bremsstrahlung is None:
            raise ValueError("This spectrum has no electron-electron bremsstrahlung component.")
        ne_cm3 = float(self.ne_cm3)
        return np.asarray(self.electron_electron_bremsstrahlung, dtype=np.float64) / (
            ne_cm3 * ne_cm3
        )


__all__ = [
    "Array1D",
    "ElementSpectrum",
    "SnapshotSpectrum",
]
