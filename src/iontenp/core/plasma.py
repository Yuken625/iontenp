"""Plasma composition/state containers and density helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import AMU_G, ERG_PER_KEV, M_E_G, M_P_G, Element

Array1D = npt.NDArray[np.float64]


def _validated_ion_fraction_state(
    composition: "PlasmaComposition",
    ion_fractions: Mapping[str, npt.ArrayLike],
) -> tuple[dict[str, Array1D], Array1D, Array1D, float]:
    """Validate ion fractions and derive charge moments and electron density."""
    extra = [symbol for symbol in ion_fractions if symbol not in composition.element_symbols]
    if extra:
        raise ValueError(f"ion_fractions has unused element keys: {extra}.")

    resolved: dict[str, Array1D] = {}
    ion_charge_states = np.zeros(len(composition.elements), dtype=np.float64)
    ion_charge_second_moments = np.zeros(len(composition.elements), dtype=np.float64)
    for i, element in enumerate(composition.elements):
        if element.symbol not in ion_fractions:
            raise ValueError(f"Missing ion fractions for element {element.symbol!r}.")
        fraction = np.asarray(ion_fractions[element.symbol], dtype=np.float64)
        expected_shape = (element.atomic_number + 1,)
        if fraction.shape != expected_shape:
            raise ValueError(f"ion_fractions[{element.symbol!r}] must have shape {expected_shape}.")
        if np.any(~np.isfinite(fraction)) or np.any(fraction < 0.0):
            raise ValueError(
                f"ion_fractions[{element.symbol!r}] must contain non-negative finite values."
            )
        total = float(np.sum(fraction))
        if not np.isclose(total, 1.0, rtol=1e-8, atol=1e-12):
            raise ValueError(f"ion_fractions[{element.symbol!r}] must sum to 1.0, got {total}.")
        resolved[element.symbol] = fraction.astype(np.float64, copy=True)
        charge = np.arange(element.atomic_number + 1, dtype=np.float64)
        ion_charge_states[i] = float(np.sum(charge * fraction))
        ion_charge_second_moments[i] = float(np.sum(charge**2 * fraction))

    electron_density = float(np.sum(composition.ion_densities_cm3 * ion_charge_states))
    if not np.isfinite(electron_density) or electron_density <= 0.0:
        raise ValueError("electron_density_cm3 must be positive and finite.")
    return resolved, ion_charge_states, ion_charge_second_moments, electron_density


@dataclass(frozen=True)
class PlasmaComposition:
    """Static plasma composition and species metadata.

    ``PlasmaComposition`` is the source of truth for element order, species order,
    ion number densities, and masses.  It does not store thermodynamic state
    or solve equations.  The species axis always starts with electrons and is
    followed by the configured elements, so arrays keyed by species must use
    ``("e", *element_symbols)``.

    Parameters
    ----------
    elements
        Element metadata in the order used by downstream state, evolution,
        spectral, and table-model arrays.
    ion_densities_cm3
        Element ion number densities in ``cm^-3``.  Values must be positive
        and finite.  Electron density is derived from ion fractions and is not
        stored here.

    Notes
    -----
    Keeping composition metadata separate from dynamic state makes it possible
    to validate array ordering and to reuse the same composition across evolution,
    spectrum synthesis, and table-model construction.
    """

    elements: tuple[Element, ...]
    ion_densities_cm3: Array1D
    _element_symbols: tuple[str, ...] = field(init=False, repr=False)
    _element_names: tuple[str, ...] = field(init=False, repr=False)
    _atomic_numbers: tuple[int, ...] = field(init=False, repr=False)
    _species_symbols: tuple[str, ...] = field(init=False, repr=False)
    _species_names: tuple[str, ...] = field(init=False, repr=False)
    _masses_g: Array1D = field(init=False, repr=False)
    _ion_indices: npt.NDArray[np.int64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate composition arrays and cache immutable composition metadata."""
        if len(self.elements) == 0:
            raise ValueError("elements must not be empty.")
        if not all(isinstance(element, Element) for element in self.elements):
            raise ValueError("elements must contain Element instances.")
        element_symbols = tuple(element.symbol for element in self.elements)
        if len(set(element_symbols)) != len(element_symbols):
            raise ValueError("elements must not contain duplicate symbols.")

        n_ion = len(self.elements)
        ion_densities = np.array(self.ion_densities_cm3, dtype=np.float64, copy=True)
        if ion_densities.shape != (n_ion,):
            raise ValueError(f"ion_densities_cm3 must have shape {(n_ion,)}.")
        if np.any(~np.isfinite(ion_densities)) or np.any(ion_densities <= 0.0):
            raise ValueError("ion_densities_cm3 must contain positive finite values.")

        element_names = tuple(element.name for element in self.elements)
        atomic_numbers = tuple(element.atomic_number for element in self.elements)
        species_symbols = ("e", *element_symbols)
        species_names = ("electron", *element_names)
        ion_masses_g = (
            np.asarray(
                [element.atomic_mass_amu for element in self.elements],
                dtype=np.float64,
            )
            * AMU_G
        )
        masses_g = np.concatenate(([M_E_G], ion_masses_g)).astype(np.float64)
        ion_indices = np.arange(1, n_ion + 1, dtype=np.int64)

        ion_densities.setflags(write=False)
        masses_g.setflags(write=False)
        ion_indices.setflags(write=False)

        object.__setattr__(self, "ion_densities_cm3", ion_densities)
        object.__setattr__(self, "_element_symbols", element_symbols)
        object.__setattr__(self, "_element_names", element_names)
        object.__setattr__(self, "_atomic_numbers", atomic_numbers)
        object.__setattr__(self, "_species_symbols", species_symbols)
        object.__setattr__(self, "_species_names", species_names)
        object.__setattr__(self, "_masses_g", masses_g)
        object.__setattr__(self, "_ion_indices", ion_indices)

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in the composition order."""
        return self._element_symbols

    @property
    def element_names(self) -> tuple[str, ...]:
        """Return element names in the composition order."""
        return self._element_names

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        """Return atomic numbers in the composition order."""
        return self._atomic_numbers

    @property
    def species_symbols(self) -> tuple[str, ...]:
        """Return species symbols with the electron entry first."""
        return self._species_symbols

    @property
    def species_names(self) -> tuple[str, ...]:
        """Return species names with the electron entry first."""
        return self._species_names

    @property
    def masses_g(self) -> Array1D:
        """Return read-only species masses in grams, with electrons first."""
        return self._masses_g

    @property
    def electron_index(self) -> int:
        """Return the electron position on the species axis."""
        return 0

    @property
    def ion_indices(self) -> npt.NDArray[np.int64]:
        """Return read-only ion positions on the species axis."""
        return self._ion_indices


@dataclass(frozen=True)
class PlasmaState:
    """Dynamic plasma state tied to a :class:`PlasmaComposition`.

    Parameters
    ----------
    composition
        Static composition and species metadata.
    eps_erg_cm3
        Species internal-energy densities in ``erg cm^-3`` using
        ``composition.species_symbols`` order.
    ion_fractions
        Mapping from element symbol to charge-state fractions.  For atomic
        number ``Z``, the array shape is ``(Z + 1,)`` and entry ``q`` is the
        fraction in charge state ``q``.

    Notes
    -----
    Temperatures, electron density, charge states, and species densities are
    derived from ``eps_erg_cm3``, ``ion_fractions``, and ``composition``.  They are
    not independent state variables.  This convention mirrors the evolution
    layer, where internal energy and ion fractions are the dynamic variables
    and temperatures are diagnostics.
    """

    composition: PlasmaComposition
    eps_erg_cm3: Array1D
    ion_fractions: Mapping[str, Array1D]
    _electron_density_cm3: float = field(init=False, repr=False)
    _ion_charge_states: Array1D = field(init=False, repr=False)
    _ion_charge_second_moments: Array1D = field(init=False, repr=False)
    _densities_cm3: Array1D = field(init=False, repr=False)
    _charge_states: Array1D = field(init=False, repr=False)
    _charge_second_moments: Array1D = field(init=False, repr=False)
    _kt_erg: Array1D = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the canonical state and cache its derived quantities.

        Ion fractions are checked but never clipped or renormalized.  Electron
        density and temperatures are derived from the accepted canonical state.
        """
        eps = np.asarray(self.eps_erg_cm3, dtype=np.float64)
        if eps.shape != (len(self.composition.species_symbols),):
            raise ValueError(
                f"eps_erg_cm3 must have shape {(len(self.composition.species_symbols),)}."
            )
        if np.any(~np.isfinite(eps)) or np.any(eps <= 0.0):
            raise ValueError("eps_erg_cm3 must contain positive finite values.")
        (
            ion_fractions,
            ion_charge_states,
            ion_charge_second_moments,
            electron_density,
        ) = _validated_ion_fraction_state(self.composition, self.ion_fractions)

        kt_erg = (2.0 / 3.0) * (
            eps / np.concatenate(([electron_density], self.composition.ion_densities_cm3))
        )

        object.__setattr__(self, "eps_erg_cm3", eps)
        object.__setattr__(self, "ion_fractions", ion_fractions)
        object.__setattr__(self, "_electron_density_cm3", electron_density)
        object.__setattr__(self, "_ion_charge_states", ion_charge_states)
        object.__setattr__(self, "_ion_charge_second_moments", ion_charge_second_moments)
        object.__setattr__(
            self,
            "_densities_cm3",
            np.concatenate(([electron_density], self.composition.ion_densities_cm3)).astype(
                np.float64
            ),
        )
        object.__setattr__(
            self,
            "_charge_states",
            np.concatenate(([1.0], ion_charge_states)).astype(np.float64),
        )
        object.__setattr__(
            self,
            "_charge_second_moments",
            np.concatenate(([1.0], ion_charge_second_moments)).astype(np.float64),
        )
        object.__setattr__(self, "_kt_erg", kt_erg.astype(np.float64))

    @property
    def species_symbols(self) -> tuple[str, ...]:
        """Return species symbols in composition order, with electrons first."""
        return self.composition.species_symbols

    @property
    def species_names(self) -> tuple[str, ...]:
        """Return species names in composition order, with electrons first."""
        return self.composition.species_names

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in composition order."""
        return self.composition.element_symbols

    @property
    def element_names(self) -> tuple[str, ...]:
        """Return element names in composition order."""
        return self.composition.element_names

    @property
    def masses_g(self) -> Array1D:
        """Return species masses in grams, with electrons first."""
        return self.composition.masses_g

    @property
    def electron_density_cm3(self) -> float:
        """Return the charge-neutrality electron density in ``cm^-3``."""
        return self._electron_density_cm3

    @property
    def ion_charge_states(self) -> Array1D:
        """Return element-resolved mean ionic charges in composition order."""
        return self._ion_charge_states

    @property
    def ion_charge_second_moments(self) -> Array1D:
        """Return element-resolved second charge moments ``<Z^2>``."""
        return self._ion_charge_second_moments

    @property
    def densities_cm3(self) -> Array1D:
        """Return species number densities in ``cm^-3``, with electrons first."""
        return self._densities_cm3

    @property
    def charge_states(self) -> Array1D:
        """Return species mean charges, using unity for the electron entry."""
        return self._charge_states

    @property
    def charge_second_moments(self) -> Array1D:
        """Return species-resolved second charge moments, including electrons."""
        return self._charge_second_moments

    @property
    def kt_erg(self) -> Array1D:
        """Return species thermal energies ``kT`` in ergs."""
        return self._kt_erg

    @property
    def electron_te_keV(self) -> float:
        """Return the derived electron temperature ``kT_e`` in keV."""
        return float(self._kt_erg[self.electron_index] / ERG_PER_KEV)

    @property
    def electron_index(self) -> int:
        """Return the electron position on the species axis."""
        return self.composition.electron_index

    @property
    def ion_indices(self) -> npt.NDArray[np.int64]:
        """Return ion positions on the species axis."""
        return self.composition.ion_indices


def make_plasma_state_from_temperatures(
    *,
    composition: PlasmaComposition,
    ion_fractions: Mapping[str, npt.ArrayLike],
    kt_keV: Mapping[str, float],
) -> PlasmaState:
    """Build a plasma state from species temperatures.

    ``kt_keV`` must contain exactly the species keys in
    ``composition.species_symbols``.  Temperatures are converted to internal-energy
    densities and are not stored as an independent state variable.
    """
    missing = [symbol for symbol in composition.species_symbols if symbol not in kt_keV]
    extra = [symbol for symbol in kt_keV if symbol not in composition.species_symbols]
    if missing or extra:
        raise ValueError(
            "kt_keV keys must match composition.species_symbols exactly; "
            f"missing={missing}, extra={extra}."
        )
    temperature_keV = np.asarray(
        [float(kt_keV[symbol]) for symbol in composition.species_symbols],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(temperature_keV)) or np.any(temperature_keV <= 0.0):
        raise ValueError("kt_keV must contain positive finite values.")

    _, _, _, electron_density_cm3 = _validated_ion_fraction_state(composition, ion_fractions)
    densities_cm3 = np.concatenate(([electron_density_cm3], composition.ion_densities_cm3))
    eps_erg_cm3 = 1.5 * densities_cm3 * temperature_keV * ERG_PER_KEV
    return PlasmaState(
        composition=composition,
        eps_erg_cm3=eps_erg_cm3,
        ion_fractions=ion_fractions,
    )


def mean_ion_mass_mu(plasma: PlasmaComposition | PlasmaState) -> float:
    """Return mean ion mass in proton-mass units.

    Parameters
    ----------
    plasma
        Static composition or dynamic state whose ion composition should be used.

    Returns
    -------
    float
        Number-density-weighted mean ion mass divided by the proton mass.
        The result is dimensionless and uses the ion species only; electrons
        are excluded.
    """
    if isinstance(plasma, PlasmaComposition):
        ion_densities = plasma.ion_densities_cm3
        ion_masses = plasma.masses_g[1:]
    else:
        ion = plasma.ion_indices
        ion_densities = plasma.densities_cm3[ion]
        ion_masses = plasma.masses_g[ion]

    mean_ion_mass_g = float(np.sum(ion_densities * ion_masses) / np.sum(ion_densities))
    return mean_ion_mass_g / M_P_G


__all__ = [
    "Array1D",
    "PlasmaComposition",
    "PlasmaState",
    "make_plasma_state_from_temperatures",
    "mean_ion_mass_mu",
]
