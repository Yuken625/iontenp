"""Plasma composition/state construction helpers for evolution workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import (
    ERG_PER_KEV,
    Element,
    get_element_table,
)
from iontenp.core.plasma import PlasmaComposition

Array1D = npt.NDArray[np.float64]
RUNTIME_ENERGY_FLOOR_ERG_CM3 = 1e-60


@dataclass(frozen=True, slots=True)
class RuntimePlasmaState:
    """Lightweight runtime plasma state for solver hot paths.

    This mirrors the subset of :class:`~iontenp.core.plasma.PlasmaState`
    needed by the evolution RHS, cooling, and Jacobian code without running
    the heavier public-object validation path on every ODE evaluation.
    """

    composition: PlasmaComposition
    eps_erg_cm3: Array1D
    ion_fractions: Mapping[str, Array1D]
    electron_density_cm3: float
    ion_charge_states: Array1D
    ion_charge_second_moments: Array1D
    densities_cm3: Array1D
    charge_states: Array1D
    charge_second_moments: Array1D
    kt_erg: Array1D
    ion_fraction_block: Array1D | None = None

    @property
    def electron_index(self) -> int:
        """Return the electron position on the species axis."""
        return self.composition.electron_index

    @property
    def ion_indices(self) -> npt.NDArray[np.int64]:
        """Return ion positions on the species axis."""
        return self.composition.ion_indices

    @property
    def masses_g(self) -> Array1D:
        """Return species masses in grams."""
        return self.composition.masses_g

    @property
    def element_symbols(self) -> tuple[str, ...]:
        """Return element symbols in the composition order."""
        return self.composition.element_symbols

    @property
    def electron_te_keV(self) -> float:
        """Return electron ``kT`` in keV derived from internal energy."""
        return float(self.kt_erg[self.electron_index] / ERG_PER_KEV)


def _runtime_ion_fraction(
    *,
    element: str,
    values: npt.ArrayLike,
    n_stage: int,
) -> Array1D:
    """Return a validated and normalized ion-fraction vector."""
    fraction = np.asarray(values, dtype=np.float64)
    expected_shape = (n_stage,)
    if fraction.shape != expected_shape:
        raise ValueError(f"ion_fractions[{element!r}] must have shape {expected_shape}.")
    if np.any(~np.isfinite(fraction)):
        raise ValueError(f"ion_fractions[{element!r}] contains non-finite values.")
    fraction = np.maximum(fraction, 0.0)
    total = float(np.sum(fraction))
    if total <= 0.0:
        raise ValueError(f"ion_fractions[{element!r}] has non-positive total.")
    return fraction / total


def _runtime_ion_fraction_no_projection(
    *,
    element: str,
    values: npt.ArrayLike,
    n_stage: int,
) -> Array1D:
    """Return raw runtime ion fractions without projection.

    This is the solver hot-path behavior: keep the ODE state as-is, require
    only shape and finiteness, and avoid per-call clipping/renormalization.
    """
    fraction = np.asarray(values, dtype=np.float64)
    expected_shape = (n_stage,)
    if fraction.shape != expected_shape:
        raise ValueError(f"ion_fractions[{element!r}] must have shape {expected_shape}.")
    if np.any(~np.isfinite(fraction)):
        raise ValueError(f"ion_fractions[{element!r}] contains non-finite values.")
    return fraction


def _ion_charge_moments_from_fraction(fraction: Array1D) -> tuple[float, float]:
    charge = np.arange(fraction.shape[0], dtype=np.float64)
    return float(np.dot(charge, fraction)), float(np.dot(charge**2, fraction))


def _resolved_ion_fraction_state(
    composition: PlasmaComposition,
    ion_fractions: Mapping[str, npt.ArrayLike],
    *,
    normalize: bool,
    electron_density_floor: float | None = None,
) -> tuple[dict[str, Array1D], Array1D, Array1D, float]:
    runtime_ion_fractions: dict[str, Array1D] = {}
    ion_charge_states = np.zeros_like(composition.ion_densities_cm3)
    ion_charge_second_moments = np.zeros_like(composition.ion_densities_cm3)
    for i, element in enumerate(composition.elements):
        if element.symbol not in ion_fractions:
            raise ValueError(f"Missing ion fractions for element {element.symbol!r}.")
        if normalize:
            fraction = _runtime_ion_fraction(
                element=element.symbol,
                values=ion_fractions[element.symbol],
                n_stage=element.atomic_number + 1,
            )
        else:
            fraction = _runtime_ion_fraction_no_projection(
                element=element.symbol,
                values=ion_fractions[element.symbol],
                n_stage=element.atomic_number + 1,
            )
        runtime_ion_fractions[element.symbol] = fraction
        ion_charge_states[i], ion_charge_second_moments[i] = _ion_charge_moments_from_fraction(
            fraction
        )

    electron_density = float(np.sum(composition.ion_densities_cm3 * ion_charge_states))
    if electron_density_floor is None:
        if electron_density <= 0.0:
            raise ValueError("Electron density is zero. Use non-zero charge states.")
    else:
        electron_density = max(electron_density, electron_density_floor)
        if not np.isfinite(electron_density):
            raise ValueError("electron_density_cm3 must be finite.")
    return (
        runtime_ion_fractions,
        ion_charge_states,
        ion_charge_second_moments,
        electron_density,
    )


def _runtime_eps_erg_cm3(values: npt.ArrayLike, n_species: int) -> Array1D:
    """Return a runtime-safe internal-energy-density vector."""
    eps = np.asarray(values, dtype=np.float64)
    expected_shape = (n_species,)
    if eps.shape != expected_shape:
        raise ValueError(f"eps_erg_cm3 must have shape {expected_shape}.")
    if np.any(~np.isfinite(eps)):
        raise ValueError("eps_erg_cm3 contains non-finite values.")
    return np.maximum(eps, RUNTIME_ENERGY_FLOOR_ERG_CM3)


def build_plasma_composition(
    number_ratios: Mapping[str, float],
    n_ion_cm3: float,
) -> PlasmaComposition:
    """Build a static plasma composition from positive element abundances."""
    if not np.isfinite(float(n_ion_cm3)) or n_ion_cm3 <= 0.0:
        raise ValueError("n_ion_cm3 must be positive and finite.")
    if not number_ratios:
        raise ValueError("number_ratios must not be empty.")

    element_table = get_element_table()
    missing = [symbol for symbol in number_ratios if symbol not in element_table]
    if missing:
        raise ValueError(f"Unsupported element symbols: {missing}.")

    abundances: list[float] = []
    elements: list[Element] = []
    for symbol, value in number_ratios.items():
        abundance = float(value)
        if not np.isfinite(abundance) or abundance <= 0.0:
            raise ValueError(f"number_ratios[{symbol!r}] must be positive and finite.")
        abundances.append(abundance)
        elements.append(element_table[symbol])

    abundance = np.asarray(abundances, dtype=np.float64)
    ion_dens = n_ion_cm3 * abundance / np.sum(abundance)
    return PlasmaComposition(
        elements=tuple(elements),
        ion_densities_cm3=ion_dens,
    )


def electron_density_cm3_from_ion_fractions(
    composition: PlasmaComposition,
    ion_fractions: Mapping[str, npt.ArrayLike],
) -> float:
    """Return electron density implied by ion fractions."""
    _runtime_ion_fractions, _ion_charge_states, _second_moments, ne_cm3 = (
        _resolved_ion_fraction_state(
            composition,
            ion_fractions,
            normalize=True,
        )
    )
    return ne_cm3


def runtime_plasma_state_from_ion_fractions(
    composition: PlasmaComposition,
    eps_erg_cm3: npt.ArrayLike,
    ion_fractions: Mapping[str, npt.ArrayLike],
) -> RuntimePlasmaState:
    """Return lightweight runtime plasma state implied by ion fractions.

    This is intended for ODE RHS/Jacobian hot paths. It does not clip or
    renormalize ion fractions; it preserves the raw solver state and only validates shape
    and finiteness.
    """
    n_species = len(composition.elements) + 1
    eps = _runtime_eps_erg_cm3(eps_erg_cm3, n_species)

    runtime_ion_fractions, ion_charge_states, ion_charge_second_moments, electron_density = (
        _resolved_ion_fraction_state(
            composition,
            ion_fractions,
            normalize=False,
            electron_density_floor=1e-30,
        )
    )

    densities = np.empty(n_species, dtype=np.float64)
    densities[0] = electron_density
    densities[1:] = composition.ion_densities_cm3

    charge_states = np.empty(n_species, dtype=np.float64)
    charge_states[0] = 1.0
    charge_states[1:] = ion_charge_states

    charge_second_moments = np.empty(n_species, dtype=np.float64)
    charge_second_moments[0] = 1.0
    charge_second_moments[1:] = ion_charge_second_moments

    kt_erg = (2.0 / 3.0) * (eps / densities)
    return RuntimePlasmaState(
        composition=composition,
        eps_erg_cm3=eps,
        ion_fractions=runtime_ion_fractions,
        electron_density_cm3=electron_density,
        ion_charge_states=ion_charge_states,
        ion_charge_second_moments=ion_charge_second_moments,
        densities_cm3=densities,
        charge_states=charge_states,
        charge_second_moments=charge_second_moments,
        kt_erg=np.asarray(kt_erg, dtype=np.float64),
    )


@dataclass(frozen=True, slots=True)
class PreparedRuntimeState:
    """Static layout and charge weights for building runtime states from ``y``.

    The packed state is ``(eps_s, f_X[0..Z_X])`` with the thermal block on the
    species axis and the ion-fraction blocks concatenated in composition
    order (:func:`~iontenp.evolution.state_vector.build_state_vector_layout`).
    ``moment_matrix`` has rows ``q`` (one per element) followed by rows
    ``q^2``, so one product gives every mean charge and second moment.
    """

    n_thermal: int
    n_state: int
    element_symbols: tuple[str, ...]
    element_slices: tuple[slice, ...]
    ion_densities_cm3: Array1D
    moment_matrix: npt.NDArray[np.float64]


def prepare_runtime_state(composition: PlasmaComposition) -> PreparedRuntimeState:
    """Prepare the flat-vector runtime-state constructor for one composition."""
    n_thermal = len(composition.elements) + 1
    n_elements = len(composition.elements)
    slices: list[slice] = []
    offset = 0
    for element in composition.elements:
        slices.append(slice(offset, offset + element.atomic_number + 1))
        offset += element.atomic_number + 1
    moment_matrix = np.zeros((2 * n_elements, offset), dtype=np.float64)
    for k, element_slice in enumerate(slices):
        charge = np.arange(element_slice.stop - element_slice.start, dtype=np.float64)
        moment_matrix[k, element_slice] = charge
        moment_matrix[n_elements + k, element_slice] = charge**2
    moment_matrix.setflags(write=False)
    densities = np.asarray(composition.ion_densities_cm3, dtype=np.float64).copy()
    densities.setflags(write=False)
    return PreparedRuntimeState(
        n_thermal=n_thermal,
        n_state=n_thermal + offset,
        element_symbols=tuple(composition.element_symbols),
        element_slices=tuple(slices),
        ion_densities_cm3=densities,
        moment_matrix=moment_matrix,
    )


def runtime_plasma_state_from_state_vector(
    composition: PlasmaComposition,
    prepared: PreparedRuntimeState,
    y: npt.ArrayLike,
) -> RuntimePlasmaState:
    """Return the runtime state of a packed vector, as one array evaluation.

    Equivalent to :func:`runtime_plasma_state_from_ion_fractions` on the
    unpacked blocks (same energy floor and ``n_e`` floor, no clipping or
    renormalization of ion fractions). Charge moments come from one product
    with ``prepared.moment_matrix``, so they can differ from the per-element
    dot products by floating-point roundoff only. Invalid input is passed to
    the per-element path, which raises the same errors.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n_th = prepared.n_thermal
    if y_arr.shape != (prepared.n_state,):
        raise ValueError(f"state vector must have length {prepared.n_state}.")
    if not np.all(np.isfinite(y_arr)):
        block = y_arr[n_th:]
        runtime_plasma_state_from_ion_fractions(
            composition,
            y_arr[:n_th],
            {s: block[sl] for s, sl in zip(prepared.element_symbols, prepared.element_slices)},
        )
        raise AssertionError("non-finite state vector passed the per-element validation")
    eps = np.maximum(y_arr[:n_th], RUNTIME_ENERGY_FLOOR_ERG_CM3)
    block = y_arr[n_th:].copy()
    n_elements = len(prepared.element_symbols)
    moments = prepared.moment_matrix @ block
    ion_charge_states = moments[:n_elements]
    ion_charge_second_moments = moments[n_elements:]
    electron_density = max(float(np.sum(prepared.ion_densities_cm3 * ion_charge_states)), 1e-30)
    if not np.isfinite(electron_density):
        raise ValueError("electron_density_cm3 must be finite.")

    densities = np.empty(n_th, dtype=np.float64)
    densities[0] = electron_density
    densities[1:] = prepared.ion_densities_cm3
    charge_states = np.empty(n_th, dtype=np.float64)
    charge_states[0] = 1.0
    charge_states[1:] = ion_charge_states
    charge_second_moments = np.empty(n_th, dtype=np.float64)
    charge_second_moments[0] = 1.0
    charge_second_moments[1:] = ion_charge_second_moments
    return RuntimePlasmaState(
        composition=composition,
        eps_erg_cm3=eps,
        ion_fractions={
            s: block[sl] for s, sl in zip(prepared.element_symbols, prepared.element_slices)
        },
        electron_density_cm3=electron_density,
        ion_charge_states=ion_charge_states,
        ion_charge_second_moments=ion_charge_second_moments,
        densities_cm3=densities,
        charge_states=charge_states,
        charge_second_moments=charge_second_moments,
        kt_erg=(2.0 / 3.0) * (eps / densities),
        ion_fraction_block=block,
    )


def runtime_electron_density_cm3_from_ion_fractions(
    composition: PlasmaComposition,
    ion_fractions: Mapping[str, npt.ArrayLike],
) -> float:
    """Return raw-runtime electron density implied by ion fractions."""
    _runtime_ion_fractions, _ion_charge_states, _second_moments, electron_density = (
        _resolved_ion_fraction_state(
            composition,
            ion_fractions,
            normalize=False,
            electron_density_floor=1e-30,
        )
    )
    return electron_density


__all__ = [
    "Array1D",
    "build_plasma_composition",
    "electron_density_cm3_from_ion_fractions",
    "PreparedRuntimeState",
    "RuntimePlasmaState",
    "prepare_runtime_state",
    "runtime_electron_density_cm3_from_ion_fractions",
    "runtime_plasma_state_from_ion_fractions",
    "runtime_plasma_state_from_state_vector",
]
