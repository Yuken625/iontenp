"""Notebook-facing entry points that prepare one-zone evolution problems.

These functions take plain arguments (strings, numbers, mappings), validate
them, and build the records of an :class:`~iontenp.evolution.problem.EvolutionProblem`:
the :class:`~iontenp.core.PlasmaComposition`, the initial
:class:`~iontenp.core.PlasmaState`, and the
:class:`~iontenp.evolution.config.PhysicsOptions`.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.identity import DEFAULT_ATOMIC_DATA
from iontenp.core.constants import get_solar_abundance_table
from iontenp.core.plasma import PlasmaComposition, make_plasma_state_from_temperatures
from iontenp.evolution.config import ElectronEnergyLosses, PhysicsOptions
from iontenp.evolution.initial_ionization import InitialIonization
from iontenp.evolution.problem import (
    EvolutionProblem,
    _composition_record,
    _prepare_problem,
    _prepare_shock_problem,
    _resolve_atomic_database,
)
from iontenp.evolution.state import build_plasma_composition


def physics_from_arguments(
    *,
    atomic_data: str = DEFAULT_ATOMIC_DATA,
    electron_energy_losses: ElectronEnergyLosses = "ionization",
    coulomb_exchange: str | float = "stage_resolved",
    multiple_ionization: bool = False,
) -> PhysicsOptions:
    """Return the validated :class:`PhysicsOptions` of the public physics arguments."""
    return PhysicsOptions(
        atomic_data=atomic_data,
        electron_energy_losses=electron_energy_losses,
        coulomb_exchange=coulomb_exchange,
        multiple_ionization=multiple_ionization,
    )


def composition_from_arguments(
    *,
    elements: tuple[str, ...] | list[str],
    abundance_table: str = "angr",
    abundance: Mapping[str, float] | None = None,
    n_ion_cm3: float = 1.0,
) -> PlasmaComposition:
    """Return the plasma composition of the public composition arguments.

    The number ratio of each element is that of ``abundance_table`` times its
    multiplier in ``abundance``; elements whose ratio is zero are dropped.  The
    ratios are normalized so that the ion densities sum to ``n_ion_cm3``.
    """
    if isinstance(elements, str) or not elements:
        raise ValueError(
            'elements must be a non-empty sequence of element symbols, e.g. ("H", "He").'
        )
    symbols = tuple(str(symbol) for symbol in elements)
    if len(set(symbols)) != len(symbols):
        raise ValueError("elements must not contain duplicates.")
    if not math.isfinite(float(n_ion_cm3)) or float(n_ion_cm3) <= 0.0:
        raise ValueError("n_ion_cm3 must be positive and finite.")
    table = get_solar_abundance_table(abundance_table)
    multipliers = {} if abundance is None else {str(k): float(v) for k, v in abundance.items()}
    unknown = sorted(set(symbols) - set(table))
    if unknown:
        raise ValueError(f"Unknown element symbols in elements: {unknown}.")
    unused = sorted(set(multipliers) - set(symbols))
    if unused:
        raise ValueError(f"abundance names elements that are not in elements: {unused}.")
    for symbol, scale in multipliers.items():
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError(f"abundance[{symbol!r}] must be non-negative and finite.")
    ratios = {
        symbol: float(table[symbol]) * multipliers.get(symbol, 1.0)
        for symbol in symbols
        if float(table[symbol]) * multipliers.get(symbol, 1.0) > 0.0
    }
    if not ratios:
        raise ValueError("The composition contains no element with a positive abundance.")
    return build_plasma_composition(number_ratios=ratios, n_ion_cm3=float(n_ion_cm3))


def _prepare(
    *,
    elements,
    abundance_table,
    abundance,
    n_ion_cm3,
    initial_ionization,
    initial_cie_kt_keV,
    physics: PhysicsOptions,
    build_problem,
) -> EvolutionProblem:
    composition = composition_from_arguments(
        elements=elements,
        abundance_table=abundance_table,
        abundance=abundance,
        n_ion_cm3=n_ion_cm3,
    )
    ionization = InitialIonization.from_arguments(initial_ionization, initial_cie_kt_keV)
    atomic_database = _resolve_atomic_database(physics)
    ion_fractions = ionization.resolve(composition, atomic_database)
    record = _composition_record(
        abundance_table=abundance_table, abundance=abundance, n_ion_cm3=n_ion_cm3
    )
    return build_problem(composition, ionization, atomic_database, ion_fractions, record)


def prepare_evolution_from_shock(
    *,
    elements: tuple[str, ...] | list[str],
    n_ion_cm3: float,
    v_shock_km_s: float,
    beta: float | Literal["min"] = "min",
    abundance_table: str = "angr",
    abundance: Mapping[str, float] | None = None,
    initial_ionization: str | Mapping[str, npt.ArrayLike] = "singly_ionized",
    initial_cie_kt_keV: float | None = None,
    atomic_data: str = DEFAULT_ATOMIC_DATA,
    electron_energy_losses: ElectronEnergyLosses = "ionization",
    coulomb_exchange: str | float = "stage_resolved",
    multiple_ionization: bool = False,
) -> EvolutionProblem:
    """Prepare evolution of the plasma immediately behind a strong shock.

    Parameters
    ----------
    elements
        Element symbols present in the plasma.  Elements not listed are absent.
    n_ion_cm3
        Post-shock total ion (nucleus) density in ``cm^-3``.
    v_shock_km_s
        Shock speed in ``km s^-1`` in the upstream rest frame.
    beta
        Initial electron temperature divided by the number-density-weighted mean
        ion temperature; ``"min"`` (default) is ``m_e/<m_i>_n``, no collisionless
        electron heating.  See :func:`iontenp.beta_min`.
    abundance_table, abundance
        Baseline abundance table and element-wise multipliers relative to it.
    initial_ionization, initial_cie_kt_keV
        Charge states at the shock: ``"singly_ionized"`` (default), ``"cie"`` with
        its ion-balance temperature in keV, or element-keyed fractions.
    atomic_data
        Concrete ``"family:release"`` selection, default ``"atomdb:3.1.3"``.
    electron_energy_losses, coulomb_exchange, multiple_ionization
        Physics choices; see :class:`~iontenp.evolution.config.PhysicsOptions`.

    Notes
    -----
    Species temperatures follow the strong-shock jump ``kT_s = (3/16) m_s v^2``
    (Mach number much larger than one) before the ``beta`` partition.
    """
    physics = physics_from_arguments(
        atomic_data=atomic_data,
        electron_energy_losses=electron_energy_losses,
        coulomb_exchange=coulomb_exchange,
        multiple_ionization=multiple_ionization,
    )

    def build_problem(composition, ionization, atomic_database, ion_fractions, record):
        return _prepare_shock_problem(
            composition=composition,
            ion_fractions=ion_fractions,
            initial_ionization=ionization,
            physics=physics,
            atomic_database=atomic_database,
            v_shock_km_s=v_shock_km_s,
            beta=beta,
            composition_record=record,
        )

    return _prepare(
        elements=elements,
        abundance_table=abundance_table,
        abundance=abundance,
        n_ion_cm3=n_ion_cm3,
        initial_ionization=initial_ionization,
        initial_cie_kt_keV=initial_cie_kt_keV,
        physics=physics,
        build_problem=build_problem,
    )


def prepare_evolution_from_temperatures(
    *,
    elements: tuple[str, ...] | list[str],
    n_ion_cm3: float,
    kt_keV: float | Mapping[str, float],
    abundance_table: str = "angr",
    abundance: Mapping[str, float] | None = None,
    initial_ionization: str | Mapping[str, npt.ArrayLike] = "singly_ionized",
    initial_cie_kt_keV: float | None = None,
    atomic_data: str = DEFAULT_ATOMIC_DATA,
    electron_energy_losses: ElectronEnergyLosses = "ionization",
    coulomb_exchange: str | float = "stage_resolved",
    multiple_ionization: bool = False,
) -> EvolutionProblem:
    """Prepare evolution from given initial species temperatures.

    ``kt_keV`` is one temperature in keV for all species, or a mapping keyed by
    the electron ``"e"`` and every element symbol.  The other arguments are the
    same as for :func:`prepare_evolution_from_shock`.  An overionized
    (recombining) start is obtained with ``initial_ionization="cie"`` and an
    ``initial_cie_kt_keV`` above the electron temperature.
    """
    physics = physics_from_arguments(
        atomic_data=atomic_data,
        electron_energy_losses=electron_energy_losses,
        coulomb_exchange=coulomb_exchange,
        multiple_ionization=multiple_ionization,
    )

    def build_problem(composition, ionization, atomic_database, ion_fractions, record):
        if isinstance(kt_keV, Mapping):
            temperatures = {str(symbol): float(value) for symbol, value in kt_keV.items()}
        elif isinstance(kt_keV, Real) and not isinstance(kt_keV, bool):
            temperatures = {symbol: float(kt_keV) for symbol in composition.species_symbols}
        else:
            raise TypeError("kt_keV must be a number or a mapping keyed by species symbol.")
        state = make_plasma_state_from_temperatures(
            composition=composition,
            ion_fractions=ion_fractions,
            kt_keV=temperatures,
        )
        return _prepare_problem(
            initial=state,
            physics=physics,
            atomic_database=atomic_database,
            initial_state={
                "from": "temperatures",
                "kt_keV": dict(temperatures),
                **record,
                **ionization.record(),
            },
        )

    return _prepare(
        elements=elements,
        abundance_table=abundance_table,
        abundance=abundance,
        n_ion_cm3=n_ion_cm3,
        initial_ionization=initial_ionization,
        initial_cie_kt_keV=initial_cie_kt_keV,
        physics=physics,
        build_problem=build_problem,
    )


def beta_min(
    *,
    elements: tuple[str, ...] | list[str],
    abundance_table: str = "angr",
    abundance: Mapping[str, float] | None = None,
) -> float:
    """Return ``beta_min = m_e / <m_i>_n`` for a composition.

    ``<m_i>_n`` is the number-density-weighted mean ion (nucleus) mass.  The
    value depends only on the composition, not on density, initial ionization,
    or shock speed.
    """
    composition = composition_from_arguments(
        elements=elements,
        abundance_table=abundance_table,
        abundance=abundance,
    )
    return composition_beta_min(composition)


def composition_beta_min(composition: PlasmaComposition) -> float:
    """Return ``m_e / <m_i>_n`` for an already resolved composition."""
    masses = np.asarray(composition.masses_g, dtype=np.float64)
    ion = np.asarray(composition.ion_indices)
    densities = np.asarray(composition.ion_densities_cm3, dtype=np.float64)
    mean_ion_mass = float(np.sum(densities * masses[ion]) / np.sum(densities))
    return float(masses[composition.electron_index] / mean_ion_mass)


__all__ = [
    "DEFAULT_ATOMIC_DATA",
    "ElectronEnergyLosses",
    "beta_min",
    "composition_beta_min",
    "composition_from_arguments",
    "physics_from_arguments",
    "prepare_evolution_from_shock",
    "prepare_evolution_from_temperatures",
]
