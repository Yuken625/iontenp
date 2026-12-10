"""Shared source-term evaluators for coupled plasma evolution."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.plasma import PlasmaComposition, PlasmaState
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.collisions import CoulombExchangeModel
from iontenp.evolution.cooling import (
    ElectronCoolingModel,
    PreparedCooling,
    coupled_cooling_source_rhs,
)
from iontenp.evolution.ionization import element_ionization_rhs
from iontenp.evolution.state import RuntimePlasmaState
from iontenp.evolution.thermal import PreparedThermalExchange, internal_energy_rhs

Array1D = npt.NDArray[np.float64]
InterpolatedRates = Mapping[str, tuple[npt.NDArray[np.float64], Array1D]]


def interpolate_rates_by_element(
    *,
    composition: PlasmaComposition,
    rate_provider: ChargeStateRateProvider,
    te_keV: float,
) -> dict[str, tuple[Array1D, Array1D]]:
    """Interpolate ionization and recombination rates for all active elements."""
    return rate_provider.interpolate_many(composition.element_symbols, te_keV)


def energy_source_rhs(
    *,
    t_s: float,
    plasma: PlasmaState | RuntimePlasmaState,
    rate_provider: ChargeStateRateProvider,
    cooling_model: ElectronCoolingModel,
    prepared_thermal: PreparedThermalExchange,
    prepared_cooling: PreparedCooling | None,
    coulomb_exchange_model: CoulombExchangeModel,
    prescribed_ln_lambda: float | None,
    interpolated_rates: InterpolatedRates | None = None,
    ion_fraction_rhs: Mapping[str, Array1D] | None = None,
    ionization_fraction_rhs: Mapping[str, Array1D] | None = None,
) -> Array1D:
    """Return Coulomb redistribution plus configured electron cooling.

    Coulomb exchange sums to zero over species. Cooling models may add a net
    electron-energy sink, so only the combined vector can change total thermal
    energy.
    """
    # Rates are needed only to build the ionization RHS here; cooling models
    # read the supplied ``ion_fraction_rhs`` instead of re-evaluating rates.
    rates = (
        interpolate_rates_by_element(
            composition=plasma.composition,
            rate_provider=rate_provider,
            te_keV=float(plasma.electron_te_keV),
        )
        if interpolated_rates is None and ion_fraction_rhs is None
        else interpolated_rates
    )
    deps_dt = internal_energy_rhs(
        t_s,
        plasma,
        coulomb_exchange_model=coulomb_exchange_model,
        prescribed_ln_lambda=prescribed_ln_lambda,
        prepared=prepared_thermal,
    )
    derivatives = (
        ionization_rhs_by_element(plasma=plasma, interpolated_rates=rates)
        if ion_fraction_rhs is None
        else ion_fraction_rhs
    )
    deps_dt += coupled_cooling_source_rhs(
        model=cooling_model,
        ion_fraction_rhs=derivatives,
        ionization_fraction_rhs=ionization_fraction_rhs,
        t_s=t_s,
        plasma=plasma,
        rate_provider=rate_provider,
        prepared=prepared_cooling,
        interpolated_rates=rates,
    )
    return np.asarray(deps_dt, dtype=np.float64)


def ionization_rhs_by_element(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    interpolated_rates: InterpolatedRates,
) -> dict[str, Array1D]:
    """Return per-element ionization/recombination RHS blocks."""
    ne_cm3 = float(plasma.electron_density_cm3)
    return {
        element: element_ionization_rhs(
            plasma.ion_fractions[element],
            ne_cm3,
            interpolated_rates[element][0],
            interpolated_rates[element][1],
        )
        for element in plasma.composition.element_symbols
    }


__all__ = [
    "Array1D",
    "InterpolatedRates",
    "energy_source_rhs",
    "interpolate_rates_by_element",
    "ionization_rhs_by_element",
]
