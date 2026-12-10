"""RHS kernel for coupled plasma evolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.ionization_potential import IonizationPotentialTable
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.charge_state_rates import (
    ChargeStateRateProvider,
    ConcatenatedChargeStateRates,
)
from iontenp.evolution.collisions import CoulombExchangeModel
from iontenp.evolution.cooling import (
    ElectronCoolingModel,
    IonizationPotentialCoolingModel,
    NoCoolingModel,
    PreparedCooling,
    PreparedIonizationPotentialCooling,
    ionization_potential_edge_energies,
    ionization_potential_source_from_edge_flux,
    prepare_electron_cooling_model,
    requires_ionization_only_rhs,
)
from iontenp.evolution.ionization import (
    PreparedChargeNetwork,
    charge_network_divergence,
    charge_network_edge_flux,
    charge_network_rhs_from_rates,
    prepare_charge_network,
)
from iontenp.evolution.source_terms import energy_source_rhs
from iontenp.evolution.state import (
    PreparedRuntimeState,
    prepare_runtime_state,
    runtime_plasma_state_from_state_vector,
)
from iontenp.evolution.state_vector import (
    StateVectorLayout,
    pack_state_vector,
    unpack_state_vector,
)
from iontenp.evolution.thermal import (
    PreparedThermalExchange,
    internal_energy_rhs,
    prepare_thermal_exchange,
)

FlatCoolingPath = Literal["none", "ionization_potential"]

Array1D = npt.NDArray[np.float64]
IonFractions = Mapping[str, Array1D]


def _ion_fraction_debug_summary(ion_fractions: IonFractions) -> dict[str, dict[str, object]]:
    """Return compact diagnostics for ion-fraction vectors."""
    summary: dict[str, dict[str, object]] = {}
    for element, values in ion_fractions.items():
        fraction = np.asarray(values, dtype=np.float64)
        finite_mask = np.isfinite(fraction)
        finite_values = fraction[finite_mask]
        summary[element] = {
            "shape": tuple(int(v) for v in fraction.shape),
            "n_nonfinite": int(np.size(fraction) - np.count_nonzero(finite_mask)),
            "min": None if finite_values.size == 0 else float(np.min(finite_values)),
            "max": None if finite_values.size == 0 else float(np.max(finite_values)),
            "sum": None if finite_values.size == 0 else float(np.sum(finite_values)),
        }
    return summary


@dataclass(frozen=True)
class EvolutionRHSKernel:
    """Evaluate coupled temperature-ionization derivatives."""

    composition: PlasmaComposition
    layout: StateVectorLayout
    rate_provider: ChargeStateRateProvider
    cooling_model: ElectronCoolingModel
    ionization_potential_table: IonizationPotentialTable | None = None
    prepared_thermal: PreparedThermalExchange | None = None
    prepared_cooling: PreparedCooling | None = None
    coulomb_exchange_model: CoulombExchangeModel = "stage_resolved"
    prescribed_ln_lambda: float | None = None
    prepared_network: PreparedChargeNetwork | None = None
    _prepared_state: PreparedRuntimeState = field(init=False, repr=False, compare=False)
    _concatenated_rates: ConcatenatedChargeStateRates | None = field(
        init=False, repr=False, compare=False
    )
    _flat_cooling: FlatCoolingPath | None = field(init=False, repr=False, compare=False)
    _edge_energies: Array1D | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Prepare static thermal, cooling, and charge-network data once per kernel."""
        if self.prepared_network is None:
            object.__setattr__(
                self,
                "prepared_network",
                prepare_charge_network(self.composition, self.rate_provider),
            )
        n_th = self.layout.n_thermal
        expected = tuple(
            slice(s.start - n_th, s.stop - n_th)
            for s in (self.layout.ion_fraction_slices[e] for e in self.composition.element_symbols)
        )
        if (
            self.prepared_network.element_symbols != tuple(self.composition.element_symbols)
            or self.prepared_network.element_slices != expected
            or self.prepared_network.n_stage_total != self.layout.n_state - n_th
            or n_th != len(self.composition.species_symbols)
        ):
            raise ValueError("Charge network does not match the state-vector layout.")
        if self.prepared_thermal is None:
            object.__setattr__(self, "prepared_thermal", prepare_thermal_exchange(self.composition))
        if self.prepared_cooling is None:
            object.__setattr__(
                self,
                "prepared_cooling",
                prepare_electron_cooling_model(
                    self.cooling_model,
                    self.composition,
                    ionization_potential_table=self.ionization_potential_table,
                ),
            )
        object.__setattr__(self, "_prepared_state", prepare_runtime_state(self.composition))
        concatenated = None
        if isinstance(self.rate_provider, ChargeStateRateProvider):
            concatenated = self.rate_provider.concatenated_rates(
                self.prepared_network.element_symbols
            )
            if concatenated.values.shape[1] != self.prepared_network.source_index.size:
                raise ValueError("Charge network does not match the concatenated rates.")
        object.__setattr__(self, "_concatenated_rates", concatenated)
        object.__setattr__(self, "_flat_cooling", self._resolve_flat_cooling())
        object.__setattr__(
            self,
            "_edge_energies",
            ionization_potential_edge_energies(
                self.prepared_cooling,
                self.prepared_network.source_index,
                self.prepared_network.destination_index,
            )
            if self._flat_cooling == "ionization_potential"
            else None,
        )

    def _resolve_flat_cooling(self) -> FlatCoolingPath | None:
        """Return the built-in cooling handled on flat arrays, else ``None``.

        Radiative, composite, and custom models keep the general per-element
        :func:`energy_source_rhs` path.
        """
        if type(self.cooling_model) is NoCoolingModel:
            return "none"
        if (
            type(self.cooling_model) is IonizationPotentialCoolingModel
            and isinstance(self.prepared_cooling, PreparedIonizationPotentialCooling)
            and self.prepared_cooling.stage_energy_weights_erg_cm3 is not None
        ):
            return "ionization_potential"
        return None

    def _flat_rates(self, te_keV: float) -> Array1D:
        """Return interpolated rates concatenated in network edge order."""
        if self._concatenated_rates is not None:
            return self.rate_provider.interpolate_concatenated(self._concatenated_rates, te_keV)
        return np.concatenate(
            [
                part
                for pair in self.rate_provider.interpolate_many_flat(
                    self.prepared_network.element_symbols, te_keV
                )
                for part in pair
            ]
        )

    def _split(self, block: Array1D) -> dict[str, Array1D]:
        network = self.prepared_network
        return {
            symbol: block[element_slice]
            for symbol, element_slice in zip(
                network.element_symbols, network.element_slices, strict=True
            )
        }

    def __call__(self, t_s: float, y: Array1D) -> Array1D:
        """Evaluate the coupled energy and charge-state ODE vector field.

        Ion fractions are read from the raw solver trial state without
        clipping or renormalization. This preserves a smooth vector field for
        implicit integration; physical admissibility is checked after solving.
        The state, rates, network, and built-in cooling are evaluated on the
        flat ion-fraction block in one pass each.
        """
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.shape[0] != self.layout.n_state:
            raise ValueError(f"state vector must have length {self.layout.n_state}.")
        try:
            plasma_state = runtime_plasma_state_from_state_vector(
                self.composition, self._prepared_state, y_arr
            )
        except ValueError as exc:
            eps_erg_cm3, ion_fractions = unpack_state_vector(y_arr, self.layout)
            eps_e = float(eps_erg_cm3[self.composition.electron_index])
            ion_debug = _ion_fraction_debug_summary(ion_fractions)
            raise ValueError(
                "Invalid plasma state during RHS evaluation: "
                f"t_s={float(t_s):.16g}, "
                f"eps_e_erg_cm3={eps_e:.16g}, "
                f"ion_fraction_debug={ion_debug}. "
                f"Original error: {exc}"
            ) from exc

        network = self.prepared_network
        ne_cm3 = float(plasma_state.electron_density_cm3)
        rates = self._flat_rates(float(plasma_state.electron_te_keV))
        fractions = plasma_state.ion_fraction_block
        flux = charge_network_edge_flux(network, fractions, ne_cm3, rates)
        dion_flat = charge_network_divergence(network, flux)

        if self._flat_cooling is None:
            ionization_only = None
            if requires_ionization_only_rhs(self.prepared_cooling):
                # Same edge fluxes with recombination removed, for IP cooling
                # without a photon-loss table.
                ionization_only = self._split(
                    charge_network_rhs_from_rates(
                        network,
                        fractions,
                        ne_cm3,
                        np.where(network.ionization_edge_mask, rates, 0.0),
                    )
                )
            deps_dt = energy_source_rhs(
                t_s=t_s,
                plasma=plasma_state,
                rate_provider=self.rate_provider,
                cooling_model=self.cooling_model,
                prepared_cooling=self.prepared_cooling,
                interpolated_rates=None,
                ion_fraction_rhs=self._split(dion_flat),
                ionization_fraction_rhs=ionization_only,
                prepared_thermal=self.prepared_thermal,
                coulomb_exchange_model=self.coulomb_exchange_model,
                prescribed_ln_lambda=self.prescribed_ln_lambda,
            )
        else:
            deps_dt = internal_energy_rhs(
                t_s,
                plasma_state,
                coulomb_exchange_model=self.coulomb_exchange_model,
                prescribed_ln_lambda=self.prescribed_ln_lambda,
                prepared=self.prepared_thermal,
            )
            if self._flat_cooling == "ionization_potential":
                # Without a photon-loss table only ionization edges count.
                source_flux = (
                    flux
                    if self.prepared_cooling.include_recombination_release
                    else np.where(network.ionization_edge_mask, flux, 0.0)
                )
                deps_dt[self.composition.electron_index] += (
                    ionization_potential_source_from_edge_flux(self._edge_energies, source_flux)
                )

        if not np.all(np.isfinite(dion_flat)):
            # Raises the per-element error of the packing contract.
            pack_state_vector(deps_dt, self._split(dion_flat), self.layout)
        out = np.empty(self.layout.n_state, dtype=np.float64)
        out[: self.layout.n_thermal] = deps_dt
        out[self.layout.n_thermal :] = dion_flat
        return out


__all__ = ["Array1D", "EvolutionRHSKernel"]
