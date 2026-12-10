"""Jacobian builders for coupled evolution solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.ionization_potential import IonizationPotentialTable
from iontenp.core.constants import ERG_PER_KEV
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.collisions import CoulombExchangeModel
from iontenp.evolution.cooling import (
    CoolingJacobianContext,
    ElectronCoolingModel,
    PreparedCooling,
    electron_cooling_jacobian_row,
    prepare_electron_cooling_model,
    requires_ionization_only_rhs,
)
from iontenp.evolution.ionization import (
    PreparedChargeNetwork,
    charge_network_jacobian,
    prepare_charge_network,
)
from iontenp.evolution.source_terms import energy_source_rhs, interpolate_rates_by_element
from iontenp.evolution.state import (
    RUNTIME_ENERGY_FLOOR_ERG_CM3,
    PreparedRuntimeState,
    prepare_runtime_state,
    runtime_plasma_state_from_ion_fractions,
    runtime_plasma_state_from_state_vector,
)
from iontenp.evolution.state_vector import StateVectorLayout, unpack_state_vector
from iontenp.evolution.thermal import (
    PreparedThermalExchange,
    coulomb_exchange_partials,
    prepare_thermal_exchange,
)

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _FiniteDifferenceStencil:
    """Offsets and numerator weights for one finite-difference column."""

    offsets: tuple[float, ...]
    numerator_weights: tuple[float, ...]
    denominator: float


def _validate_fd_relstep(name: str, value: float) -> float:
    relstep = float(value)
    if not np.isfinite(relstep) or not 0.0 < relstep < 1.0:
        raise ValueError(f"{name} must be finite and satisfy 0 < step < 1.")
    return relstep


def _representable_fd_step(
    *,
    value: float,
    proposed_step: float,
    offsets: tuple[int, ...],
) -> float:
    """Return a finite step whose requested samples differ from ``value``."""
    if not np.isfinite(value):
        raise ValueError("finite-difference state value must be finite.")
    step = float(proposed_step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("finite-difference step must be positive and finite.")

    upward_spacing = float(np.nextafter(value, np.inf) - value)
    downward_spacing = float(value - np.nextafter(value, -np.inf))
    step = max(step, upward_spacing, downward_spacing)
    sample_values = tuple(float(value + offset * step) for offset in offsets)
    if any(not np.isfinite(sample) for sample in sample_values):
        raise ValueError("finite-difference sample is not finite.")
    if len(set(sample_values)) != len(sample_values):
        raise ValueError("finite-difference step is not representable at the state value.")
    return step


def _central_fd_stencil(
    *,
    value: float,
    relstep: float,
    scale_floor: float,
) -> _FiniteDifferenceStencil:
    """Return the existing two-point central stencil for a state variable."""
    step = _representable_fd_step(
        value=float(value),
        proposed_step=float(relstep) * max(abs(float(value)), float(scale_floor)),
        offsets=(-1, 1),
    )
    minus = float(value) - step
    plus = float(value) + step
    return _FiniteDifferenceStencil(
        offsets=(step, -step),
        numerator_weights=(1.0, -1.0),
        denominator=plus - minus,
    )


def _energy_fd_stencil(
    *,
    value: float,
    relstep: float,
) -> _FiniteDifferenceStencil | None:
    """Return the derivative stencil for a runtime-clipped energy value.

    The runtime maps every raw energy below ``RUNTIME_ENERGY_FLOOR_ERG_CM3``
    to the same physical state, so its derivative there is exactly zero.
    At and immediately above the floor, a second-order forward stencil avoids
    sampling across that non-differentiable clipping boundary.
    """
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("finite-difference state value must be finite.")
    if value < RUNTIME_ENERGY_FLOOR_ERG_CM3:
        return None

    step = _representable_fd_step(
        value=value,
        proposed_step=float(relstep) * max(abs(value), RUNTIME_ENERGY_FLOOR_ERG_CM3),
        offsets=(-1, 0, 1, 2),
    )
    if value - step > RUNTIME_ENERGY_FLOOR_ERG_CM3:
        return _FiniteDifferenceStencil(
            offsets=(step, -step),
            numerator_weights=(1.0, -1.0),
            denominator=2.0 * step,
        )
    return _FiniteDifferenceStencil(
        offsets=(0.0, step, 2.0 * step),
        numerator_weights=(-3.0, 4.0, -1.0),
        denominator=2.0 * step,
    )


def _energy_rhs_from_state_vector(
    *,
    t_s: float,
    composition: PlasmaComposition,
    layout: StateVectorLayout,
    y: Array1D,
    rate_provider: ChargeStateRateProvider,
    cooling_model: ElectronCoolingModel,
    prepared_thermal: PreparedThermalExchange,
    prepared_cooling: PreparedCooling | None,
    coulomb_exchange_model: CoulombExchangeModel,
    prescribed_ln_lambda: float | None,
    prepared_state: PreparedRuntimeState | None = None,
) -> Array1D:
    if prepared_state is None:
        eps_erg_cm3, ion_fractions = unpack_state_vector(y, layout)
        plasma = runtime_plasma_state_from_ion_fractions(composition, eps_erg_cm3, ion_fractions)
    else:
        plasma = runtime_plasma_state_from_state_vector(composition, prepared_state, y)
    rates_by_element = interpolate_rates_by_element(
        composition=composition,
        rate_provider=rate_provider,
        te_keV=float(plasma.electron_te_keV),
    )
    return energy_source_rhs(
        t_s=t_s,
        plasma=plasma,
        rate_provider=rate_provider,
        cooling_model=cooling_model,
        prepared_thermal=prepared_thermal,
        prepared_cooling=prepared_cooling,
        coulomb_exchange_model=coulomb_exchange_model,
        prescribed_ln_lambda=prescribed_ln_lambda,
        interpolated_rates=rates_by_element,
    )


ThermalDerivative = Literal["analytic", "finite_difference"]


@dataclass(frozen=True)
class CoupledEvolutionJacobian:
    """Jacobian of the coupled energy and charge-state ODE system.

    Charge-state rows are exact: the global transition network gives
    ``d(df/dt)/df`` at fixed ``n_e`` and ``T_e``, and the chain through
    ``n_e = sum_X n_X sum_q q f_q`` and ``T_e = 2 eps_e / (3 n_e)`` adds the
    remaining column dependence.

    Thermal rows use the exact partials of the Coulomb exchange
    (:func:`coulomb_exchange_partials`) and of the built-in cooling models
    when ``thermal_derivative="analytic"``. They fall back to the
    finite-difference block of every state column when the analytic form
    does not hold at the current state (``ohshiro2024``, an active Coulomb
    logarithm floor, numerical guards, or a cooling model without an
    ``electron_source_jacobian_row``), or when
    ``thermal_derivative="finite_difference"`` is requested.
    """

    composition: PlasmaComposition
    layout: StateVectorLayout
    rate_provider: ChargeStateRateProvider
    cooling_model: ElectronCoolingModel
    ionization_potential_table: IonizationPotentialTable | None = None
    prepared_thermal: PreparedThermalExchange | None = None
    prepared_cooling: PreparedCooling | None = None
    prepared_network: PreparedChargeNetwork | None = None
    coulomb_exchange_model: CoulombExchangeModel = "stage_resolved"
    prescribed_ln_lambda: float | None = None
    thermal_derivative: ThermalDerivative = "analytic"
    thermal_fd_relstep: float = 1e-7
    thermal_energy_fd_relstep: float = 1e-5

    def __post_init__(self) -> None:
        """Validate options and prepare static thermal, cooling, and network data."""
        _validate_fd_relstep("thermal_fd_relstep", self.thermal_fd_relstep)
        _validate_fd_relstep("thermal_energy_fd_relstep", self.thermal_energy_fd_relstep)
        if self.thermal_derivative not in {"analytic", "finite_difference"}:
            raise ValueError("thermal_derivative must be 'analytic' or 'finite_difference'.")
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
        if self.prepared_network.element_slices != expected:
            raise ValueError("Charge network does not match the state-vector layout.")
        if n_th != len(self.composition.species_symbols):
            raise ValueError("State-vector layout does not match the composition.")
        object.__setattr__(self, "_prepared_state", prepare_runtime_state(self.composition))
        densities = np.asarray(self.composition.ion_densities_cm3, dtype=np.float64)
        charges = [np.arange(z + 1, dtype=np.float64) for z in self.composition.atomic_numbers]
        # d n_e / d f_{X,q} = n_X q, and the moments M, L per stage.
        object.__setattr__(
            self,
            "_ne_weights",
            np.concatenate([n_x * q for n_x, q in zip(densities, charges, strict=True)]),
        )
        object.__setattr__(self, "_second_weights", np.concatenate([q**2 for q in charges]))
        object.__setattr__(
            self,
            "_log_weights",
            np.concatenate([np.r_[0.0, q[1:] ** 2 * np.log(q[1:])] for q in charges]),
        )
        object.__setattr__(
            self,
            "_stage_species",
            np.concatenate(
                [np.full(q.size, k, dtype=np.int64) for k, q in enumerate(charges, start=1)]
            ),
        )

    def __call__(self, t_s: float, y: Array1D) -> Array2D:
        """Return the dense physical Jacobian ``d(dy/dt)/dy``."""
        y_arr = np.asarray(y, dtype=np.float64)
        plasma = runtime_plasma_state_from_state_vector(
            self.composition, self._prepared_state, y_arr
        )
        n_th = self.layout.n_thermal
        n_state = self.layout.n_state
        ie = self.composition.electron_index

        ne = float(plasma.electron_density_cm3)
        te_keV = float(plasma.electron_te_keV)
        raw_eps = y_arr[:n_th]
        # Runtime clipping makes the RHS constant below the energy floor; at
        # the floor the analytic value is the physical-side derivative.
        eps_active = raw_eps >= RUNTIME_ENERGY_FLOOR_ERG_CM3
        fractions = y_arr[n_th:n_state]
        raw_ne = float(np.dot(self._ne_weights, fractions))
        dne_dfrac = self._ne_weights if raw_ne > 1e-30 else np.zeros_like(self._ne_weights)
        dte_deps_e = (2.0 / 3.0) / (ne * ERG_PER_KEV) if eps_active[ie] else 0.0
        dte_dne = -te_keV / ne

        flat_rates = self.rate_provider.interpolate_many_flat_with_derivative(
            self.prepared_network.element_symbols, te_keV
        )

        def network_rows(rates) -> Array2D:
            direct, dion, dion_dte = charge_network_jacobian(
                self.prepared_network, fractions, ne, rates
            )
            rows = np.zeros((n_state - n_th, n_state), dtype=np.float64)
            rows[:, n_th:] = direct + np.outer(dion / ne + dion_dte * dte_dne, dne_dfrac)
            rows[:, ie] = dion_dte * dte_deps_e
            return rows

        charge = network_rows(flat_rates)
        ionization_rows = None
        if self.thermal_derivative == "analytic" and requires_ionization_only_rhs(
            self.prepared_cooling
        ):
            ionization_rows = network_rows(
                [
                    (ion, np.zeros_like(rec), dion, np.zeros_like(drec))
                    for ion, rec, dion, drec in flat_rates
                ]
            )

        jac = np.zeros((n_state, n_state), dtype=np.float64)
        jac[n_th:, :] = charge
        thermal = None
        if self.thermal_derivative == "analytic":
            thermal = self._analytic_thermal_block(
                plasma=plasma,
                eps_active=eps_active,
                dne_dfrac=dne_dfrac,
                dte_deps_e=dte_deps_e,
                dte_dne=dte_dne,
                charge_rows=charge,
                ionization_rows=ionization_rows,
            )
        jac[:n_th, :] = self._thermal_block(t_s=t_s, y=y_arr) if thermal is None else thermal
        return jac

    def _analytic_thermal_block(
        self,
        *,
        plasma,
        eps_active: npt.NDArray[np.bool_],
        dne_dfrac: Array1D,
        dte_deps_e: float,
        dte_dne: float,
        charge_rows: Array2D,
        ionization_rows: Array2D | None = None,
    ) -> Array2D | None:
        """Return exact thermal rows, or ``None`` when a fallback is required."""
        n_th = self.layout.n_thermal
        ie = self.composition.electron_index
        cooling = electron_cooling_jacobian_row(
            self.cooling_model,
            plasma=plasma,
            prepared=self.prepared_cooling,
            context=CoolingJacobianContext(
                n_state=self.layout.n_state,
                n_thermal=n_th,
                electron_index=int(ie),
                element_symbols=tuple(self.prepared_network.element_symbols),
                element_slices=tuple(self.prepared_network.element_slices),
                dne_dfrac=dne_dfrac,
                dte_deps_e=dte_deps_e,
                dte_dne=dte_dne,
                charge_rows=charge_rows,
                ionization_rows=ionization_rows,
            ),
        )
        if cooling is None:
            return None
        kt_erg = np.asarray(plasma.kt_erg, dtype=np.float64)
        partials = coulomb_exchange_partials(
            plasma=plasma,
            kt_erg=kt_erg,
            coulomb_exchange_model=self.coulomb_exchange_model,
            prescribed_ln_lambda=self.prescribed_ln_lambda,
            prepared=self.prepared_thermal,
        )
        if partials is None:
            return None
        densities = np.asarray(plasma.densities_cm3, dtype=np.float64)
        ne = densities[ie]
        block = np.zeros((n_th, self.layout.n_state), dtype=np.float64)
        dkt_deps = np.where(eps_active, (2.0 / 3.0) / densities, 0.0)
        block[:, :n_th] = partials.d_kt * dkt_deps[None, :]
        # n_e also sets kT_e = 2 eps_e / (3 n_e).
        dq_dne = partials.d_ne + partials.d_kt[:, ie] * (-kt_erg[ie] / ne)
        species = self._stage_species
        block[:, n_th:] = (
            np.outer(dq_dne, dne_dfrac)
            + partials.d_second_moment[:, species] * self._second_weights[None, :]
            + partials.d_log_moment[:, species] * self._log_weights[None, :]
            + partials.d_stage
        )
        block[ie, :] += cooling
        return block

    def _thermal_block(self, *, t_s: float, y: Array1D) -> Array2D:
        """Finite-difference thermal rows with respect to every state column."""
        n_th = self.layout.n_thermal
        block = np.zeros((n_th, self.layout.n_state), dtype=np.float64)
        for col in range(self.layout.n_state):
            if col < n_th:
                stencil = _energy_fd_stencil(
                    value=float(y[col]),
                    relstep=self.thermal_energy_fd_relstep,
                )
                if stencil is None:
                    continue
            else:
                stencil = _central_fd_stencil(
                    value=float(y[col]),
                    relstep=self.thermal_fd_relstep,
                    # Fractions have a natural unit scale even for nearly empty
                    # stages. Scaling by tiny populations makes the thermal
                    # difference indistinguishable from floating-point noise.
                    scale_floor=1.0,
                )

            numerator = np.zeros(n_th, dtype=np.float64)
            for offset, weight in zip(
                stencil.offsets,
                stencil.numerator_weights,
                strict=True,
            ):
                y_sample = np.asarray(y, dtype=np.float64).copy()
                y_sample[col] = float(y[col]) + offset
                deps_sample = _energy_rhs_from_state_vector(
                    t_s=t_s,
                    composition=self.composition,
                    layout=self.layout,
                    y=y_sample,
                    rate_provider=self.rate_provider,
                    cooling_model=self.cooling_model,
                    prepared_thermal=self.prepared_thermal,
                    prepared_cooling=self.prepared_cooling,
                    coulomb_exchange_model=self.coulomb_exchange_model,
                    prescribed_ln_lambda=self.prescribed_ln_lambda,
                    prepared_state=self._prepared_state,
                )
                if np.any(~np.isfinite(deps_sample)):
                    raise ValueError("thermal finite-difference RHS sample must be finite.")
                numerator += weight * deps_sample
            block[:, col] = numerator / stencil.denominator
        return block


__all__ = ["CoupledEvolutionJacobian", "ThermalDerivative"]
