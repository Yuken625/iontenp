"""Optically thin radiative (photon-loss) cooling of the electron energy.

This module holds everything specific to the cooling-rate table: the source
term, its preparation, and its Jacobian row. The generic evolution code uses
the model only through the optional capabilities of
:class:`~iontenp.evolution.cooling.ElectronCoolingModel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.cooling_rates import (
    CoolingRatePolicy,
    CoolingRateProvider,
    CoolingRateTable,
)
from iontenp.core.plasma import PlasmaComposition, PlasmaState
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.cooling import CoolingJacobianContext, PreparedCooling
from iontenp.evolution.state import RuntimePlasmaState

Array1D = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PreparedRadiativeCooling:
    """Static coefficients for radiative cooling-curve reconstruction."""

    provider: CoolingRateProvider
    ion_densities_cm3_by_element: Mapping[str, float]


@dataclass(frozen=True)
class RadiativeCoolingModel:
    """Optically thin radiative cooling term for the electron energy equation.

    The model reconstructs a positive volumetric cooling rate from an
    cooling-rate table and inserts it as an electron internal-energy sink.
    The cooling-rate table must represent the intended energy band.  For evolution
    source terms this should be a bolometric-equivalent table, not an X-ray
    band-limited diagnostic table.

    The default out-of-range rule uses table endpoint values.  This keeps
    the finite-temperature handling in the runtime provider rather than
    baking extrapolated rows into the atomic-data table itself.

    A bolometric table contains the radiative-recombination photons, whose
    energy includes the binding energy of the captured electron. The model
    therefore sets ``removes_recombination_photon_energy``: combined with
    ionization-potential cooling, that potential is returned to the electrons
    on recombination so it is not removed twice.

    ``te_fd_relstep`` is the relative central-difference step in ``T_e`` of
    the analytic Jacobian row; the table kernels are piecewise linear in
    ``T_e``.
    """

    cooling_rate_table: CoolingRateTable
    component: str = "total"
    temperature_policy: str = "endpoint"
    name: str = "radiative"
    te_fd_relstep: float = 1e-6
    removes_recombination_photon_energy: ClassVar[bool] = True
    energy_budget_terms: ClassVar[frozenset[str]] = frozenset({"photon_loss"})

    def __post_init__(self) -> None:
        """Validate the Jacobian temperature step."""
        step = float(self.te_fd_relstep)
        if not np.isfinite(step) or not 0.0 < step < 1.0:
            raise ValueError("te_fd_relstep must be finite and satisfy 0 < step < 1.")
        object.__setattr__(self, "te_fd_relstep", step)

    def prepare_for_evolution(
        self, composition: PlasmaComposition, **_: object
    ) -> PreparedRadiativeCooling:
        """Prepare for an evolution; the table holds every coefficient."""
        return self.prepare(composition)

    def prepare(self, composition: PlasmaComposition) -> PreparedRadiativeCooling:
        """Validate element coverage and prepare density-weighted lookup data."""
        missing = set(composition.element_symbols) - set(self.cooling_rate_table.element_symbols)
        if missing:
            raise ValueError(
                f"Radiative cooling-rate table is missing active elements: {sorted(missing)!r}."
            )
        provider = CoolingRateProvider(
            table=self.cooling_rate_table,
            component=self.component,
            policy=CoolingRatePolicy(
                temperature_policy=self.temperature_policy,  # type: ignore[arg-type]
            ),
        )
        return PreparedRadiativeCooling(
            provider=provider,
            ion_densities_cm3_by_element={
                symbol: float(composition.ion_densities_cm3[i])
                for i, symbol in enumerate(composition.element_symbols)
            },
        )

    @staticmethod
    def _runtime_cooling_rate_erg_cm3_s(
        *,
        provider: CoolingRateProvider,
        te_keV: float,
        electron_density_cm3: float,
        ion_densities_cm3: Mapping[str, float],
        ion_fractions: Mapping[str, npt.ArrayLike],
    ) -> float:
        """Evaluate the cooling source on raw ODE trial states.

        Implicit solvers evaluate the RHS at Newton/collocation trial states.
        Those states can contain small negative ion fractions even when the
        accepted solution stays physical.  Forcing trial fractions into range
        would change the vector field, so the evolution RHS uses the linear
        cooling extension for all finite fractions and leaves physical
        admissibility to result validation.  Non-finite cooling kernels still
        raise when a positive charge-state fraction contributes.
        """
        ne = float(electron_density_cm3)
        if not np.isfinite(ne) or ne < 0.0:
            raise ValueError("electron_density_cm3 must be finite and >= 0.")

        table_elements = set(provider.table.element_symbols)
        total = 0.0
        for element, n_element_raw in ion_densities_cm3.items():
            n_element = float(n_element_raw)
            if not np.isfinite(n_element) or n_element < 0.0:
                raise ValueError(f"ion_densities_cm3[{element!r}] must be finite and >= 0.")
            if n_element == 0.0:
                continue
            if element not in table_elements:
                raise KeyError(f"Cooling-rate table does not contain element {element!r}.")
            if element not in ion_fractions:
                raise KeyError(f"Missing ion fractions for element {element!r}.")

            kernel = provider.cooling_kernel(str(element), float(te_keV))
            fractions = np.asarray(ion_fractions[element], dtype=np.float64)
            if fractions.shape != kernel.shape:
                raise ValueError(
                    f"ion_fractions[{element!r}] must have shape {kernel.shape}, "
                    f"got {fractions.shape}."
                )
            if np.any(~np.isfinite(fractions)):
                raise ValueError(f"ion_fractions[{element!r}] must be finite.")

            contributing_missing = (fractions > 0.0) & ~np.isfinite(kernel)
            if np.any(contributing_missing):
                charge_states = np.flatnonzero(contributing_missing).astype(int).tolist()
                raise ValueError(
                    f"Cooling kernel for element {element!r}, component {provider.component!r}, "
                    f"te_keV={float(te_keV)} contains non-finite values for contributing "
                    f"charge states {charge_states}."
                )
            weighted_kernel = float(np.dot(fractions, np.where(np.isfinite(kernel), kernel, 0.0)))
            if not np.isfinite(weighted_kernel):
                raise ValueError(
                    f"Reconstructed cooling kernel for element {element!r} is invalid: "
                    f"{weighted_kernel}."
                )
            total += ne * n_element * weighted_kernel
        return float(total)

    def energy_source_rhs(
        self,
        t_s: float,
        plasma: PlasmaState | RuntimePlasmaState,
        rate_provider: ChargeStateRateProvider,
        *,
        prepared: PreparedCooling | None = None,
        interpolated_rates: Mapping[str, tuple[Array1D, Array1D]] | None = None,
    ) -> Array1D:
        """Return the optically thin radiative sink on the electron component."""
        del t_s, rate_provider, interpolated_rates
        if not isinstance(prepared, PreparedRadiativeCooling):
            raise RuntimeError("RadiativeCoolingModel received invalid prepared data.")
        out = np.zeros_like(plasma.eps_erg_cm3)
        ie = int(plasma.electron_index)
        rate = self._runtime_cooling_rate_erg_cm3_s(
            provider=prepared.provider,
            te_keV=float(plasma.electron_te_keV),
            electron_density_cm3=float(plasma.electron_density_cm3),
            ion_densities_cm3=prepared.ion_densities_cm3_by_element,
            ion_fractions=plasma.ion_fractions,
        )
        out[ie] = -float(rate)
        return out

    def electron_source_jacobian_row(
        self,
        *,
        plasma: PlasmaState | RuntimePlasmaState,
        prepared: PreparedCooling | None,
        context: CoolingJacobianContext,
    ) -> Array1D:
        """Return ``d(-n_e S(T_e))/dy`` with ``S = sum_X n_X f_X . Lambda_X(T_e)``.

        The fraction and density columns are exact; ``dS/dT_e`` is a central
        difference of the interpolated kernels with step ``te_fd_relstep * T_e``.
        """
        if not isinstance(prepared, PreparedRadiativeCooling):
            raise RuntimeError("RadiativeCoolingModel received invalid prepared data.")
        n_state = context.n_state
        n_th = context.n_thermal
        te_keV = float(plasma.electron_te_keV)
        ne = float(plasma.electron_density_cm3)
        fractions = np.zeros(n_state - n_th, dtype=np.float64)
        kernels = np.zeros(n_state - n_th, dtype=np.float64)
        for symbol, element_slice in zip(
            context.element_symbols,
            context.element_slices,
            strict=True,
        ):
            n_x = float(prepared.ion_densities_cm3_by_element.get(symbol, 0.0))
            kernel = prepared.provider.cooling_kernel(symbol, te_keV)
            kernels[element_slice] = n_x * np.where(np.isfinite(kernel), kernel, 0.0)
            fractions[element_slice] = plasma.ion_fractions[symbol]
        weighted = float(np.dot(fractions, kernels))
        step = self.te_fd_relstep * te_keV

        def weighted_at(te_sample: float) -> float:
            total = 0.0
            for symbol, element_slice in zip(
                context.element_symbols,
                context.element_slices,
                strict=True,
            ):
                n_x = float(prepared.ion_densities_cm3_by_element.get(symbol, 0.0))
                kernel = prepared.provider.cooling_kernel(symbol, te_sample)
                total += n_x * float(
                    np.dot(fractions[element_slice], np.where(np.isfinite(kernel), kernel, 0.0))
                )
            return total

        d_weighted_dte = (weighted_at(te_keV + step) - weighted_at(te_keV - step)) / (2 * step)
        # Source is -n_e * S(T_e) with S = sum_X n_X f_X . Lambda_X(T_e).
        row = np.zeros(n_state, dtype=np.float64)
        row[n_th:] = (
            -ne * kernels - (weighted + ne * d_weighted_dte * context.dte_dne) * context.dne_dfrac
        )
        row[context.electron_index] = -ne * d_weighted_dte * context.dte_deps_e
        return row


__all__ = ["PreparedRadiativeCooling", "RadiativeCoolingModel"]
