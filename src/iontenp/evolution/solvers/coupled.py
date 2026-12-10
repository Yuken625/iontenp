"""Coupled temperature-ionization evolution solver.

This module intentionally keeps all steps of the solve in one place:

- time-grid validation
- event construction and terminal-event repair
- runtime kernel/Jacobian setup
- solve_ivp execution
- EvolutionResult finalization

The physics kernels themselves remain separated in ``rhs.py``, ``jacobian.py``,
``thermal.py``, ``cooling.py``, ``ionization.py``, and ``source_terms.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.ionization_potential import IonizationPotentialTable
from iontenp.core.constants import ERG_PER_KEV
from iontenp.core.result import EvolutionResult
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.config import SolverOptions
from iontenp.evolution.cooling import (
    ElectronCoolingModel,
    electron_cooling_source_terms,
    prepare_electron_cooling_model,
)
from iontenp.evolution.electron_energy_losses import BUILTIN_COOLING_TERM_NAMES
from iontenp.evolution.jacobian import CoupledEvolutionJacobian
from iontenp.evolution.postprocess import (
    build_evolution_result,
    density_history_from_ion_fractions,
)
from iontenp.evolution.problem import EvolutionProblem
from iontenp.evolution.rhs import EvolutionRHSKernel
from iontenp.evolution.solvers.scipy_ivp import solve_ivp_checked
from iontenp.evolution.state import runtime_plasma_state_from_ion_fractions
from iontenp.evolution.state_vector import (
    StateVectorLayout,
    build_state_vector_layout,
    pack_state_vector,
    state_layout_info,
    unpack_state_vector,
)
from iontenp.evolution.thermal import prepare_thermal_exchange

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]

DEFAULT_T_EVAL_COUNT = 1000
DEFAULT_T_EVAL_FIRST_POSITIVE_OFFSET_S = 1.0


# ----------------------------------------------------------------------
# Time grid / event / sparsity helpers
# ----------------------------------------------------------------------


def resolve_time_grid(
    t_span_s: tuple[float, float],
    t_eval_s: npt.ArrayLike | None,
) -> Array1D:
    """Validate or build the solver time grid."""
    t_span = np.asarray(t_span_s, dtype=np.float64)
    if t_span.shape != (2,):
        raise ValueError("t_span_s must contain exactly two values.")
    if np.any(~np.isfinite(t_span)):
        raise ValueError("t_span_s must contain finite values.")
    t0, t1 = (float(t_span[0]), float(t_span[1]))
    span_s = t1 - t0
    if t0 < 0.0 or not np.isfinite(span_s) or span_s <= 0.0:
        raise ValueError("t_span_s must satisfy finite 0 <= t0 < t1.")

    if t_eval_s is None:
        n_positive = DEFAULT_T_EVAL_COUNT - 1
        first_delta_s = min(DEFAULT_T_EVAL_FIRST_POSITIVE_OFFSET_S, span_s / n_positive)
        delta_grid_s = np.concatenate(
            (
                np.asarray([0.0], dtype=np.float64),
                np.geomspace(first_delta_s, span_s, n_positive, dtype=np.float64),
            )
        )
        t_eval = t0 + delta_grid_s
        t_eval[0] = t0
        t_eval[-1] = t1
        return t_eval

    t_eval = np.asarray(t_eval_s, dtype=np.float64)
    if t_eval.ndim != 1 or t_eval.size == 0:
        raise ValueError("t_eval_s must be a non-empty one-dimensional array.")
    if np.any(~np.isfinite(t_eval)):
        raise ValueError("t_eval_s must contain finite values.")
    if np.any(np.diff(t_eval) <= 0.0):
        raise ValueError("t_eval_s must be strictly increasing.")
    if t_eval[0] < t0 or t_eval[-1] > t1:
        raise ValueError("t_eval_s must lie within t_span_s.")
    return t_eval


def resolve_tau_eval(tau_eval_cm3_s: npt.ArrayLike | None) -> Array1D | None:
    """Validate requested ionization ages for exact dense-output sampling."""
    if tau_eval_cm3_s is None:
        return None
    tau_eval = np.asarray(tau_eval_cm3_s, dtype=np.float64)
    if tau_eval.ndim != 1 or tau_eval.size == 0:
        raise ValueError("tau_eval_cm3_s must be a non-empty one-dimensional array.")
    if np.any(~np.isfinite(tau_eval)) or np.any(tau_eval < 0.0):
        raise ValueError("tau_eval_cm3_s must contain finite non-negative values.")
    if np.any(np.diff(tau_eval) <= 0.0):
        raise ValueError("tau_eval_cm3_s must be strictly increasing.")
    return tau_eval


def _tau_eval_samples(
    *,
    solution,
    tau_eval_cm3_s: Array1D,
    tau_scale_cm3_s: float,
) -> tuple[Array1D, Array2D]:
    """Return times and dense-output states where the tau component hits each target.

    ``tau`` is the last augmented state component and increases strictly while
    ``n_e > 0``.  Each target is bracketed between solver breakpoints and the
    time is found by Brent's method on the dense-output ``tau`` component, so
    the state carries the solver's own continuous-extension accuracy instead of
    a linear interpolation between stored result samples.
    """
    from scipy.optimize import brentq

    dense = solution.sol
    if dense is None:
        raise RuntimeError("tau_eval_cm3_s sampling requires solve_ivp dense output.")
    ts = np.asarray(dense.ts, dtype=np.float64)
    tau_nodes = np.asarray(dense(ts), dtype=np.float64)[-1] * tau_scale_cm3_s
    if np.any(np.diff(tau_nodes) <= 0.0):
        raise RuntimeError("tau is not strictly increasing between solver breakpoints.")
    reached = float(tau_nodes[-1])
    if float(tau_eval_cm3_s[-1]) > reached:
        raise ValueError(
            "evolution does not reach the requested tau: "
            f"tau_max={reached:.6e} < tau_eval_cm3_s[-1]={float(tau_eval_cm3_s[-1]):.6e}."
        )

    times = np.empty(tau_eval_cm3_s.size, dtype=np.float64)
    for i, target in enumerate(tau_eval_cm3_s):
        target_f = float(target)
        upper = int(np.searchsorted(tau_nodes, target_f, side="left"))
        if upper == 0 or tau_nodes[upper] == target_f:
            times[i] = ts[upper]
            continue
        lower = upper - 1
        times[i] = brentq(
            lambda t_s: float(dense(t_s)[-1]) * tau_scale_cm3_s - target_f,
            float(ts[lower]),
            float(ts[upper]),
            xtol=1.0e-14 * max(1.0, abs(float(ts[upper]))),
            rtol=4.0 * np.finfo(np.float64).eps,
        )
    return times, np.asarray(dense(times), dtype=np.float64).reshape(-1, times.size)


def _merge_samples(
    *,
    t_hist: Array1D,
    y_hist: Array2D,
    t_new: Array1D,
    y_new: Array2D,
) -> tuple[Array1D, Array2D]:
    """Insert extra samples into a strictly increasing history.

    A new time within ``1e-12`` relative of an existing sample replaces that
    sample so the stored ``tau`` matches the requested value exactly.
    """
    t_arr = np.asarray(t_hist, dtype=np.float64).copy()
    y_arr = np.asarray(y_hist, dtype=np.float64).copy()
    extra_t: list[float] = []
    extra_y: list[Array1D] = []
    for t_value, y_value in zip(np.asarray(t_new), np.asarray(y_new).T, strict=True):
        atol = 1.0e-12 * max(1.0, abs(float(t_value)))
        close = np.flatnonzero(np.isclose(t_arr, float(t_value), rtol=0.0, atol=atol))
        if close.size:
            y_arr[:, int(close[0])] = y_value
        else:
            extra_t.append(float(t_value))
            extra_y.append(np.asarray(y_value, dtype=np.float64))
    if not extra_t:
        return t_arr, y_arr
    t_all = np.concatenate((t_arr, np.asarray(extra_t, dtype=np.float64)))
    y_all = np.column_stack((y_arr, *extra_y))
    order = np.argsort(t_all, kind="stable")
    return t_all[order], y_all[:, order]


def _tau_electron_density_weights(
    *,
    composition,
    layout: StateVectorLayout,
) -> Array1D:
    """Return physical-state weights whose dot product is electron density."""
    weights = np.zeros(layout.n_state, dtype=np.float64)
    for element, ion_density_cm3 in zip(
        composition.elements, composition.ion_densities_cm3, strict=True
    ):
        fraction_slice = layout.ion_fraction_slices[element.symbol]
        charge = np.arange(element.atomic_number + 1, dtype=np.float64)
        if fraction_slice.stop - fraction_slice.start != charge.size:
            raise ValueError(f"State layout is inconsistent for element {element.symbol!r}.")
        weights[fraction_slice] = float(ion_density_cm3) * charge
    weights.setflags(write=False)
    return weights


def _tau_scale_cm3_s(*, composition, t_span_s: tuple[float, float]) -> float:
    """Return a finite normalization scale for the passive tau state."""
    t0, t1 = (float(t_span_s[0]), float(t_span_s[1]))
    scale = float(np.sum(composition.ion_densities_cm3, dtype=np.float64)) * (t1 - t0)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("tau_scale_cm3_s must be positive and finite.")
    return scale


@dataclass(frozen=True)
class _AugmentedTauRHS:
    """Add a normalized passive tau coordinate to a physical RHS kernel."""

    physical_rhs: object
    electron_density_weights_cm3: Array1D
    tau_scale_cm3_s: float
    n_physical_state: int

    def __call__(self, t_s: float, y_augmented: Array1D) -> Array1D:
        """Evaluate physical derivatives and passive ``d tau / dt = n_e``."""
        y = np.asarray(y_augmented, dtype=np.float64)
        expected_shape = (self.n_physical_state + 1,)
        if y.shape != expected_shape:
            raise ValueError(f"augmented state vector must have shape {expected_shape}.")
        physical_y = y[: self.n_physical_state]
        derivative = np.empty_like(y)
        derivative[: self.n_physical_state] = self.physical_rhs(t_s, physical_y)
        electron_density_cm3 = float(np.dot(self.electron_density_weights_cm3, physical_y))
        derivative[-1] = electron_density_cm3 / self.tau_scale_cm3_s
        return derivative


@dataclass(frozen=True)
class _AugmentedTauJacobian:
    """Augment a physical Jacobian with the normalized tau derivative."""

    physical_jacobian: object
    electron_density_weights_cm3: Array1D
    tau_scale_cm3_s: float
    n_physical_state: int

    def __call__(self, t_s: float, y_augmented: Array1D) -> Array2D:
        """Return the physical Jacobian augmented by the scaled tau row."""
        y = np.asarray(y_augmented, dtype=np.float64)
        physical_y = y[: self.n_physical_state]
        physical_jac = np.asarray(self.physical_jacobian(t_s, physical_y), dtype=np.float64)
        expected_shape = (self.n_physical_state, self.n_physical_state)
        if physical_jac.shape != expected_shape:
            raise ValueError(f"physical Jacobian must have shape {expected_shape}.")
        jac = np.zeros(
            (self.n_physical_state + 1, self.n_physical_state + 1),
            dtype=np.float64,
        )
        jac[: self.n_physical_state, : self.n_physical_state] = physical_jac
        jac[-1, : self.n_physical_state] = self.electron_density_weights_cm3 / self.tau_scale_cm3_s
        return jac


def _wrap_event_for_augmented_state(event, *, n_physical_state: int):
    """Pass only the physical prefix to an existing solver event."""

    def augmented_event(t_s: float, y_augmented: Array1D) -> float:
        """Evaluate the wrapped event on the unaugmented physical state."""
        return float(event(t_s, np.asarray(y_augmented, dtype=np.float64)[:n_physical_state]))

    for attribute in ("terminal", "direction"):
        if hasattr(event, attribute):
            setattr(augmented_event, attribute, getattr(event, attribute))
    return augmented_event


def _coupled_jac_sparsity(
    layout: StateVectorLayout,
    electron_index: int,
    electron_density_weights_cm3: Array1D,
) -> object | None:
    """Build conservative sparsity pattern for the coupled ODE system."""
    try:
        from scipy.sparse import csr_matrix
    except Exception:
        return None

    n_physical = layout.n_state
    n = n_physical + 1
    n_th = layout.n_thermal
    ion_cols: list[int] = []
    for fraction_slice in layout.ion_fraction_slices.values():
        ion_cols.extend(range(fraction_slice.start, fraction_slice.stop))

    rows: list[int] = []
    cols: list[int] = []
    for row in range(n_th):
        rows.extend([row] * n_physical)
        cols.extend(range(n_physical))

    dep_cols = [int(electron_index)] + ion_cols
    for fraction_slice in layout.ion_fraction_slices.values():
        for row in range(fraction_slice.start, fraction_slice.stop):
            rows.extend([row] * len(dep_cols))
            cols.extend(dep_cols)

    tau_cols = np.flatnonzero(np.asarray(electron_density_weights_cm3) != 0.0)
    rows.extend([n_physical] * int(tau_cols.size))
    cols.extend(int(col) for col in tau_cols)

    data = np.ones(len(rows), dtype=bool)
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def _electron_temperature_floor_event(
    *,
    composition,
    layout: StateVectorLayout,
    electron_temperature_floor_keV: float,
    thermal_equilibrium_rtol: float | None = None,
):
    """Build a terminal event that stops when electron temperature hits a floor."""
    floor_erg = float(electron_temperature_floor_keV) * ERG_PER_KEV
    equilibrium_rtol = None if thermal_equilibrium_rtol is None else float(thermal_equilibrium_rtol)

    def event(_t_s: float, y: Array1D) -> float:
        """Return the signed temperature-floor event margin."""
        eps_erg_cm3, ion_fractions = unpack_state_vector(y, layout)
        plasma = runtime_plasma_state_from_ion_fractions(composition, eps_erg_cm3, ion_fractions)
        electron_kt_erg = float(plasma.kt_erg[composition.electron_index])
        electron_temperature_margin = (electron_kt_erg / floor_erg) - 1.0
        if equilibrium_rtol is None:
            return float(electron_temperature_margin)

        if composition.ion_indices.size == 0:
            return float(electron_temperature_margin)

        electron_scale = max(abs(electron_kt_erg), 1.0e-30 * ERG_PER_KEV)
        max_relative_nonequilibrium = float(
            np.max(
                np.abs(plasma.kt_erg[composition.ion_indices] - electron_kt_erg) / electron_scale
            )
        )
        equilibrium_margin = max_relative_nonequilibrium - equilibrium_rtol
        return float(max(electron_temperature_margin, equilibrium_margin))

    event.terminal = True
    event.direction = -1.0
    return event


def _terminal_event_sample(solution) -> tuple[float, Array1D] | None:
    """Return the last terminal event sample if solve_ivp recorded one."""
    t_events = getattr(solution, "t_events", None)
    y_events = getattr(solution, "y_events", None)
    if not t_events or not y_events:
        return None
    event_times = np.asarray(t_events[0], dtype=np.float64)
    event_states = np.asarray(y_events[0], dtype=np.float64)
    if event_times.size == 0 or event_states.shape[0] == 0:
        return None
    return float(event_times[-1]), np.asarray(event_states[-1], dtype=np.float64)


def _append_terminal_event_sample(
    *,
    t_hist: Array1D,
    y_hist: Array2D,
    event_time_s: float,
    event_state: Array1D,
) -> tuple[Array1D, Array2D]:
    """Append or replace the final sample with the exact terminal event state."""
    t_arr = np.asarray(t_hist, dtype=np.float64).copy()
    y_arr = np.asarray(y_hist, dtype=np.float64).copy()
    atol = 1.0e-12 * max(1.0, abs(float(event_time_s)))
    if t_arr.size == 0:
        return (
            np.asarray([event_time_s], dtype=np.float64),
            np.asarray(event_state, dtype=np.float64)[:, np.newaxis],
        )
    if np.isclose(float(t_arr[-1]), float(event_time_s), rtol=0.0, atol=atol):
        t_arr[-1] = float(event_time_s)
        y_arr[:, -1] = np.asarray(event_state, dtype=np.float64)
        return t_arr, y_arr
    if event_time_s > float(t_arr[-1]):
        return (
            np.concatenate((t_arr, np.asarray([event_time_s], dtype=np.float64))),
            np.column_stack((y_arr, np.asarray(event_state, dtype=np.float64))),
        )
    return t_arr, y_arr


# ----------------------------------------------------------------------
# Setup / finalize helpers
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class _CoupledSolveSetup:
    """Prepared runtime objects for one coupled solve."""

    problem: EvolutionProblem
    layout: StateVectorLayout
    y0: Array1D
    physical_rhs: EvolutionRHSKernel
    rhs: _AugmentedTauRHS
    jac: _AugmentedTauJacobian | None
    jac_sparsity: object | None
    events: object | None
    t_span_s: tuple[float, float]
    tau_scale_cm3_s: float
    prepared_cooling: object | None
    rate_provider: ChargeStateRateProvider
    tau_eval_cm3_s: Array1D | None = None


def _build_coupled_solve_setup(
    *,
    problem: EvolutionProblem,
    solver: SolverOptions,
    rate_provider: ChargeStateRateProvider,
    ionization_potential_table: IonizationPotentialTable | None,
    cooling_model: ElectronCoolingModel,
    t_span_s: tuple[float, float],
) -> _CoupledSolveSetup:
    """Build runtime kernel, Jacobian, and event objects for one solve."""
    physics = problem.physics
    composition = problem.composition
    cooling = cooling_model
    prepared_cooling = prepare_electron_cooling_model(
        cooling,
        composition,
        ionization_potential_table=ionization_potential_table,
    )

    layout = build_state_vector_layout(composition, include_ion_fractions=True)
    prepared_thermal = prepare_thermal_exchange(composition)
    physical_y0 = pack_state_vector(
        problem.initial.eps_erg_cm3,
        problem.initial.ion_fractions,
        layout,
    )
    physical_rhs = EvolutionRHSKernel(
        composition=composition,
        layout=layout,
        rate_provider=rate_provider,
        cooling_model=cooling,
        ionization_potential_table=ionization_potential_table,
        prepared_thermal=prepared_thermal,
        prepared_cooling=prepared_cooling,
        coulomb_exchange_model=physics.coulomb_kernel[0],
        prescribed_ln_lambda=physics.coulomb_kernel[1],
    )
    electron_density_weights_cm3 = _tau_electron_density_weights(
        composition=composition, layout=layout
    )
    tau_scale_cm3_s = _tau_scale_cm3_s(composition=composition, t_span_s=t_span_s)
    rhs = _AugmentedTauRHS(
        physical_rhs=physical_rhs,
        electron_density_weights_cm3=electron_density_weights_cm3,
        tau_scale_cm3_s=tau_scale_cm3_s,
        n_physical_state=layout.n_state,
    )
    y0 = np.concatenate((physical_y0, np.asarray([0.0], dtype=np.float64)))

    events = None
    if solver.stop_below_electron_temperature_keV is not None:
        physical_event = _electron_temperature_floor_event(
            composition=composition,
            layout=layout,
            electron_temperature_floor_keV=solver.stop_below_electron_temperature_keV,
            thermal_equilibrium_rtol=solver.stop_require_thermal_equilibrium_rtol,
        )
        events = _wrap_event_for_augmented_state(
            physical_event,
            n_physical_state=layout.n_state,
        )

    jac = None
    jac_sparsity = _coupled_jac_sparsity(
        layout,
        composition.electron_index,
        electron_density_weights_cm3,
    )
    if solver.jacobian_mode == "analytic":
        jac = _AugmentedTauJacobian(
            physical_jacobian=CoupledEvolutionJacobian(
                composition=composition,
                layout=layout,
                rate_provider=rate_provider,
                cooling_model=cooling,
                ionization_potential_table=ionization_potential_table,
                prepared_thermal=prepared_thermal,
                prepared_cooling=prepared_cooling,
                prepared_network=physical_rhs.prepared_network,
                coulomb_exchange_model=physics.coulomb_kernel[0],
                prescribed_ln_lambda=physics.coulomb_kernel[1],
            ),
            electron_density_weights_cm3=electron_density_weights_cm3,
            tau_scale_cm3_s=tau_scale_cm3_s,
            n_physical_state=layout.n_state,
        )
        # The exact Jacobian is dense; a sparsity pattern only applies to SciPy's
        # finite-difference Jacobian.
        jac_sparsity = None
    return _CoupledSolveSetup(
        problem=problem,
        layout=layout,
        y0=y0,
        physical_rhs=physical_rhs,
        rhs=rhs,
        jac=jac,
        jac_sparsity=jac_sparsity,
        events=events,
        t_span_s=(float(t_span_s[0]), float(t_span_s[1])),
        tau_scale_cm3_s=tau_scale_cm3_s,
        prepared_cooling=prepared_cooling,
        rate_provider=rate_provider,
    )


def _cumulative_integral(t_s: Array1D, values: Array1D) -> Array1D:
    out = np.zeros_like(values)
    if values.size <= 1:
        return out
    dt = np.diff(t_s)
    out[1:] = np.cumsum(0.5 * (values[:-1] + values[1:]) * dt)
    return out


def _cooling_diagnostic_rates(
    *,
    setup: _CoupledSolveSetup,
    t_hist: Array1D,
    eps_hist: Array2D,
    ion_hist: Mapping[str, Array2D],
) -> dict[str, Array1D]:
    composition = setup.problem.composition
    ie = int(composition.electron_index)
    # Every built-in term has a rate, zero when the run does not apply it.
    diagnostic_rates = {
        f"{name}_cooling_erg_cm3_s": np.zeros(t_hist.shape, dtype=np.float64)
        for name in BUILTIN_COOLING_TERM_NAMES
    }
    for i, t_s in enumerate(t_hist):
        ion_fractions = {element: ion_hist[element][i] for element in composition.element_symbols}
        plasma = runtime_plasma_state_from_ion_fractions(
            composition,
            eps_hist[i],
            ion_fractions,
        )
        rates_by_element = {
            element: setup.rate_provider.interpolate(element, float(plasma.electron_te_keV))
            for element in composition.element_symbols
        }
        terms = electron_cooling_source_terms(
            model=setup.physical_rhs.cooling_model,
            t_s=float(t_s),
            plasma=plasma,
            rate_provider=setup.rate_provider,
            prepared=setup.prepared_cooling,
            interpolated_rates=rates_by_element,
        )
        for name, source in terms.items():
            key = f"{name}_cooling_erg_cm3_s"
            if key not in diagnostic_rates:
                diagnostic_rates[key] = np.zeros(t_hist.shape, dtype=np.float64)
            # Signed loss: recombination potential release is a negative loss.
            diagnostic_rates[key][i] = -float(np.asarray(source, dtype=np.float64)[ie])

    total = np.zeros(t_hist.shape, dtype=np.float64)
    for key, values in diagnostic_rates.items():
        if key.endswith("_cooling_erg_cm3_s"):
            total += values
    diagnostic_rates["total_electron_cooling_erg_cm3_s"] = total
    diagnostic_rates["ionization_potential_release_erg_cm3_s"] = -diagnostic_rates[
        "ionization_potential_cooling_erg_cm3_s"
    ]
    return diagnostic_rates


def _cooling_diagnostics(
    *,
    setup: _CoupledSolveSetup,
    t_hist: Array1D,
    eps_hist: Array2D,
    ion_hist: Mapping[str, Array2D],
    integration_t_hist: Array1D,
    integration_eps_hist: Array2D,
    integration_ion_hist: Mapping[str, Array2D],
) -> dict[str, Array1D]:
    """Evaluate public cooling rates and integrate on solver breakpoints.

    The cumulative energy uses the solver's dense-output breakpoint history,
    not the user-requested output grid. Integrated values are then sampled at
    public result times, avoiding a diagnostic that changes with ``t_eval_s``.
    """
    diagnostic_rates = _cooling_diagnostic_rates(
        setup=setup,
        t_hist=t_hist,
        eps_hist=eps_hist,
        ion_hist=ion_hist,
    )
    integration_rates = _cooling_diagnostic_rates(
        setup=setup,
        t_hist=integration_t_hist,
        eps_hist=integration_eps_hist,
        ion_hist=integration_ion_hist,
    )
    if diagnostic_rates.keys() != integration_rates.keys():
        raise RuntimeError("Cooling diagnostic components changed across the solver history.")
    if t_hist.size == 0 or t_hist[0] < integration_t_hist[0] or t_hist[-1] > integration_t_hist[-1]:
        raise RuntimeError("Public evolution times fall outside the solver history.")
    diagnostics = dict(diagnostic_rates)
    for key, values in integration_rates.items():
        if key.endswith("_erg_cm3_s"):
            integrated_key = key.removesuffix("_erg_cm3_s") + "_integrated_erg_cm3"
            cumulative = _cumulative_integral(integration_t_hist, values)
            diagnostics[integrated_key] = np.interp(t_hist, integration_t_hist, cumulative)
    ionpot = setup.physical_rhs.ionization_potential_table
    if ionpot is not None and set(setup.problem.composition.element_symbols).issubset(
        ionpot.ionization_potential_erg_by_element
    ):
        diagnostics["ionization_potential_energy_erg_cm3"] = sum(
            density
            * (
                ion_hist[symbol]
                @ np.r_[0.0, np.cumsum(ionpot.get_ionization_potential_erg(symbol))]
            )
            for symbol, density in zip(
                setup.problem.composition.element_symbols,
                setup.problem.composition.ion_densities_cm3,
                strict=True,
            )
        )
    return diagnostics


def _solver_internal_history(solution) -> tuple[Array1D, Array2D]:
    dense_solution = solution.sol
    if dense_solution is None:
        raise RuntimeError("Cooling diagnostics require solve_ivp dense output.")
    t_hist = np.asarray(dense_solution.ts, dtype=np.float64)
    if t_hist.ndim != 1 or t_hist.size == 0 or np.any(np.diff(t_hist) <= 0.0):
        raise RuntimeError("solve_ivp returned invalid dense-output breakpoints.")
    y_hist = np.asarray(dense_solution(t_hist), dtype=np.float64)
    if y_hist.ndim != 2 or y_hist.shape[1] != t_hist.size:
        raise RuntimeError("solve_ivp returned an invalid dense-output state history.")
    return t_hist, y_hist


def _physical_history(
    *,
    setup: _CoupledSolveSetup,
    y_hist: Array2D,
) -> tuple[Array2D, dict[str, Array2D]]:
    layout = setup.layout
    physical_y_hist = y_hist[: layout.n_state, :]
    eps_hist = physical_y_hist[: layout.n_thermal, :].T.astype(np.float64)
    ion_hist = {
        element: physical_y_hist[fraction_slice, :].T.astype(np.float64)
        for element, fraction_slice in layout.ion_fraction_slices.items()
    }
    return eps_hist, ion_hist


def _finalize_coupled_solution(
    *,
    setup: _CoupledSolveSetup,
    solver: SolverOptions,
    solution,
) -> EvolutionResult:
    """Convert a raw solve_ivp solution into an EvolutionResult."""
    composition = setup.problem.composition
    layout = setup.layout

    t_hist = np.asarray(solution.t, dtype=np.float64)
    y_hist = np.asarray(solution.y, dtype=np.float64)
    termination_time_s = None
    if solution.status == 1 and solver.stop_below_electron_temperature_keV is not None:
        event_sample = _terminal_event_sample(solution)
        if event_sample is not None:
            termination_time_s, event_state = event_sample
            t_hist, y_hist = _append_terminal_event_sample(
                t_hist=t_hist,
                y_hist=y_hist,
                event_time_s=termination_time_s,
                event_state=event_state,
            )
        elif t_hist.size > 0:
            termination_time_s = float(t_hist[-1])
    if setup.tau_eval_cm3_s is not None:
        tau_eval_t_s, tau_eval_y = _tau_eval_samples(
            solution=solution,
            tau_eval_cm3_s=setup.tau_eval_cm3_s,
            tau_scale_cm3_s=setup.tau_scale_cm3_s,
        )
        t_hist, y_hist = _merge_samples(
            t_hist=t_hist,
            y_hist=y_hist,
            t_new=tau_eval_t_s,
            y_new=tau_eval_y,
        )

    physical_y_hist = y_hist[: layout.n_state, :]
    normalized_tau_hist = y_hist[layout.n_state, :]
    eps_hist, ion_hist = _physical_history(setup=setup, y_hist=y_hist)
    integration_t_hist, integration_y_hist = _solver_internal_history(solution)
    integration_eps_hist, integration_ion_hist = _physical_history(
        setup=setup,
        y_hist=integration_y_hist,
    )
    density_hist, _ = density_history_from_ion_fractions(
        base_basis=composition,
        ion_hist=ion_hist,
    )
    tau_cm3_s = normalized_tau_hist * setup.tau_scale_cm3_s
    diagnostics = _cooling_diagnostics(
        setup=setup,
        t_hist=t_hist,
        eps_hist=eps_hist,
        ion_hist=ion_hist,
        integration_t_hist=integration_t_hist,
        integration_eps_hist=integration_eps_hist,
        integration_ion_hist=integration_ion_hist,
    )

    meta = dict(setup.problem.metadata)
    meta.update(
        {
            "ionization_potential_cooling_sign": "signed_loss_negative_for_release",
            "state_variable": "internal_energy_density_and_ion_fractions",
            "tau_origin_time_s": setup.t_span_s[0],
            "tau_scale_cm3_s": setup.tau_scale_cm3_s,
            "cooling_diagnostic_integration_point_count": int(integration_t_hist.size),
            "t_span_s": setup.t_span_s,
            "tau_eval_cm3_s": (
                None if setup.tau_eval_cm3_s is None else setup.tau_eval_cm3_s.tolist()
            ),
        }
    )
    if solution.status == 1 and solver.stop_below_electron_temperature_keV is not None:
        termination_reason = "electron_temperature_floor"
        if solver.stop_require_thermal_equilibrium_rtol is not None:
            termination_reason = "electron_temperature_floor_and_thermal_equilibrium"
        meta.update(
            {
                "terminated_early": True,
                "termination_reason": termination_reason,
                "termination_time_s": termination_time_s,
                "stop_below_electron_temperature_keV": solver.stop_below_electron_temperature_keV,
                "stop_require_thermal_equilibrium_rtol": (
                    solver.stop_require_thermal_equilibrium_rtol
                ),
            }
        )

    return build_evolution_result(
        t_s=t_hist,
        tau_cm3_s=tau_cm3_s,
        composition=composition,
        eps_hist=eps_hist,
        density_hist=density_hist,
        species_names=composition.species_symbols,
        ion_fractions=ion_hist,
        diagnostics=diagnostics,
        state_vector=physical_y_hist.T.astype(np.float64),
        state_layout=state_layout_info(layout),
        meta=meta,
    )


# ----------------------------------------------------------------------
# Public coupled solver
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledEvolutionSolver:
    """Solve thermal and ionization state in one coupled ODE system."""

    rate_provider: ChargeStateRateProvider
    cooling_model: ElectronCoolingModel
    ionization_potential_table: IonizationPotentialTable | None = None

    def solve(
        self,
        problem: EvolutionProblem,
        t_span_s: tuple[float, float],
        *,
        solver: SolverOptions,
        t_eval_s: npt.ArrayLike | None = None,
        tau_eval_cm3_s: npt.ArrayLike | None = None,
    ) -> EvolutionResult:
        """Run the coupled evolution solve.

        ``tau_eval_cm3_s`` adds samples at exactly those ionization ages,
        located on the solver dense output, to the ``t_eval_s`` history.
        """
        t_eval = resolve_time_grid(t_span_s=t_span_s, t_eval_s=t_eval_s)
        tau_eval = resolve_tau_eval(tau_eval_cm3_s)
        setup = _build_coupled_solve_setup(
            problem=problem,
            solver=solver,
            rate_provider=self.rate_provider,
            ionization_potential_table=self.ionization_potential_table,
            cooling_model=self.cooling_model,
            t_span_s=t_span_s,
        )
        if tau_eval is not None:
            setup = replace(setup, tau_eval_cm3_s=tau_eval)
        solution = solve_ivp_checked(
            solver=solver,
            fun=setup.rhs,
            t_span_s=t_span_s,
            y0=setup.y0,
            t_eval_s=t_eval,
            events=setup.events,
            jac=setup.jac,
            jac_sparsity=setup.jac_sparsity,
            dense_output=True,
            error_prefix="Coupled evolution solve",
        )
        return _finalize_coupled_solution(
            setup=setup,
            solver=solver,
            solution=solution,
        )


def solve_coupled_evolution(
    problem: EvolutionProblem,
    *,
    solver: SolverOptions,
    rate_provider: ChargeStateRateProvider,
    cooling_model: ElectronCoolingModel,
    ionization_potential_table: IonizationPotentialTable | None = None,
    t_span_s: tuple[float, float],
    t_eval_s: npt.ArrayLike | None = None,
    tau_eval_cm3_s: npt.ArrayLike | None = None,
) -> EvolutionResult:
    """Solve coupled plasma evolution with resolved atomic data.

    ``cooling_model`` is the complete electron cooling model, usually built by
    :func:`~iontenp.evolution.electron_energy_losses.build_electron_cooling_model`.
    """
    coupled_solver = CoupledEvolutionSolver(
        rate_provider=rate_provider,
        cooling_model=cooling_model,
        ionization_potential_table=ionization_potential_table,
    )
    return coupled_solver.solve(
        problem,
        t_span_s=t_span_s,
        solver=solver,
        t_eval_s=t_eval_s,
        tau_eval_cm3_s=tau_eval_cm3_s,
    )


__all__ = [
    "CoupledEvolutionSolver",
    "DEFAULT_T_EVAL_COUNT",
    "resolve_tau_eval",
    "resolve_time_grid",
    "solve_coupled_evolution",
]
