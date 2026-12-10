"""User-facing plasma evolution entry points."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.result import EvolutionResult
from iontenp.evolution.atomic_data import EvolutionAtomicData, load_evolution_atomic_data
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider, shared_rate_provider
from iontenp.evolution.config import SolverOptions
from iontenp.evolution.cooling import ElectronCoolingModel, NoCoolingModel, cooling_energy_budget
from iontenp.evolution.electron_energy_losses import (
    atomic_data_needs,
    build_electron_cooling_model,
)
from iontenp.evolution.extrapolation import (
    DEFAULT_EXTRAPOLATION_WARNING_FRACTION,
    extrapolation_meta,
)
from iontenp.evolution.identity import (
    evolution_run_identity,
    evolution_schemes,
    software_versions,
)
from iontenp.evolution.problem import (
    EvolutionProblem,
)
from iontenp.evolution.solvers.coupled import (
    resolve_tau_eval,
    resolve_time_grid,
    solve_coupled_evolution,
)

Array1D = npt.NDArray[np.float64]


def _resolve_atomic_data(
    *,
    prepared_problem: EvolutionProblem,
    atomic_data_bundle: object | None,
) -> tuple[
    EvolutionAtomicData,
    ChargeStateRateProvider,
    ElectronCoolingModel,
    dict[str, object],
    dict[str, object],
]:
    """Resolve the atomic data, rate provider, and cooling model of one run."""
    resolved_version = prepared_problem.atomic_database.release
    needs = atomic_data_needs(prepared_problem.physics.electron_energy_losses)
    resolved_atomic_data = (
        load_evolution_atomic_data(
            resolved_version,
            family=prepared_problem.atomic_database.family,
            **needs.load_arguments(),
        )
        if atomic_data_bundle is None
        else atomic_data_bundle
    )
    if not isinstance(resolved_atomic_data, EvolutionAtomicData):
        raise ValueError("atomic_data_bundle must be an EvolutionAtomicData.")
    if resolved_atomic_data.database != prepared_problem.atomic_database:
        raise ValueError(
            "EvolutionAtomicData database does not match the prepared run: "
            f"{resolved_atomic_data.database!r} != {prepared_problem.atomic_database!r}."
        )
    # Built even when a custom model replaces it, so that missing tables fail
    # the same way for every run of these physics.
    cooling_model = build_electron_cooling_model(
        prepared_problem.physics.electron_energy_losses,
        resolved_atomic_data,
        prepared_problem.composition,
    )

    # One provider per loaded table in the process: it holds the finite copy
    # and the joined grids, which are the same for every evolution of the table.
    rate_provider = shared_rate_provider(
        resolved_atomic_data.charge_state_rate_table,
        multiple_ionization=prepared_problem.physics.multiple_ionization,
    )
    rate_policy_meta = {
        "charge_state_rate_interpolation": rate_provider.interpolation,
        "charge_state_rate_nan_policy": rate_provider.nan_policy,
        "charge_state_rate_temperature_policy": rate_provider.temperature_policy,
    }
    meta = resolved_atomic_data.result_metadata()
    meta.update(rate_policy_meta)
    resolved_identity = resolved_atomic_data.resolved_identity(
        prepared_problem.physics.atomic_data_selection,
        **needs.identity_arguments(),
    )
    identity_meta = resolved_identity.to_mapping()
    identity_meta.update(rate_policy_meta)
    meta = {
        "atomic_data_identity": resolved_identity.to_mapping(),
        "atomic_data_provenance": meta,
        **rate_policy_meta,
    }
    return resolved_atomic_data, rate_provider, cooling_model, meta, identity_meta


def _update_result_meta(result: EvolutionResult, updates: Mapping[str, object]) -> None:
    if len(updates) == 0:
        return
    meta = dict(result.meta)
    meta.update(updates)
    result.meta = meta


def _warn_if_cached_by_other_version(result: EvolutionResult, path: Path) -> None:
    recorded = result.meta.get("software_versions")
    current = software_versions()
    if not isinstance(recorded, Mapping):
        warnings.warn(
            f"Cached result {path} records no software versions; delete the cache directory "
            "to recompute it with the installed iontenp.",
            UserWarning,
            stacklevel=3,
        )
        return
    for key, label in (("iontenp", "version"), ("iontenp_source", "source commit")):
        if recorded.get(key) != current.get(key):
            warnings.warn(
                f"Cached result {path} was computed with iontenp {label} "
                f"{recorded.get(key)!r}, but the running iontenp has {current.get(key)!r}; "
                "delete the cache directory to recompute.",
                UserWarning,
                stacklevel=3,
            )
            return


SOLVER_OPTION_KEYS = frozenset(
    {
        "method",
        "rtol",
        "atol",
        "max_step",
        "jacobian_mode",
        "use_jac_sparsity",
        "stop_below_electron_temperature_keV",
        "stop_require_thermal_equilibrium_rtol",
    }
)


def solver_options_from_mapping(
    solver_options: Mapping[str, object] | None,
    *,
    allow_stop_conditions: bool = True,
) -> SolverOptions:
    """Validate a ``solver_options`` mapping and return :class:`SolverOptions`."""
    options = {} if solver_options is None else dict(solver_options)
    unknown = sorted(set(options) - SOLVER_OPTION_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown solver_options keys {unknown}; allowed keys are {sorted(SOLVER_OPTION_KEYS)}."
        )
    if not allow_stop_conditions:
        stops = sorted(key for key in options if key.startswith("stop_"))
        if stops:
            raise ValueError(
                f"solver_options {stops} are not allowed here: a stopped evolution would not "
                "reach every requested ionization age."
            )
    solver = SolverOptions(**options)
    solver.validate()
    return solver


def evolve(
    problem: EvolutionProblem,
    t_span_s: tuple[float, float],
    *,
    t_eval_s: Array1D | None = None,
    tau_eval_cm3_s: Array1D | None = None,
    cache_dir: str | Path | None = None,
    solver_options: Mapping[str, object] | None = None,
    extrapolation_warning_fraction: float = DEFAULT_EXTRAPOLATION_WARNING_FRACTION,
) -> EvolutionResult:
    """Solve the time evolution of a prepared problem.

    Parameters
    ----------
    problem
        Problem from :func:`iontenp.prepare_evolution_from_shock` or
        :func:`iontenp.prepare_evolution_from_temperatures`.
    t_span_s
        Start and end time in seconds.
    t_eval_s
        Optional output times in seconds.  By default the start time plus 999
        logarithmically spaced times up to the end.
    tau_eval_cm3_s
        Optional ionization ages ``tau`` (cm^-3 s) at which exact samples are
        added to the stored history.  Their times are roots of the solver dense
        output, so :meth:`EvolutionResult.snapshot_at_tau` at those ages does not
        interpolate between stored samples.  Every value must be reached within
        ``t_span_s``.
    cache_dir
        Optional directory for result caching.  A result with the same
        content-derived ``result_id`` is loaded instead of recomputed, and a new
        result is saved there.  The code version is not part of ``result_id``;
        a warning is emitted when a cached result was computed by another
        iontenp version or source commit.
    solver_options
        Optional solver settings: ``method`` (``"Radau"`` or ``"BDF"``),
        ``rtol``, ``atol``, ``max_step``, ``jacobian_mode``,
        ``use_jac_sparsity``, ``stop_below_electron_temperature_keV``, and
        ``stop_require_thermal_equilibrium_rtol``.
    extrapolation_warning_fraction
        Warn once if, at a stored time where the electron temperature is above
        the temperatures covered by AtomDB's fit of a rate ``a -> b``, the
        estimated fraction of ion ``b`` supplied by that extrapolated rate,
        ``f_a C_ab / L_b`` (``L_b``: total ionization plus recombination
        coefficient out of ``b``), exceeds this value.  Every transition that
        used an extrapolated value is recorded in
        ``result.meta["extrapolated_rates"]`` whatever this value.  It does not
        change the calculation or ``result_id``.

    Returns
    -------
    EvolutionResult
        Temperatures, densities, charge states, ``tau``, and run metadata.
    """
    return _evolve(
        problem,
        t_span_s,
        t_eval_s=t_eval_s,
        tau_eval_cm3_s=tau_eval_cm3_s,
        solver=solver_options_from_mapping(solver_options),
        cache_dir=cache_dir,
        extrapolation_warning_fraction=extrapolation_warning_fraction,
    )


def _evolve(
    problem: EvolutionProblem,
    t_span_s: tuple[float, float],
    *,
    t_eval_s: Array1D | None = None,
    tau_eval_cm3_s: Array1D | None = None,
    solver: SolverOptions | None = None,
    cache_dir: str | Path | None = None,
    atomic_data: EvolutionAtomicData | None = None,
    cooling_model: ElectronCoolingModel | None = None,
    extrapolation_warning_fraction: float = DEFAULT_EXTRAPOLATION_WARNING_FRACTION,
    warn_extrapolation: bool = True,
) -> EvolutionResult:
    """Integrate a prepared problem; the single internal evolution entry point.

    ``atomic_data`` replaces the registry entry for ``problem.atomic_database``
    and must carry that same database identity.  ``cooling_model`` replaces the
    cooling model implied by ``problem.physics``; it is not part of the run
    identity, so it cannot be combined with ``cache_dir``.  Both exist for
    tests and validation.  Missing data are never generated implicitly.
    ``warn_extrapolation=False`` records ``meta["extrapolated_rates"]`` without
    warning, for callers that run many evolutions and warn once (table models).

    The charge-state rate table must contain every element of the problem.
    Ionization-potential cooling requires an ionization-potential table, and
    radiative cooling a bolometric-equivalent cooling-rate table.  The
    atomic-data content digest and rate evaluation policy are part of the run
    identity, so cache hits are tied to calculation content, not file paths.
    """
    solver = SolverOptions() if solver is None else solver
    solver.validate()
    warning_fraction = float(extrapolation_warning_fraction)
    if not np.isfinite(warning_fraction) or warning_fraction < 0:
        raise ValueError("extrapolation_warning_fraction must be finite and nonnegative.")

    def extrapolation_updates(result: EvolutionResult) -> dict[str, object]:
        return {
            "extrapolated_rates": extrapolation_meta(
                result,
                resolved_atomic_data.charge_state_rate_table,
                multiple_ionization=prepared.physics.multiple_ionization,
                warning_fraction=warning_fraction,
                warn=warn_extrapolation,
            )
        }

    if not isinstance(problem, EvolutionProblem):
        raise TypeError("problem must be EvolutionProblem.")
    prepared = problem
    # Only NoCoolingModel for physics without cooling is the model the physics
    # itself builds; any other model passed here replaces the physics' source
    # term, which result_id does not describe.
    custom_cooling = cooling_model is not None and not (
        isinstance(cooling_model, NoCoolingModel)
        and prepared.physics.electron_energy_losses == "none"
    )
    if custom_cooling and cache_dir is not None:
        # A custom model is not part of result_id, so a cached result could
        # silently belong to a different source term.
        raise ValueError("Result caching is not supported with a custom cooling_model.")
    if prepared.physics.multiple_ionization and custom_cooling:
        raise ValueError("Multiple-ionization runs do not support a custom cooling model.")
    (
        resolved_atomic_data,
        rate_provider,
        physics_cooling_model,
        atomic_data_result_meta,
        atomic_data_identity,
    ) = _resolve_atomic_data(prepared_problem=prepared, atomic_data_bundle=atomic_data)
    resolved_t_eval_s = resolve_time_grid(t_span_s=t_span_s, t_eval_s=t_eval_s)
    resolved_tau_eval_cm3_s = resolve_tau_eval(tau_eval_cm3_s)
    expected_result_id = evolution_run_identity(
        prepared,
        t_span_s=t_span_s,
        t_eval_s=resolved_t_eval_s,
        atomic_data_identity=atomic_data_identity,
        solver=solver,
        tau_eval_cm3_s=resolved_tau_eval_cm3_s,
    )
    out_path = None if cache_dir is None else Path(cache_dir) / f"{expected_result_id}.npz"
    if out_path is not None and out_path.is_file():
        result = EvolutionResult.load_npz(out_path)
        _warn_if_cached_by_other_version(result, out_path)
        loaded_id = result.meta.get("result_id")
        if loaded_id != expected_result_id:
            raise ValueError(
                f"Saved result at {out_path} does not match current run identity "
                f"({loaded_id!r} != {expected_result_id!r})."
            )
        # initial_state describes how this call built the state and is not part
        # of the run identity, so it comes from this call, not from the file.
        _update_result_meta(
            result,
            {
                "loaded_from": str(out_path),
                "initial_state": dict(prepared.metadata.get("initial_state", {})),
                **extrapolation_updates(result),
            },
        )
        result.validate()
        return result

    start_s = time.perf_counter()
    result = solve_coupled_evolution(
        prepared,
        solver=solver,
        rate_provider=rate_provider,
        # The table enters result_id only when the physics reads it; passing it
        # otherwise would add diagnostics that a cached result cannot reproduce.
        ionization_potential_table=(
            resolved_atomic_data.ionization_potential_table
            if custom_cooling
            or atomic_data_needs(prepared.physics.electron_energy_losses).ionization_potentials
            else None
        ),
        t_span_s=t_span_s,
        t_eval_s=resolved_t_eval_s,
        cooling_model=physics_cooling_model if cooling_model is None else cooling_model,
        tau_eval_cm3_s=resolved_tau_eval_cm3_s,
    )
    runtime_s = float(time.perf_counter() - start_s)
    result.runtime_s = runtime_s
    updates: dict[str, object] = {
        "result_id": expected_result_id,
        "solver_options": solver.to_mapping(),
        "scheme": evolution_schemes(),
        "software_versions": software_versions(),
        "runtime_s": runtime_s,
    }
    if custom_cooling:
        # physics["electron_energy_losses"] names the cooling of every ordinary
        # run; only a model passed here differs from it.
        updates["cooling_model_override"] = cooling_energy_budget(cooling_model)
    updates.update(atomic_data_result_meta)
    updates.update(extrapolation_updates(result))
    _update_result_meta(result, updates)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_npz(out_path)
        _update_result_meta(result, {"saved_to": str(out_path)})
    result.validate()
    return result


__all__ = ["SOLVER_OPTION_KEYS", "evolve", "solver_options_from_mapping"]
