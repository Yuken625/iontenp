# Evolution

`iontenp` evolves a spatially homogeneous plasma, whose Coulomb relaxation and ionization form a stiff system of ODEs. The workflow has two steps:

1. `prepare_evolution_from_shock(...)` or `prepare_evolution_from_temperatures(...)` builds the initial plasma state and resolves the physical model and the atomic data.
2. `evolve(...)` integrates it over a time span with the given output grid, solver options, and cache directory.

Keeping the steps separate lets one prepared problem be reused across numerical experiments.

The required atomic data are listed in [choosing a workflow](../getting-started/choosing-workflow.md#prerequisites-and-executable-examples). The output is an in-memory `EvolutionResult`, which is also saved when `cache_dir` is given. Start with the [minimal example](../getting-started/minimal-evolution.md) or follow the [evolution tutorial](https://github.com/Yuken625/iontenp/blob/main/tutorials/01_evolution.ipynb).

## Define the physical problem

For a shock-heated initial state:

```python
import iontenp

problem = iontenp.prepare_evolution_from_shock(
    elements=("H", "He", "C", "N", "O", "Ne", "Mg", "Si", "S", "Fe"),
    abundance_table="angr",
    abundance={"Fe": 2.0},
    n_ion_cm3=1.0,
    v_shock_km_s=1200.0,
    beta=0.05,
    initial_ionization="singly_ionized",
    atomic_data="atomdb:3.1.3",
    electron_energy_losses="ionization",
    coulomb_exchange="stage_resolved",
    multiple_ionization=False,
)
```

Every argument after `v_shock_km_s` is optional and is shown here with its default, except `beta` (default `"min"`) and `abundance` (default: no rescaling).

- `elements` defines the evolved elements. Only these elements are present.
- `abundance_table` selects the number ratios of a bundled table (`iontenp.available_abundance_tables()`); `abundance` multiplies the ratio of the listed elements. Record both.
- `n_ion_cm3` is the post-shock number density of all ions.
- `beta` is the initial electron-to-mean-ion temperature ratio; `"min"` is $\beta_{\min}=m_e/\langle m_i\rangle$, which depends only on the composition (`iontenp.beta_min(elements=...)`). See [shock compression and beta](../physics-numerics/shock-compression-beta.md).
- `initial_ionization` is `"singly_ionized"`, `"cie"` with an explicit `initial_cie_kt_keV`, or a mapping from element symbol to charge-state fractions.
- `atomic_data` is a concrete `"family:release"` selection.
- `electron_energy_losses` is `"none"`, `"ionization"` (ionization-potential cooling), or the experimental `"ionization_and_radiation"`, which also needs a prepared radiative cooling table.
- `coulomb_exchange` is `"stage_resolved"`, `"ohshiro2024"`, or a number that fixes the Coulomb logarithm.
- `multiple_ionization=True` includes electron-impact multiple ionization from the same prepared rate table; see [single and multiple ionization use one rate table](atomic-data.md#single-and-multiple-ionization-use-one-rate-table).

See [Coulomb, NEI, and cooling](../physics-numerics/coulomb-nei-cooling.md) for the physics of each choice and the [configuration reference](../reference/configuration.md) for the recorded settings.

To prescribe the initial temperatures directly, use `prepare_evolution_from_temperatures(...)` with `kt_keV` in place of `v_shock_km_s` and `beta`. `kt_keV` is either one temperature for every species or a mapping keyed by `"e"` and the element symbols. The other arguments are the same.

## Configure and run the solver

```python
import numpy as np

t_eval_s = np.concatenate(([0.0], np.geomspace(1.0, 1.0e13, 300)))
result = iontenp.evolve(
    problem,
    t_span_s=(0.0, 1.0e13),
    t_eval_s=t_eval_s,
    solver_options={"method": "Radau", "rtol": 1.0e-7, "atol": 1.0e-14},
)
result.validate()
```

`solver_options` accepts `method` (`"Radau"` or `"BDF"`), `rtol`, `atol`, `max_step`, `jacobian_mode`, `use_jac_sparsity`, and the stop conditions below; an unknown key is an error. Omitted keys keep their defaults (see [numerical integration](../physics-numerics/numerical-integration.md#error-tolerances)).

`Radau` is the current default because Coulomb equilibration and the NEI network form a stiff system. `t_eval_s` controls saved samples, not the adaptive internal solver steps. A denser output grid therefore improves sampling but does not by itself demonstrate solver convergence.

`EvolutionResult.snapshot_at_tau()` returns the plasma state at a requested $\tau$, which must lie within the result. Between stored samples it interpolates the temperatures, internal energies, densities, and ion fractions independently and linearly in $\tau$ (not in $\log\tau$), then clips negative ion fractions to zero and renormalizes each element. It is not a new ODE solve, and the interpolated $kT$ is not exactly $2\epsilon/(3n)$ of the interpolated energies. On the default logarithmic output grid the interpolation error can be large between widely spaced samples. When snapshots are needed at specific ionization ages, pass them as `tau_eval_cm3_s`: each requested $\tau$ (cm$^{-3}$ s) is located on the solver dense output and inserted into the saved history, so the snapshot at that value involves no interpolation. Every requested value must be reached within `t_span_s`, and the values are part of the run identifier. Table models always use this exact path.

```python
result = iontenp.evolve(
    problem,
    t_span_s=(0.0, 1.0e13),
    tau_eval_cm3_s=np.geomspace(1.0e9, 1.0e12, 16),
)
snapshot = result.snapshot_at_tau(1.0e10)
```

## Stop conditions

The final time is always an upper bound. An optional solver event stops the run when the electron temperature crosses `stop_below_electron_temperature_keV` from above. If `stop_require_thermal_equilibrium_rtol` is also set, both conditions must hold at the same time; the equilibrium tolerance never stops a run on its own.

Only a downward crossing counts. In the [minimal evolution](../getting-started/minimal-evolution.md) run with `stop_below_electron_temperature_keV=1.17`, the upward crossing during heating does not stop the run; the downward crossing at $\tau\approx3.2\times10^{14}$ cm$^{-3}$ s does (the lower panel enlarges the crossings):

![Electron temperature with and without a temperature floor of 1.17 keV](figures/stop_condition.png)

When the event fires, the metadata record `terminated_early=True`, `termination_time_s`, and a `termination_reason` that names the configured condition (`"electron_temperature_floor"` or `"electron_temperature_floor_and_thermal_equilibrium"`).

Stop settings are numerical settings: pass them in `solver_options`, for example `{"stop_below_electron_temperature_keV": 0.3}`. They are not accepted by the table-model writer, whose rows must reach every $\tau$ of the grid.

## Save and reuse results

`evolve(..., cache_dir="path/to/cache")` saves the result and, on a later call with the same run identifier (`result_id`), loads it instead of integrating again. The identifier is a hash of the initial state, physics, atomic data, solver options, time span, and output grid. It excludes the arguments used to construct an identical state, and also the iontenp and SciPy versions; loading a result saved by another iontenp version issues a warning. Clear the cache directory after updating the code. A file modification time or a familiar filename does not show how a result was produced.

For one-off examples, omit `cache_dir`. For production grids, record the `result_id` and metadata of every reused result and confirm that it was computed with the current code. See [recorded inputs and versions](../reference/metadata-provenance.md).

## Acceptance checks

A run that finishes is not yet a checked result. Before using a calculation in research:

1. Call `result.validate()`. It raises an error if a history has the wrong shape or a non-finite value, if a density, temperature, or internal energy is not positive, if $\tau$ decreases, or if the ion fractions of an element do not sum to one.
2. Compare `result.kt_keV["e"]` with the temperature grid of the charge-state rate table, $10^4$ to $10^9$ K (0.86 eV to 86 keV). Outside it the rates are held at their endpoint values. With `beta="min"` the electrons start at $\tfrac{3}{16}m_ev_\mathrm{shock}^2$, about 1.07 eV at 1000 km s$^{-1}$, so below about 900 km s$^{-1}$ they start below the grid.
3. Read `result.meta["extrapolated_rates"]`: the ions whose rates were extrapolated beyond AtomDB's fits, and how large their fractions were (see [rates extrapolated beyond AtomDB's fits](atomic-data.md#rates-extrapolated-beyond-atomdbs-fits)).
4. Repeat the run with tighter `rtol` and `atol` and with a different output grid, and compare the quantities you use, following the [convergence procedure](../physics-numerics/numerical-integration.md#convergence-procedure).
5. Keep `manifest.json` of the AtomDB release with the run configuration (see [recorded inputs and versions](../reference/metadata-provenance.md)).

The Coulomb exchange and the charge-state network themselves are compared with independent references in [validation status](../reference/validation-status.md); those comparisons are not repeated for each run.

The evolution equations and solver-specific cautions are described in [Coulomb, NEI, and cooling](../physics-numerics/coulomb-nei-cooling.md) and [numerical integration](../physics-numerics/numerical-integration.md).
