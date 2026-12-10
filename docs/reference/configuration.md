# Configuration reference

Every setting is passed as a plain value: a string, a number, a mapping, or an array. The functions validate the values and record them under the same names in the result metadata and the run identifier (see [recorded inputs and versions](metadata-provenance.md)).

## Composition and initial state

These arguments are shared by `prepare_evolution_from_shock`, `prepare_evolution_from_temperatures`, `beta_min` (composition only), and `write_snapshot_table_model`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `elements` | required | Ordered element symbols. They define the whole plasma, including $n_e$, `beta_min`, and table normalization; other elements are absent, not merely unevolved |
| `abundance_table` | `"angr"` | Bundled number-ratio table; `iontenp.available_abundance_tables()` lists the names |
| `abundance` | no rescaling | Element-keyed multipliers relative to `abundance_table` |
| `n_ion_cm3` | required | Total ion number density in cm$^{-3}$ (post-shock for `prepare_evolution_from_shock`) |
| `initial_ionization` | `"singly_ionized"` | `"singly_ionized"`, `"cie"`, or a mapping from element symbol to charge-state fractions (each array of length $Z+1$, summing to 1) |
| `initial_cie_kt_keV` | `None` | CIE ion-balance temperature in keV; required with `"cie"` and rejected otherwise. It is not the post-shock temperature |

Zero-abundance elements are removed from the resolved composition. The composition determines `beta_min`; together with the initial ionization it determines the electron density. A CIE initial state uses the same atomic data as the evolution. The run identifier records the resolved state (element densities, internal energies, ion fractions), not the arguments that produced it.

### Initial temperatures

| Function | Arguments | Meaning |
| --- | --- | --- |
| `prepare_evolution_from_shock` | `v_shock_km_s`, `beta="min"` | Strong-shock temperatures $kT_s=\tfrac{3}{16}m_sv_\mathrm{shock}^2$ partitioned by `beta`; see [shock compression and beta](../physics-numerics/shock-compression-beta.md). A number must lie between `beta_min` and 1 |
| `prepare_evolution_from_temperatures` | `kt_keV` | One temperature in keV for every species, or a mapping keyed by `"e"` and every element symbol |

Temperatures are converted to internal-energy densities; temperature is not stored independently. `result.meta["initial_state"]` records how the state was built: the composition arguments (`abundance_table`, `abundance`, `n_ion_cm3`) and `initial_ionization` as given (element-keyed fractions included); for a shock, also the shock speed, the requested and used beta, `beta_min`, the mean ion mass, and the jump condition `"strong_shock_mass_proportional"`; from temperatures, also `kt_keV` for every species. These entries are not part of the run identifier; a result loaded from `cache_dir` carries the record of the current call.

## Physics

These arguments are shared by both preparation functions and `write_snapshot_table_model`.

These four values are recorded unchanged in `result.meta["physics"]`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `atomic_data` | `"atomdb:3.1.3"` | Database family and concrete release, as `"family:release"`. `"latest"` and a bare release are rejected |
| `electron_energy_losses` | `"ionization"` | `"none"`; `"ionization"` removes the ionization potential from the electrons on ionization; `"ionization_and_radiation"` (experimental) also applies the prepared optically thin cooling loss, and recombination then returns the potential |
| `coulomb_exchange` | `"stage_resolved"` | `"stage_resolved"`, `"ohshiro2024"`, or a positive number that fixes the Coulomb logarithm with the `stage_resolved` charge factors |
| `multiple_ionization` | `False` | `True` also uses the database's electron-impact multiple-ionization edges $q\to q+k$ ($k>1$) of the prepared rate table; `False` uses only its $q\to q+1$ edges |

See [Coulomb, NEI, and cooling](../physics-numerics/coulomb-nei-cooling.md) for the physics of each choice.

## Numerical settings

| Argument | Default | Meaning |
| --- | --- | --- |
| `t_span_s` | required | Start and end time in seconds |
| `t_eval_s` | $t_0$ plus 999 logarithmically spaced times (1000 in total) | Saved output times; not the adaptive internal steps |
| `tau_eval_cm3_s` | `None` | Ionization ages located on the dense output and inserted into the saved history; each must be reached within `t_span_s` |
| `cache_dir` | `None` | Directory where the result is saved and, when the run identifier matches, loaded |
| `solver_options` | `None` | Mapping of solver settings (below); omitted keys keep their defaults |

`t_eval_s` and `tau_eval_cm3_s` are arguments of `evolve` only. The table writer derives its ionization ages from the `tau` axis. The run-time wall clock is always recorded.

### `solver_options`

| Key | Default | Meaning |
| --- | --- | --- |
| `method` | `"Radau"` | SciPy integration method: `"Radau"` or `"BDF"`; other methods are rejected because the system is stiff |
| `rtol` | `1e-6` | Relative error tolerance |
| `atol` | `1e-13` | Absolute error tolerance, applied to unscaled internal energies (erg cm$^{-3}$) and ion fractions |
| `max_step` | `None` | Optional maximum internal step in seconds |
| `jacobian_mode` | `"analytic"` | `"analytic"` (exact coupled Jacobian) or `"numerical"` (SciPy finite differences) |
| `use_jac_sparsity` | `None` | With `jacobian_mode="numerical"`, `None` passes the network sparsity pattern to `Radau` and `BDF` automatically; `False` disables it |
| `stop_below_electron_temperature_keV` | `None` | `evolve` only: stop when the electron temperature falls through this value |
| `stop_require_thermal_equilibrium_rtol` | `None` | `evolve` only: also require thermal equilibrium within this tolerance for the temperature stop |

An unknown key is an error. `result.meta["solver_options"]` and the run identifier record every key, defaults included.

## Spectral synthesis

| Argument | Default | Meaning |
| --- | --- | --- |
| `include_eebrems` | `False` | Add electron-electron bremsstrahlung to the continuum |
| `thermal_broadening` | `False` | `True` broadens lines with the sampled ion temperatures; a mapping `{element: kT_keV}` also broadens and overrides the listed elements |

The atomic data are inherited from the result. The spectrum is the volume emissivity; see [broadening and normalization](../physics-numerics/broadening-normalization.md). The current spectrum metadata record the broadening flag but not the complete override mapping, so preserve that mapping separately.

## Table model

`write_snapshot_table_model` takes the composition, physics, and numerical-settings arguments above (without stop conditions, `t_eval_s`, or `tau_eval_cm3_s`), the spectral arguments, and:

| Argument | Default | Meaning |
| --- | --- | --- |
| `model_name` | required | Prefix of the two output files, `<model_name>_<emission_measure_convention>_line.mod` and `<model_name>_<emission_measure_convention>_cont.mod` |
| `output_dir` | required | Directory of the two files; created if missing |
| `grid` | required | Mapping with `"v_shock"` and `"tau"` axes and an optional `"beta"` axis; see [XSPEC table models](../user-guide/xspec-table-models.md#grid-and-output-files) |
| `beta` | `None` (`"min"`) | Fixed beta when `grid` has no beta axis; `None` selects `"min"`. Giving both a `"beta"` axis and `beta` is an error |
| `energy_edges_keV` | required | Strictly increasing energy-bin edges |
| `emission_measure_convention` | `"apec_hydrogen"` | `"apec_hydrogen"` or `"total_ion_squared"`; a plasma without hydrogen requires `"total_ion_squared"` |
| `overwrite` | `False` | Replace existing files of the same name |
| `metadata` | `None` | Additional JSON-compatible metadata written with the tables |
