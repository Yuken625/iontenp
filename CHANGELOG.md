# Changelog

This file records user-visible changes in `iontenp` releases.

## 1.0.0 (2026-12-10)

This is the first public stable release; there is no earlier public release.

Intended stable scope:

- One-zone Coulomb equilibration and non-equilibrium-ionization evolution of
  shock-heated plasma, with one concrete run-level atomic-data release that
  spectral synthesis inherits from the result, and results that record their
  inputs and versions.
- Optional ionization-potential cooling. Without radiative cooling it removes
  the potential on ionization edges only, including multiple-ionization edges
  with `multiple_ionization=True`, and does not return it on recombination, so it
  acts as a continuous loss in ionization balance; with a radiative cooling
  table, recombination returns the potential as a correction to the
  photon-loss table.
- The `stage_resolved` Coulomb logarithm, with the reduced-mass relative speed
  and the quantum closest-approach limit,
  \(b_\mathrm{min}=\max\{qr e^2/(3\mu u^2),\ \hbar/(2\mu\sqrt{3}u)\}\) with
  \(u^2=kT_i/m_i+kT_j/m_j\).
- Optically thin snapshot spectra with electron–electron bremsstrahlung stored
  once per spectrum, and AtomDB thermal Doppler broadening integrated exactly
  into the output bins with a Gaussian cumulative-distribution kernel.
- XSPEC additive table models written with Astropy, without HEASoft. The
  default `emission_measure_convention="apec_hydrogen"` gives a `norm` that
  matches XSPEC `apec`/`vnei`.
- Versioned AtomDB atomic-data preparation through `iontenp atomic-data`.

Public API:

- The top-level namespace exports `prepare_evolution_from_shock`,
  `prepare_evolution_from_temperatures`, `beta_min`, `evolve`,
  `EvolutionResult`, `plot_evolution`, `available_abundance_tables`,
  `synthesize_snapshot_spectrum`, and `write_snapshot_table_model`.
- Composition, physics, and execution settings are plain arguments:
  `elements`, `abundance_table`, `abundance`, `n_ion_cm3`,
  `initial_ionization`, `initial_cie_kt_keV`, `atomic_data`,
  `electron_energy_losses`, `coulomb_exchange`, `multiple_ionization`,
  `cache_dir`, and `solver_options`. The internal configuration classes are not
  part of the public API.
- `atomic_data` is a concrete `"family:release"` string, by default
  `"atomdb:3.1.3"`. Calculations reject `"latest"` and an omitted release; a
  later change of the default will be recorded here.
- `synthesize_snapshot_spectrum` returns the physical volume emissivity
  (photons cm⁻³ s⁻¹ per bin), without the XSPEC/APEC 10¹⁴ factor, and
  `SnapshotSpectrum.kernel` gives the per-element kernel. The 10¹⁴ factor is used
  only inside table models.
- `synthesize_snapshot_spectra` synthesizes spectra at several ionization ages
  with one atomic-data session and returns a dictionary keyed by the requested
  `tau`, in the requested order; each spectrum equals the one
  `synthesize_snapshot_spectrum` returns for that `tau`. Empty, two-dimensional,
  and repeated `tau` requests are rejected.
- AtomDB spectral synthesis keeps the loaded AtomDB emissivity data (about
  0.9 GB for Z = 1–30) for later spectra of the same release in the process,
  so only the first spectrum pays the setup of about 0.4 s; the spectra are
  unchanged.
- `write_snapshot_table_model(..., workers=N)` or
  `workers={"evolution": N, "spectra": M}` builds the table in worker
  processes: evolution workers and spectrum workers process different
  `(v_shock, beta)` pairs at the same time. The rows match a serial build with
  BLAS limited to one thread before Python starts; a serial build with more
  BLAS threads differs by solver roundoff (relative about 1e-6). Nothing is
  written if a row fails. AtomDB only.
- Repeated evolutions in one process reuse the loaded rate tables and the
  prepared rate grids (about 1 s and 140 MiB per evolution for Z = 1–30);
  results are unchanged. Results are saved to `cache_dir` through a temporary
  file, so a partly written file is never visible.
- `write_snapshot_table_model` takes a `grid` mapping of `v_shock`, `tau`, and
  an optional `beta` axis; without a beta axis it writes a two-parameter table
  at one fixed beta (default `"min"`).
- `plot_evolution` sizes figures for an AAS journal two-column page:
  `width="page"` (default, 7.10 in, across both columns) or
  `width="column"` (3.35 in), with 11 pt text and 12 pt axis labels at 1:1
  scale. Temperature legends sit above the axes on columns spanning its
  width, up to four in a column figure and eight at page width; ion fractions stack one panel per
  element with a charge-stage color bar, at most six elements per figure. The
  style ignores the user's `matplotlibrc` and session `rcParams`.
- `plot_evolution` is the only plotting function. The axis-level helpers
  `plot_temperature_history`, `plot_density_history`, and
  `plot_ion_fraction_history` are removed; they drew with the user's
  `rcParams` and so could not keep the fixed style.
- `plot_evolution(quantity="density")` draws the electron density, and
  `quantity="energy"` the internal-energy density of each species with the
  cumulative electron energy lost to ionization and to radiation.
- `plot_spectrum`, `plot_element_spectra`, and `plot_spectra` plot snapshot
  spectra in photons per keV, in the style of `plot_evolution`: one spectrum
  split into line, continuum, and pseudocontinuum; one spectrum by element;
  and several spectra labelled by ionization age.
- AtomDB line emissivities are in the `iontenp.spectral.atomdb` submodule.
- Atomic data are prepared with `iontenp atomic-data prepare atomdb:3.1.3`
  and the options `--ionrec`, `--ionpot`, and `--cooling` (default: `--ionrec
  --ionpot`); `--atomdb-version` and `--with-cooling` are removed, and the
  release must be named. Tables not requested are kept, so a table can be
  added to a prepared release. The tables are stored in
  `~/iontenp-data/atomdb/<release>/` (or `$IONTENP_DATA_DIR`), not in
  `$ATOMDB/iontenp/atomic-data-v1/`, and `prepare` and `list` print the
  directory. `manifest.json` has format version 3, with a generation record for
  each table; older records are not read, so the tables must be prepared
  again. `list` prints lines such as `atomdb:3.1.3	ionrec,ionpot`.
- One rate table contains every ionization edge $q\to q+k$ and is evaluated
  with PyAtomDB `extrap=True`. Single-ionization runs use its $q\to q+1$
  edges; `multiple_ionization=True` uses all of them, without separately
  prepared tables. Above the temperature range of AtomDB's recombination fits
  the v0.1.0 table had no value and used zero, so recombination at those
  temperatures, and with it `result_id`, changes. The ranges are recorded in
  the table; `result.meta["extrapolated_rates"]` lists the transitions that
  used extrapolated values in a run, and `iontenp.evolve` warns once when the
  estimated fraction of an ion supplied by such a rate exceeds
  `extrapolation_warning_fraction` (default $10^{-3}$); an XSPEC table model
  warns once for the whole table, naming the affected rows.
- Negative rate coefficients within float64 roundoff are set to zero by
  default (`--negative-rate-policy roundoff_zero`); the count, threshold, and
  largest change are recorded for each process. `build_atomdb_charge_state_rate_table`
  is removed; use `build_atomdb_charge_transition_table` and
  `ChargeTransitionRateTable.single_ionization_table`.
- `SnapshotTableModel.output_paths` names the two files `"line"` and
  `"continuum"`, and the FITS primary header `SPCKIND` uses the same values
  (v0.1.0 tables wrote `line_plus_pseudo`; the line table still holds lines
  plus pseudocontinuum).
- Table FITS headers record the atomic data as `ATOMDATA = 'atomdb:3.1.3'`
  (v0.1.0 tables wrote `ATOMDBRQ`/`ATOMDBAC`) and no longer write the spectral
  normalization keywords `NORMMODE`, `RAWUNIT`, `SPCUNIT`, `SCLCONV`, `SCLFACT`,
  `DENSCALE`, `ABNDREM` and `XAPEC`, whose values were fixed; `SRCUNIT`,
  `TVSCALE`, `TVSCONV` and `DENDEF` define the table values. With element-keyed
  initial fractions, `INITION` is `element_fractions` and the fractions are in
  the template metadata.
- Table FITS headers record the physics options (`ELOSSES`, `COULEXCH`,
  `MULTION`), the solver options (`SOLVMETH`, `RTOL`, `ATOL`, `MAXSTEP`, `JACMODE`,
  `JACSPARS`) and the source commit (`IONTSRC`), so a `.mod` file alone names
  its calculation conditions.
- Table FITS headers also record the abundance factors (`ABUNDOVR`),
  `include_eebrems` (`EEBREMS`), `thermal_broadening` (`THBROAD`), the content
  digest of the prepared atomic data (`ATOMDIG`; rows built from different
  atomic data are refused), a digest of the per-row evolution `result_id`s
  (`EVOIDS`), the number of rows read from `cache_dir` (`EVOCACHE`), and the
  source commit of the evolutions (`EVOSRC`).
- `write_snapshot_table_model` refuses existing output files before any
  evolution is computed, and writes both tables in a staging directory before
  moving them into place, so a failure does not leave a new line table next to
  an old continuum table. A log-interpolated grid axis must be positive.
- `iontenp atomic-data list` skips a release directory that fails validation
  and prints the reason on standard error.
- `result.meta["initial_state"]` records the composition arguments and, from
  temperatures, `kt_keV`; a result loaded from `cache_dir` carries the record of
  the current call. Spectra from `synthesize_snapshot_spectrum` record
  `evolution_result_id`.
- The atomic-data identity no longer stores a separate `requested` selection
  (atomic-data identity schema 2, run identity schema 4): the calculation layer
  takes only a concrete release. Every `result_id` changes, so existing
  evolution caches are recomputed.
- `result.meta` no longer writes `cooling_model` and `cooling_energy_budget`;
  `physics["electron_energy_losses"]` names the cooling, and a cooling model
  passed to the internal `_evolve` is recorded as `cooling_model_override`.
- Spectrum and table metadata use the argument names: `atomic_data`,
  `thermal_broadening` (as given, including element temperatures),
  `abundance_table`, `beta_used`, and `software_versions`.
- Result metadata record the arguments under the same names:
  `meta["physics"]`, `meta["solver_options"]` (defaults included),
  `meta["scheme"]`, and `meta["initial_state"]` (how the state was built).
- The run identity writes every input, defaults included, with a schema
  version; the code version is not part of it. Results record the git commit
  of the imported source in `meta["software_versions"]["iontenp_source"]`
  (`None` for an installation that no git working tree tracks), and
  loading a cached result from another iontenp version or source commit issues
  a warning.

Defaults and recorded inputs:

- The solver defaults to `rtol=1e-6`, `atol=1e-13`; `atol` dominates the
  error weight of the unscaled energy components (see numerical integration).
- `solver_options["method"]` accepts only the stiff SciPy methods `"Radau"`
  (default) and `"BDF"`.
- `solver_options["jacobian_mode"]` defaults to `"analytic"` (the exact coupled
  Jacobian) instead of `"numerical"` (SciPy finite differences). Over 16 test
  conditions the two modes agree to the level of the solver tolerance, and the
  analytic mode makes `evolve` 1.2 to 5.5 times faster; with
  `coulomb_exchange="ohshiro2024"` it is slower, because its energy rows fall
  back to finite differences. `jacobian_mode` is part of the run identity, so a
  run with default solver options gets a new `result_id` and no longer reuses a
  cached result computed with the old default. Pass
  `jacobian_mode="numerical"` to reproduce earlier results.
- The shock jump is the strong-shock limit, recorded in the metadata as
  `"strong_shock_mass_proportional"`.
- Results record the Python, iontenp, NumPy, SciPy, and PyAtomDB versions in
  `meta["software_versions"]`, and tables record the package versions in the
  FITS header.
- The package requires PyAtomDB 1.1 (`>=1.1,<1.2`), the version used for all
  validation.
- The evolution right-hand side evaluates the rates, the charge-state network,
  the stage-resolved Coulomb sums and ionization-potential cooling as whole-array
  operations instead of loops over elements and species pairs. The equations,
  tolerances, numerical floors and rate interpolation are unchanged. For 15
  elements one right-hand-side call is about 3.5 times faster, and `evolve` about
  2.4 times (`jacobian_mode="numerical"`) and 1.8 times (`"analytic"`) faster.
  The right-hand side changes only by floating-point roundoff, but the adaptive
  step sequence can change, so results differ from earlier source commits at the
  level of the solver tolerance; a cached result from an earlier commit loads
  with the source-commit warning.

Experimental or not included:

- Radiative cooling is experimental: its time-grid, energy-band, and
  cooling-table temperature-grid convergence has not been tested.
- Atomic data from SPEX are not included; selecting them raises
  `AtomicDataBackendUnavailableError`.

Validation:

- External benchmarks, as notebooks under `benchmarks/`, compare with Spitzer
  equilibration and PyAtomDB NEI/CIE ion balance (both pass) and with XSPEC
  `vnei`, and characterize the temperature interpolation of the AtomDB NEI
  emissivity grid.
- The `vnei` comparison fails its original criterion (5% total, 15% per band)
  in two ways: between AtomDB grid temperatures, Fe K of underionized plasma
  differs by up to 46%, because `vnei` interpolates the emissivity linearly in
  temperature and PyAtomDB, used by iontenp, log–log; and without multiple
  ionization (the default), the 1–2 keV band at τ = 10¹⁰ cm⁻³ s is 16–17% low.
  With multiple ionization at grid temperatures it agrees within 3.9% per band.
- On 2026-11-30, after the first run, the `vnei` benchmark's exit status was
  revised to use the multiple-ionization grid-temperature cases and a check that
  PyAtomDB reproduces `vnei` when it uses `vnei`'s interpolation. The original
  criterion is still evaluated and reported for every case.
- The `vnei` benchmark runs the `xspec` executable of a separately installed
  HEASoft, given by `HEADAS`, in a subprocess instead of importing PyXspec, so
  HEASoft is not an iontenp requirement. Its results are unchanged: the XSPEC
  band values agree with the earlier PyXspec run to 1e-10 relative.
- Three benchmarks are added for claims that were checked only internally: the
  energy budget of ionization-potential cooling
  (`03_ip_cooling_energy_budget.ipynb`), the reconstruction of direct spectra from
  table rows (`06_table_reconstruction.ipynb`), and loading and evaluating the
  tables in XSPEC (`07_xspec_table_load.ipynb`, with a separately installed
  HEASoft).
