# Recorded inputs and versions

A result can be reproduced only if the code version, the atomic data, the physical inputs, the numerical settings, and the output sampling are known. Each evolution result carries a run identifier, `result_id`: a hash of every physical and numerical input, defaults included. A filename alone does not identify a run.

## Evolution record

Preserve at least:

- `iontenp` version and source commit (`software_versions`);
- `result_id` and whether the result was freshly computed or loaded;
- the AtomDB release, the content checksums of the tables used, and `manifest.json` of the release;
- the resolved composition, element order, ion densities, initial species internal-energy densities, and ion fractions;
- the recipe that produced the state (`initial_state`): composition arguments, initial ionization, and the shock speed, `beta_min` and beta used, or the initial temperatures;
- the physics options (`physics`: `atomic_data`, `electron_energy_losses`, `coulomb_exchange`, `multiple_ionization`);
- the solver options (`solver_options`: method, tolerances, maximum step, Jacobian mode, and stop conditions);
- `t_span_s`, exact `t_eval_s`, actual final time, termination reason, and runtime when measured;
- requested `tau_eval_cm3_s` (`None` when not requested); and
- the names of the numerical and energy-accounting schemes (`scheme`).

`EvolutionResult.meta` holds these records under `physics`, `solver_options`,
`scheme`, `initial_state` (the recipe that built the state), and
`atomic_data_identity`, which carries the AtomDB release and the content
checksums of the tables used, independent of file paths. `atomic_data_provenance`
carries the file paths, the checksums of `manifest.json`, and the generation
record of each table. Store both nested mappings. `extrapolated_rates` lists
the ions whose rates used values extrapolated beyond AtomDB's fits; it is
derived from the stored history and is not part of `result_id`.
`result_id` is computed from the resolved initial state, not from the arguments
that built it. Two sets of arguments producing numerically identical states are
therefore the same evolution input; `initial_state` only explains how the state
was built. `EvolutionResult.meta["software_versions"]` records the Python,
iontenp, NumPy, SciPy, and PyAtomDB versions of the run and, when iontenp is
imported from a git working tree, `iontenp_source`: the commit and a hash of any
uncommitted source changes (a cached result keeps those of the run that created
it). XSPEC tables record the package versions in the primary header (`IONTVER`,
`NUMPYVER`, `SCIPYVER`, `PYADBVER`, `PYVER`). The versions are not part of
`result_id`: the run identifier contains every physical and numerical input
(defaults included) and a schema version, but not the code version. Loading a
cached result whose iontenp version or source commit differs from the running
code issues a warning; delete the cache directory after updating the code.

## Atomic-data record

Keep `manifest.json` of every AtomDB release used, together with
`EvolutionResult.meta["atomic_data_identity"]` and
`EvolutionResult.meta["atomic_data_provenance"]`. The content of the record
file and the difference between file checksums and table content checksums
are described in [prepared atomic-data files](atomic-data-files.md#record-file).

## Spectrum record

Preserve:

- the source evolution `result_id` or complete snapshot state;
- snapshot time and $\tau$;
- exact energy-bin edges;
- resolved database family/release inherited from the source result (`atomic_data`, for example `"atomdb:3.1.3"`);
- the units of the volume emissivity (`spectrum_units`, `raw_spectrum_units`);
- included spectral components, including the single plasma-wide electron-electron bremsstrahlung array; and
- `thermal_broadening` as given: `False`, `True` (each element's sampled ion temperature), or the element-keyed temperatures in keV.

## Table-model record

Preserve both output files and the complete template metadata, including:

- model name and output filenames;
- `v_shock`, `beta`, and `tau` axes in their fixed order;
- energy-bin edges and total grid shape;
- abundance and `beta_min` metadata;
- the `result_id` of the evolution at every shock/beta point;
- spectral normalization, AtomDB, and broadening settings;
- emission-measure convention;
- continuum `INTPSPEC` inclusion and electron-electron density factor;
- writer implementation and package version; and
- the row-count, FITS-structure, and target-XSPEC load checks.

Element `scale_Z` values chosen later in XSPEC are analysis parameters, not self-consistent plasma abundances. Record them with the fit result, not as replacements for the table's generation abundance.

## Reusing cached results

A cached result is reused only when its `result_id` matches the complete current configuration. Before plotting or fitting, confirm that the file you analyse belongs to the intended run. When regenerating a product, keep the input configuration and output names together; do not replace an `.npz` or `.mod` file without keeping how it was produced.
