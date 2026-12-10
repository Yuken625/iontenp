# API reference

This reference generates current signatures and docstrings from the public modules. Start with the task-oriented guides if you need a complete workflow or the physical assumptions behind an argument.

## Modules

- [Core](core.md): plasma composition, state and result containers, elements, and constants.
- [Atomic data](atomic_data.md): preparation and loading of the rate-coefficient, ionization-potential, and cooling-rate tables.
- [Evolution](evolution.md): one-zone preparation (from a shock or from temperatures) and stiff integration.
- [Spectral](spectral.md): snapshot spectral synthesis, the spectrum container, and AtomDB line emissivity.
- [Table model](table_model.md): snapshot XSPEC additive table construction and writing.
- [Visualization](visualization.md): evolution-history plotting helpers.

The top-level `iontenp` namespace lazily exports the main notebook-facing API to avoid importing optional heavy dependencies before they are needed. Specialized functionality remains available from its explicit submodule. Each top-level name is the same object as in the module listed below, where its reference is rendered.

| Top-level name | Documented in |
| --- | --- |
| `prepare_evolution_from_shock`, `prepare_evolution_from_temperatures`, `beta_min`, `evolve` | [Evolution](evolution.md) |
| `EvolutionResult`, `available_abundance_tables` | [Core](core.md) |
| `synthesize_snapshot_spectrum`, `synthesize_snapshot_spectra` | [Spectral](spectral.md) |
| `write_snapshot_table_model` | [Table model](table_model.md) |
| `plot_evolution`, `plot_spectrum`, `plot_element_spectra`, `plot_spectra` | [Visualization](visualization.md) |

`EvolutionResult.snapshot_at_tau` returns a `PlasmaSnapshot` ([Core](core.md)), `synthesize_snapshot_spectrum` returns a `SnapshotSpectrum` ([Spectral](spectral.md)), and `synthesize_snapshot_spectra` returns a dictionary of them keyed by `tau`.

```{toctree}
:hidden:

core
atomic_data
evolution
spectral
table_model
visualization
```
