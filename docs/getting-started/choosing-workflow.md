# Choosing a workflow

Choose the smallest workflow that answers the scientific question. Every path begins with an explicit plasma, shock, physics, and atomic-data definition.

Complete [Installation](installation.md) and the [minimal calculation](minimal-evolution.md)
first. For a shock-derived evolution, use
`prepare_evolution_from_shock(...)` → `evolve(...)`.

| Goal | Primary input | Primary output | Guide |
| --- | --- | --- | --- |
| Follow one plasma zone from shock-derived or prescribed temperatures | composition, shock speed and `beta` or temperatures, physics settings | `EvolutionResult` | [Evolution](../user-guide/evolution.md) |
| Inspect an optically thin spectrum at one state | an evolution result and one $\tau$ | `SnapshotSpectrum` | [Spectral synthesis](../user-guide/spectral-synthesis.md) |
| Fit a grid in XSPEC | shock and $\tau$ axes, optionally a beta axis, plus spectral settings | line and continuum additive table files | [XSPEC table models](../user-guide/xspec-table-models.md) |
| Prepare or check the atomic data | AtomDB installation and version | rate-coefficient, ionization-potential, and cooling tables with their checksum record | [Atomic data](../user-guide/atomic-data.md) |

## Prerequisites and executable examples

| Workflow | Required inputs and environment | Executable tutorial |
| --- | --- | --- |
| Time evolution | Initialized AtomDB and derived charge-state rates/ionization potentials for the selected version; composition, initial state, physics, time span, and solver settings. Radiative cooling additionally needs `cooling_rates`. | [One-zone evolution](https://github.com/Yuken625/iontenp/blob/main/tutorials/01_evolution.ipynb) |
| Snapshot spectrum | An evolution result covering the requested $\tau$; matching AtomDB emissivity data, energy-bin edges, and broadening settings. Output is a source-frame spectrum, before instrument response or distance dilution. | [Snapshot synthesis](https://github.com/Yuken625/iontenp/blob/main/tutorials/02_snapshot_spectrum.ipynb) |
| XSPEC table generation | Both evolution and spectral inputs, fixed shock, $\tau$, and energy grids with a beta axis or one fixed beta, and an output directory. Astropy writes the paired line-like and continuum `.mod` files. Loading the files in XSPEC needs a separate HEASoft installation. | [Snapshot table model](https://github.com/Yuken625/iontenp/blob/main/tutorials/03_table_model.ipynb) |

The [tutorial index](https://github.com/Yuken625/iontenp/blob/main/tutorials/README.md) is the reading-order reference.

## Decision points

Use a snapshot spectrum when the plasma can be represented by one state.

Use a table model when the final analysis must vary a precomputed grid inside XSPEC. A table model trades flexibility for repeated-fit speed, so its axes, normalization convention, AtomDB version, and solver configuration must be fixed and recorded before generation.

If a result will support a publication or shared analysis, read [recorded inputs and versions](../reference/metadata-provenance.md) and [validation status and limitations](../reference/validation-status.md) before choosing acceptance criteria.
