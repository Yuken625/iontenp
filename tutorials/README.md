# Tutorials

Three notebooks walk through what iontenp does, in order. Each has a Japanese
copy next to it (`*.ja.ipynb`, see [README.ja.md](./README.ja.md)) with the same code.

1. [Evolve a shock-heated plasma](./01_evolution.ipynb): prepare the plasma
   behind a shock with `prepare_evolution_from_shock(...)`, evolve it with
   `evolve(...)`, and plot its temperatures and ionization against the
   ionization age.
2. [Synthesize a snapshot spectrum](./02_snapshot_spectrum.ipynb): the
   optically thin spectrum of an evolved plasma at one ionization age.
3. [Build an XSPEC table model](./03_table_model.ipynb): line and continuum
   tables over shock speed and ionization age, and how to load them in XSPEC.

## Before you run them

Follow the [installation guide](../docs/getting-started/installation.md),
including the preparation of the AtomDB 3.1.3 atomic data. Run the notebooks
from the repository root in the `iontenp-env` environment. If the atomic data
are not prepared, the first cell that runs a calculation stops with an error
that names the `iontenp atomic-data prepare` command to run.

## After the tutorials

- The [user guide](../docs/user-guide/evolution.md) covers the options the
  tutorials leave out: starting from given temperatures, abundances, the
  physics and solver options, and caching results.
- The [physics and numerics pages](../docs/physics-numerics/state-units-tau.md)
  describe the model, the state variables, and the units.
- Before using results in research, read the
  [validation status and limitations](../docs/reference/validation-status.md).
  The tutorials are worked examples; their grids and settings are not
  convergence studies or production defaults.
