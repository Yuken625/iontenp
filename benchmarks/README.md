# Benchmarks

These notebooks are the evidence for the claims of the release that users can
check themselves. Each one is self-contained and can be run independently to
answer one question: it states the question, the reference or relation checked,
and the acceptance criterion at the top, shows the comparison as figures and a
table, and ends with a cell that fails if the criterion is not met. Results of
past runs and their interpretation are summarized in
[validation status](../docs/reference/validation-status.md).

## Evolution

| Notebook | Reference / relation checked | Requirements | Time |
| --- | --- | --- | --- |
| `01_spitzer_equilibration.ipynb` | Spitzer (1962) eq. 5-31 two-temperature equilibration law: closed-form analytical solution of Masai (1994, eq. 5) for constant $\ln\Lambda = 33$, and independent quadrature for temperature-dependent `stage_resolved` $\ln\Lambda$ | `iontenp-env` | 10 s |
| `02_pyatomdb_ion_balance.ipynb` | PyAtomDB `apec.return_ionbal` constant-temperature NEI and CIE ion balance | `iontenp-env`; single- and multiple-ionization tables for AtomDB 3.1.3 | 8 min |
| `03_ip_cooling_energy_budget.ipynb` | Thermal energy plus the integrated ionization-potential loss stays constant | `iontenp-env`; single-ionization tables | 1 min |

## Spectral synthesis

| Notebook | Reference / relation checked | Requirements | Time |
| --- | --- | --- | --- |
| `04_xspec_vnei_comparison.ipynb` | XSPEC `vnei` spectra (`NEIVERS 3.1.3`, `abund angr`), off and on the AtomDB temperature grid | `iontenp-env`; a separate HEASoft installation (recorded run: XSPEC 12.15.1); multiple-ionization tables; AtomDB 3.1.3 NEI emissivity files | 4 min |
| `05_atomdb_temperature_interpolation.ipynb` | AtomDB 3.1.3 NEI emissivity grid itself (leave-one-out prediction of grid nodes with four interpolation rules) | `iontenp-env`; AtomDB 3.1.3 NEI emissivity files (`apec_v3.1.3_nei_line.fits`, `apec_v3.1.3_nei_comp.fits`) | 10 s |

`05_atomdb_temperature_interpolation.ipynb` measures the reference data rather
than iontenp; it fails only on non-finite values.

## XSPEC table models

| Notebook | Reference / relation checked | Requirements | Time |
| --- | --- | --- | --- |
| `06_table_reconstruction.ipynb` | Table rows reproduce direct spectral synthesis for both emission-measure conventions | `iontenp-env`; single-ionization tables | 10 s |
| `07_xspec_table_load.ipynb` | Written tables load as XSPEC `atable`, link, and interpolate as intended | `iontenp-env`; single-ionization tables; a separate HEASoft installation (recorded run: XSPEC 12.15.1) | 10 s |

## Running them

The notebooks use the tables prepared during
[installation](../docs/getting-started/installation.md); single- and
multiple-ionization runs read the same rate table (see
[atomic data](../docs/user-guide/atomic-data.md#single-and-multiple-ionization-use-one-rate-table)).
Benchmarks with radiative cooling also need its table:

```bash
conda run -n iontenp-env iontenp atomic-data prepare atomdb:3.1.3 --cooling
```

Open the notebooks in Jupyter, or run them from the repository root:

```bash
conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/01_spitzer_equilibration.ipynb
conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/02_pyatomdb_ion_balance.ipynb
conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/03_ip_cooling_energy_budget.ipynb
conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/05_atomdb_temperature_interpolation.ipynb
conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/06_table_reconstruction.ipynb
```

The executed copies, and the tables written by `06_table_reconstruction.ipynb`, go
to `benchmarks/output/`, which Git ignores.

### The XSPEC notebooks

HEASoft is not an iontenp dependency and is not installed into `iontenp-env`.
`04_xspec_vnei_comparison.ipynb` and `07_xspec_table_load.ipynb` run the `xspec`
executable of an existing HEASoft installation in a subprocess through
`_xspec_cli.py`, which sources that installation's `headas-init.sh` for the
subprocess only, so PyXspec is not needed. Set `HEADAS` to the HEASoft root (the
directory that contains `headas-init.sh` and `bin/xspec`):

```bash
HEADAS=/path/to/heasoft conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/04_xspec_vnei_comparison.ipynb
HEADAS=/path/to/heasoft conda run -n iontenp-env jupyter nbconvert --to notebook --execute --output-dir benchmarks/output benchmarks/07_xspec_table_load.ipynb
```

Without `HEADAS` these notebooks stop in their first code cell with a message
that the check was not executed. Each notebook evaluates all its models in one
XSPEC session; the helper reads back every parameter it sets and fails if one
differs from the request. XSPEC prints model values with ten significant digits,
which limits the agreement these notebooks can show to about 1e-9.

The benchmarks verify the implementation against these references and
relations; they do not establish the correctness of the reference physics or
atomic data themselves.
