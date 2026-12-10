# Installation

## Obtain the source and choose a working directory

With Git and conda available, clone the release repository into a working
location of your choice and enter its root:

```bash
git clone https://github.com/Yuken625/iontenp.git
cd iontenp
```

If you already have a source checkout or extracted source distribution, enter
that directory instead. All relative paths below are relative to this root,
which contains `pyproject.toml`, `environments/`, and `tutorials/`.
Record the source revision (for a Git checkout, `git rev-parse HEAD`) with research
outputs.

## Install the package

The environment targets Python 3.12 on Linux x86_64 and also installs on macOS;
the validation evidence for this release was produced on Linux x86_64 and macOS arm64. The conda
specification `environments/iontenp.yml` includes the scientific and notebook stacks. Install
the local package without replacing compiled conda packages:

```bash
conda env create --file environments/iontenp.yml
conda activate iontenp-env
python -m pip install --no-deps .
python -c "from importlib.metadata import version; print(version('iontenp'))"
```

If the `iontenp-env` environment already exists, activate and verify it rather
than repeating `conda env create`. All commands on this page run in the
activated environment.

## Prepare the atomic data

A calculation needs two kinds of atomic data:

- the AtomDB files, read through PyAtomDB, which provide the rate fits and the
  line and continuum emissivities; and
- tables that `iontenp atomic-data prepare` evaluates from those files: the
  ionization and recombination rate coefficients on a temperature grid, the
  ionization potentials, and optionally the radiative cooling rates. They are
  stored with a record of their AtomDB version and SHA-256 checksums.

Neither is bundled with the package. The steps below prepare both for AtomDB
3.1.3, the release used by the examples. If you already use AtomDB, follow the
same steps with the path of your installation; step 2 is then skipped.

### 1. Set `ATOMDB`

Choose a persistent, writable directory (or your existing AtomDB directory)
and store its path in the environment:

```bash
conda env config vars set -n iontenp-env ATOMDB=/path/to/atomdb
conda deactivate && conda activate iontenp-env
echo "$ATOMDB"
```

`conda env config vars set` stores the value in the environment, so new
terminals and Jupyter kernels started from it see `ATOMDB`; the reactivation
applies it to the current shell. A calculation that cannot find AtomDB stops
with an error before it starts.

### 2. Initialize a new AtomDB directory

Skip this step if the directory already contains the `userdata` and `VERSION`
files that PyAtomDB initialization creates.

Plan for disk space and download time before starting. One AtomDB release with
its emissivity files occupies several gigabytes (the AtomDB 3.1.3 NEI line file
alone is about 450 MB), and the tables that `iontenp` prepares for 3.1.3 occupy
about 60 MB. The official initializer downloads the *latest* AtomDB release; if
that is not 3.1.3, step 3 downloads 3.1.3 as well, so allow space for two
releases (the unused one can be removed afterwards).

Run the official interactive PyAtomDB setup (PyAtomDB is provided by the
environment above):

```bash
python -c "import pyatomdb; pyatomdb.util.initialize()"
```

When the initializer asks for the installation directory, enter the same path as
`$ATOMDB`. Choose the anonymous usage-statistics setting yourself; `iontenp`
never makes this choice. The initializer's non-interactive mode cannot select
these settings independently, so initialize interactively even if later steps
run in batch jobs.

### 3. Prepare the tables for AtomDB 3.1.3

```bash
iontenp atomic-data prepare atomdb:3.1.3
iontenp atomic-data list
```

`list` should show

```text
atomdb:3.1.3	ionrec,ionpot
```

that is, the ionization and recombination rate coefficients and the ionization
potentials for AtomDB 3.1.3, stored in `~/iontenp-data/atomdb/3.1.3/`. If this
line is already present, `prepare` is not needed. Preparation can download AtomDB 3.1.3 and make it the active release
of the directory; check the active release afterwards if the directory is
shared with other analyses. Calculations never download or prepare data
themselves.

Radiative cooling (experimental) and a storage location other than
`~/iontenp-data` need additional options; see
[atomic data](../user-guide/atomic-data.md). If a step fails, see
[troubleshooting](../user-guide/troubleshooting.md).

## Verify and run

```bash
python -c "from importlib.metadata import version; import iontenp, numpy, scipy, pyatomdb; print(version('iontenp'))"
iontenp atomic-data list
ls $ATOMDB/apec_v3.1.3_line.fits $ATOMDB/apec_v3.1.3_nei_line.fits
```

The last command checks the AtomDB emissivity files that snapshot spectra need.
Retain the package version, the AtomDB version, and the checksum record of the
prepared tables with research outputs; see
[recorded inputs and versions](../reference/metadata-provenance.md).
Continue to the [minimal evolution calculation](minimal-evolution.md), then
[choose a workflow](choosing-workflow.md). To run notebooks, start `jupyter lab`
from the repository root in this environment and select its Python kernel;
[tutorials](https://github.com/Yuken625/iontenp/blob/main/tutorials/README.md) gives the reading order.

## Optional output dependencies

XSPEC table-model files are written with Astropy and do not require HEASoft,
HEASP, or PyXspec. Loading the generated files in XSPEC is a separate validation
step in the target analysis environment, not a requirement for construction;
the benchmark `benchmarks/07_xspec_table_load.ipynb` does it with a separately
installed HEASoft.
