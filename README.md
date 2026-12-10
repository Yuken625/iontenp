# iontenp

`iontenp` is a research Python package for one-zone non-equilibrium ionization
(NEI) relaxation in shock-heated, optically thin plasmas. It connects atomic-data
tables prepared from AtomDB to stiff plasma evolution, snapshot spectral
synthesis, and XSPEC additive table-model generation.

The package does not solve spatial hydrodynamics or radiative transfer. Its
primary use case is post-shock plasma in systems such as supernova remnants.

## Start here

Follow these steps from installation to a first calculation, then choose the
workflow for your research question. Terms such as ionization age, `beta`, and
prepared atomic-data tables are defined in the [glossary](./docs/reference/glossary.md).

1. [Install the package and prepare atomic data](./docs/getting-started/installation.md).
   Choose the instructions for a new AtomDB installation, an existing usable
   installation, or atomic-data tables that are already prepared.
2. [Run the minimal evolution example](./docs/getting-started/minimal-evolution.md).
   Construct a shock-derived state, evolve it, and plot the result.
3. [Choose evolution, a snapshot spectrum, or an XSPEC table](./docs/getting-started/choosing-workflow.md).
   Each guide identifies its inputs, outputs, and executable tutorial.

## Quick start

These steps set up the source, the Python environment, and AtomDB **3.1.3**
data on a machine without AtomDB. The environment `environments/iontenp.yml`
targets Linux x86_64 and also installs on macOS.
Allow several gigabytes of disk space and download time (see step 3).

1. Create the environment and install the package:

   ```bash
   git clone https://github.com/Yuken625/iontenp.git
   cd iontenp
   conda env create --file environments/iontenp.yml
   conda activate iontenp-env
   python -m pip install --no-deps .
   ```

2. Choose a persistent, writable directory for AtomDB, store it in the
   environment, and reactivate so the current shell sees it:

   ```bash
   conda env config vars set -n iontenp-env ATOMDB=/path/to/atomdb
   conda deactivate && conda activate iontenp-env
   echo "$ATOMDB"
   ```

   The stored value also reaches new shells and Jupyter kernels started from
   the environment.

3. Initialize AtomDB with the official interactive PyAtomDB setup:

   ```bash
   python -c "import pyatomdb; pyatomdb.util.initialize()"
   ```

   Enter the same directory as `$ATOMDB` when it asks for the installation
   directory, and choose the anonymous usage-statistics setting yourself. The
   initializer downloads the latest AtomDB release; if that is not 3.1.3, the
   next step downloads 3.1.3 as well, so allow disk space for both.

4. Prepare the `iontenp` atomic-data tables for AtomDB 3.1.3 and check them:

   ```bash
   iontenp atomic-data prepare atomdb:3.1.3
   iontenp atomic-data list
   ```

   `list` should show `atomdb:3.1.3	ionrec,ionpot`. The tables are stored in
   `~/iontenp-data/atomdb/3.1.3/`.
   If you skip step 3, `prepare` stops before changing files and asks you to
   run it.

With an existing usable AtomDB installation (including `userdata` and
`VERSION`), point `ATOMDB` there and skip step 3; if `iontenp atomic-data list`
already shows the entry above, skip step 4 too. See
[Installation](./docs/getting-started/installation.md) for details and
troubleshooting.

Save the following as `quickstart.py` and run `python quickstart.py`:

```python
import matplotlib.pyplot as plt
import iontenp

# 1. Prepare the plasma immediately behind a 1000 km/s shock
problem = iontenp.prepare_evolution_from_shock(
    elements=("H", "He", "O"),
    n_ion_cm3=1.0,
    v_shock_km_s=1000.0,
    atomic_data="atomdb:3.1.3",
)

# 2. Calculate its time evolution
result = iontenp.evolve(problem, t_span_s=(0.0, 5.0e14))

# 3. Inspect the result
print("final electron kT (keV):", result.kt_keV["e"][-1])
fig = iontenp.plot_evolution(result, quantity="temperature")
plt.show()
```

It runs in a few seconds once the atomic data are prepared. With AtomDB 3.1.3 it prints a final electron
temperature of about 1.15 keV and displays the electron and ion temperature
histories; close the plot window to end the script. The example uses an
H/He/O-only plasma with angr solar abundance ratios (other elements are absent),
singly ionized initial charge states, the default `beta="min"` (the minimum
initial electron heating), ionization-potential cooling, and default solver
settings. The calculation does not download data or save results.
See the [full example](./docs/getting-started/minimal-evolution.md) for its
assumptions and expected output, and the
[acceptance checks](./docs/user-guide/evolution.md#acceptance-checks) before
using a calculation in research.

At `beta="min"` the electrons start at only about 1 eV
((3/16) mₑv²) and are heated by Coulomb collisions with the much hotter ions.
The electron temperature peaks near 1.19 keV, where electrons and ions have
equilibrated, and then declines slowly: without a radiative cooling table,
ionization-potential cooling removes the ionization potential on every
ionization and does not return it on recombination, which is the
potential-energy part of the recombination radiation. Bremsstrahlung and line
cooling are not included. For a full solar composition they would cool the gas
on an ionization age of about 3×10¹⁴ cm⁻³ s at 1 keV, comparable to the end of
this run (τ ≈ 5.5×10¹⁴ cm⁻³ s); see
[ionization-potential cooling](./docs/physics-numerics/coulomb-nei-cooling.md).

### Next: a snapshot spectrum

Save the following as `spectrum.py` and run it to synthesize the optically
thin spectrum at the ionization age τ = 10¹¹ cm⁻³ s, here with iron added:

```python
import matplotlib.pyplot as plt
import numpy as np

import iontenp

problem = iontenp.prepare_evolution_from_shock(
    elements=("H", "He", "O", "Fe"),
    n_ion_cm3=1.0,
    v_shock_km_s=1000.0,
    atomic_data="atomdb:3.1.3",
)
result = iontenp.evolve(problem, t_span_s=(0.0, 1.0e12), tau_eval_cm3_s=[1.0e11])

edges_keV = np.geomspace(0.3, 8.0, 801)
spectrum = iontenp.synthesize_snapshot_spectrum(result, 1.0e11, edges_keV)
plt.loglog(spectrum.energy_centers_keV, spectrum.total / np.diff(edges_keV))
plt.xlabel("Energy (keV)")
plt.ylabel("Emissivity (photons cm$^{-3}$ s$^{-1}$ keV$^{-1}$)")
plt.show()
```

The plot shows a bremsstrahlung continuum with O and Fe L lines below 2 keV
and a weak Fe K feature near 6.5 keV. The values are volume emissivities of
the plasma, not an observed flux; see the
[spectral synthesis guide](./docs/user-guide/spectral-synthesis.md) and the
[tutorials](./tutorials/README.md), which you run with `jupyter lab` from the
repository root in the activated environment.

## Documentation

- [Documentation home](./docs/index.md)
- [Installation](./docs/getting-started/installation.md)
- [Minimal evolution quickstart](./docs/getting-started/minimal-evolution.md)
- [Workflow guide](./docs/getting-started/choosing-workflow.md)
- [Physics and numerics](./docs/physics-numerics/state-units-tau.md)
- [API reference](./docs/api/core.md)
- [Executable tutorials](./tutorials/README.md)
- [Validation scope and evidence](./docs/reference/validation-status.md)
- [Glossary](./docs/reference/glossary.md)

The published documentation is written for research users and is self-contained.
The source distribution and release repository intentionally omit internal design
notes and work-in-progress plans.

## Citing iontenp

If you use `iontenp` in research, please cite the paper in which the model was presented:

> Ohshiro, Y., Suzuki, S., Okada, Y., Suzuki, H., & Yamaguchi, H. 2024, ApJ, 976, 180, [doi:10.3847/1538-4357/ad822d](https://doi.org/10.3847/1538-4357/ad822d)

and the software release you used. `CITATION.cff` in the repository holds both, and GitHub shows them under "Cite this repository".

To reproduce the Coulomb energy exchange of that paper, set `coulomb_exchange="ohshiro2024"`. The default, `"stage_resolved"`, averages the charge factor and the Coulomb logarithm over the charge states of each species; see [Coulomb energy exchange](./docs/physics-numerics/coulomb-nei-cooling.md#coulomb-energy-exchange) for the difference.

## Scope and maturity

This is version 1.0.0, the first public stable release. Its stable workflows
are:

- one-zone Coulomb equilibration and NEI evolution;
- optional ionization-potential cooling;
- optically thin snapshot spectra;
- snapshot XSPEC additive table models;
- explicit, versioned atomic-data preparation.

The release ships benchmarks in `benchmarks/` that users can rerun. Spitzer electron–proton relaxation and PyAtomDB
constant-temperature NEI and CIE ion balance agree within their criteria.
Constant-temperature spectra were compared with XSPEC `vnei`:

- At AtomDB grid temperatures and with `multiple_ionization=True`,
  which like `vnei` includes multiple ionization, they agree within 1.4% over
  0.3–10 keV and 3.9% in every band.
- Without multiple ionization (the default) the 1–2 keV band at τ = 10¹⁰ cm⁻³ s is
  16–17% low, also at grid temperatures, so the comparison fails its 15% band
  criterion.
- Between grid temperatures the Fe K band of underionized plasma differs by up
  to 46%, so the comparison also fails there. `vnei` interpolates the AtomDB
  emissivity table linearly in temperature, iontenp (through PyAtomDB)
  log–log. In a leave-one-out test at twice the grid spacing, the linear rule
  errs by up to +440% in Fe K and the log–log rule by up to 23%, so iontenp's
  Fe K between grid temperatures is itself uncertain at that level.

For comparisons with `vnei`, use `multiple_ionization=True` and grid temperatures. The
benchmarks also check the energy budget of ionization-potential cooling, that
table rows reproduce direct spectral synthesis, and that the tables load and
evaluate in XSPEC. See
[validation status](./docs/reference/validation-status.md) for criteria,
results, and limitations.

Experimental features:

- optically thin radiative cooling, whose convergence has not been tested.

Atomic data from SPEX cannot be used in this release.

With scientific results, keep the code version, the physical and solver
settings, and the AtomDB release and checksums of the atomic-data tables.

## Reproducibility checks

The public repository includes the unit tests and documentation sources used to
check the released code. The test and documentation tools are not part of the
analysis environment; add them, then run the checks:

```bash
conda run -n iontenp-env python -m pip install --no-deps --editable .
conda run -n iontenp-env python -m pip install "pytest>=7" "sphinx>=8" "myst-parser>=4" "sphinx-book-theme>=1.1" "sphinxcontrib-mermaid>=1"
conda run -n iontenp-env python -m sphinx -b html -W --keep-going docs docs/_build/html
conda run -n iontenp-env env MPLBACKEND=Agg pytest test/unit
```

The external benchmarks are in `benchmarks/`; its README lists their
requirements and commands, and each script states its criterion.

HEASoft is used only by the XSPEC benchmark, which runs a separately installed
`xspec` executable, and for loading tables in XSPEC, not by the package or the
table-model writer. HEASP and PyXspec are not needed.
