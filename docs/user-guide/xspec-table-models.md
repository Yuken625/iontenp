# XSPEC table models

`write_snapshot_table_model` runs the evolution and spectral synthesis over a fixed `(v_shock, beta, tau)` grid, or a `(v_shock, tau)` grid at one fixed beta, then writes two additive XSPEC table files: line-like emission and continuum. Build the grid only after the physical assumptions, atomic database release, energy grid, and normalization convention are fixed.

## Build a snapshot grid

The prerequisites are those of evolution and spectral synthesis together; see
[choosing a workflow](../getting-started/choosing-workflow.md#prerequisites-and-executable-examples).
The input grids and configuration determine two `.mod` files in `output_dir`
and the build metadata. For a reduced, executable example with output checks,
follow the [table-model tutorial](https://github.com/Yuken625/iontenp/blob/main/tutorials/03_table_model.ipynb).

```python
import numpy as np

import iontenp

elements = ("H", "He", "O")
build = iontenp.write_snapshot_table_model(
    model_name="iontenp_demo",
    output_dir="products/table-model",
    elements=elements,
    n_ion_cm3=1.0,
    initial_ionization="singly_ionized",
    grid={
        "v_shock": np.array([1000.0, 1500.0]),
        "beta": np.geomspace(iontenp.beta_min(elements=elements), 1.0, 3),
        "tau": np.geomspace(1.0e9, 1.0e12, 20),
    },
    energy_edges_keV=np.geomspace(0.1, 20.0, 2001),
    t_span_s=(0.0, 5.0e14),
    atomic_data="atomdb:3.1.3",
    cache_dir="products/evolution-results",
    solver_options={"method": "Radau", "rtol": 1.0e-6, "atol": 1.0e-13},
    emission_measure_convention="apec_hydrogen",
    include_eebrems=True,
    overwrite=False,
)

print(build.output_paths)
print("beta_min:", build.beta_min)
```

The composition (`abundance_table`, `abundance`), the initial ionization, and the physics arguments (`atomic_data`, `electron_energy_losses`, `coulomb_exchange`, `multiple_ionization`) are the same as for [evolution](evolution.md#define-the-physical-problem). `solver_options` does not accept stop conditions, because every row must reach the whole $\tau$ axis. `thermal_broadening` is the same as for [spectral synthesis](spectral-synthesis.md#thermal-broadening).

`include_eebrems` defaults to `False`; the example enables electron–electron bremsstrahlung, which matters only at high electron temperature (tens of keV) and is not part of the APEC/`vnei` emissivities. The example also omits multiple ionization (the default), so it is not a `vnei`-like table; see below for the settings to use for that comparison. An `atable` is zero outside its tabulated energy range, and the redshift shifts that range, so choose `energy_edges_keV` to cover the full response energy range with margin. This is an expensive production calculation, not a quick test. Start with a reduced axis and energy grid, verify metadata and XSPEC loading, then generate the full grid from the same explicit configuration.

## Parallel builds

`workers` runs the build in worker processes. Two stages work at the same time on different `(v_shock, beta)` pairs: evolution workers solve the evolutions, and spectrum workers synthesize every tabulated $\tau$ of the evolutions they receive.

```python
build = iontenp.write_snapshot_table_model(..., workers={"evolution": 8, "spectra": 2})
```

An integer `workers=N` means `N` evolution workers and one spectrum worker. The default, `workers=None`, builds serially. The rows and their order do not depend on the number of workers; nothing is written if any row fails, and the error names the pair.

- Each spectrum worker holds the AtomDB emissivity data, about 0.9 GB for Z = 1–30. Evolution workers share one read-only copy of the rate tables.
- One spectrum worker keeps up with evolution workers while their number is at most (evolution time of one pair) / (spectrum time of one pair); for Z = 1–30 and 20 values of $\tau$, that is a few evolution workers per spectrum worker.
- The workers run linear algebra (BLAS) on one thread each. A serial build does not change the BLAS threads of your Python process, and the number of BLAS threads changes the roundoff of the solver. A parallel table and a serial table therefore differ by roundoff, typically a relative $10^{-6}$ or less (about $2\times10^{-6}$ for an O line in a small H/He/O table). To make a serial build equal a parallel one bit for bit, limit BLAS to one thread before Python starts:

  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python build_table.py
  ```

  Setting these variables inside a running Python process has no effect on a BLAS library that is already loaded.
- Parallel builds support AtomDB atomic data.

## Grid and output files

`grid` maps `"v_shock"` (km s$^{-1}$), `"tau"` (cm$^{-3}$ s), and optionally `"beta"` to strictly increasing arrays. The axis order is fixed as `v_shock`, `beta`, then `tau`; $\tau$ varies fastest in the written row order. XSPEC interpolates `v_shock` linearly and `beta` and `tau` logarithmically by default; to change one axis, give `{"values": array, "interpolation": "linear"}` or `"log"` in place of its array. A beta axis must lie within `beta_min` to 1 for the composition; compute its lower end with `iontenp.beta_min(...)` for the exact elements and abundances.

Without a `"beta"` axis, every row uses one fixed beta, `beta=` (default `"min"`), and the files have only the `v_shock` and `tau` parameters; the fixed value is written to the primary header as `BETAFIX`. Giving both a `"beta"` axis and `beta=` is an error.

For each `(v_shock, beta)` pair, the builder performs one evolution and samples all requested $\tau$ values. The tabulated $\tau$ values are passed to the evolution as `tau_eval_cm3_s`, so each snapshot state comes from the solver dense output at that exact $\tau$ rather than from linear interpolation between saved `t_eval_s` samples. Changing the $\tau$ axis therefore changes the evolution `result_id`. Each snapshot spectrum is synthesized once and split consistently into:

- a line-like table containing lines plus pseudocontinuum; and
- a continuum table.

When electron-electron bremsstrahlung is enabled, its plasma-wide contribution
is written to the continuum table's `INTPSPEC` column. It is never assigned to
an element `ADDSP_Z` column, so element scale parameters do not rescale it.
The line-like table keeps `INTPSPEC` at zero.

The files are named `<model_name>_<emission_measure_convention>_line.mod` and `<model_name>_<emission_measure_convention>_cont.mod`. Both must be kept together with their metadata and generation configuration. Changing an axis, energy edge, component definition, or output filename defines a different table.

For tables meant to be compared with XSPEC `vnei`, `vpshock`, or similar models, which include multiple ionization, pass `multiple_ionization=True`; it uses the same prepared rate table (see [single and multiple ionization use one rate table](atomic-data.md#single-and-multiple-ionization-use-one-rate-table)). How the rows still differ from `vnei` by construction is described in [validation status](../reference/validation-status.md#spectral-comparison-with-xspec-vnei).

At `beta="min"`, shocks slower than about 900 km s$^{-1}$ start with an electron temperature below the lower edge of the rate grid (0.86 eV), where rates are evaluated at the grid endpoint without a warning; see [shock compression and beta](../physics-numerics/shock-compression-beta.md). This affects the earliest phase of each row with small `v_shock` and `beta`.

Rows are computed at the supplied `n_ion_cm3`. Two-body rates make the evolution nearly self-similar in $\tau$, so a table built at 1 cm$^{-3}$ approximately describes other densities at the same $\tau$; the Coulomb logarithm and the absolute solver tolerance retain a weak density dependence, so build the table at a representative density if this matters.

`elements` defines the whole plasma: elements outside it are absent, not merely frozen. They contribute neither electrons nor emission, and the normalization density $n_\mathrm{ion,total}$ sums only over the listed elements. Use the full composition for production tables.

## Use the tables in XSPEC

The two files describe one plasma. Load both and add them with every parameter tied:

```text
XSPEC> model atable{iontenp_demo_apec_hydrogen_line.mod} + atable{iontenp_demo_apec_hydrogen_cont.mod}
```

Then link each parameter of the second component (`v_shock`, `beta` if present, `tau`, every `scale_<Z>`, the redshift, and `norm`) to the corresponding parameter of the first. Each component has its parameters in the order `v_shock`, `beta` (with a beta axis), `tau`, one `scale_<Z>` per element in the build order, `z`, and `norm`. For the demo table (H, He, O, with a beta axis) that is 8 parameters per component, so parameters 9–16 are linked to 1–8:

```text
XSPEC> newpar 9 =p1
XSPEC> newpar 10 =p2
...
XSPEC> newpar 16 =p8
```

For $N$ parameters per component, link parameter $N+i$ to parameter $i$ for $i=1,\dots,N$. Fitting only one of the files describes neither the line nor the continuum emission of a physical plasma.

| Parameter | Unit | Interpolation | Range and default |
| --- | --- | --- | --- |
| `v_shock` | km s$^{-1}$ | linear | grid limits are hard limits; initial value is the lowest grid value |
| `beta` (only with a beta axis) | dimensionless, $T_e/\langle T_i\rangle_n$ at the shock | logarithmic | `beta_min` to 1 for the grid composition; initial value is the lowest grid value |
| `tau` | cm$^{-3}$ s | logarithmic | grid limits are hard limits; initial value is the lowest grid value |
| `scale_<Z>` | dimensionless, relative to the build composition | — | frozen at 1, range 0–10; rescales emission only |
| `z` | redshift | — | added by XSPEC because the files set `REDSHIFT` |
| `norm` | see below | — | free |

The FITS `UNITS` column is left empty, so XSPEC does not display these units. The electron temperature is not a table parameter: it is the evolution's $T_e(\tau)$ for the given `v_shock` and `beta`, including Coulomb heating and the ionization-potential loss. Each row is one snapshot at a single $\tau$ whose electron temperature has evolved with $\tau$. It therefore corresponds to `gnei` (which also separates the current and the ionization-weighted temperature) more closely than to the constant-temperature `vnei`, and it is not a distribution of ionization ages as in `vpshock` or `vnpshock`. Set the initial values of `v_shock`, `beta`, and `tau` before fitting; XSPEC starts at the lowest grid corner. The interpolation column gives the defaults.

To recover $kT_e$, the mean ion temperature, or the charge states for fitted parameters, rerun the evolution for that `(v_shock, beta)` with the same plasma and physics settings and sample it at the fitted $\tau$. Fitted values between grid nodes are interpolated by XSPEC in the spectrum, so rerunning at the fitted values gives the state of that parameter set rather than of a node:

```python
problem = iontenp.prepare_evolution_from_shock(
    elements=elements, n_ion_cm3=1.0, v_shock_km_s=v_fit, beta=beta_fit,
    atomic_data="atomdb:3.1.3",
)
state = iontenp.evolve(problem, t_span_s=(0.0, 5.0e14), tau_eval_cm3_s=[tau_fit]).snapshot_at_tau(tau_fit)
print(state.kt_keV["e"], state.ion_fractions["O"])
```

Pass the same composition, initial ionization, and physics arguments as the table build.

## Emission-measure convention

The convention fixes what the XSPEC `norm` means, with $D_A$ the angular-diameter distance:

| `emission_measure_convention` | `norm` | Comparable to |
| --- | --- | --- |
| `total_ion_squared` | $\dfrac{10^{-14}}{4\pi D_A^2(1+z)^2}\displaystyle\int n_\mathrm{ion,total}^2\,dV$ | no standard XSPEC model |
| `apec_hydrogen` (default) | $\dfrac{10^{-14}}{4\pi D_A^2(1+z)^2}\displaystyle\int n_e n_H\,dV$ | `apec`, `vnei`, `vpshock` |

`apec_hydrogen` requires hydrogen in the plasma and is the convention to use when comparing emission measures or densities with other XSPEC plasma models. In that convention each tabulated bin holds

$$
S = 10^{14}\sum_Z \varepsilon_Z\,\frac{n_Z}{n_H}\quad(\text{photons cm}^3\,\text{s}^{-1}\text{ per bin}),
$$

where $\varepsilon_Z=j_Z/(n_en_Z)$ is the photon emissivity of element $Z$ per electron and element density at the snapshot. Electron–electron bremsstrahlung, which scales with $n_e^2$, enters the continuum table with $n_e/n_H$ in place of $n_Z/n_H$. The product `norm` $\times S$ is the photon flux in photons cm$^{-2}$ s$^{-1}$ per bin. A `total_ion_squared` norm converts to the hydrogen convention by multiplying by $n_en_H/n_\mathrm{ion,total}^2$ evaluated at the snapshot; $n_e$ changes with $\tau$, so the factor differs between rows. Each file records the exact definition in its `norm_definition` metadata.

Element `scale_Z` parameters linearly rescale precomputed emissivity components relative to the composition used to build the table (the solar table times `abundance`), not relative to solar abundances as in `vnei`. They are not self-consistent abundance changes: they do not recompute electron density, ionization history, Coulomb exchange, or cooling. If abundance feedback matters, regenerate the evolution and table for the new composition.

## Writer and XSPEC checks

The built-in writer uses Astropy. HEASP and PyXspec are not needed to create the files. In the target analysis environment, separately verify that XSPEC or PyXspec loads both files, exposes the expected axes, and evaluates the model at grid nodes and interpolated points; [`benchmarks/07_xspec_table_load.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/07_xspec_table_load.ipynb) does this for a small table with a separately installed HEASoft.

The writer stores model fluxes only. The OGIP table-model format allows an optional flux-error array alongside each tabulated spectrum, but iontenp does not write one, so the files carry no estimate of model uncertainty (atomic data, emissivity temperature interpolation, or time sampling). Statistical or systematic uncertainty models must be supplied by the analysis rather than inferred from these files.

## Reproducibility checks

- Pin one run-level atomic-data release explicitly.
- Preserve the exact shock, beta (axis or fixed value), tau, and energy axes.
- Confirm every requested $\tau$ is covered by its evolution run.
- Preserve solver, physics, abundance, broadening, and emission-measure settings.
- Do not silently overwrite an existing model; compare metadata before using `overwrite=True`.
- Validate row count against the full grid shape and load the final files in the intended XSPEC environment.
