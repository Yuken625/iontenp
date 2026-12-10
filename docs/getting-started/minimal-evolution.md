# Minimal evolution quickstart

## Before you start

Complete [installation](installation.md), set `ATOMDB`, and prepare AtomDB 3.1.3 without radiative cooling. The example below follows the plasma behind a 1000 km/s shock, prints the final electron temperature, and plots the temperatures against ionization age. It takes a few seconds once the atomic data are prepared and writes no files.

## Run from a clean process

From the repository root, activate `iontenp-env` as described in Installation.
Save the block below as `minimal_evolution.py` in your working directory and run
`python minimal_evolution.py` (or paste it into a fresh Python session).
It does not download or prepare atomic data. The atomic data are named
explicitly; every other setting uses its default.

The workflow has three steps: prepare the plasma immediately behind the shock,
evolve it, and inspect the result. Preparation resolves the composition, the
post-shock temperatures, and the initial charge states internally.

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

This example follows one plasma zone immediately behind the shock, with no
spatial hydrodynamics, radiation transport, or detector response. It uses an H/He/O-only plasma with `angr` solar abundance ratios
(other elements are absent), singly ionized initial charge states, Coulomb exchange and ionization-potential cooling, with radiative
cooling disabled. The default `beta="min"` selects minimum initial electron heating (see [shock compression and beta](../physics-numerics/shock-compression-beta.md)): the electrons start at $kT_e=\tfrac{3}{16}m_ev^2\approx1$ eV for 1000 km s$^{-1}$ and are heated by Coulomb collisions with the hotter ions. Output
times and solver settings use the defaults (1000 output times, logarithmically
spaced; see [numerical integration](../physics-numerics/numerical-integration.md#error-tolerances));
setting `t_eval_s` is optional.

With AtomDB 3.1.3 the script prints a final electron temperature of about 1.154 keV
and draws this figure (`plt.show()` waits until you close the window):

![Electron, H, He, and O temperatures against ionization age](figures/minimal_evolution_temperature.png)

After equilibration the temperature declines slowly because ionization-potential
cooling without radiative cooling also removes the potential-energy part of the
recombination radiation (see [ionization-potential cooling](../physics-numerics/coulomb-nei-cooling.md#ionization-potential-cooling)).

## Use the result

Every history in `result` is a NumPy array sampled on `result.t_s` (s), here 1000 output
times. Species quantities are dictionaries keyed by `"e"` and the element symbols:

- `result.kt_keV["O"]` and `result.density_cm3["e"]`: temperature (keV) and number density (cm$^{-3}$);
- `result.ion_fractions["O"]`: shape `(1000, 9)`, where column $q$ is the fraction of O$^{q+}$
  (column 0 is neutral);
- `result.tau_cm3_s`: ionization age (cm$^{-3}$ s) at each output time.

To plot these columns, one curve per charge $q$, add to the script:

```python
fig = iontenp.plot_evolution(
    result, quantity="ion_fraction", elements=("O",)
)
plt.show()
```

![Oxygen charge-state fractions against ionization age](figures/minimal_evolution_o_ion_fractions.png)

For example, `result.ion_fractions["O"][-1, 7]` is the O$^{7+}$ fraction at the end of the run.
See [visualization](../user-guide/visualization-results.md) for element selection and figure saving.

Both figures use $\tau$ as their horizontal axis because it is accumulated from the evolving
electron density, $\int n_e\,dt$; it is not generally a constant density times $t$, so convert
between $t$ and $\tau$ with `result.t_s` and `result.tau_cm3_s` rather than by dividing by a density.

A successful run is not a checked result; before using a calculation in research, go through the [acceptance checks](../user-guide/evolution.md#acceptance-checks).

Continue with [visualization and result interpretation](../user-guide/visualization-results.md), or synthesize a spectrum with the [spectral guide](../user-guide/spectral-synthesis.md).
For a worked notebook, follow [the evolution tutorial](https://github.com/Yuken625/iontenp/blob/main/tutorials/01_evolution.ipynb).
For other goals, use [workflow selection](choosing-workflow.md).
