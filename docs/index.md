# iontenp

`iontenp` models the one-zone, non-equilibrium relaxation of a shock-heated plasma. It evolves species energy densities and ion fractions, then uses those snapshots to synthesize optically thin spectra or XSPEC additive table models.

The code is intended for research workflows in which the downstream plasma history is prescribed rather than solved hydrodynamically. Its main capabilities are:

- Coulomb thermal equilibration between electrons and ions;
- a collisional ionization and recombination network;
- optional ionization-potential cooling and experimental radiative cooling;
- snapshot spectral synthesis with AtomDB emissivities; and
- snapshot XSPEC table-model generation.

`iontenp` does not solve spatial hydrodynamics, radiative transfer, or an instrument response.

## Start here

1. [Installation](getting-started/installation.md): obtain the source and set up Python, then follow the path for new AtomDB data, existing AtomDB data, or atomic-data tables that are already prepared.
2. [Minimal evolution quickstart](getting-started/minimal-evolution.md): construct a shock-derived state, prepare evolution from it, and run and plot a one-zone calculation.
3. [Choosing a workflow](getting-started/choosing-workflow.md): select evolution, a snapshot spectrum, or an XSPEC table and continue to its guide and executable tutorial.

## User guides

- [Evolution](user-guide/evolution.md)
- [Spectral synthesis](user-guide/spectral-synthesis.md)
- [XSPEC table models](user-guide/xspec-table-models.md)
- [Atomic data](user-guide/atomic-data.md)
- [Visualization and result interpretation](user-guide/visualization-results.md)
- [Troubleshooting](user-guide/troubleshooting.md)

## Scientific and operational reference

Read [state, units, and ionization age](physics-numerics/state-units-tau.md) before interpreting a result. The remaining [physics and numerics](physics-numerics/index.md) pages state the approximations and solver behavior. The [reference](reference/index.md) pages cover configuration, commands, recorded inputs and versions, the prepared atomic-data files, and current validation limits. Generated signatures are available in the [API reference](api/index.md).

## Citing iontenp

If you use `iontenp` in research, please cite the paper in which the model was presented:

> Ohshiro, Y., Suzuki, S., Okada, Y., Suzuki, H., & Yamaguchi, H. 2024, ApJ, 976, 180, [doi:10.3847/1538-4357/ad822d](https://doi.org/10.3847/1538-4357/ad822d)

and the software release you used. `CITATION.cff` in the repository holds both, and GitHub shows them under "Cite this repository".

To reproduce the Coulomb energy exchange of that paper, set `coulomb_exchange="ohshiro2024"`. The default, `"stage_resolved"`, averages the charge factor and the Coulomb logarithm over the charge states of each species; see [Coulomb energy exchange](physics-numerics/coulomb-nei-cooling.md#coulomb-energy-exchange) for the difference.

## Stability

This is version 1.0.0 (the first public stable release). Its stable interfaces are the public functions for evolution, spectral synthesis, and table models and the result objects they return. Radiative cooling is experimental. See [validation status](reference/validation-status.md) for the evidence and known limitations. Research conclusions should be accompanied by the exact code version, AtomDB version, solver and physics configuration, and the validation checks appropriate to the calculation.

```{toctree}
:hidden:

getting-started/index
user-guide/index
physics-numerics/index
reference/index
api/index
```
