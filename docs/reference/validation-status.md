# Validation status and limitations

Validation is conditional on the exact code, atomic data, solver, writer, and optional-runtime environment. This page describes the evidence for version 1.0.0 and the benchmarks shipped with it. It is not a certification of every scientific configuration.

## Evidence

Each row states the claim, its acceptance criterion as coded, and the recorded outcome. Rows marked *shipped* link the benchmark notebook that reproduces the result; each ends with a cell that fails when its criterion is not met, and executed copies are not committed, so rerun the notebook to inspect the numbers. Rows marked *internal* summarize checks kept in the development repository; they are not part of the release. Unless noted, results were produced with AtomDB 3.1.3, PyAtomDB 1.1.0, and SciPy 1.17.1 on Linux x86_64 (the target platform) and on macOS arm64, with the same outcomes on both; where a value differs between the two at roundoff level, the larger is given. The benchmarks set their own tight solver tolerances (for example `rtol=1e-8`, `atol=1e-30`).

| Claim | Evidence | Criterion | Result |
| --- | --- | --- | --- |
| The Coulomb exchange implementation and solver reproduce Spitzer's two-temperature equilibration law (implementation verification; the logarithm itself is not independently validated) | Shipped: [`benchmarks/01_spitzer_equilibration.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/01_spitzer_equilibration.ipynb) | $T_e(t)$ within $10^{-6}$ of the initial temperature gap of Masai (1994, eq. 5) for constant $\ln\Lambda = 33$ and of an independent quadrature for `stage_resolved` $\ln\Lambda$; energy conserved to $10^{-12}$; Masai eq. (5) vs quadrature within $10^{-11}$ | Pass: max $1.6\times10^{-11}$ ($1.5\times10^{-11}$ prescribed, $1.6\times10^{-11}$ `stage_resolved`); $T_e+T_i$ conserved to $3.4\times10^{-15}$; Masai eq. (5) vs quadrature max $1.4\times10^{-14}$ |
| Constant-temperature NEI and CIE charge states match PyAtomDB | Shipped: [`benchmarks/02_pyatomdb_ion_balance.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/02_pyatomdb_ion_balance.ipynb) | $\lvert\Delta f\rvert\le0.01$ for O and Fe at 0.3, 1, 3 keV, $\tau=10^9$–$10^{12}$ and CIE, against `return_ionbal` with the matching multiple-ionization setting. Both use the same AtomDB rates, so this checks the rate network and solver, not the atomic data | Pass: max $3.3\times10^{-6}$ with and without multiple ionization |
| Ionization-potential cooling conserves thermal energy plus the integrated ionization loss | Shipped: [`benchmarks/03_ip_cooling_energy_budget.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/03_ip_cooling_energy_budget.ipynb) | Per case: closure $\le10^{-3}$ of the ionization loss; loss rate $\ge0$; fraction sums within $10^{-7}$ | Pass for 16 shock, tolerance, and Jacobian cases: closure $\le1.0\times10^{-7}$ of the total energy (at most $4.6\times10^{-5}$ of the loss). This checks the source-term wiring and diagnostic, not the atomic data |
| Constant-temperature NEI spectra match XSPEC `vnei` | Shipped: [`benchmarks/04_xspec_vnei_comparison.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/04_xspec_vnei_comparison.ipynb) | Per case: 0.3–10 keV photon flux within 5% and each band within 15% (fixed before the first run) | **Fails** in two ways. Between AtomDB grid temperatures, Fe K of underionized plasma differs by up to −46% ($\tau\le10^{11}$ cm$^{-3}$ s, $kT\le1$ keV) with and without multiple ionization. Without multiple ionization (the default), the 1–2 keV band at $\tau=10^{10}$ cm$^{-3}$ s is 16–17% low, also at grid temperatures. Passes with multiple ionization at grid temperatures: within 1.4% in total and 3.9% in every band (Fe K within 0.2%). See the tables below |
| The off-grid Fe K difference comes from the temperature interpolation rule, not from the atomic data | Shipped: same notebook | Per off-grid case: Fe L and Fe K of PyAtomDB's `NEISession`, evaluated with each XSPEC interpolation rule, within 1% of `vnei` run with the same setting. This criterion was added after the first run had shown the Fe K failures | Pass: within 0.5%. This compares the two reference codes; it does not test iontenp. The script's exit status combines it with the grid-temperature cases with multiple ionization above and does not include the original criterion for the other cases, which the report still records |
| Temperature interpolation error of the AtomDB NEI emissivity grid | Shipped: [`benchmarks/05_atomdb_temperature_interpolation.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/05_atomdb_temperature_interpolation.ipynb) | Characterization only: leave-one-out prediction of a grid node from its two neighbours (twice the grid spacing) for four interpolation rules | For grid nodes at 0.54–2.7 keV the rule iontenp uses (log–log) is within 3.3% for O VII/VIII and Fe L, 4% for 2–5 keV, and 23% for Fe K; linear-in-$T$ interpolation (the `vnei` default) is off by up to +440% in Fe K. At the 0.27 keV node, where Fe K is $10^5$ times weaker than at 0.54 keV, log–log errs by up to 78% in Fe K. See below |
| Table rows reproduce direct spectral synthesis | Shipped: [`benchmarks/06_table_reconstruction.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/06_table_reconstruction.ipynb) | Relative difference $\le5\times10^{-6}$ for both emission-measure conventions | Pass: line and continuum identical after float32 storage; physical total within $6\times10^{-8}$ |
| Written tables load and evaluate in XSPEC | Shipped: [`benchmarks/07_xspec_table_load.ipynb`](https://github.com/Yuken625/iontenp/blob/main/benchmarks/07_xspec_table_load.ipynb) | Both tables load as `atable` with the expected parameters; the linked line + continuum sum equals the components at an off-node point to $10^{-6}$; linear `v_shock` interpolation matches the node mean to $10^{-5}$ | Pass with XSPEC 12.15.1: sum and interpolation within $6\times10^{-10}$, the precision of the values XSPEC prints. An earlier check through PyXspec 2.1.5 gave an exact sum and interpolation to $10^{-16}$ |
| Analytic and numerical Jacobian modes agree | Shipped: [`test/unit/test_evolution_analytic_jacobian.py`](https://github.com/Yuken625/iontenp/blob/main/test/unit/test_evolution_analytic_jacobian.py) | Block-wise relative difference to central differences below $10^{-5}$ | Pass with and without multiple ionization, without cooling, with ionization-potential cooling, and with radiative cooling |
| Solver options give consistent histories | Internal solver comparison | One H/He/O shock case solved with Radau with the analytic Jacobian at the default `rtol=1e-6, atol=1e-13` and at `rtol=3e-7, atol=3e-14`: maximum relative $kT_e$ difference $<2\times10^{-3}$ and maximum O fraction difference $<10^{-4}$ over the history | Pass: $1.8\times10^{-6}$ and $1.2\times10^{-6}$. Only one case and one tolerance step are compared, so this is not a convergence study of the default settings |

### Spectral comparison with XSPEC `vnei`

The benchmark compares direct snapshot spectra with `vnei` at equal, constant electron and ion temperatures, starting from neutral gas, without ionization-potential cooling. An iontenp table row differs from `vnei` by construction: its electron temperature evolves with $\tau$ (Coulomb heating and the ionization-potential loss), its default initial state is singly ionized, and between AtomDB grid temperatures its emissivity is interpolated log–log rather than linearly.

Relative difference of iontenp from `vnei` (%). Each case is evaluated at the requested temperature (off grid) and at the nearest temperature of the AtomDB 3.1.3 NEI emissivity grid (grid node), which is spaced by 0.1 dex. Bold values exceed the 15% band criterion.

| `multiple_ionization` | Temperature | kT (keV) | $\tau$ (cm$^{-3}$ s) | 0.3–10 keV | O VII/VIII | Fe L | 1–2 keV | 2–5 keV | Fe K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `False` | off grid | 0.5 | $10^{10}$ | −2.1 | −0.2 | −9.0 | **−17.0** | −8.7 | **−46.4** |
| `False` | grid node | 0.5437 | $10^{10}$ | −2.1 | −0.2 | −8.8 | **−16.3** | −1.0 | −0.9 |
| `False` | off grid | 1 | $10^{10}$ | −2.3 | +0.1 | −8.0 | **−17.2** | −3.5 | **−18.5** |
| `False` | grid node | 1.085 | $10^{10}$ | −2.3 | +0.2 | −7.8 | **−17.1** | −1.6 | −1.7 |
| `False` | off grid | 1 | $10^{11}$ | −0.9 | −0.4 | −0.6 | −3.4 | −4.4 | −14.2 |
| `False` | grid node | 1.085 | $10^{11}$ | −0.7 | −0.1 | −0.4 | −3.3 | −2.8 | −1.0 |
| `False` | off grid | 3 | $10^{11}$ | +0.1 | −0.3 | +1.8 | +0.5 | −2.1 | −2.7 |
| `False` | grid node | 2.725 | $10^{11}$ | +0.3 | −0.1 | +1.8 | +0.3 | −2.2 | −1.8 |
| `False` | off grid | 3 | $10^{12}$ | −0.5 | −0.3 | −0.5 | −0.6 | −0.7 | −0.7 |
| `False` | grid node | 2.725 | $10^{12}$ | −0.4 | −0.2 | −0.4 | −0.5 | −0.9 | −0.2 |
| `True` | off grid | 0.5 | $10^{10}$ | −1.0 | −0.3 | −1.0 | −5.3 | −8.5 | **−46.0** |
| `True` | grid node | 0.5437 | $10^{10}$ | −0.9 | −0.3 | −0.6 | −3.9 | −0.8 | −0.2 |
| `True` | off grid | 1 | $10^{10}$ | −0.8 | −0.3 | −0.6 | −3.7 | −3.0 | **−17.5** |
| `True` | grid node | 1.085 | $10^{10}$ | −0.8 | −0.3 | −0.7 | −3.8 | −1.1 | −0.0 |
| `True` | off grid | 1 | $10^{11}$ | −1.3 | −0.6 | −1.2 | −2.9 | −4.3 | −13.5 |
| `True` | grid node | 1.085 | $10^{11}$ | −1.2 | −0.4 | −1.1 | −2.8 | −2.8 | −0.2 |
| `True` | off grid | 3 | $10^{11}$ | −1.6 | −0.6 | −1.4 | −1.8 | −2.0 | −1.0 |
| `True` | grid node | 2.725 | $10^{11}$ | −1.4 | −0.3 | −1.0 | −1.6 | −2.2 | −0.2 |
| `True` | off grid | 3 | $10^{12}$ | −0.5 | −0.3 | −0.6 | −0.6 | −0.7 | −0.7 |
| `True` | grid node | 2.725 | $10^{12}$ | −0.4 | −0.2 | −0.4 | −0.5 | −0.9 | −0.2 |

`vnei` includes multiple ionization, so `multiple_ionization=True` is the like-for-like setting; without it iontenp underestimates the 1–2 keV band and Fe L at $\tau=10^{10}$ at every temperature.

Iontenp and `vnei` read the same AtomDB 3.1.3 NEI line and pseudocontinuum emissivities, so the off-grid Fe K differences are not differences of atomic data or ion balance. We attribute them to the rule used to interpolate the per-ion emissivity between neighbouring grid temperatures; the rules are defined in [temperature interpolation of emissivities](../physics-numerics/broadening-normalization.md#temperature-interpolation-of-emissivities). XSPEC `vnei` interpolates linearly by default; iontenp uses PyAtomDB's log–log rule. The attribution is an inference. The benchmark shows that PyAtomDB evaluated with each XSPEC rule reproduces `vnei` (table below), and the off-grid Fe K differences of iontenp are close to those of PyAtomDB's log–log rule (−46.4% against −48.1% at 0.5 keV and $10^{10}$ cm$^{-3}$ s, −18.5% against −18.5% at 1 keV and $10^{10}$, −14.2% against −9.3% at 1 keV and $10^{11}$). Iontenp has not been compared with PyAtomDB `NEISession` directly, and the remaining 5-point difference at 1 keV and $10^{11}$ cm$^{-3}$ s is not explained.

These rules were identified in XSPEC 12.15.1 and PyAtomDB 1.1.0. The working setting is `APECLOGTINTERP` (with a T). The XSPEC manual spells it `APECLOGINTERP`, and that spelling has no effect on `vnei` in XSPEC 12.15.1. No XSPEC setting interpolates the emissivity logarithmically. Evaluated with each XSPEC rule, PyAtomDB's Fe spectrum reproduces the Fe part of `vnei` run with the same rule:

| kT (keV) | $\tau$ (cm$^{-3}$ s) | Fe K, log–log vs `vnei` | Fe K, linear vs `vnei` | Fe K, log-$T$ weight vs `vnei` with `APECLOGTINTERP yes` |
| --- | --- | --- | --- | --- |
| 0.5 | $10^{10}$ | −48.1 | +0.0 | +0.0 |
| 1 | $10^{10}$ | −18.5 | +0.5 | +0.5 |
| 1 | $10^{11}$ | −9.3 | +0.3 | +0.3 |
| 3 | $10^{11}$ | −0.8 | −0.0 | −0.0 |
| 3 | $10^{12}$ | −0.3 | −0.0 | −0.0 |

To measure which rule is closer to the tabulated values, `05_atomdb_temperature_interpolation.ipynb` removes one grid node, predicts it from its two neighbours with the node's own ion population, and compares with the tabulated node value. Maximum relative error over Fe and O at grid nodes of 0.54–2.7 keV and $\tau=10^{10}$–$10^{12}$ cm$^{-3}$ s:

| Band | linear | log-$T$ weight, linear mixture | log–log | log–inverse-$T$ |
| --- | --- | --- | --- | --- |
| O VII/VIII 0.55–0.68 keV | 2.9% | 1.0% | 2.5% | 0.4% |
| Fe L 0.7–1.2 keV | 3.2% | 1.1% | 3.2% | 0.6% |
| 2–5 keV | 9.2% | 17% | 3.9% | 3.5% |
| Fe K 6.3–7.0 keV | 443% | 513% | 23% | 17% |

At the 0.27 keV node the same test gives, for Fe K, errors of +2800% to +4300% (linear), +3200% to +4900% (log-$T$ weight), −41% to −78% (log–log), and up to −56% (log–inverse-$T$); Fe L and O VII/VIII stay within 10% for all rules and 2–5 keV within 13% for the logarithmic rules. Fe K emission there is five orders of magnitude weaker than at 0.54 keV, so these errors matter only where such faint Fe K is analysed.

This test uses twice the grid spacing. For a smooth emissivity the error at the actual spacing should be about four times smaller, which is an inference and has not been tested; the true emissivity between grid nodes would require a direct atomic calculation at those temperatures. Within these limits, the linear rules of `vnei` strongly overestimate Fe K between grid temperatures of underionized plasma, while the log–log rule used by iontenp underestimates it by up to about 23% at twice the spacing. The log–inverse-$T$ rule is best for the ionizing Fe K cases (within 10% at $\tau\le10^{11}$ cm$^{-3}$ s) but not universally: at $\tau=10^{12}$ cm$^{-3}$ s, where recombination contributes, its Fe K error reaches 17% against 5% for log–log. Iontenp keeps the log–log rule.

## Covered behavior

The automated test suite covers the state and result objects, evolution configuration and API behavior, charge-state rates and cooling connections, spectral decomposition and normalization, thermal broadening, table-grid construction, Astropy FITS writing, and visualization helpers.

A particular run additionally needs the [acceptance checks](../user-guide/evolution.md#acceptance-checks) of the evolution guide.

## Known constraints

- The evolution model is one-zone. It does not solve hydrodynamics, spatial advection, radiative transfer, or instrument response.
- Without radiative cooling, ionization-potential cooling removes the recombination potential energy but no other radiative loss, so the electron temperature of an equilibrated plasma declines slowly. The omitted bremsstrahlung and line losses cool a solar-composition plasma at 1 keV on $\tau\approx3\times10^{14}$ cm$^{-3}$ s; see [ionization-potential cooling](../physics-numerics/coulomb-nei-cooling.md#ionization-potential-cooling).
- Convergence with respect to solver tolerances has been checked only for one case and one tolerance step (above). Run the [tolerance study](../physics-numerics/numerical-integration.md#convergence-procedure) for each scientific configuration.
- The shock-heated temperature history is not compared with an external code; the benchmarks above test Coulomb relaxation and constant-temperature ionization separately.
- The default `multiple_ionization=False` omits multiple ionization. For low-$\tau$ iron this changes individual charge-state fractions by up to about 0.1 relative to `multiple_ionization=True` (an estimate from development runs, not a shipped benchmark).
- The `stage_resolved` Coulomb logarithm uses the reduced-mass closest approach, the quantum limit, and electron plus ion Debye screening. For the Spitzer benchmark cases where $T_e > (m_e/m_i)T_i$, it is larger by 0.9–1.2 (3–4%) than the NRL Plasma Formulary electron–ion expression, which uses different constants and a single-temperature approximation.
- Spectra between AtomDB grid temperatures use PyAtomDB's log–log temperature interpolation of the emissivity table. For underionized Fe K at $kT\lesssim1$ keV its error at twice the grid spacing reaches about 23% (see above), and XSPEC `vnei`, which interpolates linearly, differs from iontenp by up to 46% between grid temperatures. Compare with `vnei` at grid temperatures, or account for this difference.
- Above the temperature range of AtomDB's recombination fits the rates are AtomDB's extrapolation of the fits, which no shipped benchmark tests; the run records and warns about the ions affected. Rate coefficients are interpolated linearly in temperature, NaN entries of user-supplied tables are treated as zero, and outside the temperature grid the endpoint rates are used without a warning, not a validated extrapolation; at `beta="min"` slow shocks start near the lower edge of the rate grid.
- Radiative cooling is experimental. Energy closure of coupled NEI, ionization-potential, and radiative terms has been checked for selected single-element O and Fe cases with a validation cooling table; time-grid convergence, energy-band convergence, and temperature-grid interpolation error of the prepared cooling table have not been tested. Its one-zone energy loss does not create a self-consistent cooling-flow structure.
- The default absolute tolerance acts on unscaled internal energies and dominates their error weight; see [numerical integration](../physics-numerics/numerical-integration.md#error-tolerances).
- AtomDB thermal-broadening metadata does not fully preserve per-element temperature overrides.
- XSPEC `scale_Z` parameters rescale emission only and are not self-consistent abundance variations.
- The Astropy writer does not write the optional flux-error columns of the OGIP table-model format, so tables carry no model-uncertainty estimate.

## Conditions requiring separate validation

Repeat the appropriate scientific checks when changing:

- AtomDB or PyAtomDB version, or the format or content of a prepared atomic-data table;
- initial composition, ionization mode, beta range, cooling model, or Coulomb prescription;
- solver method, tolerance, Jacobian mode, stop condition, or time grid;
- spectral energy grid, normalization, component selection, or broadening;
- table-model axes, emission-measure convention, writer, or XSPEC version.

Regenerating the prepared atomic-data tables can be expensive and version sensitive. A failure of the stated generation path is a validation failure, not permission to substitute an undocumented fallback. The XSPEC benchmarks need a separate HEASoft installation, which is not an iontenp dependency; report them as unexecuted rather than treating a skipped check as passed.
