# Numerical integration and stopping

## Stiff ODE formulation

Coulomb equilibration and charge-state kinetics contain widely separated timescales, so the coupled one-zone system is stiff. `iontenp` uses SciPy `solve_ivp`; `Radau` is the default implicit method and `BDF` is an alternative for controlled comparison.

The solver state contains species internal energies, ion fractions, and a normalized auxiliary variable for $\tau$. Public `PlasmaState` validation objects are not reconstructed on every right-hand-side call; lightweight prepared and runtime objects keep validation outside the hot path without changing the equations.

## Error tolerances

`rtol` and `atol` control the adaptive solver error estimate. The default values are `rtol=1e-6` and `atol=1e-13`, but a scientifically adequate choice depends on state scaling and the diagnostic of interest. SciPy weights the local error of each component by $\mathrm{atol}+\mathrm{rtol}\,|y|$. The energy components are stored unscaled in erg cm$^{-3}$ and `atol` is a single absolute value, so `atol` dominates that weight for every energy component below $\mathrm{atol}/\mathrm{rtol}=10^{-7}$ erg cm$^{-3}$, which includes all energies of a plasma with $n_e\sim1$ cm$^{-3}$ below about 30 keV. The effective relative tolerance of $\epsilon_s$ is then $\mathrm{atol}/\epsilon_s$ rather than `rtol`. At $\beta_{\min}$, $\epsilon_e\approx 2.6\times10^{-12}\,(n_e/1\,\mathrm{cm^{-3}})(v_\mathrm{shock}/1000\,\mathrm{km\,s^{-1}})^2$ erg cm$^{-3}$, so the default `atol` corresponds to about 4% of $\epsilon_e$ at $n_e=1$ cm$^{-3}$ and 1000 km s$^{-1}$, and to about $4\times10^{-5}$ once the electrons reach 1 keV. An ion species has $\epsilon_Z/\epsilon_e = n_Zm_Z/(n_em_e)$ at $\beta_{\min}$, so only elements with $A\,n_Z/n_H\lesssim6\times10^{-4}$ (for example Na, Al, Ar, or Ca at solar abundance) have less internal energy than the electrons. The same `atol` also acts on the ion fractions, which are of order one.

This is a bound on the error weight, not a measured error. For the 1000 km s$^{-1}$ H/He/O example of the [minimal evolution](../getting-started/minimal-evolution.md) page, lowering `atol` to $10^{-16}$ or $10^{-19}$ changes $kT_e$ by at most $1.8\times10^{-6}$ (relative) and the O fractions by at most $1.1\times10^{-6}$, so there the solution is limited by `rtol`. Do not assume this for other densities, velocities, or compositions: to make `rtol` govern the energies, choose $\mathrm{atol}\lesssim\mathrm{rtol}\,\epsilon_{\min}$, where $\epsilon_{\min}$ is the smallest internal energy you analyze, and include `atol` in the tolerance study below.

`t_eval_s` specifies output samples. It does not constrain all internal steps. If it is omitted, the output grid is the start time $t_0$ plus 999 logarithmically spaced offsets from $\min(1\,\mathrm{s},\,t_\mathrm{end}/999)$ to $t_\mathrm{end}$; this grid is part of the run identifier and limits the accuracy of later interpolation such as `snapshot_at_tau`, unless exact ages are requested with `tau_eval_cm3_s`. `max_step` can limit internal step size when a physical transition must be resolved, but reducing it increases cost and is not a replacement for a tolerance study.

`jacobian_mode="numerical"` lets SciPy estimate the Jacobian by finite differences. With `use_jac_sparsity=None` (the default) the network sparsity pattern is passed to `Radau` and `BDF` automatically; `False` disables it. Verify that it preserves the relevant histories while improving the intended cost metric. Because the energy rows depend on every state column, this estimate costs roughly one right-hand-side evaluation per state component.

`jacobian_mode="analytic"` (the default) supplies the exact coupled Jacobian instead. Charge-state rows are differentiated through the transition network, including the electron-density and electron-temperature dependence of every column. Coulomb exchange rows are analytic for the `stage_resolved` and `prescribed_ln_lambda` models. Ionization-potential cooling reuses the charge-state rows (the ionization-edge rows when radiative cooling is off), mixed classical/quantum Coulomb-logarithm pairs are differentiated per charge stage, and radiative cooling is analytic except for the temperature slope of the cooling curve, which uses a central difference. The energy rows fall back to finite differences for `ohshiro2024`, where a Coulomb-logarithm floor is active, at numerical guards, and for custom cooling models. The Jacobian is dense, so no sparsity pattern is used. Both modes solve the same equations; results differ at the level of the solver tolerance, and `jacobian_mode` is part of the run identifier. A hybrid mode is not supported.

## Fraction handling

The right-hand side does not clip or renormalize ion fractions. Doing so would alter the vector field and introduce nonsmooth behavior into the numerical Jacobian. Two numerical guards act only on implicit-solver trial states: internal energies below $10^{-60}$ erg cm$^{-3}$ are treated as that floor when temperatures are derived, and the electron density used in the source terms is bounded away from zero. Neither is a physical floor, and neither is active in an accepted physical solution. Fraction-sum drift and small negative values are solver diagnostics to investigate through tolerances, state scaling, or the numerical method. Any post-processing correction must be explicit and must not overwrite the evidence used to assess the raw solve.

## Stopping events

The integration always has a requested final time. It may also stop when:

- electron temperature falls below `stop_below_electron_temperature_keV`; or
- that temperature condition is met while the largest relative difference between an ion temperature and the electron temperature is below `stop_require_thermal_equilibrium_rtol`.

The equilibrium condition requires the temperature-floor condition. Record the termination reason and the actual final time and $\tau$. A run that reaches its final time without triggering a configured physical stop is not equivalent to one that satisfies the stop condition.

## Convergence procedure

For the observables used in an analysis:

1. Run the explicit baseline configuration and keep its `result_id`.
2. Tighten `rtol` and `atol`, then compare temperatures, mean charges, selected fractions, cooling diagnostics, and spectra on a common coordinate.
3. Refine `t_eval_s` only to test sampling and interpolation of stored outputs.
4. If necessary, reduce `max_step` to test whether a rapid transition is being missed.
5. Compare `Radau` and `BDF` when solver-specific behavior is suspected.
6. Call `result.validate()` on every run of the comparison.

Report the maximum or percentile differences in physically relevant regions. A successful exit status or a visually similar plot alone is not a convergence result.
