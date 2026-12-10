# Visualization and result interpretation

An `EvolutionResult` contains histories sampled on `t_s`. Its static element and species ordering comes from `result.composition`; the species convention includes the electron followed by the active elements.

## Read the main quantities

- `eps_erg_cm3[species]` is the solved internal-energy density of each species.
- `ion_fractions[element]` is a two-dimensional array indexed by time and charge state.
- `kt_keV[species]`, `density_cm3[species]`, and `tau_cm3_s` are derived histories.
- `diagnostics`, `runtime_s`, and `meta` record solver diagnostics, run time, and the inputs and versions of the run.

Do not treat temperature as an independently conserved state. Check it against the underlying internal energy and density when diagnosing a discrepancy.

## Plot standard histories

Pass a result to `plot_evolution` to create a figure without defining panels:

```python
import iontenp

fig = iontenp.plot_evolution(result, quantity="temperature")
```

Select elements when needed; electrons remain included:

```python
fig = iontenp.plot_evolution(
    result, quantity="temperature", elements=("O",),
)
fig = iontenp.plot_evolution(
    result, quantity="ion_fraction", elements=("O",),
)
fig.savefig("ion_fractions.pdf")
```

`quantity` selects one quantity per call: `"temperature"`, `"ion_fraction"`,
`"density"`, or `"energy"`. Omitting `elements` selects all active elements. Selected elements must be present in the
result; for a run containing both O and Fe, use `elements=("O", "Fe")`.
The default horizontal coordinate is
`tau`; pass `x_axis="t"` for time in seconds. The function returns a Matplotlib
Figure without saving or calling `show`. Notebooks display figures normally;
in a Python script, use `matplotlib.pyplot.show()` to display them.

The figure is sized for an AAS journal two-column page (AASTeX v7). The
default `width="page"` is the full text width, 513.12 pt (7.10 in), for a
`figure*` that spans both columns; `width="column"` is one column, 242.27 pt
(3.35 in). Include the figure at its own size, for example with
`\includegraphics[width=\textwidth]{ion_fractions.pdf}` in a `figure*`; the
AASTeX `\plotone` command scales a figure to 0.85 of the available width
unless `\epsscale{1.176}` precedes it. Text is 11 pt and axis labels 12 pt,
larger than the 10 pt body text, and the height follows from the content.

The figures below come from a run of H, He, O, and Fe behind a 1000 km/s
shock, otherwise as in the [minimal evolution example](../getting-started/minimal-evolution.md)
(AtomDB 3.1.3, no radiative cooling).

`quantity="temperature"`:

![Electron and element temperatures against ionization age](figures/evolution_temperature.png)

The legend holds up to four columns in a column figure and up to eight at page
width, read row by row. Beyond ten elements the colors repeat with dashed lines.

`quantity="ion_fraction", elements=("O", "Fe")`:

![Oxygen and iron charge-state fractions against ionization age](figures/evolution_ion_fraction.png)

A figure holds at most six elements; select fewer elements per figure for more.

`quantity="density"`:

![Electron density against ionization age](figures/evolution_density.png)

Only the electron density $n_e$ is plotted: with a fixed ion density it is the
only density that changes, so `elements` does not apply.

`quantity="energy"`:

![Internal-energy densities and cumulative ionization loss against ionization age](figures/evolution_energy.png)

Solid lines are the internal-energy densities `eps_erg_cm3`. `ion. loss` and
`rad. loss` are the cumulative electron energy lost to ionization and to
radiation, from `result.diagnostics`. A loss appears only when it is positive at
some time, so `rad. loss` is absent here, without radiative cooling. The $\tau$
view shows six decades below the largest value. With radiative cooling,
recombination can return potential energy and make the ionization loss
negative; such values are masked on the logarithmic axis.

The style does not depend on your `matplotlibrc` or on `rcParams` changed in
the session. Settings that Matplotlib reads when saving still apply: do not
save with `bbox_inches="tight"`, which changes the width, and note that
`pdf.fonttype` decides how fonts are embedded in a PDF (Matplotlib's default
is Type 3; `plt.rc_context({"pdf.fonttype": 42})` around `savefig` embeds
TrueType fonts).

For a $\tau$ axis, `plot_evolution` uses a strict logarithmic x scale. Temperature, ion-fraction, and energy histories also use logarithmic y scales, and the standard ion-fraction view spans $10^{-2}$ to 2. Nonpositive values are masked only for plotting; the result arrays are not altered.

## Plot snapshot spectra

Three functions plot `SnapshotSpectrum` objects, each with one kind of figure:

```python
import iontenp

fig = iontenp.plot_spectrum(spectrum)
fig = iontenp.plot_element_spectra(spectrum, elements=("O", "Fe"))
spectra = iontenp.synthesize_snapshot_spectra(result, [1.0e10, 1.0e11], energy_edges_keV)
fig = iontenp.plot_spectra(spectra, energy_range_keV=(0.4, 1.2))
```

The figures below use the run of the previous section, with
`energy_edges_keV = np.geomspace(0.1, 20.0, 2001)` and `spectrum` at
$\tau=10^{11}$ cm$^{-3}$ s.

`plot_spectrum(spectrum)`:

![Total spectrum split into line, continuum, and pseudocontinuum](figures/spectrum_components.png)

When the spectrum includes electron-electron bremsstrahlung, it is drawn as
`e-e brems.`, which is part of the continuum.

`plot_element_spectra(spectrum, elements=("O", "Fe"))`:

![Total spectrum and the parts from O and Fe](figures/spectrum_elements.png)

Omitting `elements` selects them all. Electron-electron bremsstrahlung belongs
to no element and is only in the total. The spectrum must be split by element.

`plot_spectra(spectra, energy_range_keV=(0.4, 1.2))`:

![Total spectra at two ionization ages](figures/spectra_by_tau.png)

Each spectrum is labelled by the ionization age recorded in its metadata. The
function takes the dictionary that `synthesize_snapshot_spectra` returns or a
list of spectra, which may use different energy grids.

Spectra store photons per energy bin. The figures divide each bin by its
width, giving photons cm$^{-3}$ s$^{-1}$ keV$^{-1}$, so a curve does not depend
on the choice of bins, and draw the bins as stairs. Both axes are logarithmic;
`energy_range_keV=(low, high)` limits the energy axis, and the y axis shows
five decades below the largest value in that range. Nonpositive bins, such
as line bins without a line, are drawn below the axis, so a line rises from
its bottom; the stored values are not altered. The width, the fixed style, and the legend above the
axes are those of `plot_evolution`; with long entries the legend uses fewer
columns, down to two.

## Interpret tau plots carefully

The first sample commonly has $\tau=0$, so it cannot appear on a logarithmic axis. Its absence from the plot is not data loss. Inspect the stored arrays directly when the initial condition matters.

Because $\tau=\int n_e\,dt$, equal spacing in $\tau$ does not imply equal spacing in time when the electron density evolves. A feature's downstream length also requires a flow model, which `iontenp` does not provide.

## Diagnostic checks

Use plots to expose a hypothesis, then quantify it from arrays. `result.validate()` already rejects inconsistent shapes, non-finite values, a decreasing $\tau$, and ion fractions that do not sum to one; the remaining checks before research use are the [acceptance checks](evolution.md#acceptance-checks).

For comparisons, plot both absolute histories and a normalized difference on the same common time or $\tau$ grid. Record any interpolation used for alignment. A visually smooth curve does not establish convergence, conservation, or the right atomic data.
