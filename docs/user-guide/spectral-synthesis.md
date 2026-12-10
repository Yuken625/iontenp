# Spectral synthesis

`synthesize_snapshot_spectrum` converts the plasma state of an `EvolutionResult` at one ionization age into an optically thin, source-frame photon spectrum. It does not evolve the plasma and does not apply absorption, distance dilution, redshift, or an instrument response.

## Synthesize at an ionization age

The block below continues from a `result` produced by the
[minimal evolution example](../getting-started/minimal-evolution.md); it is not
a standalone script. It also needs the AtomDB emissivity files; see
[choosing a workflow](../getting-started/choosing-workflow.md#prerequisites-and-executable-examples).
Inputs are the result, one ionization age, energy edges, and two optional
settings; output is a `SnapshotSpectrum` in memory. The [snapshot tutorial](https://github.com/Yuken625/iontenp/blob/main/tutorials/02_snapshot_spectrum.ipynb)
provides a complete evolution-to-spectrum run with component diagnostics.

```python
import numpy as np

import iontenp

energy_edges_keV = np.geomspace(0.1, 20.0, 2001)
spectrum = iontenp.synthesize_snapshot_spectrum(
    result,
    tau_cm3_s=1.0e11,
    energy_edges_keV=energy_edges_keV,
    include_eebrems=False,
    thermal_broadening=False,
)
spectrum.validate()
emissivity = spectrum.total                  # photons cm^-3 s^-1 per bin
o_kernel = spectrum.kernel("O", "line")      # photons cm^3 s^-1 per bin
```

The call takes one ionization age. For several ages, use `synthesize_snapshot_spectra`, which shares one atomic-data session across the spectra instead of setting it up for each call. It returns a dictionary keyed by the requested ages, in the requested order, like `EvolutionResult.snapshots_at_tau()`; each value equals the spectrum that `synthesize_snapshot_spectrum` returns for that age:

```python
spectra = iontenp.synthesize_snapshot_spectra(
    result, [1.0e10, 1.0e11, 1.0e12], energy_edges_keV
)
for tau, spectrum_at_tau in spectra.items():
    print(f"tau = {tau:.1e} cm^-3 s:", spectrum_at_tau.total.sum())
```

The ages must lie within the result and must not repeat. Iterate with `.items()` rather than looking up a computed age, which can differ from the key by roundoff.

The first AtomDB spectrum of a release in a Python process loads AtomDB's emissivity data, about 0.9 GB for Z = 1–30, in about 0.4 s. The data are kept for later spectra of the same release until the process ends, so only the first call pays this setup. The results do not depend on whether the data were loaded before.

To plot the spectrum per unit energy, split into its components, by element, or
at several ages:

```python
fig = iontenp.plot_spectrum(spectrum)
fig = iontenp.plot_element_spectra(spectrum, elements=("He", "O"))
fig = iontenp.plot_spectra(spectra, energy_range_keV=(0.4, 1.2))
```

With the minimal-evolution result, the three calls draw:

![Spectrum at tau = 1e11 split into line, continuum, and pseudocontinuum](figures/spectral_synthesis_components.png)

![Spectrum at tau = 1e11 and the parts from He and O](figures/spectral_synthesis_elements.png)

![Spectra at tau = 1e10, 1e11, and 1e12 between 0.4 and 1.2 keV](figures/spectral_synthesis_ages.png)

The options of these functions are described in [visualization and result interpretation](visualization-results.md#plot-snapshot-spectra).

The state at the requested $\tau$ comes from `snapshot_at_tau()`, which interpolates linearly between stored samples unless that $\tau$ was requested with `tau_eval_cm3_s`; see [configure and run the solver](evolution.md#configure-and-run-the-solver). A direct spectrum from an interpolated sample can therefore differ from a table row, which always uses the exact state.

Between the temperatures of the AtomDB emissivity grid, the emissivity of each ion is interpolated log–log in temperature. Fe K of underionized plasma at $kT_e\lesssim1$ keV is the most sensitive to this, and XSPEC `vnei`, which interpolates linearly, can differ from iontenp there by tens of percent; see [temperature interpolation of emissivities](../physics-numerics/broadening-normalization.md#temperature-interpolation-of-emissivities).

## Inspect components

`SnapshotSpectrum` uses strictly increasing energy-bin edges and preserves the element order of the plasma composition. Each element contains separate line, pseudocontinuum, and continuum arrays on the same bins. Keep those components separate until the downstream normalization and table-model requirements are clear.

The database family and release are inherited from the atomic-data record in `EvolutionResult`; the call does not select them again.

Electron-electron bremsstrahlung is a plasma-wide component rather than an
element contribution. When enabled, it is stored once in
`spectrum.electron_electron_bremsstrahlung` and included once in
`total_continuum` and `total`.

## Normalization

The spectrum is the volume emissivity $\sum_Z n_en_Z\varepsilon_Z$ in photons cm$^{-3}$ s$^{-1}$ per bin, where $\varepsilon_Z$ is the emissivity kernel of element $Z$ per unit $n_en_Z$. `spectrum.by_element[Z]` holds each element's contribution and `spectrum.kernel(Z, component)` divides it by $n_en_Z$ (`spectrum.ne_cm3` is the electron density of the sample); `component` is `"total"`, `"line"`, `"continuum"`, or `"pseudocontinuum"`. Electron-electron bremsstrahlung has no element kernel. The XSPEC/APEC $10^{14}$ value scale is applied only inside [XSPEC table models](xspec-table-models.md).

Read [broadening and normalization](../physics-numerics/broadening-normalization.md) before comparing spectra from different configurations.

## Thermal broadening

`thermal_broadening=True` broadens lines with each element's ion temperature at the sampled age. A mapping such as `{"O": 5.0}` also broadens, but uses the given $kT$ in keV for the listed elements and the sampled ion temperature for the others.

O VIII Ly$\alpha$ of the minimal-evolution result at $\tau=10^{10}$ cm$^{-3}$ s, on 0.1 eV bins, where the sampled O temperature is 13.9 keV:

![O VIII Lyman-alpha without broadening, with the sampled O temperature, and with kT = 5 keV for O](figures/spectral_synthesis_thermal_broadening.png)

The width follows the [thermal Doppler width](../physics-numerics/broadening-normalization.md#thermal-doppler-broadening) $\sigma_E=E\sqrt{kT_Z/m_Zc^2}$.

The spectrum metadata record whether broadening was enabled but not the
per-element temperatures of a mapping; keep that mapping with the analysis.
