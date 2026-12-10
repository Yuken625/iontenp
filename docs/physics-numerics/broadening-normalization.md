# Spectral broadening and normalization

## Per-bin spectral quantities

PyAtomDB returns photon spectra integrated over each requested energy bin. Its raw convention is photons cm$^3$ s$^{-1}$ bin$^{-1}$. `iontenp` retains separate continuum, line, and pseudocontinuum components for each element.

## Normalization

`synthesize_snapshot_spectrum` multiplies each element kernel by

$$
n_e n_Z,
$$

so every array of the returned spectrum is the volume emissivity of the current plasma state in photons cm$^{-3}$ s$^{-1}$ bin$^{-1}$. `spectrum.kernel(Z, component)` divides the contribution of element $Z$ by $n_en_Z$ again and returns the element kernel $\varepsilon_Z=j_Z/(n_en_Z)$ in photons cm$^3$ s$^{-1}$ bin$^{-1}$, the emissivity per electron and per ion of element $Z$ (the PyAtomDB abundance factor is divided out). It is not normalized per $n_en_H$: to use it with an APEC-style emission measure $\int n_en_H\,dV$, multiply each element by $n_Z/n_H$, as the `apec_hydrogen` table convention does.

The factor $10^{14}$, which cancels the $10^{-14}$ of the XSPEC normalization, is applied only inside XSPEC table models, where the tabulated values are later multiplied by the fitted `norm`. With $D_A$ the angular-diameter distance, the two emission-measure conventions are

| `emission_measure_convention` | `norm` | Factor multiplying the element kernel $\varepsilon_Z$ |
| --- | --- | --- |
| `apec_hydrogen` (default) | $10^{-14}\int n_en_H\,dV\,/\,[4\pi D_A^2(1+z)^2]$ | $n_Z/n_H$ |
| `total_ion_squared` | $10^{-14}\int n_\mathrm{ion,total}^2\,dV\,/\,[4\pi D_A^2(1+z)^2]$ | $(n_e/n_\mathrm{ion,total})(n_Z/n_\mathrm{ion,total})$ |

See [XSPEC table models](../user-guide/xspec-table-models.md#emission-measure-convention) for their use. Spectra add no volume, distance, or observed-flux normalization.

## Temperature interpolation of emissivities

AtomDB tabulates the line and continuum emissivity of each ion on an
electron-temperature grid spaced by 0.1 dex. At a snapshot electron
temperature $T$ between neighbouring grid temperatures $T_1<T<T_2$, the
emissivity of each ion is interpolated from the two tabulated values $\varepsilon_1$
and $\varepsilon_2$; the ion population itself is taken at the exact state and is
not interpolated. Four rules are in use:

| Rule | Interpolated emissivity | Used by |
| --- | --- | --- |
| linear | $(1-w)\,\varepsilon_1+w\,\varepsilon_2$, $w=(T-T_1)/(T_2-T_1)$ | XSPEC `vnei` (default) |
| log-$T$ weight, linear mixture | $(1-w)\,\varepsilon_1+w\,\varepsilon_2$, $w=\ln(T/T_1)/\ln(T_2/T_1)$ | XSPEC `vnei` with `xset APECLOGTINTERP yes` |
| log–log | $\varepsilon_1^{1-w}\varepsilon_2^{w}$, $w=\ln(T/T_1)/\ln(T_2/T_1)$ | PyAtomDB `NEISession`, and therefore iontenp |
| log–inverse-$T$ | $\varepsilon_1^{1-w}\varepsilon_2^{w}$, $w=(1/T-1/T_1)/(1/T_2-1/T_1)$ | reference rule; exact for $\varepsilon\propto e^{-E_0/kT}$ |

Iontenp synthesizes spectra through PyAtomDB and therefore uses the log–log
rule; it has no option to change it.

The rule matters most for emission whose excitation threshold $E_0$ is far
above $kT_e$. Its emissivity behaves roughly as $e^{-E_0/kT}$ and changes by a
large factor across one grid step; interpolation of $\ln\varepsilon$ in $1/T$ is
exact for a pure exponential. The prominent case is Fe K (6–7 keV) of
underionized plasma at $kT_e\lesssim1$ keV. The figure shows the 6.3–7.0 keV
emissivity of Fe at the AtomDB 3.1.3 grid temperatures, for a fixed ion
population (ionizing plasma at 1 keV and $\tau=10^{10}$ cm$^{-3}$ s), and each
rule between neighbouring grid temperatures:

![Fe K emissivity at the AtomDB grid temperatures and the four interpolation rules between them](figures/fe_k_interpolation.png)

Lines with thresholds
comparable to $kT_e$, such as O VII/VIII and Fe L at 0.5–3 keV, are much less
sensitive. The measured interpolation errors and the resulting differences
from XSPEC `vnei` are given in
[validation status](../reference/validation-status.md#spectral-comparison-with-xspec-vnei).

## Thermal Doppler broadening

For element mass $m_Z$ and ion temperature $kT_Z$, the nonrelativistic logarithmic-energy width is

$$
\sigma_{\ln E}=\sqrt{\frac{kT_Z}{m_Zc^2}}.
$$

For AtomDB spectra, the line and pseudocontinuum photons of each energy bin are treated as one line at the bin's arithmetic center $E_c$ with $\sigma_E=\sigma_{\ln E}E_c$. Each profile is integrated exactly into the output bins with the normal cumulative distribution function and truncated at $8\sigma_E$ (the truncated tails hold about $10^{-15}$ of the profile). No interpolation width is added, so a width much smaller than the bins leaves the spectrum unchanged. Photons broadened beyond the energy band are lost and the result is not renormalized. Bins with a nonpositive center energy, or elements with a nonpositive ion temperature, are left unbroadened. All charge states of an element share that element's ion temperature.

Because AtomDB lines are already binned, the line position within a bin is unknown. A resolved profile therefore shows the physical width plus the bin quantization (variance $\approx\sigma_E^2+\Delta E^2/12$). Use bins narrower than $\sigma_E$ when the line shape itself matters.

Thermal broadening is applied to line and pseudocontinuum components. It does not include bulk velocity dispersion, turbulence, cosmological redshift, or an instrument response.

## Recorded broadening temperatures

By default, broadening uses the state ion temperature for each element. A per-element override mapping may be supplied. The spectrum metadata record whether broadening was enabled but not the override mapping. Preserve the exact mapping externally whenever overrides are used; otherwise the output cannot be reproduced exactly from the spectrum metadata alone.

## Table-model abundance scaling

XSPEC table models may expose linear `scale_Z` parameters for precomputed elemental components. These scales do not feed back into electron density, ionization, Coulomb exchange, or cooling. They are emission-only modifiers. A self-consistent abundance change requires a new plasma composition, evolution, and table build.

## Checks

- Compare integrated photon totals before and after thermal broadening; a deficit near the band edges is photon escape, not an error.
- Refine the energy grid around the narrowest relevant features.
- Verify all compared spectra use the same normalization mode and XSPEC factor.
- Record whether the quantity is a volume emissivity, an emission-measure-normalized kernel, or an observed flux constructed downstream.
