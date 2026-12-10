# Shock initialization, compression, and beta

## Strong-shock temperature scale

The one-zone state is initialized from a shock speed using the strong-shock, mass-proportional temperature scale

$$
kT_s = \frac{3}{16}m_s v_{\mathrm{shock}}^2
$$

before electron-ion mixing. This is the Rankine–Hugoniot result for a strong (Mach $\gg 1$), $\gamma=5/3$ shock, with $v_\mathrm{shock}$ measured in the upstream rest frame and each species thermalizing its own directed kinetic energy; cosmic-ray, magnetic, and radiative losses at the shock are not included. It establishes a post-shock thermal-energy budget; the code does not evolve an upstream flow through a resolved shock.

The supplied `n_ion_cm3` is the post-shock total ion density of the one-zone model. Evolution does not infer it from an upstream density or a compression ratio. If an upstream density is the observed or simulated input, converting it to `n_ion_cm3` is a separate model step whose compression assumption must be recorded.

## Electron heating parameter beta

`beta` is the ratio of the initial electron temperature to the number-density-weighted mean ion temperature, $\beta = T_e/\langle T_i\rangle_n$ with $\langle T_i\rangle_n=\sum_Z n_ZT_Z/\sum_Z n_Z$. Observational studies often quote $T_e/T_p$ instead; the two agree for pure hydrogen or at $\beta=1$, and otherwise must be converted using the species temperatures. The allowed range is

$$
\beta_{\min} \leq \beta \leq 1.
$$

At `beta="min"`, species retain the mass-proportional strong-shock temperatures, so $\beta_{\min}=m_e/\langle m_i\rangle_n$ with $\langle m_i\rangle_n=\sum_Z n_Zm_Z/\sum_Z n_Z$. It depends on the composition but not on the initial ionization, and is resolved from the actual plasma composition rather than treated as a universal constant (for example $4.3\times10^{-4}$ for angr H/He/O, compared with $m_e/m_p=5.4\times10^{-4}$). The initial charge states enter only through the electron density in the common temperature $k\bar T=\sum_s n_skT_s/\sum_s n_s$ used by $\beta>\beta_{\min}$.

For $\beta>\beta_{\min}$, every species temperature, electrons and ions alike, is moved toward the common temperature by the same fraction $s$:

$$
kT_s = kT_s^{(0)} + s\,\bigl(k\bar T - kT_s^{(0)}\bigr),
\qquad kT_s^{(0)}=\frac{3}{16}m_s v_{\mathrm{shock}}^2,
\qquad 0\le s\le 1 .
$$

The fraction $s$ is the unique value for which the resulting temperatures give the requested $\beta=T_e/\langle T_i\rangle_n$; it is found by bisection, with $s=0$ at $\beta_{\min}$ and $s=1$ at $\beta=1$. Because $\sum_s n_s\,(k\bar T - kT_s^{(0)})=0$ by the definition of $\bar T$, the total thermal energy $\tfrac32\sum_s n_skT_s$ equals its strong-shock value for every $s$. Beta changes the initial partition of a fixed post-shock thermal budget; it does not add energy.

The initial temperatures behind a 1000 km s$^{-1}$ shock in angr H/He/O with singly ionized initial charge states:

![Initial electron, H, He, and O temperatures against beta](figures/beta_initial_temperatures.png)

Because every species, not only the electrons, is mixed toward the common temperature, $\beta>\beta_{\min}$ also partly equilibrates the ions among themselves. One parameter therefore sets both the electron heating and the ion–ion temperature ratios; it cannot represent mass-proportional ion heating combined with enhanced electron heating, as suggested for fast collisionless shocks. This affects the ion temperatures, and hence thermal Doppler widths, at early $\tau$.

At $\beta_{\min}$ the initial electron temperature is only $kT_e\approx 1.07\,\mathrm{eV}\,(v_\mathrm{shock}/1000\,\mathrm{km\,s^{-1}})^2$, close to or below the lower edge of the tabulated rate grid ($10^4$ K, 0.86 eV, for the default tables) for slow shocks. Rates are then evaluated at the grid endpoint without a warning; compare $kT_e(t)$ with the grid minimum recorded in `manifest.json` and judge whether the affected early phase matters for your result. For parameter grids, compute or record the resolved `beta_min` for the exact composition. A beta axis copied from another composition may be invalid.

## Limits and checks

- Verify the $v^2$ scaling of the initialized thermal energy.
- Confirm total thermal energy is unchanged when beta is varied at fixed shock and composition.
- Test values close to `beta_min`, where rounding must not create an inadmissible state.
- Keep shock initialization separate from any assumed cosmic-ray modification, magnetic pressure, radiative compression, or non-Maxwellian electron heating; those effects are not represented by changing beta alone.
