# Coulomb equilibration, NEI, and cooling

## Coulomb energy exchange

Each species pair $(i,j)$ exchanges thermal energy at the Spitzer rate

$$
\frac{d\epsilon_i}{dt} = \sum_{j\neq i}
\frac{4\sqrt{2\pi}\,e^4\,n_i n_j\,K_{ij}}{m_i m_j\,u_{ij}^{3}}\,(kT_j - kT_i),
\qquad u_{ij}^2 = \frac{kT_i}{m_i} + \frac{kT_j}{m_j},
$$

where $n_i$ is the species number density and $K_{ij}$ carries the charges and the Coulomb logarithm. Species are the electrons and one species per element: all charge states of an element share one temperature, and $K_{ij}$ averages the charge factor over the charge-state distributions $f_{i,q}$ of the two species. The Coulomb logarithm is $\ln\Lambda=\ln(\lambda_D/b_\mathrm{min})$: the Debye length $\lambda_D$ describes screening by the whole plasma and is common to all pairs, whereas the minimum impact parameter $b_\mathrm{min}$ depends on the charges and the relative speed of the colliding pair. The pair terms are antisymmetric, so Coulomb exchange alone conserves $\sum_s\epsilon_s$; that sum is a key diagnostic because an implementation error can heat or cool the total plasma while individual histories still look plausible. For two species this reduces to Spitzer's equilibration time $t_\mathrm{eq}$ (Spitzer 1962). Energy exchange with neutral atoms is not included, which matters only while the gas is mostly neutral.

The model is selected with `coulomb_exchange`:

- `stage_resolved` (default): $K_{ij}=\sum_{q,r} f_{i,q}f_{j,r}\,q^2r^2\,\ln\Lambda_{ij,qr}$ over the positive charge stages of each species (the electron is one stage with $q=1$; neutral stages carry no charge and are excluded). The logarithm is $\ln\Lambda_{ij,qr}=\max\{\ln(\lambda_D/b_\mathrm{min}),\,2\}$ with $b_\mathrm{min}=\max\{qr\,e^2/(3\mu_{ij}u_{ij}^2),\ \hbar/(2\mu_{ij}\sqrt{3}\,u_{ij})\}$: the classical distance of closest approach for the mean squared relative speed $3u_{ij}^2$ and reduced mass $\mu_{ij}=m_im_j/(m_i+m_j)$, or the quantum (de Broglie) limit, whichever is larger. The Debye length includes electrons and all ion stages, $\lambda_D^{-2}=4\pi e^2\sum_s n_s\langle q^2\rangle_s/kT_s$, for every pair. Strictly, ions slower than the colliding electrons cannot follow an electron–ion collision and do not screen it; including them for electron–ion pairs is a deliberate approximation that lowers $\ln\Lambda$ compared with electron-only screening. At equal temperatures the reduction is $\tfrac12\ln(1+\sum_i n_i\langle q^2\rangle_i/n_e)$: 0.35 for pure hydrogen, 0.39 for fully ionized solar H/He, and more for metal-rich plasma; it is smaller when the ions are hotter than the electrons. At equal temperatures and $m_e\ll m_i$ the classical branch is Spitzer's $b_0=Ze^2/(3kT)$; the reduced-mass form keeps $\ln\Lambda_{ei}$ from absorbing the ion temperature when $T_i\gg T_e$.
- `ohshiro2024`: the form of [Ohshiro et al. (2024)](https://doi.org/10.3847/1538-4357/ad822d), retained to reproduce that work. The charge factor uses the squared mean charge of each species, $K_{ij}=\bar z_i^2\bar z_j^2\ln\Lambda$ with $\bar z_i=\sum_q q f_{i,q}$, instead of $\langle q^2\rangle_i\ge\bar z_i^2$; the two agree when one charge state dominates and differ most when neutral and charged fractions coexist. One scalar logarithm is shared by all pairs, $\Lambda=\tfrac{3}{2\bar z e^3}\sqrt{(kT_e)^3/(\pi n_e)}=\lambda_{D,e}/b_0$: the electron-only Debye length $\lambda_{D,e}=\sqrt{kT_e/(4\pi n_ee^2)}$ divided by the electron–ion closest approach $b_0=\bar z e^2/(3kT_e)$, where $\bar z=\sum_X n_X\bar z_X/\sum_X n_X$ is the mean charge of all ions (neutral atoms counted with zero charge). The charge in $\Lambda$ therefore enters through the closest approach, represented by the plasma mean for every pair, including ion–ion pairs. The implementation bounds $\ln\Lambda$ below by 2 as a numerical guard, which does not act for SNR conditions ($\ln\Lambda\approx30$).
- a number: $K_{ij}=\langle q^2\rangle_i\langle q^2\rangle_j\ln\Lambda$ with that constant $\ln\Lambda$, for controlled comparisons. It is recorded as `coulomb_exchange_model="prescribed_ln_lambda"` with `prescribed_ln_lambda`. A prescribed value is a physical approximation.

## Non-equilibrium ionization network

By default, adjacent charge states are coupled by electron-impact ionization and recombination rates evaluated at the electron temperature. Schematically,

$$
\frac{df_q}{dt} = n_e\left[I_{q-1}f_{q-1} - (I_q + R_q)f_q + R_{q+1}f_{q+1}\right],
$$

where $I_q$ is the total electron-impact ionization coefficient (direct collisional ionization plus excitation–autoionization) from charge $q$ to $q+1$ and $R_q$ the total radiative plus dielectronic recombination coefficient from $q$ to $q-1$, both in cm$^3$ s$^{-1}$. Boundary charge states omit nonexistent transitions. The network conserves the number of nuclei of each element, so the fractions sum to one; charge neutrality is imposed separately by deriving $n_e$ from the fractions. The evolving fractions therefore also change the electron density, the Coulomb coupling, and the $\tau$ accumulation rate.

The network neglects photoionization, charge exchange, three-body recombination, and non-Maxwellian electrons. By default (`multiple_ionization=False`) it also omits multiple ionization (Auger) branches; for low-$\tau$ iron this shifts the charge-state distribution to lower mean charge, by up to about 0.1 in individual fractions compared with `multiple_ionization=True`. This size is an estimate from development runs; no shipped benchmark measures it.

With `multiple_ionization=True`, the network additionally retains the prepared final-charge branches $q\to q+k$. If $C_{q,k}$ is the nonnegative coefficient for that transition, add $C_{q,k}$ to $M_{q+k,q}$ and subtract it from $M_{q,q}$, where columns identify the source charge. Adjacent RR+DR is assembled by the same rule, so $d\boldsymbol f/dt=n_e M(T_e)\boldsymbol f$ has zero column sums. Non-adjacent rates are not added to the adjacent coefficient. Diagonal losses are derived from the interpolated off-diagonal rates.

The rate coefficients are tabulated on 10,000 logarithmically spaced electron temperatures from $10^4$ to $10^9$ K (0.86 eV to 86 keV), so adjacent grid temperatures differ by about 0.1%. During the evolution they are evaluated at the current electron temperature by linear interpolation in temperature, which this spacing makes accurate. Above the temperature range of AtomDB's recombination fits, the prepared table holds AtomDB's extrapolation of the fit (PyAtomDB `extrap=True`); the ranges are recorded in the table, and every run lists in `result.meta["extrapolated_rates"]` the transitions that used extrapolated values and warns once when the estimated fraction of an ion supplied by such a rate exceeds `extrapolation_warning_fraction` (default $10^{-3}$) (see [rates extrapolated beyond AtomDB's fits](../user-guide/atomic-data.md#rates-extrapolated-beyond-atomdbs-fits)). NaN entries of a user-supplied single-ionization table are treated as zero rates. Outside the grid the endpoint rates are used, without a warning; this occurs at the start of slow shocks at `beta="min"` (below about 900 km s$^{-1}$, see [shock compression and beta](shock-compression-beta.md)) and above 86 keV. Logarithmic interpolation is available only when all required rates are strictly positive. The interpolation rule and the treatment of the grid edges are part of the numerical model: check that the electron-temperature history of a run stays within the grid, and do not read endpoint rates as a validated extrapolation.

## Ionization-potential cooling

With `electron_energy_losses="ionization"` (the default) or `"ionization_and_radiation"`, the energy needed to ionize is taken from the electrons, using a separate ionization-potential dataset with cumulative potentials $\chi_{Z,q}$ ($\chi_{Z,0}=0$). With radiative cooling disabled, only ionization edges contribute:

$$
\frac{d\epsilon_e}{dt}\Big|_\mathrm{IP} = -\sum_Z n_Z\,\boldsymbol\chi_Z\cdot\Big(\frac{d\boldsymbol f_Z}{dt}\Big)_\mathrm{ionization}\le 0,
$$

where the derivative contains the ionization edges of the network only. In an optically thin plasma, radiative and dielectronic recombination emit the potential energy (and the captured electron's kinetic energy) as photons, so recombination does not return energy to the electrons unless a radiative cooling table is also applied. In that coupled case the recombination photon energy is part of the photon-loss table, and the full network derivative is used: recombination then corrects the table for the potential it releases (`cooling_energy_budget = "photon_loss_plus_potential_release"`). Without the table the budget is `"ionization_potential_loss_only"`. The ionization-only form is the electron energy equation of [Ohshiro et al. (2024)](https://doi.org/10.3847/1538-4357/ad822d), Eq. (12), which likewise omits radiative cooling.

Each ionization removes the ionization potential from the total kinetic energy of the electrons; how that energy is shared between the incident and the ejected electron does not matter, because the electrons are assumed to thermalize instantly. The ejected electron then adds to $n_e$ without adding energy, so $kT_e=2\epsilon_e/(3n_e)$ also drops by dilution. With `multiple_ionization=True`, an inner-shell ionization followed by Auger decay is represented by its net charge change $q\to q+k$ and removes only $\chi_{q+k}-\chi_q$; the remaining inner-shell energy is assumed to go to the Auger electrons, and fluorescence photons are neglected. A captured electron's kinetic energy stays in the pool, so $kT_e$ rises slightly when recombination lowers $n_e$. Physically that energy leaves with the recombination photon; it is removed only when radiative cooling is enabled, because the photon-loss table contains it. Without radiative cooling this recombination-radiation loss (of order $kT_e$ per recombination) is neglected. The ionization-potential and radiative cooling terms are the only additional electron energy sources and sinks.

With the radiative cooling table, the electron source is

$$
\frac{d\epsilon_e}{dt}\Big|_\mathrm{IP+rad} = -\sum_Z n_Z\,\boldsymbol\chi_Z\cdot\Big(\frac{d\boldsymbol f_Z}{dt}\Big)_\mathrm{full} - L_\gamma,
$$

where $(d\boldsymbol f_Z/dt)_\mathrm{full}$ contains both ionization and recombination and $L_\gamma$ is the photon-loss rate of the table, which counts the full energy of every emitted photon. Per process, with $\Delta\chi=\chi_{Z,q+1}-\chi_{Z,q}$ and $E_\mathrm{kin}$ the kinetic energy of the captured electron:

| Process | Potential term | $-L_\gamma$ | Net change of $\epsilon_e$ |
| --- | --- | --- | --- |
| Collisional ionization $q\to q+1$ | $-\Delta\chi$ | 0 | $-\Delta\chi$ |
| Recombination $q+1\to q$ | $+\Delta\chi$ | $-(E_\mathrm{kin}+\Delta\chi)$ | $-E_\mathrm{kin}$ |
| Collisional excitation of a line | 0 | $-E_\mathrm{line}$ | $-E_\mathrm{line}$ |
| Bremsstrahlung | 0 | $-E_\gamma$ | $-E_\gamma$ |

The table charges the electrons for the whole recombination photon, but its $\Delta\chi$ part was stored as ion potential energy at ionization rather than taken from the current electron thermal energy; the $+\Delta\chi$ of the potential term returns it, so recombination removes only $E_\mathrm{kin}$ from the electrons. This accounting is exact only if the table represents the bolometric photon loss of the same atomic data. Radiative cooling without ionization-potential cooling is not a consistent budget: the table would remove the recombination potential that ionization never took from the electrons.

The result reports `ionization_potential_cooling_erg_cm3_s` (a volumetric loss rate in erg cm$^{-3}$ s$^{-1}$, nonnegative without radiative cooling), `ionization_potential_release_erg_cm3_s` (its negative, same unit), their integrals on the solver breakpoints (erg cm$^{-3}$), and the ionization energy density `ionization_potential_energy_erg_cm3` (erg cm$^{-3}$). In these names the suffix `_erg_cm3_s` denotes erg cm$^{-3}$ s$^{-1}$, not the unit erg cm$^3$ s$^{-1}$ of a cooling function. With radiative cooling disabled, $\sum_s\epsilon_s$ plus the integrated ionization loss is conserved; recombination radiation, including the kinetic energy of the captured electrons, is then not counted (see above). This term is not a radiative emissivity table. Disabling it changes the electron thermal history even if the same charge-state rates are retained.

Without radiative cooling the term is therefore not only a transient accounting of ionization. In ionization balance every ionization is matched by a recombination, so the electrons lose

$$
L_\mathrm{IP} = n_e\sum_Z n_Z\sum_q \alpha_{Z,q}\,f_{Z,q}\,(\chi_{Z,q}-\chi_{Z,q-1})
$$

continuously, where $\alpha_{Z,q}$ is the total recombination rate coefficient from charge $q$ (this form assumes single ionization, `multiple_ionization=False`). This is the potential-energy part of the recombination radiation. A run with ionization-potential cooling but without radiative cooling therefore includes one radiative channel and omits bremsstrahlung, line emission, and the kinetic energy of recombining electrons.

The omitted radiative losses limit the ionization ages for which a run without radiative cooling is meaningful. The cooling time measured in ionization age is

$$
\tau_\mathrm{cool}=n_e t_\mathrm{cool}\approx\frac{3}{2}\,\frac{n_e+n_\mathrm{ion}}{n_H}\,\frac{kT}{\Lambda(T)},
$$

with the cooling function $\Lambda$ defined by the loss rate $n_en_H\Lambda$. For a solar-composition plasma at 1 keV, $\Lambda\approx2\times10^{-23}$ erg cm$^3$ s$^{-1}$ and $\tau_\mathrm{cool}\approx3\times10^{14}$ cm$^{-3}$ s; it is longer for metal-poor gas and for higher temperatures. This is a CIE estimate; in underionized plasma at low $\tau$ line cooling can be several times larger, which shortens $\tau_\mathrm{cool}$.

The electron temperature behind a 1000 km s$^{-1}$ shock in angr H, He, C, N, O, Ne, Mg, Si, S, and Fe for the three `electron_energy_losses` settings:

![Electron temperature against ionization age for the three electron energy-loss settings](figures/electron_energy_losses.png)

The run with radiative cooling, which is [experimental](#optically-thin-radiative-cooling), is stopped at 0.1 keV with `stop_below_electron_temperature_keV`, where the electrons cool catastrophically.

## Optically thin radiative cooling

:::{admonition} Experimental
:class: warning

Radiative cooling is experimental in this release. Its energy accounting has been checked for selected single-element cases, but time-grid convergence, energy-band convergence, and temperature-grid interpolation error of the prepared cooling table have not been tested. Do not use it for quantitative conclusions without your own convergence study.
:::

With `electron_energy_losses="ionization_and_radiation"`, a prepared cooling table supplies a positive volumetric loss rate reconstructed from electron density, ion densities, ion fractions, and electron temperature. The loss enters the electron energy equation.

Cooling kernels use linear temperature interpolation. Outside the temperature range of the table, evaluation is either rejected or uses the endpoint values, depending on how the table was prepared. Non-finite cooling data in a charge state with nonzero population is an error; it is not silently replaced.

Radiative cooling remains a one-zone optically thin loss model. It does not calculate radiation transport, absorption, hydrodynamic compression, or a spatial cooling layer.

## Coupled validation

Test the terms both separately and together:

- Coulomb-only runs should conserve the summed thermal energy to numerical accuracy.
- Every element's fraction sum should remain near one without RHS clipping or renormalization.
- Ionization-potential cooling should track actual ionization: with radiative cooling disabled, thermal energy plus the integrated ionization loss should stay constant and the loss rate nonnegative.
- Radiative cooling should produce finite, nonnegative loss rates over the sampled temperature range.
- Toggling a cooling term should change only the intended energy source terms and their downstream coupled response.
- The AtomDB release, checksums, interpolation rule, and temperature range of every table used should be recorded with the result.
