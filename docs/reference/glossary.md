# Glossary

Short definitions of terms used throughout these pages. Physics details are in [Physics & Numerics](../physics-numerics/state-units-tau.md).

| Term | Meaning |
| --- | --- |
| One-zone | A single, spatially uniform parcel of plasma followed in time; no spatial structure, gradients, or transport. |
| Lagrangian | Following one fluid parcel as it moves, so that time measures the age of that parcel since it was shocked. |
| NEI | Non-equilibrium ionization: the charge-state distribution lags behind the equilibrium value for the current electron temperature, as in recently shocked plasma. |
| CIE | Collisional ionization equilibrium: the stationary charge-state distribution at a fixed electron temperature. |
| Ionization age $\tau$ | $\tau=\int n_e\,dt$ in cm$^{-3}$ s; it measures how far ionization has progressed. For most ions at $kT\sim1$ keV, values above about $10^{12}$ cm$^{-3}$ s are close to CIE; Fe at lower temperature and recombining plasma can need $10^{13}$ or more. |
| `beta` ($\beta$) | Initial electron temperature divided by the density-weighted mean ion temperature just behind the shock. `beta="min"` means the electrons get only their mass-proportional share, $\beta_{\min}=m_e/\langle m_i\rangle_n$. Larger values also move the ion temperatures toward each other; see [shock compression and beta](../physics-numerics/shock-compression-beta.md). |
| `v_shock` | Shock speed in km s$^{-1}$; it sets the post-shock temperature of each species, $kT_s=\tfrac{3}{16}m_sv_\mathrm{shock}^2$ before electron heating (that is, at `beta="min"`). A single speed is passed as `v_shock_km_s` to `prepare_evolution_from_shock`; a table axis of speeds is `grid["v_shock"]`, like `grid["beta"]` and `grid["tau"]`. |
| Snapshot table model | An XSPEC additive table whose every row is the spectrum of one plasma state at a single ionization age $\tau$, as written by `write_snapshot_table_model`. It is not a sum over a distribution of ionization ages, as in plane-parallel shock models such as `vpshock`. |
| `angr` | The Anders & Grevesse (1989) solar abundance table, the default abundance baseline (as in XSPEC `abund angr`). |
| AtomDB / PyAtomDB | The atomic database of rates and emissivities (AtomDB) and its Python interface (PyAtomDB). |
| Prepared atomic-data tables | The ionization and recombination rate coefficients, ionization potentials, and optional radiative cooling rates that `iontenp atomic-data prepare` evaluates from one AtomDB release, stored with `manifest.json`, a record of versions and SHA-256 checksums. Error messages and code call this directory the *registry*; see [prepared atomic-data files](atomic-data-files.md). |
| Ionization-potential cooling | Removing the ionization potential from the electron thermal energy on each ionization; without radiative cooling it is not returned on recombination, so it is also a continuous loss in ionization balance. |
| Emission measure | $\int n_en_H\,dV$ (or another density product) of the emitting gas; the XSPEC `norm` of an additive plasma model is proportional to it. |
| Source frame | The rest frame of the emitting plasma: before redshift, absorption, distance dilution, or instrument response. |
| Multiple ionization | Electron-impact ionization that removes several electrons at once ($q\to q+k$, mostly by Auger decay after inner-shell ionization). Enabled with `multiple_ionization=True`; without it only $q\to q+1$ is included. The multiple-ionization tables are stored under `atomdb/multiple-ionization/` and their `manifest.json` records `"multiple_ionization": true`. |
| Line, continuum, pseudocontinuum | Spectral components from AtomDB: resolved lines, true continuum (bremsstrahlung, recombination, two-photon), and the sum of many weak lines stored on the energy grid. |
| `beta_min` ($\beta_{\min}$) | The smallest allowed `beta`, $m_e/\langle m_i\rangle_n$, at which each species starts with $kT_s=\tfrac{3}{16}m_sv_\mathrm{shock}^2$, that is, with no extra electron heating at the shock. It depends only on the composition (`iontenp.beta_min(elements=...)`). |
| `stage_resolved` / `ohshiro2024` | The two Coulomb-logarithm prescriptions of `coulomb_exchange`. `stage_resolved` (default) averages the charge factor over the charge states; `ohshiro2024` uses the squared mean charge and is kept to reproduce earlier calculations. See [Coulomb energy exchange](../physics-numerics/coulomb-nei-cooling.md#coulomb-energy-exchange). |
| Electron–electron bremsstrahlung | Free–free emission from electron–electron collisions, important only at $kT_e$ of tens of keV and not part of the AtomDB emissivities. Enabled with `include_eebrems=True`; it scales with $n_e^2$ and is stored once for the whole plasma. |
| Run identifier (`result_id`) | A hash of every physical and numerical input of an evolution, defaults included; results with the same identifier are the same calculation. See [recorded inputs and versions](metadata-provenance.md). |
| Radau / BDF | Implicit SciPy integrators for stiff ordinary differential equations; Radau is the default. |
| Snapshot spectrum | The optically thin spectrum of the plasma at one ionization age. |
| `atable` | An XSPEC additive table model read from a FITS `.mod` file. |
