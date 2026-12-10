# State, units, and ionization age

## Model scope

`iontenp` evolves one spatially homogeneous plasma zone after shock initialization. Time is the independent solver coordinate. The model has no spatial gradients, radiation transport, magnetic-field evolution, or hydrodynamic feedback.

## Composition and solved variables

`PlasmaComposition` is the source of truth for static composition:

- element order and symbols;
- the element axis of charge-state arrays;
- the species axis `("e", *element_symbols)`; and
- fixed ion-number densities for the one-zone problem.

The ODE solves only for:

- species internal-energy density, `eps_erg_cm3`; and
- element charge-state fractions, `ion_fractions`.

Temperatures, electron density, mean charge, species densities, and ionization age are derived. This avoids maintaining an independently evolved temperature that could disagree with internal energy.

For each species with number density $n_s$, the nonrelativistic thermal relation is

$$
\epsilon_s = \frac{3}{2} n_s kT_s.
$$

Ion fractions for an element $Z$ satisfy

$$
\sum_{q=0}^{Z} f_{Z,q} = 1,
$$

and determine its mean charge and the electron density under charge neutrality.

How ionization and recombination change $\epsilon_e$ is described in [ionization-potential cooling](coulomb-nei-cooling.md#ionization-potential-cooling).

## Units

The internal system is CGS, with these public conventions:

| Quantity | Convention |
| --- | --- |
| Internal-energy density | erg cm$^{-3}$ |
| Number density | cm$^{-3}$ |
| Temperature-like energy $kT$ | keV |
| Shock velocity | km s$^{-1}$ |
| Time | s |
| Ionization age | cm$^{-3}$ s |
| Atomic rate coefficient | cm$^3$ s$^{-1}$ |
| Volumetric heating or cooling rate (names ending in `_erg_cm3_s`) | erg cm$^{-3}$ s$^{-1}$ |
| Cooling function $\Lambda$, defined by the loss rate $n_en_H\Lambda$ | erg cm$^3$ s$^{-1}$ |

Conversions occur at explicit boundaries. A change that crosses keV, erg, Kelvin, km/s, or cm/s must be checked dimensionally.

## Ionization age

Ionization age is accumulated from the evolving electron density:

$$
\tau(t) = \int_{t_0}^{t} n_e(t')\,dt'.
$$

The solver carries a normalized auxiliary ODE for this integral. Therefore, $\tau$ remains coupled to the same adaptive integration as the physical state and is not reconstructed later as $n_e(t_0)(t-t_0)$.

Consequences for interpretation:

- $\tau$ must be nondecreasing when electron density is nonnegative;
- equal intervals in $\tau$ need not correspond to equal intervals in time;
- a requested snapshot at $\tau$ must lie within the calculated history; and
- converting $\tau$ to distance requires an additional flow assumption.

The initial value $\tau=0$ is physically valid but cannot be drawn on a logarithmic axis. Plotting utilities mask it for display without changing the stored result.

## State acceptance checks

Check fraction sums, finite and nonnegative internal energies and densities, positive finite derived temperatures where required by a rate provider, and consistency of the composition ordering across every mapping. A serialized result must preserve both the composition and all state histories; arrays without their element and species labels are not self-describing.
