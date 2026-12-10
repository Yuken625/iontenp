# Atomic data

`iontenp` evaluates three physical quantities from AtomDB before a
calculation and stores each in its own table:

| Table | `prepare` option | Quantity | Needed for |
| --- | --- | --- | --- |
| `charge_state_rates` | `--ionrec` | electron-impact ionization and radiative plus dielectronic recombination rate coefficients (cm³ s⁻¹) on an electron-temperature grid | every evolution |
| `ionization_potentials` | `--ionpot` | ionization potential of each ion | ionization-potential cooling (on by default) |
| `cooling_rates` | `--cooling` | radiative cooling rate of each ion | radiative cooling only |

Each table has its own format, units, and SHA-256 checksum, recorded with the
AtomDB and package versions that produced it; see
[prepared atomic-data files](../reference/atomic-data-files.md). The AtomDB
line and continuum emissivities used for spectra are read directly from the
AtomDB files and are not prepared; `prepare` makes only the tables of the
charge-state evolution.

## Prepare the tables for one AtomDB release

With `ATOMDB` set to an initialized AtomDB directory (see
[installation](../getting-started/installation.md#prepare-the-atomic-data)),
prepare a concrete release:

```bash
iontenp atomic-data prepare atomdb:3.1.3
iontenp atomic-data list
```

Without `--ionrec`, `--ionpot`, or `--cooling`, `prepare` makes the rate
coefficients and the ionization potentials, as with `--ionrec --ionpot`. The
command downloads the release when needed, makes it the active release of the
directory, and evaluates the requested tables. The requested tables are
published together, or none of them. An uninitialized directory makes it stop
before changing any file. Calculations never initialize AtomDB, download it,
or prepare tables themselves.

### Add or regenerate one table

Tables that a run of `prepare` does not request are kept unchanged. To add the
radiative cooling rates to a release that already has the other two tables:

```bash
iontenp atomic-data prepare atomdb:3.1.3 --cooling
```

`list` then shows `atomdb:3.1.3	ionrec,ionpot,cooling`. Each table keeps its
own record of the AtomDB, iontenp, and PyAtomDB versions that produced it and
of when it was generated. Radiative cooling is
[experimental](../physics-numerics/coulomb-nei-cooling.md#optically-thin-radiative-cooling);
prepare its table only when the calculation uses it. A calculation that needs
a table the release does not have stops and prints the `prepare` command that
adds it.

## Single and multiple ionization use one rate table

`charge_state_rates` contains every electron-impact ionization from charge $q$
to $q+k$ that AtomDB gives: direct collisional ionization and
excitation–autoionization ($k=1$), and the removal of several electrons at once
($k>1$, mostly through Auger decay after inner-shell ionization). It also
contains the radiative plus dielectronic recombination from $q+1$ to $q$. The
table covers H to Zn on 10,000 logarithmically spaced temperatures from $10^4$
to $10^9$ K.

By default (`multiple_ionization=False`) a calculation uses only the $q\to q+1$
ionization of this table. The $k>1$ rates are dropped, not added to
$q\to q+1$. With `multiple_ionization=True` every edge is used:

```python
import iontenp

problem = iontenp.prepare_evolution_from_shock(
    elements=("H", "He", "O", "Fe"),
    n_ion_cm3=1.0,
    v_shock_km_s=2000.0,
    atomic_data="atomdb:3.1.3",
    multiple_ionization=True,
)
```

Ionization-potential cooling and, if enabled, radiative cooling include the
multiple-ionization branches in the same energy budget. XSPEC `vnei`-like
models include multiple ionization, so use this setting when comparing with
them.

To inspect the rate coefficients directly:

```python
from iontenp.atomic_data import load_atomdb_charge_transition_bundle

bundle = load_atomdb_charge_transition_bundle(atomdb_version="3.1.3")
rates = bundle.charge_state_rate_table
print(rates.database, rates.source_charge["Fe"], rates.destination_charge["Fe"])
single = rates.single_ionization_table()  # the q -> q+1 rates that multiple_ionization=False uses
```

The loader checks the checksums, the AtomDB release, the array shapes, and that
every rate is finite and nonnegative. `build_atomdb_charge_transition_table`
with explicit `elements` and `te_grid_K` evaluates a smaller table at exactly
the supplied temperatures, without interpolation.

## Rates extrapolated beyond AtomDB's fits

AtomDB fits each recombination rate over a limited temperature range. Above
the upper end of that range the table holds AtomDB's own extrapolation of the
fit (PyAtomDB `extrap=True`), not a measured or calculated value. `prepare`
also evaluates every rate without extrapolation and records, in the metadata
of `charge_state_rates`, the temperatures of the grid at which the tabulated
value is extrapolated (`extrapolated_rates`).

After each evolution, and also when a result is read from `cache_dir`,
`result.meta["extrapolated_rates"]["ions"]` lists every transition $a\to b$
whose rate used an extrapolated value at a stored time. For each it gives the
electron-temperature range in which the rate is extrapolated, the first and
last stored time in that range, the largest fraction $f_a$ of the source ion
within its element (for recombination, the recombining ion $q+1$), and the
largest impact estimate

$$
\frac{f_a\,C_{a\to b}(T_e)}{L_b(T_e)},
$$

where $C_{a\to b}$ is the extrapolated rate coefficient and $L_b$ the total
ionization plus recombination coefficient out of ion $b$ (the electron density
cancels). At steady state this is the part of the fraction of ion $b$ supplied
by the extrapolated rate; out of steady state it is an order-of-magnitude
estimate, not a bound. A single `UserWarning` is issued when any estimate
exceeds `extrapolation_warning_fraction` of `iontenp.evolve` (default
$10^{-3}$). This setting changes neither the calculation nor `result_id`.
When an XSPEC table model is written, the per-row warnings are replaced by
one warning for the whole table; each transition is listed with the number of
$(v_\mathrm{shock},\beta)$ rows in which it exceeds the threshold and the row
with the largest estimate.

The fraction of the source ion alone does not decide the warning: above
$kT\approx0.86$ keV the recombination fit of H⁺ is extrapolated while H⁺ is
almost all of the hydrogen, but its recombination supplies only about
$2\times10^{-8}$ of H⁰. In shock runs from 1000 to 2000 km s⁻¹ (final
$kT_e$ 1.2–4.8 keV) the largest estimate was below $10^{-6}$ and no warning
was issued. A warning means that part of the result depends on the
extrapolated rates; compare with another database or treat that part as
uncertain.

## Store the tables elsewhere

By default the tables of AtomDB release `X.Y.Z` are stored in
`~/iontenp-data/atomdb/X.Y.Z/`. The data directory is chosen in this order:

1. an explicit `--data-dir PATH` on the command line (or the `data_dir`
   argument of the `iontenp.atomic_data` functions);
2. the `IONTENP_DATA_DIR` environment variable;
3. `~/iontenp-data`.

`prepare` and `list` print the data directory they use. The calculation
functions (`prepare_evolution_from_shock`,
`prepare_evolution_from_temperatures`, and `write_snapshot_table_model`) take
no directory argument. To use a custom directory, pass `--data-dir` to both
`prepare` and `list` and set the same path for calculations:

```bash
conda env config vars set -n iontenp-env IONTENP_DATA_DIR=/path/to/tables
```

## Choose the AtomDB release

Calculations always name a concrete release, `atomic_data="atomdb:3.1.3"` by
default. The release is selected once, when the problem is prepared;
evolution, CIE initialization, and spectral synthesis from the result use the
same release, and no other release or database is substituted.

`prepare` alone also accepts `atomdb:latest`, which is resolved when preparing
and can name different data over time. The record of each table keeps both
the requested and the resolved version, but a concrete version is the
reproducible choice.

## Checks before using the tables

`list` shows only tables whose checksums and format pass validation. For each
run, also confirm that the electron temperature stays within the temperature
grid, as described in the [evolution acceptance checks](evolution.md#acceptance-checks).
Keep `manifest.json` of the release with the configuration of the run: a
copied table without its record and preparation command does not identify the
data.
