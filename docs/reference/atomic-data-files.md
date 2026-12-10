# Prepared atomic-data files

This page describes the files that `iontenp atomic-data prepare` writes. For
the preparation steps, see [atomic data](../user-guide/atomic-data.md).

## Directory layout

The tables of AtomDB release `<release>` are in `<data directory>/atomdb/<release>/`.
The data directory is `~/iontenp-data` unless `--data-dir` or
`IONTENP_DATA_DIR` names another one. Each release directory contains

| File | Content | `prepare` option |
| --- | --- | --- |
| `charge_state_rates.npz` | ionization and recombination rate coefficients | `--ionrec` |
| `ionization_potentials.npz` | ionization potentials | `--ionpot` |
| `cooling_rates.npz` | radiative cooling rates | `--cooling` |
| `manifest.json` | record of versions and checksums | |

A release directory holds only the tables prepared for it; `--cooling` adds
`cooling_rates.npz` to a directory that has the other two.

## Record file

`manifest.json` has format version 3. Its top level gives the database
(`{"family": "atomdb", "release": "3.1.3"}`) and the UTC time of the last
change (`updated_at_utc`). Each table has its own entry with its file name,
table format version, SHA-256 checksum, and generation record: the requested
and resolved AtomDB versions, the generating command, the `iontenp` and
PyAtomDB versions, and a UTC start time. The generation record must agree with
the metadata stored in the `.npz` file. Tables added or regenerated later keep
their own generation record, so the tables of one release can come from
different `iontenp` versions. A record of an older format is not read; remove
the release directory and prepare again.

Two kinds of checksum are recorded:

- the SHA-256 checksum of each file identifies its exact bytes;
- each table also has a content checksum computed from its arrays,
  independent of its path. `EvolutionResult.meta["atomic_data_identity"]`
  contains the content checksums of only the tables a calculation used. The
  file paths and checksums are kept in `atomic_data_provenance` and do not
  enter `result_id`.

Because the tables of one release can differ in format and in when they were
generated, keep the generation record of each table rather than one release
number for all.

## Rate-coefficient format

`charge_state_rates.npz` stores, for each element, the electron temperature
grid in K and

- `source_charge` and `destination_charge`: the sorted, unique upward
  transitions;
- `ionization_cm3_s`, with axes (temperature, transition): the
  electron-impact ionization coefficient of each transition. The $q\to q+1$
  column is direct collisional ionization (CI) plus excitation–autoionization
  (EA); the $q\to q+k$ ($k>1$) columns come from PyAtomDB's
  multiple-ionization data;
- `recombination_cm3_s`, with axes (temperature, $q$): column $q$ is radiative
  (RR) plus dielectronic (DR) recombination from $q+1$ to $q$.

Units are K and cm³ s⁻¹. The loss rate of each charge state (the diagonal of
the rate matrix) is not stored; it is derived from these coefficients.
Single-ionization runs (`multiple_ionization=False`) use the $q\to q+1$
columns only.

The table is evaluated with PyAtomDB's
`get_ionrec_rate(..., separate=True, multiion=True, extrap=True)` on 10,000
logarithmic temperatures from $10^4$ to $10^9$ K for H to Zn. No correction of
excitation–autoionization, redistribution between charge states, charge
exchange, or reconstruction from AtomDB's eigenvector files is applied.
Reproducing PyAtomDB's standard evaluation does not establish that the set of
processes is physically complete.

The metadata records the fit types and references, the rows of the AtomDB
ionization–recombination (IR) files used, SHA-256 hashes of the AtomDB input
files and of the generating code, and the generation settings
(`component_inventory`, `input_sha256`, `generation_conditions`). A process
that AtomDB does not provide is labelled `not_recorded`; a provided fit that
evaluates to zero is labelled `recorded`. Preparation stops if an IR file, or
a level (LV) file listed in the AtomDB file map, is missing, if an evaluation
fails, or if a rate is non-finite or negative beyond roundoff (see below). LV
files not listed in the file map follow the standard PyAtomDB behaviour and
are recorded.

## Extrapolated rates

With `extrap=True`, PyAtomDB extends a fit beyond the temperature range it
covers. `prepare` evaluates every rate a second time with `extrap=False` and
records, in `metadata["extrapolated_rates"]`, for each element and each
ionization edge or recombination column, the grid intervals
(`extrapolated_K`, in K) where that evaluation is not finite or differs from
the tabulated value. Only transitions with such intervals are listed. How a
calculation reports its use of these values is described in
[rates extrapolated beyond AtomDB's fits](../user-guide/atomic-data.md#rates-extrapolated-beyond-atomdbs-fits).

## Negative rate coefficients

PyAtomDB 1.1.0 with AtomDB 3.1.3 returns tiny negative values for some
low-temperature multiple-ionization and dielectronic-recombination
coefficients.

With the default `--negative-rate-policy roundoff_zero`, a negative value of
one process contribution (CI, EA, RR, DR, or one multiple-ionization branch) is
set to zero only if its magnitude is at most `float64 eps × (largest
nonnegative value of that contribution on the temperature grid)`. A larger
negative value stops preparation. The check runs during preparation, before
any file is written. For each contribution, `component_inventory` records the
number of values set to zero, the threshold, and the largest change. Positive
values are not changed. It is a stated numerical tolerance; the fit formulas
and their temperature limits are not changed. With `--negative-rate-policy
raise`, any negative value stops preparation; with these releases a full
H–Zn preparation then stops on the standard grid.
