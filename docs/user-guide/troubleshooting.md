# Troubleshooting

Each section starts from what you see. Error messages use the word *registry*
for the directory of atomic-data tables that `iontenp atomic-data prepare`
creates.

## `AtomDB is not initialized at …` or `pyatomdb is not initialized at …`

`ATOMDB` is unset, or the directory lacks the `userdata` and `VERSION` files
that PyAtomDB initialization creates. `prepare` stops before changing any file.
Check the directory:

```bash
echo "$ATOMDB"
ls "$ATOMDB/userdata" "$ATOMDB/VERSION" && cat "$ATOMDB/VERSION"
```

If either file is missing, run the
[PyAtomDB initialization](../getting-started/installation.md#2-initialize-a-new-atomdb-directory).
The two files show only that initialization ran; they do not show that every
AtomDB FITS file is present. Having the FITS files without these markers is
not enough to skip initialization.

## `iontenp atomic-data list` prints nothing

No prepared and checksum-valid tables were found where `iontenp` looks for
them. Either they have not been prepared, or `iontenp` is looking in another
directory: an explicit `--data-dir`, then `IONTENP_DATA_DIR`, then
`~/iontenp-data` (see [store the tables elsewhere](atomic-data.md#store-the-tables-elsewhere)).
`list` prints the directory it reads on standard error.
A forgotten `IONTENP_DATA_DIR` therefore redirects `prepare`, `list`, and every
calculation; check it with `echo "$IONTENP_DATA_DIR"`. A validation error,
rather than an empty listing, means that the files are present but do not
match their recorded checksums or format; investigate it rather than treating
the data as ready.

## `… has schema_version …; this iontenp reads schema_version 3`

The tables were prepared by an older `iontenp` whose record format the current
version no longer reads. Keep the old directory's `manifest.json` with any
results computed from it, remove the release directory named in the message,
and prepare the tables again with the current package:

```bash
iontenp atomic-data prepare atomdb:3.1.3
```

Add `--cooling` if that release had radiative cooling rates. Do not edit the
record file to pass validation. Tables that earlier development versions
wrote under `$ATOMDB/iontenp/` are not read at all; remove them once the new
tables are prepared.

## `… do not include […]. Run iontenp atomic-data prepare atomdb:3.1.3 --cooling`

The calculation needs a table that was not prepared for this release, for
example the radiative cooling rates. Run the printed command; it adds that
table and keeps the others unchanged.

## Preparation stops when switching AtomDB release

Preparing a release other than the active one runs PyAtomDB's
`switch_version` with its input closed, so that preparation never waits for an
answer. If PyAtomDB needs to ask whether to overwrite files, the switch fails
and preparation stops. Run the switch interactively and then rerun
preparation:

```bash
python -c "import pyatomdb; pyatomdb.util.switch_version('3.1.3')"
iontenp atomic-data prepare atomdb:3.1.3
```

## Preparation stops on a negative rate

PyAtomDB 1.1.0 with AtomDB 3.1.3 returns tiny negative values for some
multiple-ionization and dielectronic-recombination coefficients at low
temperature. The default `--negative-rate-policy roundoff_zero` sets such a
value to zero only when it is within floating-point roundoff of zero, and
stops on a larger one; `raise` stops on any. A stop with the default means
that AtomDB returned a negative rate that is not roundoff; report it rather
than relaxing the check. See
[negative rate coefficients](../reference/atomic-data-files.md#negative-rate-coefficients).

## `UserWarning: AtomDB's rate fits do not cover the electron temperatures reached …`

During the run the electron temperature exceeded the temperature range of
AtomDB's fit of some rates, and the estimated fraction of an ion supplied by
such an extrapolated rate exceeded `extrapolation_warning_fraction` (default
$10^{-3}$). Each listed line has the form
`<ion a> -> <ion b> <process>: up to <estimate> of all <element>, at <Te range> (t = … s)`:
the transition, the largest estimate of the fraction it supplies, the
electron temperatures at which its rate is extrapolated, and the times spent
there. The calculation itself is
not changed by the warning. `result.meta["extrapolated_rates"]` lists the transitions,
temperature ranges, times, fractions, and estimates; see
[rates extrapolated beyond AtomDB's fits](atomic-data.md#rates-extrapolated-beyond-atomdbs-fits).

## `iontenp: command not found`

Activate the environment in which the package was installed and check that
its `bin` directory is on `PATH`. The entry point can be inspected without
generating data:

```bash
python -c "from iontenp.cli import main; print(main)"
```
