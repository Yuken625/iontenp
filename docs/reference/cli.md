# Command-line interface

The `iontenp` command prepares and lists the atomic-data tables. Evolution, spectral synthesis, and table generation use the Python API.

## Prepare atomic data

```text
iontenp atomic-data prepare atomdb:X.Y.Z|atomdb:latest \
    [--ionrec] [--ionpot] [--cooling] \
    [--data-dir PATH] \
    [--negative-rate-policy roundoff_zero|raise]
```

- The source `atomdb:X.Y.Z` names a concrete AtomDB release; `atomdb:latest` is resolved once, when preparing. The source is required.
- `--ionrec` prepares the ionization and recombination rate coefficients, `--ionpot` the ionization potentials, and `--cooling` the radiative cooling rates. Without any of them, `prepare` behaves as `--ionrec --ionpot`. Tables already prepared for the release and not requested are kept unchanged; see [add or regenerate one table](../user-guide/atomic-data.md#add-or-regenerate-one-table).
- `--data-dir` sets the data directory. Without it, `IONTENP_DATA_DIR` and then `~/iontenp-data` are used; see [store the tables elsewhere](../user-guide/atomic-data.md#store-the-tables-elsewhere). The tables are written to `<data directory>/atomdb/<release>/`.
- `--negative-rate-policy` defaults to `roundoff_zero`, which sets a negative rate coefficient to zero only within float64 roundoff and stops on a larger one. `raise` stops on any negative value. See [negative rate coefficients](atomic-data-files.md#negative-rate-coefficients).

The command prints the data directory, checks the AtomDB directory, resolves the requested version once, evaluates the requested tables in a temporary directory, writes their checksums and `manifest.json`, and then moves the release directory into place in one step. On success, standard output contains the installed release directory.

Progress goes to standard error: the start, completion, and elapsed time of each phase, and the elapsed time every 10 seconds while a phase runs. This shows activity, not a completion percentage or remaining time. Redirect standard error to a log to keep it.

For reproducible research, use a concrete version:

```bash
iontenp atomic-data prepare atomdb:3.1.3
```

## List prepared tables

```text
iontenp atomic-data list [--data-dir PATH]
```

Standard error shows the data directory. Standard output contains one line per AtomDB release whose tables pass checksum and format validation, followed by its tables named by their `prepare` options. Listing validates `manifest.json` without importing PyAtomDB. A release directory that fails validation is skipped, with the reason on standard error.

Example output shape:

```text
atomdb:3.1.3	ionrec,ionpot,cooling
```

## Environment and failure behavior

`prepare` requires a configured `ATOMDB` directory and may need AtomDB downloads. For a new directory, run the official PyAtomDB initialization first (see [installation](../getting-started/installation.md#2-initialize-a-new-atomdb-directory)); if it has not been run, `prepare` stops before changing files and prints the command. A failure during evaluation stops the command, and the release directory is left as it was.

A release directory whose `manifest.json` has an older record format is not changed; `prepare` stops before evaluating anything and asks to remove the directory and prepare again. Messages and their remedies are listed in [troubleshooting](../user-guide/troubleshooting.md).
