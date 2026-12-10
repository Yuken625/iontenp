# Atomic data API

`iontenp.atomic_data` evaluates, stores, validates, and loads the tables of rate coefficients, ionization potentials, and radiative cooling rates prepared from AtomDB. The AtomDB release is selected per run; the tables are stored in a user directory, not in the package.

Use the [atomic-data guide](../user-guide/atomic-data.md) for preparation, [prepared atomic-data files](../reference/atomic-data-files.md) for the file formats, or the [CLI reference](../reference/cli.md) for commands.

The package namespace re-exports names lazily; their references are rendered from the defining submodules below.

## Database selection and table checksums

```{eval-rst}
.. automodule:: iontenp.atomic_data.identity
   :members:
```

## Charge-state rates

```{eval-rst}
.. automodule:: iontenp.atomic_data.charge_state_rates
   :members:
```

## Charge transitions including multiple ionization

```{eval-rst}
.. automodule:: iontenp.atomic_data.charge_transitions
   :members:
```

## Preparation of the multiple-ionization tables

```{eval-rst}
.. automodule:: iontenp.atomic_data.atomdb_transitions
   :members:
```

## Ionization potentials

```{eval-rst}
.. automodule:: iontenp.atomic_data.ionization_potential
   :members:
```

## Radiative cooling rates

```{eval-rst}
.. automodule:: iontenp.atomic_data.cooling_rates
   :members:
```

## Electron-electron bremsstrahlung

```{eval-rst}
.. automodule:: iontenp.atomic_data.electron_electron
   :members:
```

## Table generation from AtomDB

```{eval-rst}
.. automodule:: iontenp.atomic_data.official
   :members:
```

## Optional atomic-data sources

```{eval-rst}
.. automodule:: iontenp.atomic_data.optional_backends
   :members: AtomicDataBackendUnavailableError
```
