# Spectral API

`iontenp.spectral` synthesizes optically thin snapshot spectra from an evolution result: `synthesize_snapshot_spectrum` at one ionization age, and `synthesize_snapshot_spectra` at several ages with one atomic-data session. Both are also available from the top-level `iontenp` namespace.

Use the [spectral guide](../user-guide/spectral-synthesis.md) for an end-to-end example.

```{eval-rst}
.. automodule:: iontenp.spectral
   :members:
```

## AtomDB line emissivity

`iontenp.spectral.atomdb` evaluates the emissivity of one AtomDB transition, identified by its level indices, at one ionization age.

```{eval-rst}
.. automodule:: iontenp.spectral.atomdb
   :members:
```
