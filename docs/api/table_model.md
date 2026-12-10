# Table model API

`iontenp.table_model` runs the evolution and spectral synthesis over a snapshot grid and writes additive XSPEC table files. The current writer uses Astropy; loading the result with PyXspec is a separate environment-specific validation step.

Flux-error columns are not written. Element scale parameters modify precomputed emission and are not self-consistent abundance changes.

Use the [XSPEC table-model guide](../user-guide/xspec-table-models.md) for the output files and the normalization convention.

```{eval-rst}
.. automodule:: iontenp.table_model
   :members:
```
