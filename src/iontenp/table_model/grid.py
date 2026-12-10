"""Parameter-grid definitions for snapshot table models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
import numpy.typing as npt

Array1D = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ParameterAxis:
    """One table-model parameter axis.

    The axis values are the tabulated parameter points written to the XSPEC table.
    """

    name: str
    values: Array1D

    def validate(self) -> None:
        """Validate a non-empty, finite, strictly increasing axis."""
        values = np.asarray(self.values, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"{self.name} axis values must be 1D.")
        if values.shape[0] == 0:
            raise ValueError(f"{self.name} axis must not be empty.")
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{self.name} axis contains non-finite values.")
        if np.any(np.diff(values) <= 0.0):
            raise ValueError(f"{self.name} axis must be strictly increasing.")


@dataclass(frozen=True)
class SnapshotParameterGrid:
    """Snapshot grid in ``(v_shock, beta, tau)`` or, with a fixed beta, ``(v_shock, tau)``.

    Exactly one of ``beta`` (an axis) and ``fixed_beta`` (one value used for every
    row) is given.  A fixed beta is not an XSPEC parameter; the table then has two
    interpolation parameters.
    """

    v_shock: ParameterAxis
    beta: ParameterAxis | None
    tau: ParameterAxis
    fixed_beta: float | None = None

    @property
    def axes(self) -> tuple[ParameterAxis, ...]:
        """Return the interpolation axes in XSPEC parameter order."""
        if self.beta is None:
            return (self.v_shock, self.tau)
        return (self.v_shock, self.beta, self.tau)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the XSPEC interpolation-parameter names in order."""
        return tuple(axis.name for axis in self.axes)

    @property
    def beta_values(self) -> Array1D:
        """Return the beta values used by the rows (the axis or the fixed value)."""
        if self.beta is None:
            return np.asarray([float(self.fixed_beta)], dtype=np.float64)
        return np.asarray(self.beta.values, dtype=np.float64)

    def validate(self) -> None:
        """Validate axis names, the beta choice, and each parameter axis."""
        if (self.beta is None) == (self.fixed_beta is None):
            raise ValueError("SnapshotParameterGrid needs exactly one of beta and fixed_beta.")
        if self.fixed_beta is not None and (
            not math.isfinite(float(self.fixed_beta)) or float(self.fixed_beta) <= 0.0
        ):
            raise ValueError("fixed_beta must be positive and finite.")
        expected = ("v_shock", "tau") if self.beta is None else ("v_shock", "beta", "tau")
        actual = tuple(axis.name for axis in self.axes)
        if actual != expected:
            raise ValueError(f"SnapshotParameterGrid axis names must be {expected}, got {actual}.")
        for axis in self.axes:
            axis.validate()

    def shape(self) -> tuple[int, ...]:
        """Return the axis lengths in XSPEC parameter order."""
        self.validate()
        return tuple(int(np.asarray(axis.values).shape[0]) for axis in self.axes)

    def size(self) -> int:
        """Return the total number of parameter tuples."""
        return int(np.prod(self.shape()))

    def iter_parameter_values(self):
        """Yield parameter mappings (axis names only) in FITS table row order."""
        self.validate()
        for values in product(*(np.asarray(axis.values, dtype=np.float64) for axis in self.axes)):
            yield {name: float(value) for name, value in zip(self.parameter_names, values)}
