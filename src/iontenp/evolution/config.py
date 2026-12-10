"""Configuration objects for plasma evolution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Literal, Mapping

from iontenp.atomic_data.identity import DEFAULT_ATOMIC_DATA, AtomicDataSelection
from iontenp.evolution.collisions import CoulombExchangeModel

if TYPE_CHECKING:
    pass

SolverJacobianMode = Literal["numerical", "analytic"]
ElectronEnergyLosses = Literal["none", "ionization", "ionization_and_radiation"]
ELECTRON_ENERGY_LOSSES = ("none", "ionization", "ionization_and_radiation")
COULOMB_EXCHANGE_NAMES = ("stage_resolved", "ohshiro2024")


@dataclass(frozen=True)
class PhysicsOptions:
    """Physical-model choices of one evolution, with the public argument names.

    The fields and their values are those of the physics arguments of
    :func:`~iontenp.evolution.prepare_evolution_from_shock` and are recorded
    unchanged in ``result.meta["physics"]`` and in the run identity.

    ``atomic_data`` is a concrete ``"family:release"`` selection.  The same
    database is shared by CIE initialization, evolution coefficients, and
    spectral synthesis.

    ``electron_energy_losses`` selects what the electron energy equation
    removes besides Coulomb exchange: ``"none"``; ``"ionization"``, the
    ionization potential on every ionization edge, not returned on
    recombination, so that in ionization balance it is a continuous loss equal
    to the potential-energy part of the recombination radiation; or
    ``"ionization_and_radiation"`` (experimental), which also applies the
    optically thin photon loss of a prepared bolometric cooling table and
    returns the recombination potential as a correction to that table,
    ``du_e/dt = Q_e - L_gamma + P_release``.  The radiative option's convergence
    with the output time grid, energy band, and cooling-table temperature grid
    has not been tested.

    ``coulomb_exchange`` selects the Coulomb thermal-exchange kernel:
    ``"stage_resolved"`` evaluates the charge-stage double sum with
    multicomponent Debye screening; ``"ohshiro2024"`` reproduces the
    mean-charge-squared form with one electron-ion logarithm; a positive number
    fixes ``ln Lambda`` and keeps the second charge moments of
    ``"stage_resolved"``.

    ``multiple_ionization=True`` includes the database's electron-impact
    multiple-ionization branches, which the prepared rate table holds together
    with single ionization.
    """

    atomic_data: str = DEFAULT_ATOMIC_DATA
    electron_energy_losses: ElectronEnergyLosses = "ionization"
    coulomb_exchange: str | float = "stage_resolved"
    multiple_ionization: bool = False

    def __post_init__(self) -> None:
        selection = AtomicDataSelection.parse(self.atomic_data)
        object.__setattr__(self, "atomic_data", selection.identifier)
        if self.electron_energy_losses not in ELECTRON_ENERGY_LOSSES:
            raise ValueError(
                "electron_energy_losses must be one of "
                f"{ELECTRON_ENERGY_LOSSES}; got {self.electron_energy_losses!r}."
            )
        value = self.coulomb_exchange
        if isinstance(value, bool):
            raise TypeError("coulomb_exchange must be a model name or a number, not a bool.")
        if isinstance(value, str):
            if value not in COULOMB_EXCHANGE_NAMES:
                raise ValueError(
                    f"coulomb_exchange must be one of {COULOMB_EXCHANGE_NAMES} or a positive "
                    f"number (a fixed ln Lambda); got {value!r}."
                )
        elif isinstance(value, Real):
            ln_lambda = float(value)
            if not math.isfinite(ln_lambda) or ln_lambda <= 0.0:
                raise ValueError("A numerical coulomb_exchange (fixed ln Lambda) must be positive.")
            object.__setattr__(self, "coulomb_exchange", ln_lambda)
        else:
            raise TypeError("coulomb_exchange must be a model name or a number.")
        if not isinstance(self.multiple_ionization, bool):
            raise TypeError("multiple_ionization must be True or False.")

    @property
    def atomic_data_selection(self) -> AtomicDataSelection:
        """Return the parsed ``atomic_data`` selection."""
        return AtomicDataSelection.parse(self.atomic_data)

    @property
    def coulomb_kernel(self) -> tuple[CoulombExchangeModel, float | None]:
        """Return the Coulomb kernel name and its fixed ``ln Lambda`` (or ``None``)."""
        if isinstance(self.coulomb_exchange, str):
            return self.coulomb_exchange, None
        return "prescribed_ln_lambda", float(self.coulomb_exchange)

    def to_mapping(self) -> dict[str, object]:
        """Return the JSON-compatible record written to ``result.meta["physics"]``."""
        return {
            "atomic_data": self.atomic_data,
            "electron_energy_losses": self.electron_energy_losses,
            "coulomb_exchange": self.coulomb_exchange,
            "multiple_ionization": self.multiple_ionization,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "PhysicsOptions":
        """Rebuild the options from :meth:`to_mapping`."""
        return cls(**{key: value[key] for key in cls.__dataclass_fields__})


SUPPORTED_SOLVER_METHODS = ("Radau", "BDF")


@dataclass(frozen=True)
class SolverOptions:
    """Numerical controls for the coupled SciPy ODE solve.

    The coupled one-zone NEI problem is generally stiff because thermal
    exchange, ionization, recombination, and optional cooling can operate on
    different timescales.  The default method is therefore ``"Radau"``; ``"BDF"``
    is the other supported stiff method.  Other SciPy methods are rejected by
    :meth:`validate`.

    ``rtol`` and ``atol`` are passed to ``scipy.integrate.solve_ivp`` for a
    state vector that mixes internal-energy densities and ion fractions.  They
    are numerical accuracy controls, not physical tolerances.  The energy
    components are unscaled (erg cm^-3), so the error weight
    ``atol + rtol*|y|`` of each energy is dominated by ``atol`` below
    ``atol/rtol``; the effective relative tolerance of an energy ``eps`` is then
    ``atol/eps``.  With the default ``atol=1e-13`` this is about 4% of the
    electron internal energy at ``beta="min"`` (about ``2.6e-12 erg cm^-3`` for
    ``n_e = 1 cm^-3`` and 1000 km/s) and about ``3e-5`` at 1 keV.  Choose
    ``atol <= rtol * eps_min`` when ``rtol`` should govern the smallest energy
    analysed, and check the dependence on ``atol`` for each configuration.
    ``max_step`` is measured in seconds.

    ``stop_below_electron_temperature_keV`` creates a terminal event when the
    electron temperature crosses the floor from above.  This is a computation
    stop condition, not a boundary condition.  If
    ``stop_require_thermal_equilibrium_rtol`` is also set, the event triggers
    only after the electron temperature is below the floor and the maximum
    relative ion/electron temperature difference is below that tolerance.

    ``jacobian_mode="analytic"`` (default) supplies the exact coupled Jacobian
    (dense), falling back to finite-difference thermal rows only where the
    analytic Coulomb or cooling derivative does not apply; the sparsity
    pattern is then unused.  ``jacobian_mode="numerical"`` uses SciPy's
    finite-difference Jacobian with an optional sparsity pattern.
    ``use_jac_sparsity=None`` lets the coupled solver choose the conservative
    sparsity pattern for stiff methods.
    """

    method: str = "Radau"
    rtol: float = 1e-6
    atol: float = 1e-13
    max_step: float | None = None
    stop_below_electron_temperature_keV: float | None = None
    stop_require_thermal_equilibrium_rtol: float | None = None
    jacobian_mode: SolverJacobianMode = "analytic"
    use_jac_sparsity: bool | None = None

    def to_mapping(self) -> dict[str, object]:
        """Return every option, defaults included, as written to ``result.meta``."""
        return {
            "method": self.method,
            "rtol": self.rtol,
            "atol": self.atol,
            "max_step": self.max_step,
            "stop_below_electron_temperature_keV": self.stop_below_electron_temperature_keV,
            "stop_require_thermal_equilibrium_rtol": self.stop_require_thermal_equilibrium_rtol,
            "jacobian_mode": self.jacobian_mode,
            "use_jac_sparsity": self.use_jac_sparsity,
        }

    def validate(self) -> None:
        """Validate SciPy solver method, tolerances, events, and Jacobian settings."""
        if self.method not in SUPPORTED_SOLVER_METHODS:
            raise ValueError(
                f"method must be one of {SUPPORTED_SOLVER_METHODS}; got {self.method!r}. "
                "The coupled NEI system is stiff, so only implicit SciPy methods are supported."
            )
        if self.rtol <= 0.0 or self.atol <= 0.0:
            raise ValueError("rtol and atol must be positive.")
        if self.max_step is not None and self.max_step <= 0.0:
            raise ValueError("max_step must be positive when specified.")
        if self.stop_below_electron_temperature_keV is not None:
            if self.stop_below_electron_temperature_keV <= 0.0:
                raise ValueError(
                    "stop_below_electron_temperature_keV must be positive when specified."
                )
        if self.stop_require_thermal_equilibrium_rtol is not None:
            if not math.isfinite(self.stop_require_thermal_equilibrium_rtol):
                raise ValueError(
                    "stop_require_thermal_equilibrium_rtol must be finite when specified."
                )
            if self.stop_require_thermal_equilibrium_rtol <= 0.0:
                raise ValueError(
                    "stop_require_thermal_equilibrium_rtol must be positive when specified."
                )
            if self.stop_below_electron_temperature_keV is None:
                raise ValueError(
                    "stop_require_thermal_equilibrium_rtol requires "
                    "stop_below_electron_temperature_keV."
                )
        if self.jacobian_mode == "hybrid":
            raise ValueError(
                "jacobian_mode='hybrid' is not supported in v1.0.0; use 'numerical' or 'analytic'."
            )
        if self.jacobian_mode not in {"numerical", "analytic"}:
            raise ValueError("jacobian_mode must be 'numerical' or 'analytic'.")
        if self.use_jac_sparsity is not None and not isinstance(self.use_jac_sparsity, bool):
            raise ValueError("use_jac_sparsity must be bool or None.")
        if self.use_jac_sparsity is True and self.method.lower() not in {"radau", "bdf"}:
            raise ValueError("use_jac_sparsity=True requires solver method 'Radau' or 'BDF'.")


__all__ = [
    "COULOMB_EXCHANGE_NAMES",
    "ELECTRON_ENERGY_LOSSES",
    "ElectronEnergyLosses",
    "PhysicsOptions",
    "SolverJacobianMode",
    "SolverOptions",
]
