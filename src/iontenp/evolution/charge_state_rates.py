"""Runtime charge-state transition rate evaluation for evolution solvers."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Iterable, Literal

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.charge_state_rates import ChargeStateRateTable
from iontenp.atomic_data.charge_transitions import ChargeTransitionRateTable
from iontenp.core import atomic_number

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]
ChargeStateRateInterpolationMode = Literal["linear", "log"]
ChargeStateRateTemperaturePolicy = Literal["endpoint"]
ChargeStateRateNanPolicy = Literal["zero"]


@dataclass(frozen=True)
class ChargeStateRatePolicy:
    """Rules for evaluating charge-state transition rates.

    The raw table preserves AtomDB NaNs and has a finite temperature grid.  The
    evolution RHS needs finite rates at arbitrary positive electron
    temperatures, so the provider applies these rules when it prepares the
    table and evaluates rates.
    """

    interpolation: ChargeStateRateInterpolationMode = "linear"
    nan_policy: ChargeStateRateNanPolicy = "zero"
    temperature_policy: ChargeStateRateTemperaturePolicy = "endpoint"

    def validate(self) -> None:
        """Validate the NaN, interpolation, and out-of-range rules."""
        if self.interpolation not in {"linear", "log"}:
            raise ValueError("interpolation must be 'linear' or 'log'.")
        if self.nan_policy != "zero":
            raise ValueError("nan_policy must be 'zero'.")
        if self.temperature_policy != "endpoint":
            raise ValueError("temperature_policy must be 'endpoint'.")


def _as_runtime_temperature_keV(te_keV: float) -> float:
    te = float(te_keV)
    if not np.isfinite(te) or te <= 0.0:
        raise ValueError("te_keV must be positive and finite.")
    return te


@dataclass(frozen=True)
class _TemperatureInterpolation:
    lower: int
    upper: int
    weight: float
    interval_width: float
    te_keV: float


@dataclass(frozen=True)
class ConcatenatedChargeStateRates:
    """Rate grids of several elements joined along one edge axis.

    Columns follow :meth:`ChargeStateRateProvider.interpolate_many_flat`
    concatenated in ``element_symbols`` order: for each element its
    ionization edges, then its ``q + 1 -> q`` recombination edges.
    ``values`` holds the rates in ``cm^3 s^-1`` (``linear``) or their natural
    logarithms (``log``) on the provider temperature grid, shape
    ``(n_te, n_edge)``. ``steps`` is ``values[k + 1] - values[k]``, the same
    difference the per-element interpolation forms at runtime, so linear
    interpolation gives identical floating-point results on both paths. In
    ``log`` mode the logarithms are taken once over the whole table, so
    results may differ from the per-element path in the last bit.
    """

    element_symbols: tuple[str, ...]
    interpolation: ChargeStateRateInterpolationMode
    values: Array2D
    steps: Array2D
    log_unavailable_element: str | None


@dataclass(frozen=True)
class ChargeStateRateProvider:
    """Finite runtime evaluator for ionization/recombination rates.

    Charge-state rate tables preserve NaNs because those values describe the
    raw AtomDB domain. The evolution ODE kernel needs finite RHS values, so this
    provider applies the NaN treatment explicitly at construction. The
    provider also owns interpolation and maps temperatures outside the table
    range to endpoint rates.
    """

    table: ChargeStateRateTable | ChargeTransitionRateTable
    policy: ChargeStateRatePolicy = field(default_factory=ChargeStateRatePolicy)
    multiple_ionization: bool = False
    _finite_table: ChargeStateRateTable | ChargeTransitionRateTable = field(init=False, repr=False)
    _log_unavailable_elements: frozenset[str] = field(init=False, repr=False)
    _te_grid_keV: Array1D = field(init=False, repr=False)
    _concatenated_cache: dict[tuple[str, ...], ConcatenatedChargeStateRates] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _table_digest: list[str] = field(default_factory=list, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Apply the explicit runtime NaN policy and validate interpolation support."""
        self.policy.validate()
        if not isinstance(self.multiple_ionization, bool):
            raise ValueError("multiple_ionization must be True or False.")
        if self.multiple_ionization and not isinstance(self.table, ChargeTransitionRateTable):
            raise ValueError(
                "Multiple ionization requires the multiple-ionization transition table."
            )
        table = (
            self.table.single_ionization_table()
            if isinstance(self.table, ChargeTransitionRateTable) and not self.multiple_ionization
            else self.table
        )
        finite_table = table.to_finite(nan_policy=self.policy.nan_policy)
        log_unavailable: set[str] = set()
        if self.policy.interpolation == "log":
            for element in finite_table.ionization_cm3_s:
                ion = np.asarray(finite_table.ionization_cm3_s[element], dtype=np.float64)
                rec = np.asarray(finite_table.recombination_cm3_s[element], dtype=np.float64)
                if np.any(ion <= 0.0) or np.any(rec <= 0.0):
                    log_unavailable.add(element)

        object.__setattr__(self, "_finite_table", finite_table)
        object.__setattr__(self, "_log_unavailable_elements", frozenset(log_unavailable))
        object.__setattr__(self, "_te_grid_keV", finite_table.te_grid_keV)

    @property
    def te_grid_keV(self) -> Array1D:
        """Return the electron-temperature grid in keV."""
        return self._finite_table.te_grid_keV

    @property
    def ionization_cm3_s(self) -> dict[str, Array2D]:
        """Return finite ionization-rate arrays in ``cm^3 s^-1``."""
        return dict(self._finite_table.ionization_cm3_s)

    @property
    def recombination_cm3_s(self) -> dict[str, Array2D]:
        """Return finite recombination-rate arrays in ``cm^3 s^-1``."""
        return dict(self._finite_table.recombination_cm3_s)

    @property
    def atomdb_version(self) -> str:
        """Return the AtomDB version recorded by the source table."""
        return str(self._finite_table.atomdb_version)

    @property
    def interpolation(self) -> ChargeStateRateInterpolationMode:
        """Return the configured temperature interpolation mode."""
        return self.policy.interpolation

    @property
    def nan_policy(self) -> ChargeStateRateNanPolicy:
        """Return the rule used to make raw table NaNs finite."""
        return self.policy.nan_policy

    @property
    def temperature_policy(self) -> ChargeStateRateTemperaturePolicy:
        """Return the rule used outside the tabulated temperature range."""
        return self.policy.temperature_policy

    def with_interpolation(
        self,
        interpolation: ChargeStateRateInterpolationMode,
    ) -> "ChargeStateRateProvider":
        """Return a provider over the same table with a different interpolation mode."""
        return replace(self, policy=replace(self.policy, interpolation=interpolation))

    def _rate_grids(self, element: str) -> tuple[Array1D, Array2D, Array2D]:
        if element not in self._finite_table.ionization_cm3_s:
            raise KeyError(f"Rate table does not contain element {element!r}.")
        if self.policy.interpolation == "log" and element in self._log_unavailable_elements:
            raise ValueError(
                f"Rates for element {element!r} are not strictly positive over the "
                "temperature grid; log interpolation is unavailable."
            )
        return (
            self._te_grid_keV,
            np.asarray(self._finite_table.ionization_cm3_s[element], dtype=np.float64),
            np.asarray(self._finite_table.recombination_cm3_s[element], dtype=np.float64),
        )

    def _prepare_interpolation(self, te_keV: float) -> _TemperatureInterpolation:
        te_keV = _as_runtime_temperature_keV(te_keV)
        te_grid = self._te_grid_keV
        te_eval = float(np.clip(te_keV, te_grid[0], te_grid[-1]))
        if te_grid.size == 1 or te_eval <= te_grid[0]:
            return _TemperatureInterpolation(0, 0, 0.0, 0.0, te_eval)
        if te_eval >= te_grid[-1]:
            last = te_grid.size - 1
            return _TemperatureInterpolation(last, last, 0.0, 0.0, te_eval)

        upper = int(np.searchsorted(te_grid, te_eval, side="right"))
        lower = upper - 1
        t0 = float(te_grid[lower])
        t1 = float(te_grid[upper])
        if self.policy.interpolation == "linear":
            width = t1 - t0
            weight = (te_eval - t0) / width
        else:
            log_t0 = float(np.log(t0))
            width = float(np.log(t1)) - log_t0
            weight = (float(np.log(te_eval)) - log_t0) / width
        return _TemperatureInterpolation(lower, upper, weight, width, te_eval)

    def _interpolate_flat(
        self, element: str, prepared: _TemperatureInterpolation
    ) -> tuple[Array1D, Array1D]:
        """Interpolate rates for one element using the shared temperature interval."""
        _, ion_grid, rec_grid = self._rate_grids(element)
        lower, upper, weight = prepared.lower, prepared.upper, prepared.weight
        if lower == upper:
            return ion_grid[lower].copy(), rec_grid[lower].copy()
        ion0 = ion_grid[lower]
        ion1 = ion_grid[upper]
        rec0 = rec_grid[lower]
        rec1 = rec_grid[upper]

        if self.policy.interpolation == "linear":
            ion = ion0 + weight * (ion1 - ion0)
            rec = rec0 + weight * (rec1 - rec0)
            return np.asarray(ion, dtype=np.float64), np.asarray(rec, dtype=np.float64)

        log_ion = np.log(ion0) + weight * (np.log(ion1) - np.log(ion0))
        log_rec = np.log(rec0) + weight * (np.log(rec1) - np.log(rec0))
        return np.exp(log_ion), np.exp(log_rec)

    def _interpolate_flat_with_derivative(
        self,
        element: str,
        prepared: _TemperatureInterpolation,
    ) -> tuple[Array1D, Array1D, Array1D, Array1D]:
        """Interpolate rates and return temperature derivatives at one ``te_keV``."""
        _, ion_grid, rec_grid = self._rate_grids(element)
        lower, upper, weight = prepared.lower, prepared.upper, prepared.weight
        if lower == upper:
            return (
                ion_grid[lower].copy(),
                rec_grid[lower].copy(),
                np.zeros_like(ion_grid[lower]),
                np.zeros_like(rec_grid[lower]),
            )

        ion0 = ion_grid[lower]
        ion1 = ion_grid[upper]
        rec0 = rec_grid[lower]
        rec1 = rec_grid[upper]

        if self.policy.interpolation == "linear":
            slope_ion = (ion1 - ion0) / prepared.interval_width
            slope_rec = (rec1 - rec0) / prepared.interval_width
            ion = ion0 + weight * (ion1 - ion0)
            rec = rec0 + weight * (rec1 - rec0)
            return (
                np.asarray(ion, dtype=np.float64),
                np.asarray(rec, dtype=np.float64),
                np.asarray(slope_ion, dtype=np.float64),
                np.asarray(slope_rec, dtype=np.float64),
            )

        dlogt = prepared.interval_width

        log_ion0 = np.log(ion0)
        log_ion1 = np.log(ion1)
        log_rec0 = np.log(rec0)
        log_rec1 = np.log(rec1)
        slope_log_ion = (log_ion1 - log_ion0) / dlogt
        slope_log_rec = (log_rec1 - log_rec0) / dlogt
        log_ion = log_ion0 + weight * (log_ion1 - log_ion0)
        log_rec = log_rec0 + weight * (log_rec1 - log_rec0)
        ion = np.exp(log_ion)
        rec = np.exp(log_rec)
        dion_dte = ion * slope_log_ion / prepared.te_keV
        drec_dte = rec * slope_log_rec / prepared.te_keV
        return (
            np.asarray(ion, dtype=np.float64),
            np.asarray(rec, dtype=np.float64),
            np.asarray(dion_dte, dtype=np.float64),
            np.asarray(drec_dte, dtype=np.float64),
        )

    def _expand_ionization(self, element, values):
        if not isinstance(self._finite_table, ChargeTransitionRateTable):
            return values
        size = atomic_number(element) + 1
        matrix = np.zeros((size, size))
        matrix[
            self._finite_table.destination_charge[element],
            self._finite_table.source_charge[element],
        ] = values
        return matrix

    def ionization_edges(self, element: str) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Return ``(source_charge, destination_charge)`` of each upward edge.

        The order matches the flat ionization rates of
        :meth:`interpolate_many_flat`. Adjacent mode uses ``q -> q + 1``.
        """
        if element not in self._finite_table.ionization_cm3_s:
            raise KeyError(f"Rate table does not contain element {element!r}.")
        if isinstance(self._finite_table, ChargeTransitionRateTable):
            return (
                np.asarray(self._finite_table.source_charge[element], dtype=np.int64),
                np.asarray(self._finite_table.destination_charge[element], dtype=np.int64),
            )
        source = np.arange(atomic_number(element), dtype=np.int64)
        return source, source + 1

    def interpolate_many_flat(self, elements: Iterable[str], te_keV: float):
        """Return unexpanded ``(ionization, recombination)`` rates per element.

        Ionization values follow :meth:`ionization_edges`; recombination entry
        ``q`` is the ``q + 1 -> q`` rate. One temperature lookup is shared.
        """
        prepared = self._prepare_interpolation(te_keV)
        return [self._interpolate_flat(element, prepared) for element in elements]

    def interpolate_many_flat_with_derivative(self, elements: Iterable[str], te_keV: float):
        """Return unexpanded rates and their per-keV derivatives per element.

        Each entry is ``(ionization, recombination, d_ionization, d_recombination)``
        in the order of :meth:`interpolate_many_flat`. Outside the tabulated
        range the clipped rates are constant, so their derivatives are zero.
        """
        prepared = self._prepare_interpolation(te_keV)
        return [self._interpolate_flat_with_derivative(element, prepared) for element in elements]

    def preloaded_key(self, elements: Iterable[str]) -> tuple[str, bool, str, tuple[str, ...]]:
        """Return the key that matches this provider's joined rates across processes."""
        if not self._table_digest:
            self._table_digest.append(str(self.table.content_digest()))
        return (
            self._table_digest[0],
            bool(self.multiple_ionization),
            f"{self.policy.interpolation}/{self.policy.nan_policy}/{self.policy.temperature_policy}",
            tuple(elements),
        )

    def concatenated_rates(self, elements: Iterable[str]) -> ConcatenatedChargeStateRates:
        """Join the finite rate grids of ``elements`` for one-shot interpolation.

        The result is kept per element tuple, so a provider reused across
        problems joins its grids once.  Rates installed with
        :func:`install_preloaded_concatenated_rates` (read-only memory maps
        shared between worker processes) are used when their key matches.
        """
        symbols = tuple(elements)
        cached = self._concatenated_cache.get(symbols)
        if cached is not None:
            return cached
        if _PRELOADED:
            preloaded = _PRELOADED.get(self.preloaded_key(symbols))
            if preloaded is not None:
                self._concatenated_cache[symbols] = preloaded
                return preloaded
        rates = self._join_rates(symbols)
        self._concatenated_cache[symbols] = rates
        return rates

    def _join_rates(self, symbols: tuple[str, ...]) -> ConcatenatedChargeStateRates:
        n_te = self._te_grid_keV.size
        columns: list[Array2D] = []
        log_unavailable: str | None = None
        for element in symbols:
            if element not in self._finite_table.ionization_cm3_s:
                raise KeyError(f"Rate table does not contain element {element!r}.")
            if (
                self.policy.interpolation == "log"
                and element in self._log_unavailable_elements
                and log_unavailable is None
            ):
                # Raised lazily at interpolation time, as the per-element path does.
                log_unavailable = element
            for grid in (
                self._finite_table.ionization_cm3_s[element],
                self._finite_table.recombination_cm3_s[element],
            ):
                columns.append(np.asarray(grid, dtype=np.float64).reshape(n_te, -1))
        values = (
            np.concatenate(columns, axis=1) if columns else np.zeros((n_te, 0), dtype=np.float64)
        )
        if self.policy.interpolation == "log" and log_unavailable is None:
            values = np.log(values)
        steps = values[1:] - values[:-1]
        values.setflags(write=False)
        steps.setflags(write=False)
        return ConcatenatedChargeStateRates(
            element_symbols=symbols,
            interpolation=self.policy.interpolation,
            values=values,
            steps=steps,
            log_unavailable_element=log_unavailable,
        )

    def _check_concatenated(self, rates: ConcatenatedChargeStateRates) -> None:
        if rates.interpolation != self.policy.interpolation:
            raise ValueError("Concatenated rates were prepared for another interpolation mode.")
        if rates.log_unavailable_element is not None:
            self._rate_grids(rates.log_unavailable_element)  # raises the per-element error

    def interpolate_concatenated(
        self, rates: ConcatenatedChargeStateRates, te_keV: float
    ) -> Array1D:
        """Return the concatenated flat rates of :meth:`interpolate_many_flat`.

        Values equal the concatenated per-element results (bitwise for
        ``linear``; see :class:`ConcatenatedChargeStateRates` for ``log``).
        """
        prepared = self._prepare_interpolation(te_keV)
        self._check_concatenated(rates)
        lower, upper = prepared.lower, prepared.upper
        if lower == upper:
            value = rates.values[lower].copy()
        else:
            value = rates.values[lower] + prepared.weight * rates.steps[lower]
        return np.exp(value) if rates.interpolation == "log" else value

    def interpolate_concatenated_with_derivative(
        self, rates: ConcatenatedChargeStateRates, te_keV: float
    ) -> tuple[Array1D, Array1D]:
        """Return concatenated rates and their per-keV temperature derivatives.

        Matches :meth:`interpolate_many_flat_with_derivative`; the derivative
        is zero on the clipped constant segments outside the grid.
        """
        prepared = self._prepare_interpolation(te_keV)
        self._check_concatenated(rates)
        lower, upper = prepared.lower, prepared.upper
        if lower == upper:
            value = rates.values[lower].copy()
            rate = np.exp(value) if rates.interpolation == "log" else value
            return rate, np.zeros_like(rate)
        step = rates.steps[lower]
        value = rates.values[lower] + prepared.weight * step
        slope = step / prepared.interval_width
        if rates.interpolation == "linear":
            return value, slope
        rate = np.exp(value)
        return rate, rate * slope / prepared.te_keV

    def interpolate(self, element: str, te_keV: float):
        """Return upward ionization rates and q+1 -> q recombination rates.

        Without multiple ionization this is a vector; with it, a matrix
        with row=destination, column=source, and zero diagonal.
        """
        ion, rec = self._interpolate_flat(element, self._prepare_interpolation(te_keV))
        return self._expand_ionization(element, ion), rec

    def interpolate_with_derivative(self, element: str, te_keV: float):
        """Return rates and their per-keV derivatives in the same layout."""
        ion, rec, dion, drec = self._interpolate_flat_with_derivative(
            element, self._prepare_interpolation(te_keV)
        )
        return (
            self._expand_ionization(element, ion),
            rec,
            self._expand_ionization(element, dion),
            drec,
        )

    def interpolate_many(self, elements: Iterable[str], te_keV: float):
        """Return rates for the requested elements, sharing one temperature lookup."""
        prepared = self._prepare_interpolation(te_keV)
        rates = {}
        for element in elements:
            ion, rec = self._interpolate_flat(element, prepared)
            rates[element] = self._expand_ionization(element, ion), rec
        return rates

    def interpolate_many_with_derivative(self, elements: Iterable[str], te_keV: float):
        """Return rates and per-keV derivatives with one shared temperature lookup."""
        prepared = self._prepare_interpolation(te_keV)
        rates = {}
        for element in elements:
            ion, rec, dion, drec = self._interpolate_flat_with_derivative(element, prepared)
            rates[element] = (
                self._expand_ionization(element, ion),
                rec,
                self._expand_ionization(element, dion),
                drec,
            )
        return rates


_PRELOADED: dict[tuple[str, bool, str, tuple[str, ...]], ConcatenatedChargeStateRates] = {}

_PROVIDERS_MAX = 4
_PROVIDERS: OrderedDict[tuple[int, bool], ChargeStateRateProvider] = OrderedDict()
_PROVIDERS_LOCK = threading.Lock()


def shared_rate_provider(
    table: ChargeStateRateTable | ChargeTransitionRateTable, *, multiple_ionization: bool
) -> ChargeStateRateProvider:
    """Return one provider per loaded table and ionization mode in this process.

    The provider copies the table into its finite form and keeps the joined
    grids (about 140 MiB for Z = 1-30), so reusing it for each evolution of the
    same table avoids rebuilding them.  The table object itself is the key;
    the cache holds it, so its ``id`` cannot be reused while the entry lives.
    """
    key = (id(table), bool(multiple_ionization))
    with _PROVIDERS_LOCK:
        provider = _PROVIDERS.get(key)
        if provider is not None and provider.table is table:
            _PROVIDERS.move_to_end(key)
            return provider
    provider = ChargeStateRateProvider(table=table, multiple_ionization=multiple_ionization)
    with _PROVIDERS_LOCK:
        _PROVIDERS[key] = provider
        while len(_PROVIDERS) > _PROVIDERS_MAX:
            _PROVIDERS.popitem(last=False)
    return provider


def install_preloaded_concatenated_rates(
    key: tuple[str, bool, str, tuple[str, ...]], rates: ConcatenatedChargeStateRates
) -> None:
    """Register joined rates (for example read-only memory maps) for providers with ``key``."""
    if rates.element_symbols != key[3]:
        raise ValueError("Preloaded rates do not match the element tuple of their key.")
    _PRELOADED[key] = rates
    # A provider that already joined these grids switches to the preloaded copy,
    # so its private copy can be freed.
    with _PROVIDERS_LOCK:
        providers = list(_PROVIDERS.values())
    for provider in providers:
        if key[3] in provider._concatenated_cache and provider.preloaded_key(key[3]) == key:
            provider._concatenated_cache[key[3]] = rates


__all__ = [
    "Array1D",
    "Array2D",
    "ChargeStateRateNanPolicy",
    "ChargeStateRatePolicy",
    "ChargeStateRateProvider",
    "ChargeStateRateInterpolationMode",
    "ChargeStateRateTemperaturePolicy",
    "ConcatenatedChargeStateRates",
    "install_preloaded_concatenated_rates",
    "shared_rate_provider",
]
