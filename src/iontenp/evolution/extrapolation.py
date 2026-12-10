"""Record where an evolution used rate coefficients extrapolated beyond AtomDB's fits.

``iontenp atomic-data prepare`` stores, for each transition, the table
temperatures at which AtomDB's fit does not cover the rate and the tabulated
value is AtomDB's extrapolation (``metadata["extrapolated_rates"]``).  This
module compares a result's electron temperature with those ranges.

The warning uses an impact estimate rather than the presence of an ion.  For a
transition ``a -> b`` with coefficient ``C_ab`` (cm^3 s^-1), the estimate at a
stored sample is ``f_a C_ab(T_e) / L_b(T_e)``, where ``L_b`` is the total
ionization plus recombination coefficient out of ``b``.  At steady state this
is the part of the fraction ``f_b`` supplied by the extrapolated transition
(both sides scale with ``n_e``, which cancels).  Out of steady state it is an
order-of-magnitude estimate, not a bound.
"""

from __future__ import annotations

import warnings
from typing import Mapping

import numpy as np

from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.core.result import EvolutionResult

DEFAULT_EXTRAPOLATION_WARNING_FRACTION = 1.0e-3


def _column_rates(table, element: str, *, multiple_ionization: bool):
    """Return ``(src, dst, ionization[T, edge], recombination[T, q])`` with NaN as zero."""
    ion = np.nan_to_num(np.asarray(table.ionization_cm3_s[element], dtype=float), nan=0.0)
    rec = np.nan_to_num(np.asarray(table.recombination_cm3_s[element], dtype=float), nan=0.0)
    if hasattr(table, "source_charge"):
        src = np.asarray(table.source_charge[element], dtype=int)
        dst = np.asarray(table.destination_charge[element], dtype=int)
    else:
        src = np.arange(ion.shape[1])
        dst = src + 1
    if not multiple_ionization:
        keep = dst == src + 1
        src, dst, ion = src[keep], dst[keep], ion[:, keep]
    return src, dst, ion, rec


def _at(grid_K, values, te_K):
    """Linear interpolation in temperature with endpoint values outside the grid."""
    return np.interp(te_K, grid_K, values)


def _impact_estimate(table, element, entry, fractions, te_K, *, multiple_ionization):
    grid = np.asarray(table.te_grid_K, dtype=float)
    src, dst, ion, rec = _column_rates(table, element, multiple_ionization=multiple_ionization)
    a, b = int(entry["source_charge"]), int(entry["destination_charge"])
    if entry["process"] == "recombination":
        rate = _at(grid, rec[:, b], te_K)
    else:
        rate = _at(grid, ion[:, (src == a) & (dst == b)].sum(axis=1), te_K)
    loss = _at(grid, ion[:, src == b].sum(axis=1), te_K)
    if b > 0:
        loss = loss + _at(grid, rec[:, b - 1], te_K)
    supplied = fractions[:, a] * rate
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(supplied > 0, supplied / loss, 0.0)


def _temperature_range_K(grid_K: np.ndarray, start_K: float, end_K: float):
    """Return the open range of Te whose interpolated rate uses an extrapolated grid value."""
    start = int(np.searchsorted(grid_K, start_K))
    end = int(np.searchsorted(grid_K, end_K))
    lower = float(grid_K[start - 1]) if start > 0 else 0.0
    # Above the grid the rate is held at its endpoint value, which is extrapolated.
    upper = float(grid_K[end + 1]) if end + 1 < grid_K.size else None
    return lower, upper


def extrapolated_rate_exposure(
    result: EvolutionResult,
    table,
    *,
    multiple_ionization: bool,
) -> list[dict[str, object]]:
    """Return every ion of ``result`` whose rate was extrapolated at a stored sample.

    For each transition ``a -> b``, the record gives the electron-temperature
    range in which the rate uses an extrapolated table value, the first and last
    stored time inside it, the largest fraction of the source ion ``a`` (the
    recombining ion ``q+1`` for recombination) within its element at those
    times, and the largest impact estimate ``f_a C_ab / L_b`` (see the module
    docstring).  Only stored samples are examined.
    """
    entries = table.metadata.get("extrapolated_rates")
    if not isinstance(entries, Mapping):
        return []
    grid_K = np.asarray(table.te_grid_K, dtype=float)
    te_K = np.asarray(result.te_keV, dtype=float) * K_PER_KEV
    records: list[dict[str, object]] = []
    for element in result.element_symbols:
        fractions = result.ion_fractions.get(element)
        if fractions is None:
            continue
        for entry in entries.get(element, ()):
            source, destination = int(entry["source_charge"]), int(entry["destination_charge"])
            if (
                entry["process"] == "ionization"
                and not multiple_ionization
                and destination != source + 1
            ):
                continue
            for start_K, end_K in entry["extrapolated_K"]:
                lower, upper = _temperature_range_K(grid_K, start_K, end_K)
                inside = te_K > lower
                if upper is not None:
                    inside &= te_K < upper
                if not np.any(inside):
                    continue
                times = np.asarray(result.t_s)[inside]
                impact = _impact_estimate(
                    table,
                    element,
                    entry,
                    np.asarray(fractions)[inside],
                    te_K[inside],
                    multiple_ionization=multiple_ionization,
                )
                records.append(
                    {
                        "element": element,
                        "process": str(entry["process"]),
                        "source_charge": source,
                        "destination_charge": destination,
                        "temperature_range_K": [lower, upper],
                        "time_range_s": [float(times[0]), float(times[-1])],
                        "max_source_fraction": float(np.max(fractions[inside, source])),
                        "max_impact_estimate": float(np.max(impact)),
                    }
                )
    return records


_SHOWN = 5
_EXPLANATION = (
    "The calculation itself is unchanged. If these ions matter for your result, treat them "
    "as uncertain or compare with another atomic database.\n"
    "Details: result.meta['extrapolated_rates']. Threshold: extrapolation_warning_fraction "
    "of iontenp.evolve. Explanation: the iontenp documentation, Atomic data > "
    '"Rates extrapolated beyond AtomDB\'s fits".'
)


def _ion(element: str, charge: int) -> str:
    return f"{element} {charge}+" if charge else f"{element} 0 (neutral)"


def _temperature_text(range_K) -> str:
    lower, upper = range_K
    if upper is None:
        return f"Te > {lower:.2e} K"
    return f"{lower:.2e} K < Te < {upper:.2e} K"


def describe_transition(record: Mapping[str, object]) -> str:
    """Return one human-readable line for a flagged transition record."""
    element = str(record["element"])
    start, end = record["time_range_s"]
    return (
        f"{_ion(element, int(record['source_charge']))} -> "
        f"{_ion(element, int(record['destination_charge']))} {record['process']}: "
        f"up to {float(record['max_impact_estimate']):.1e} of all {element}, at "
        f"{_temperature_text(record['temperature_range_K'])} "
        f"(t = {float(start):.2e} to {float(end):.2e} s)"
    )


def flagged_transitions(records, *, warning_fraction: float) -> list[dict[str, object]]:
    """Return the records whose impact estimate exceeds ``warning_fraction``, largest first."""
    flagged = [dict(r) for r in records if r["max_impact_estimate"] > warning_fraction]
    return sorted(flagged, key=lambda r: -float(r["max_impact_estimate"]))


def extrapolation_warning_text(
    lines: list[str], *, count: int, warning_fraction: float, scope: str = "this run"
) -> str:
    """Return the warning text for ``count`` flagged transitions described by ``lines``."""
    shown = "\n".join(f"  {line}" for line in lines[:_SHOWN])
    more = f"\n  ... and {count - _SHOWN} more" if count > _SHOWN else ""
    noun = "transition" if count == 1 else "transitions"
    return (
        f"AtomDB's rate fits do not cover the electron temperatures reached in {scope} for "
        f"{count} {noun}, so AtomDB's extrapolation of the fit was used. The extrapolated "
        "rate may set this much of the ion it produces (steady-state estimate; warning "
        f"threshold {warning_fraction:g}):\n{shown}{more}\n{_EXPLANATION}"
    )


def warn_extrapolated_rates(
    records: list[dict[str, object]], *, warning_fraction: float, stacklevel: int = 3
) -> None:
    """Emit one warning listing the transitions whose impact estimate exceeds the fraction."""
    flagged = flagged_transitions(records, warning_fraction=warning_fraction)
    if not flagged:
        return
    warnings.warn(
        extrapolation_warning_text(
            [describe_transition(r) for r in flagged],
            count=len(flagged),
            warning_fraction=warning_fraction,
        ),
        UserWarning,
        stacklevel=stacklevel,
    )


def extrapolation_meta(
    result: EvolutionResult,
    table,
    *,
    multiple_ionization: bool,
    warning_fraction: float,
    warn: bool = True,
) -> dict[str, object]:
    """Return the ``result.meta['extrapolated_rates']`` record and warn if needed.

    ``warn=False`` only records; callers that run many evolutions (table models)
    collect the records and warn once.
    """
    records = extrapolated_rate_exposure(result, table, multiple_ionization=multiple_ionization)
    if warn:
        # 6 points at the caller of iontenp.evolve.
        warn_extrapolated_rates(records, warning_fraction=warning_fraction, stacklevel=6)
    return {"warning_fraction": float(warning_fraction), "ions": records}


__all__ = [
    "DEFAULT_EXTRAPOLATION_WARNING_FRACTION",
    "describe_transition",
    "extrapolation_warning_text",
    "flagged_transitions",
    "extrapolated_rate_exposure",
    "extrapolation_meta",
    "warn_extrapolated_rates",
]
