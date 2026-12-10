"""Ionization-state evolution terms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]


def _electron_transition_generator(ion, rec):
    """Build a column-source generator; also accepts signed rate derivatives."""
    if (
        ion.ndim != 2
        or ion.shape[0] != ion.shape[1]
        or rec.ndim != 1
        or len(rec) + 1 != len(ion)
        or np.any(np.triu(ion) != 0)
    ):
        raise ValueError(
            "Expected a strictly lower triangular ionization matrix and Z recombination rates."
        )
    matrix = ion.copy()
    q = np.arange(len(rec))
    matrix[q, q + 1] = rec
    np.fill_diagonal(matrix, -matrix.sum(axis=0))
    return matrix


def element_ionization_rhs(
    fractions: Array1D,
    ne_cm3: float,
    ionization_cm3_s: Array1D | Array2D,
    recombination_cm3_s: Array1D,
) -> Array1D:
    """Return the electron ionization/recombination RHS for one element.

    ``fractions[q]`` denotes charge state ``q=0..Z``; rate entry ``q``
    connects ``q`` and ``q+1``. The conservative flux form makes the stage
    derivatives sum to zero up to roundoff. Input fractions are not clipped
    or renormalized because this function defines the ODE vector field.
    A square ionization input instead stores all upward edges as
    [destination, source]; recombination keeps the adjacent vector layout.
    """
    f = np.asarray(fractions, dtype=np.float64)
    ion = np.asarray(ionization_cm3_s, dtype=np.float64)
    rec = np.asarray(recombination_cm3_s, dtype=np.float64)
    if not np.isfinite(ne_cm3) or ne_cm3 < 0.0:
        raise ValueError("ne_cm3 must be finite and non-negative.")
    if ion.ndim == 2:
        matrix = _electron_transition_generator(ion, rec)
        if f.shape != (len(matrix),):
            raise ValueError("Fractions do not match the transition matrix.")
        return float(ne_cm3) * (matrix @ f)
    if f.ndim != 1 or ion.ndim != 1 or rec.ndim != 1:
        raise ValueError("fractions, ionization_cm3_s, and recombination_cm3_s must be 1D.")
    if f.shape[0] != ion.shape[0] + 1 or ion.shape != rec.shape:
        raise ValueError(
            "Expected len(fractions)=len(ionization)+1 and matching ion/recomb lengths."
        )

    rhs = np.zeros_like(f)
    if ion.shape[0] == 0:
        return rhs
    # Net upward flux across edge q -> q+1. Each edge leaves stage q and
    # enters stage q+1, so the stage derivatives telescope to zero.
    net_flux = float(ne_cm3) * (ion * f[:-1] - rec * f[1:])
    rhs[:-1] -= net_flux
    rhs[1:] += net_flux
    return rhs


def element_ionization_jacobian_local(
    fractions: Array1D,
    ne_cm3: float,
    ionization_cm3_s: Array1D | Array2D,
    recombination_cm3_s: Array1D,
) -> Array2D:
    """Return ``d(rhs)/d(fractions)`` at fixed density and rates.

    The matrix follows the same ``q=0..Z`` charge ordering and complete
    upward-edge layout as :func:`element_ionization_rhs`.
    """
    f = np.asarray(fractions, dtype=np.float64)
    ion = np.asarray(ionization_cm3_s, dtype=np.float64)
    rec = np.asarray(recombination_cm3_s, dtype=np.float64)
    if not np.isfinite(ne_cm3) or ne_cm3 < 0.0:
        raise ValueError("ne_cm3 must be finite and non-negative.")
    if ion.ndim == 2:
        matrix = _electron_transition_generator(ion, rec)
        if f.shape != (len(matrix),):
            raise ValueError("Fractions do not match the transition matrix.")
        return float(ne_cm3) * matrix
    if f.ndim != 1 or ion.ndim != 1 or rec.ndim != 1:
        raise ValueError("fractions, ionization_cm3_s, and recombination_cm3_s must be 1D.")
    if f.shape[0] != ion.shape[0] + 1 or ion.shape != rec.shape:
        raise ValueError(
            "Expected len(fractions)=len(ionization)+1 and matching ion/recomb lengths."
        )

    z_nuclear = ion.shape[0]
    jac = np.zeros((f.shape[0], f.shape[0]), dtype=np.float64)
    if z_nuclear == 0:
        return jac

    ne = float(ne_cm3)
    jac[0, 0] = -ne * ion[0]
    jac[0, 1] = ne * rec[0]
    for q in range(1, z_nuclear):
        jac[q, q - 1] = ne * ion[q - 1]
        jac[q, q] = -ne * (ion[q] + rec[q - 1])
        jac[q, q + 1] = ne * rec[q]
    jac[z_nuclear, z_nuclear - 1] = ne * ion[z_nuclear - 1]
    jac[z_nuclear, z_nuclear] = -ne * rec[z_nuclear - 1]
    return jac


def element_ionization_rhs_derivatives(
    fractions: Array1D,
    ne_cm3: float,
    ionization_cm3_s: Array1D | Array2D,
    recombination_cm3_s: Array1D,
    dionization_dte_keV: Array1D | Array2D,
    drecombination_dte_keV: Array1D,
) -> tuple[Array2D, Array1D, Array1D]:
    """Return local, density-chain, and temperature-chain derivatives.

    Rate-temperature inputs are derivatives per keV. The returned density and
    temperature vectors hold ion fractions fixed, so callers can apply the
    remaining state-variable chain rules explicitly.
    """
    f = np.asarray(fractions, dtype=np.float64)
    ion = np.asarray(ionization_cm3_s, dtype=np.float64)
    rec = np.asarray(recombination_cm3_s, dtype=np.float64)
    dion_dte = np.asarray(dionization_dte_keV, dtype=np.float64)
    drec_dte = np.asarray(drecombination_dte_keV, dtype=np.float64)
    if dion_dte.shape != ion.shape or drec_dte.shape != rec.shape:
        raise ValueError("Rate derivatives must match ionization/recombination shapes.")

    local_jac = element_ionization_jacobian_local(
        f,
        ne_cm3,
        ion,
        rec,
    )
    rhs = element_ionization_rhs(
        f,
        ne_cm3,
        ion,
        rec,
    )

    if ion.ndim == 2:
        return (
            local_jac,
            _electron_transition_generator(ion, rec) @ f,
            float(ne_cm3) * (_electron_transition_generator(dion_dte, drec_dte) @ f),
        )

    if ne_cm3 == 0.0:
        d_rhs_dne = np.zeros_like(f)
    else:
        d_rhs_dne = rhs / float(ne_cm3)

    z_nuclear = ion.shape[0]
    d_rhs_dte = np.zeros_like(f)
    if z_nuclear == 0:
        return local_jac, d_rhs_dne, d_rhs_dte

    ne = float(ne_cm3)
    d_rhs_dte[0] = ne * (-dion_dte[0] * f[0] + drec_dte[0] * f[1])
    for q in range(1, z_nuclear):
        d_rhs_dte[q] = ne * (
            dion_dte[q - 1] * f[q - 1]
            - (dion_dte[q] + drec_dte[q - 1]) * f[q]
            + drec_dte[q] * f[q + 1]
        )
    d_rhs_dte[z_nuclear] = ne * (
        dion_dte[z_nuclear - 1] * f[z_nuclear - 1] - drec_dte[z_nuclear - 1] * f[z_nuclear]
    )
    return local_jac, d_rhs_dne, d_rhs_dte


@dataclass(frozen=True)
class PreparedChargeNetwork:
    """Static edge list of every electron transition in the ion-fraction block.

    Indices refer to the concatenated ion-fraction block in composition order.
    Ionization edges come first for each element (provider edge order), then
    its ``q + 1 -> q`` recombination edges, matching the concatenation of
    :meth:`ChargeStateRateProvider.interpolate_many_flat`.
    """

    element_symbols: tuple[str, ...]
    element_slices: tuple[slice, ...]
    source_index: npt.NDArray[np.int64]
    destination_index: npt.NDArray[np.int64]
    n_stage_total: int
    ionization_edge_mask: npt.NDArray[np.bool_] | None = None
    """True for ionization edges, False for recombination edges."""


def prepare_charge_network(composition, rate_provider) -> PreparedChargeNetwork:
    """Build the global transition edge list once per prepared problem."""
    sources: list[npt.NDArray[np.int64]] = []
    destinations: list[npt.NDArray[np.int64]] = []
    kinds: list[npt.NDArray[np.bool_]] = []
    slices: list[slice] = []
    offset = 0
    for element in composition.elements:
        n_stage = element.atomic_number + 1
        ion_src, ion_dst = rate_provider.ionization_edges(element.symbol)
        if (
            ion_src.shape != ion_dst.shape
            or np.any(ion_src < 0)
            or np.any(ion_dst >= n_stage)
            or np.any(ion_dst <= ion_src)
        ):
            raise ValueError(f"Invalid upward ionization edges for {element.symbol!r}.")
        rec_dst = np.arange(element.atomic_number, dtype=np.int64)
        sources.extend((offset + ion_src, offset + rec_dst + 1))
        destinations.extend((offset + ion_dst, offset + rec_dst))
        kinds.extend((np.ones(ion_src.size, dtype=bool), np.zeros(rec_dst.size, dtype=bool)))
        slices.append(slice(offset, offset + n_stage))
        offset += n_stage
    source_index = np.concatenate(sources) if sources else np.zeros(0, dtype=np.int64)
    destination_index = (
        np.concatenate(destinations) if destinations else np.zeros(0, dtype=np.int64)
    )
    ionization_edge_mask = np.concatenate(kinds) if kinds else np.zeros(0, dtype=bool)
    source_index.setflags(write=False)
    destination_index.setflags(write=False)
    ionization_edge_mask.setflags(write=False)
    return PreparedChargeNetwork(
        element_symbols=tuple(composition.element_symbols),
        element_slices=tuple(slices),
        source_index=source_index,
        destination_index=destination_index,
        n_stage_total=offset,
        ionization_edge_mask=ionization_edge_mask,
    )


def charge_network_rhs(
    network: PreparedChargeNetwork,
    fractions: Array1D,
    ne_cm3: float,
    flat_rates: list[tuple[Array1D, Array1D]],
) -> Array1D:
    """Return ``d f / d t`` for all elements from one edge-flux evaluation.

    Each edge carries ``n_e k f_source`` from its source to its destination
    stage, so per-element stage sums telescope to zero. Equivalent to
    :func:`element_ionization_rhs` with and without multiple ionization.
    """
    if not np.isfinite(ne_cm3) or ne_cm3 < 0.0:
        raise ValueError("ne_cm3 must be finite and non-negative.")
    f = np.asarray(fractions, dtype=np.float64)
    if f.shape != (network.n_stage_total,):
        raise ValueError("Fractions do not match the charge network.")
    rates = np.concatenate([part for pair in flat_rates for part in pair])
    return charge_network_rhs_from_rates(network, f, ne_cm3, rates)


def charge_network_edge_flux(
    network: PreparedChargeNetwork,
    fractions: Array1D,
    ne_cm3: float,
    rates: Array1D,
) -> Array1D:
    """Return the flux ``n_e k f_source`` of every edge in ``s^-1``.

    ``rates`` is the concatenation of the ``flat_rates`` of
    :func:`charge_network_rhs` (for example from
    :meth:`ChargeStateRateProvider.interpolate_concatenated`).
    """
    if not np.isfinite(ne_cm3) or ne_cm3 < 0.0:
        raise ValueError("ne_cm3 must be finite and non-negative.")
    f = np.asarray(fractions, dtype=np.float64)
    if f.shape != (network.n_stage_total,):
        raise ValueError("Fractions do not match the charge network.")
    rates = np.asarray(rates, dtype=np.float64)
    if rates.shape != network.source_index.shape:
        raise ValueError("Flat rates do not match the charge network edges.")
    return float(ne_cm3) * rates * f[network.source_index]


def charge_network_divergence(network: PreparedChargeNetwork, flux: Array1D) -> Array1D:
    """Return ``d f / d t``: each edge flux leaves its source and enters its destination."""
    return np.bincount(
        network.destination_index, weights=flux, minlength=network.n_stage_total
    ) - np.bincount(network.source_index, weights=flux, minlength=network.n_stage_total)


def charge_network_rhs_from_rates(
    network: PreparedChargeNetwork,
    fractions: Array1D,
    ne_cm3: float,
    rates: Array1D,
) -> Array1D:
    """Return ``d f / d t`` from rates already concatenated in edge order.

    Same as :func:`charge_network_rhs`.
    """
    return charge_network_divergence(
        network, charge_network_edge_flux(network, fractions, ne_cm3, rates)
    )


def charge_network_jacobian(
    network: PreparedChargeNetwork,
    fractions: Array1D,
    ne_cm3: float,
    flat_rates_with_derivative: list[tuple[Array1D, Array1D, Array1D, Array1D]],
) -> tuple[Array2D, Array1D, Array1D]:
    """Return the network derivative pieces at fixed ``n_e`` and ``T_e``.

    Returns ``(direct, rhs, d_rhs_dte)``: ``direct = d(df/dt)/df`` with
    ``n_e`` and ``T_e`` held fixed, the network RHS itself (linear in
    ``n_e``, so its ``n_e`` derivative is ``rhs / n_e``), and the derivative
    with respect to ``T_e`` in keV through the interpolated rates.
    """
    if not np.isfinite(ne_cm3) or ne_cm3 < 0.0:
        raise ValueError("ne_cm3 must be finite and non-negative.")
    f = np.asarray(fractions, dtype=np.float64)
    n = network.n_stage_total
    if f.shape != (n,):
        raise ValueError("Fractions do not match the charge network.")
    rates = np.concatenate([part for entry in flat_rates_with_derivative for part in entry[:2]])
    d_rates = np.concatenate([part for entry in flat_rates_with_derivative for part in entry[2:]])
    if rates.shape != network.source_index.shape or d_rates.shape != rates.shape:
        raise ValueError("Flat rates do not match the charge network edges.")
    src, dst = network.source_index, network.destination_index
    ne = float(ne_cm3)
    coefficient = ne * rates
    direct = np.zeros((n, n), dtype=np.float64)
    np.add.at(direct, (dst, src), coefficient)
    np.add.at(direct, (src, src), -coefficient)
    flux = coefficient * f[src]
    rhs = np.bincount(dst, weights=flux, minlength=n) - np.bincount(src, weights=flux, minlength=n)
    d_flux = ne * d_rates * f[src]
    d_rhs_dte = np.bincount(dst, weights=d_flux, minlength=n) - np.bincount(
        src, weights=d_flux, minlength=n
    )
    return direct, rhs, d_rhs_dte


__all__ = [
    "PreparedChargeNetwork",
    "charge_network_jacobian",
    "charge_network_rhs",
    "charge_network_divergence",
    "charge_network_edge_flux",
    "charge_network_rhs_from_rates",
    "prepare_charge_network",
    "Array1D",
    "Array2D",
    "element_ionization_jacobian_local",
    "element_ionization_rhs",
    "element_ionization_rhs_derivatives",
]
