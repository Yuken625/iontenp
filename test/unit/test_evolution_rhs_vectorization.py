"""Vectorized RHS kernels must reproduce the original per-pair/per-stage loops."""

from __future__ import annotations

import numpy as np
import pytest

from iontenp.core.constants import E_CHARGE_ESU, ERG_PER_KEV, HBAR_ERG_S
from iontenp.evolution.collisions import (
    debye_length_cm,
)
from iontenp.evolution.ionization import element_ionization_rhs
from iontenp.evolution.state import (
    build_plasma_composition,
    runtime_plasma_state_from_ion_fractions,
)
from iontenp.evolution.thermal import (
    _stage_resolved_coulomb_kernel,
    internal_energy_rhs,
    prepare_thermal_exchange,
)

COMPOSITION = {"H": 1.0, "He": 0.1, "C": 3e-4, "O": 7e-4, "Si": 3e-5, "Fe": 3e-5}


def _reference_kernel(*, plasma, kt_erg, prepared):
    """Independent per-stage double sum of ln Lambda_qr, kept as the test oracle.

    ln Lambda_qr = max(ln(lambda_D / max(b_cl, b_q)), 2) with
    b_cl = q r e^2 / (3 mu u^2) and b_q = hbar / (2 mu sqrt(3 u^2)).
    """
    debye_cm = debye_length_cm(plasma, kt_erg)
    masses = 1.0 / np.asarray(prepared.inv_masses_g)
    fractions = (
        np.ones(1),
        *(np.asarray(plasma.ion_fractions[s])[1:] for s in plasma.composition.element_symbols),
    )
    weighted = tuple(f * q2 for f, q2 in zip(fractions, prepared.positive_charge_squared))
    n = len(fractions)
    kernel = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            mu = masses[i] * masses[j] / (masses[i] + masses[j])
            u2 = kt_erg[i] / masses[i] + kt_erg[j] / masses[j]
            q = prepared.positive_charge_axes[i]
            r = prepared.positive_charge_axes[j]
            b_cl = np.multiply.outer(q, r) * E_CHARGE_ESU**2 / (3.0 * mu * u2)
            b_q = HBAR_ERG_S / (2.0 * mu * np.sqrt(3.0 * u2))
            ln_lambda = np.maximum(np.log(debye_cm / np.maximum(b_cl, b_q)), 2.0)
            kernel[i, j] = kernel[j, i] = float(weighted[i] @ ln_lambda @ weighted[j])
    return kernel


def _reference_ionization_rhs(f, ne, ion, rec):
    """Original per-stage loop (pre-vectorization)."""
    z = ion.shape[0]
    rhs = np.zeros_like(f)
    rhs[0] = -ne * ion[0] * f[0] + ne * rec[0] * f[1]
    for q in range(1, z):
        rhs[q] = (
            ne * ion[q - 1] * f[q - 1] - ne * (ion[q] + rec[q - 1]) * f[q] + ne * rec[q] * f[q + 1]
        )
    rhs[z] = ne * ion[z - 1] * f[z - 1] - ne * rec[z - 1] * f[z]
    return rhs


def _plasma(rng, *, n_ion_cm3, kt_keV_range):
    composition = build_plasma_composition(COMPOSITION, n_ion_cm3)
    fractions = {}
    for element in composition.elements:
        raw = rng.random(element.atomic_number + 1) ** 4
        raw[0] *= 0.01  # mostly ionized so n_e > 0
        fractions[element.symbol] = raw / raw.sum()
    n_species = len(composition.species_symbols)
    kt_keV = 10.0 ** rng.uniform(*np.log10(kt_keV_range), size=n_species)
    densities = np.asarray(composition.ion_densities_cm3)
    n_e = float(np.sum(densities * [np.dot(np.arange(len(f)), f) for f in fractions.values()]))
    species_density = np.concatenate(([n_e], densities))
    eps = 1.5 * species_density * kt_keV * ERG_PER_KEV
    return runtime_plasma_state_from_ion_fractions(composition, eps, fractions)


@pytest.mark.parametrize(
    ("n_ion_cm3", "kt_keV_range"),
    [
        (1.0, (1e-2, 1e2)),  # SNR-like: fast path everywhere
        (1e-4, (1e-3, 1e3)),
        (1e22, (1e-4, 1e-2)),  # dense, cold: logarithm floor active for some pairs
    ],
)
def test_vectorized_coulomb_kernel_matches_reference_loop(n_ion_cm3, kt_keV_range):
    rng = np.random.default_rng(20261126)
    for _ in range(20):
        plasma = _plasma(rng, n_ion_cm3=n_ion_cm3, kt_keV_range=kt_keV_range)
        prepared = prepare_thermal_exchange(plasma.composition)
        kt_erg = np.asarray(plasma.kt_erg)
        got = _stage_resolved_coulomb_kernel(plasma=plasma, kt_erg=kt_erg, prepared=prepared)
        want = _reference_kernel(plasma=plasma, kt_erg=kt_erg, prepared=prepared)
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0.0)
        np.testing.assert_array_equal(got, got.T)


def test_dense_cold_case_exercises_logarithm_floor():
    rng = np.random.default_rng(7)
    plasma = _plasma(rng, n_ion_cm3=1e22, kt_keV_range=(1e-4, 1e-2))
    prepared = prepare_thermal_exchange(plasma.composition)
    kt_erg = np.asarray(plasma.kt_erg)
    debye = debye_length_cm(plasma, kt_erg)
    base = np.log(debye * np.maximum(kt_erg[:, None] + kt_erg[None, :], 1e-30) / E_CHARGE_ESU**2)
    assert np.any(base - prepared.stage_max_log_charge_product_matrix < 2.0)


def test_coulomb_exchange_still_conserves_energy():
    rng = np.random.default_rng(3)
    plasma = _plasma(rng, n_ion_cm3=1.0, kt_keV_range=(1e-2, 1e2))
    deps = internal_energy_rhs(0.0, plasma, prepared=prepare_thermal_exchange(plasma.composition))
    assert abs(np.sum(deps)) <= 1e-12 * np.sum(np.abs(deps))


def test_vectorized_ionization_rhs_matches_reference_loop_and_conserves():
    rng = np.random.default_rng(11)
    for z in (1, 2, 8, 26):
        for _ in range(20):
            f = rng.random(z + 1)
            f /= f.sum()
            ion = 10.0 ** rng.uniform(-16, -8, size=z)
            rec = 10.0 ** rng.uniform(-16, -10, size=z)
            ne = 10.0 ** rng.uniform(-4, 2)
            got = element_ionization_rhs(f, ne, ion, rec)
            want = _reference_ionization_rhs(f, ne, ion, rec)
            scale = ne * float(np.max(np.concatenate((ion * f[:-1], rec * f[1:]))))
            np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-14 * scale)
            assert abs(np.sum(got)) <= 1e-14 * scale * (z + 1)
    np.testing.assert_array_equal(
        element_ionization_rhs(np.ones(1), 1.0, np.zeros(0), np.zeros(0)), [0.0]
    )


def _transition_provider(rng, symbols):
    """All-electron provider with random multi-electron edges (one T point)."""
    from iontenp.atomic_data import AtomicDatabaseIdentity
    from iontenp.atomic_data.charge_transitions import ChargeTransitionRateTable
    from iontenp.core.constants import atomic_number
    from iontenp.evolution.charge_state_rates import ChargeStateRateProvider

    src, dst, ion, rec = {}, {}, {}, {}
    for symbol in symbols:
        z = atomic_number(symbol)
        edges = [(q, d) for q in range(z) for d in range(q + 1, min(z, q + 3) + 1)]
        src[symbol] = np.asarray([e[0] for e in edges])
        dst[symbol] = np.asarray([e[1] for e in edges])
        ion[symbol] = 10.0 ** rng.uniform(-16, -8, size=(2, len(edges)))
        rec[symbol] = 10.0 ** rng.uniform(-16, -10, size=(2, z))
    table = ChargeTransitionRateTable(
        te_grid_K=np.asarray([1e6, 1e8]),
        source_charge=src,
        destination_charge=dst,
        ionization_cm3_s=ion,
        recombination_cm3_s=rec,
        metadata={"database": AtomicDatabaseIdentity("atomdb", "3.1.3").to_mapping()},
    )
    return ChargeStateRateProvider(table=table, multiple_ionization=True)


@pytest.mark.parametrize("multiple_ionization", [False, True])
def test_charge_network_matches_per_element_rhs(multiple_ionization):
    from iontenp.evolution.ionization import charge_network_rhs, prepare_charge_network

    rng = np.random.default_rng(5)
    composition = build_plasma_composition(COMPOSITION, 1.0)
    provider = _transition_provider(rng, composition.element_symbols)
    if not multiple_ionization:
        from dataclasses import replace

        provider = replace(provider, multiple_ionization=False)
    network = prepare_charge_network(composition, provider)
    for te_keV in (0.1, 2.0, 50.0):
        fractions = {}
        for element in composition.elements:
            raw = rng.random(element.atomic_number + 1)
            fractions[element.symbol] = raw / raw.sum()
        flat = np.concatenate([fractions[s] for s in composition.element_symbols])
        ne = 1.3
        got = charge_network_rhs(
            network, flat, ne, provider.interpolate_many_flat(composition.element_symbols, te_keV)
        )
        expanded = provider.interpolate_many(composition.element_symbols, te_keV)
        for symbol, element_slice in zip(network.element_symbols, network.element_slices):
            want = element_ionization_rhs(fractions[symbol], ne, *expanded[symbol])
            scale = ne * max(
                float(np.max(np.abs(expanded[symbol][0]))), float(np.max(expanded[symbol][1]))
            )
            np.testing.assert_allclose(got[element_slice], want, rtol=0.0, atol=1e-14 * scale)
            assert abs(np.sum(got[element_slice])) <= 1e-14 * scale * element_slice.stop
