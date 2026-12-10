"""Flat-array RHS building blocks must reproduce the per-element path.

Oracles are the per-element functions the flat path replaces: per-element rate
interpolation, the per-element runtime state, the per-pair partials loop of
the analytic Jacobian (copied from the pre-vectorization implementation), and
the per-element RHS assembly with :func:`energy_source_rhs`.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_evolution_analytic_jacobian import _problem

from iontenp.atomic_data.charge_state_rates import ChargeStateRateTable
from iontenp.core.constants import E_CHARGE_ESU
from iontenp.core.plasma import PlasmaState
from iontenp.evolution.charge_state_rates import ChargeStateRatePolicy, ChargeStateRateProvider
from iontenp.evolution.collisions import CoulombExchangeModel, pair_logarithm_bases
from iontenp.evolution.cooling import requires_ionization_only_rhs
from iontenp.evolution.ionization import charge_network_rhs
from iontenp.evolution.source_terms import energy_source_rhs
from iontenp.evolution.state import (
    RuntimePlasmaState,
    prepare_runtime_state,
    runtime_plasma_state_from_ion_fractions,
    runtime_plasma_state_from_state_vector,
)
from iontenp.evolution.state_vector import pack_state_vector, unpack_state_vector
from iontenp.evolution.thermal import (
    Array1D,
    CoulombExchangePartials,
    PreparedThermalExchange,
    coulomb_exchange_partials,
)

PROBLEMS = [
    dict(n_ion_cm3=1.0, kt_keV_range=(0.05, 20.0)),
    dict(n_ion_cm3=1.0, kt_keV_range=(1e-3, 1e-1)),
    dict(n_ion_cm3=1e22, kt_keV_range=(1e-4, 1e-2)),  # ln Lambda floor active
]


def _close(got, want, *, rtol=1e-12):
    """Componentwise relative agreement, with an absolute floor at the block scale."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    scale = float(np.max(np.abs(want))) if want.size else 0.0
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-14 * scale)


def _rate_provider(interpolation):
    grid_K = np.array([1e5, 1e6, 1e7, 1e8])
    rng = np.random.default_rng(1)
    ion = {
        s: 10.0 ** rng.uniform(-14, -9, size=(4, z)) for s, z in (("H", 1), ("O", 8), ("Fe", 26))
    }
    rec = {s: 10.0 ** rng.uniform(-14, -11, size=(4, v.shape[1])) for s, v in ion.items()}
    rec["O"][2, 3] = np.nan  # NaN policy zeroes it; log mode then rejects O
    table = ChargeStateRateTable(grid_K, ion, rec)
    return ChargeStateRateProvider(table, policy=ChargeStateRatePolicy(interpolation=interpolation))


@pytest.mark.parametrize("interpolation", ["linear", "log"])
def test_concatenated_rates_match_per_element_interpolation(interpolation):
    provider = _rate_provider(interpolation)
    elements = ("H", "Fe") if interpolation == "log" else ("H", "O", "Fe")
    rates = provider.concatenated_rates(elements)
    grid = provider.te_grid_keV
    if interpolation == "linear":
        same = np.testing.assert_array_equal
    else:
        # The logarithms are taken once over the whole table; vectorized log/exp
        # may differ from the per-row evaluation in the last bit.
        def same(got, want):
            np.testing.assert_allclose(got, want, rtol=1e-14, atol=0.0)

    for te_keV in (
        1e-4 * grid[0],
        grid[0],
        grid[1],
        0.37 * grid[1] + 0.63 * grid[2],
        grid[-1],
        3 * grid[-1],
    ):
        want = np.concatenate(
            [p for pair in provider.interpolate_many_flat(elements, te_keV) for p in pair]
        )
        same(provider.interpolate_concatenated(rates, te_keV), want)
        entries = provider.interpolate_many_flat_with_derivative(elements, te_keV)
        value, slope = provider.interpolate_concatenated_with_derivative(rates, te_keV)
        same(value, np.concatenate([p for e in entries for p in e[:2]]))
        same(slope, np.concatenate([p for e in entries for p in e[2:]]))


def test_concatenated_rates_keep_the_lazy_log_interpolation_error():
    provider = _rate_provider("log")
    rates = provider.concatenated_rates(("H", "O", "Fe"))
    with pytest.raises(ValueError, match="'O'.*log interpolation is unavailable"):
        provider.interpolate_concatenated(rates, 1.0)
    with pytest.raises(ValueError, match="te_keV must be positive"):
        provider.interpolate_concatenated(rates, -1.0)
    with pytest.raises(ValueError, match="another interpolation mode"):
        provider.with_interpolation("linear").interpolate_concatenated(rates, 1.0)


@pytest.mark.parametrize("problem", PROBLEMS)
def test_flat_runtime_state_matches_per_element_state(problem):
    for seed in range(3):
        kernel, _, y = _problem(multiple_ionization=False, cooling="none", seed=seed, **problem)
        y = y.copy()
        y[kernel.layout.n_thermal + 1] = -1e-3  # raw solver trial states may be negative
        want = runtime_plasma_state_from_ion_fractions(
            kernel.composition, *unpack_state_vector(y, kernel.layout)
        )
        got = runtime_plasma_state_from_state_vector(
            kernel.composition, prepare_runtime_state(kernel.composition), y
        )
        for name in (
            "eps_erg_cm3",
            "ion_charge_states",
            "ion_charge_second_moments",
            "densities_cm3",
            "charge_states",
            "charge_second_moments",
            "kt_erg",
        ):
            _close(getattr(got, name), getattr(want, name), rtol=1e-14)
        for symbol, fraction in want.ion_fractions.items():
            np.testing.assert_array_equal(got.ion_fractions[symbol], fraction)
        np.testing.assert_array_equal(got.ion_fraction_block, y[kernel.layout.n_thermal :])


def test_flat_runtime_state_raises_the_per_element_errors():
    kernel, _, y = _problem(multiple_ionization=False, cooling="none", seed=0, **PROBLEMS[0])
    prepared = prepare_runtime_state(kernel.composition)
    for index in (0, kernel.layout.n_thermal + 3):
        bad = y.copy()
        bad[index] = np.nan
        with pytest.raises(ValueError) as want:
            runtime_plasma_state_from_ion_fractions(
                kernel.composition, *unpack_state_vector(bad, kernel.layout)
            )
        with pytest.raises(ValueError) as got:
            runtime_plasma_state_from_state_vector(kernel.composition, prepared, bad)
        assert str(got.value) == str(want.value)
    with pytest.raises(ValueError, match="state vector must have length"):
        runtime_plasma_state_from_state_vector(kernel.composition, prepared, y[:-1])


def _reference_coulomb_exchange_partials(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    kt_erg: Array1D,
    coulomb_exchange_model: CoulombExchangeModel,
    prescribed_ln_lambda: float | None,
    prepared: PreparedThermalExchange,
) -> CoulombExchangePartials | None:
    """Pre-vectorization per-pair loop, kept verbatim as the test oracle."""
    kt = np.asarray(kt_erg, dtype=np.float64)
    n = np.asarray(plasma.densities_cm3, dtype=np.float64)
    ie = prepared.electron_index
    if coulomb_exchange_model == "ohshiro2024" or np.any(kt <= 1e-30):
        return None
    inv_mass = prepared.inv_masses_g
    theta = kt[:, None] * inv_mass[:, None] + kt[None, :] * inv_mass[None, :]
    if np.any(theta <= 1e-40):
        return None

    second = np.asarray(plasma.charge_second_moments, dtype=np.float64)
    n_species = kt.size
    fraction_sizes = [
        np.asarray(plasma.ion_fractions[symbol]).size
        for symbol in plasma.composition.element_symbols
    ]
    offsets = np.concatenate(([0], np.cumsum(fraction_sizes))).astype(np.int64)
    d_stage = np.zeros((n_species, int(offsets[-1])), dtype=np.float64)
    stage_rows: dict[tuple[int, int], tuple[Array1D, Array1D]] = {}
    if coulomb_exchange_model == "stage_resolved":
        log_moment = np.zeros(n_species, dtype=np.float64)
        stage_weights = [np.ones(1, dtype=np.float64)]
        for k, symbol in enumerate(plasma.composition.element_symbols, start=1):
            fraction = np.asarray(plasma.ion_fractions[symbol], dtype=np.float64)[1:]
            log_moment[k] = float(np.dot(fraction, prepared.positive_charge_squared_log[k]))
            stage_weights.append(fraction * prepared.positive_charge_squared[k])
        weight_sum = float(np.sum(n * second / kt))
        inv_lambda2 = 4.0 * np.pi * E_CHARGE_ESU**2 * weight_sum
        if not np.isfinite(inv_lambda2) or inv_lambda2 <= 0.0:
            return None
        classical, quantum, _ = pair_logarithm_bases(
            kt_erg=kt, inv_masses_g=inv_mass, debye_length_cm=float(1.0 / np.sqrt(inv_lambda2))
        )
        if not (np.all(np.isfinite(classical)) and np.all(np.isfinite(quantum))):
            return None
        max_log = prepared.stage_max_log_charge_product_matrix
        classical_all = classical <= quantum
        quantum_all = classical - max_log >= quantum
        mixed = ~(classical_all | quantum_all)
        minimum_log = np.minimum(classical - max_log, quantum)
        if np.any(minimum_log[prepared.offdiag_mask] < 2.0):
            return None
        base = np.where(classical_all, classical, np.where(quantum_all, quantum, 0.0))
        gamma = np.where(classical_all, 1.0, 0.0)
        moment_product = second[:, None] * second[None, :]
        # Weight of the classical branch; ln(lambda_D) always carries M_i M_j.
        classical_weight = np.where(classical_all, moment_product, 0.0)
        kernel = base * moment_product - gamma * (
            log_moment[:, None] * second[None, :] + second[:, None] * log_moment[None, :]
        )
        for i_raw, j_raw in prepared.stage_pair_indices:
            i, j = int(i_raw), int(j_raw)
            if i == j or not mixed[i, j]:
                continue
            log_i = prepared.positive_log_charge[i]
            log_j = prepared.positive_log_charge[j]
            shifted = classical[i, j] - log_i[:, None] - log_j[None, :]
            on_classical = shifted <= quantum[i, j]
            ln_lambda = np.where(on_classical, shifted, quantum[i, j])
            w_i, w_j = stage_weights[i], stage_weights[j]
            kernel[i, j] = kernel[j, i] = float(w_i @ ln_lambda @ w_j)
            classical_weight[i, j] = classical_weight[j, i] = float(
                w_i @ on_classical.astype(np.float64) @ w_j
            )
            # dK_ij / df at stages q >= 1 of species i and of species j.
            stage_rows[(i, j)] = (
                prepared.positive_charge_squared[i] * (ln_lambda @ w_j),
                prepared.positive_charge_squared[j] * (w_i @ ln_lambda),
            )
        # d ln(lambda_D) / d(kT_k, n_e, M_k).
        g_kt = 0.5 * n * second / (kt**2 * weight_sum)
        h_ne = -0.5 * second[ie] / (kt[ie] * weight_sum)
        p_second = -0.5 * n / (kt * weight_sum)
        # d K_ij / d ln(u_ij^2): 1 on the classical branch, 1/2 on the quantum one.
        energy_weight = classical_weight + 0.5 * (moment_product - classical_weight)
    elif coulomb_exchange_model == "prescribed_ln_lambda":
        if prescribed_ln_lambda is None or not np.isfinite(prescribed_ln_lambda):
            return None
        log_moment = np.zeros(n_species, dtype=np.float64)
        base = np.full((n_species, n_species), float(prescribed_ln_lambda))
        gamma = np.zeros((n_species, n_species), dtype=np.float64)
        kernel = base * second[:, None] * second[None, :]
        g_kt = np.zeros(n_species)
        h_ne = 0.0
        p_second = np.zeros(n_species)
        energy_weight = np.zeros((n_species, n_species), dtype=np.float64)
    else:
        return None

    amplitude = prepared.pair_mass_prefactor * n[:, None] * n[None, :] / theta**1.5
    exchange = amplitude * kernel
    delta = kt[None, :] - kt[:, None]
    q = np.sum(exchange * delta, axis=1)
    moment_weight = amplitude * second[:, None] * second[None, :] * delta
    w = np.sum(moment_weight, axis=1)

    # dQ/dkT: logarithm (through lambda_D and u_ij^2), amplitude, and delta.
    d_kt = w[:, None] * g_kt[None, :]
    pair_log = amplitude * energy_weight * delta / theta
    d_kt += np.diag(np.sum(pair_log, axis=1) * inv_mass) + pair_log * inv_mass[None, :]
    amp_term = -1.5 * exchange * delta / theta
    d_kt += np.diag(np.sum(amp_term, axis=1) * inv_mass) + amp_term * inv_mass[None, :]
    d_kt += exchange - np.diag(np.sum(exchange, axis=1))

    d_ne = h_ne * w + exchange[:, ie] * delta[:, ie] / n[ie]
    d_ne[ie] += q[ie] / n[ie]

    row_term = amplitude * (base * second[None, :] - gamma * log_moment[None, :]) * delta
    col_term = amplitude * (base * second[:, None] - gamma * log_moment[:, None]) * delta
    d_second = w[:, None] * p_second[None, :] + np.diag(np.sum(row_term, axis=1)) + col_term
    gamma_weight = amplitude * gamma * delta
    d_log = -np.diag(np.sum(gamma_weight * second[None, :], axis=1)) - (
        gamma_weight * second[:, None]
    )

    for (i, j), (row_i, row_j) in stage_rows.items():
        for species, row in ((i, row_i), (j, row_j)):
            if species == ie:
                continue
            columns = slice(int(offsets[species - 1]) + 1, int(offsets[species]))
            d_stage[i, columns] += amplitude[i, j] * delta[i, j] * row
            d_stage[j, columns] += amplitude[j, i] * delta[j, i] * row
    return CoulombExchangePartials(
        d_kt=d_kt, d_ne=d_ne, d_second_moment=d_second, d_log_moment=d_log, d_stage=d_stage
    )


@pytest.mark.parametrize("problem", PROBLEMS[:2])
@pytest.mark.parametrize("exchange", ["stage_resolved", "prescribed_ln_lambda"])
def test_batched_partials_match_the_per_pair_loop(problem, exchange):
    n_mixed = 0
    for seed in range(4):
        kernel, _, y = _problem(
            multiple_ionization=False, cooling="none", seed=seed, exchange=exchange, **problem
        )
        plasma = runtime_plasma_state_from_ion_fractions(
            kernel.composition, *unpack_state_vector(y, kernel.layout)
        )
        args = dict(
            plasma=plasma,
            kt_erg=np.asarray(plasma.kt_erg),
            coulomb_exchange_model=exchange,
            prescribed_ln_lambda=kernel.prescribed_ln_lambda,
            prepared=kernel.prepared_thermal,
        )
        want = _reference_coulomb_exchange_partials(**args)
        got = coulomb_exchange_partials(**args)
        assert (got is None) == (want is None)
        if want is None:
            continue
        n_mixed += int(np.count_nonzero(want.d_stage))
        for name in ("d_kt", "d_ne", "d_second_moment", "d_log_moment", "d_stage"):
            _close(getattr(got, name), getattr(want, name))
    if exchange == "stage_resolved" and problem is PROBLEMS[0]:
        assert n_mixed > 0  # the batched mixed-pair branch is exercised


def _reference_rhs(kernel, y):
    """Per-element RHS assembly of the pre-vectorization kernel."""
    n_th = kernel.layout.n_thermal
    plasma = runtime_plasma_state_from_ion_fractions(
        kernel.composition, *unpack_state_vector(y, kernel.layout)
    )
    network = kernel.prepared_network
    flat_rates = kernel.rate_provider.interpolate_many_flat(
        network.element_symbols, float(plasma.electron_te_keV)
    )
    fractions = y[n_th:]
    ne = float(plasma.electron_density_cm3)

    def split(block):
        return {s: block[sl] for s, sl in zip(network.element_symbols, network.element_slices)}

    dion = split(charge_network_rhs(network, fractions, ne, flat_rates))
    ionization_only = None
    if requires_ionization_only_rhs(kernel.prepared_cooling):
        ionization_only = split(
            charge_network_rhs(
                network, fractions, ne, [(i, np.zeros_like(r)) for i, r in flat_rates]
            )
        )
    deps = energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=kernel.rate_provider,
        cooling_model=kernel.cooling_model,
        prepared_cooling=kernel.prepared_cooling,
        interpolated_rates=None,
        ion_fraction_rhs=dion,
        ionization_fraction_rhs=ionization_only,
        prepared_thermal=kernel.prepared_thermal,
        coulomb_exchange_model=kernel.coulomb_exchange_model,
        prescribed_ln_lambda=kernel.prescribed_ln_lambda,
    )
    return pack_state_vector(deps, dion, kernel.layout)


@pytest.mark.parametrize("multiple_ionization", [False, True])
@pytest.mark.parametrize("cooling", ["none", "ip", "ip+rad"])
@pytest.mark.parametrize("exchange", ["stage_resolved", "prescribed_ln_lambda", "ohshiro2024"])
@pytest.mark.parametrize("problem", PROBLEMS)
def test_flat_rhs_matches_per_element_assembly(multiple_ionization, cooling, exchange, problem):
    for seed in range(2):
        kernel, _, y = _problem(
            multiple_ionization=multiple_ionization,
            cooling=cooling,
            seed=seed,
            exchange=exchange,
            **problem,
        )
        expected_path = {"none": "none", "ip": "ionization_potential", "ip+rad": None}[cooling]
        assert kernel._flat_cooling == expected_path
        got, want = kernel(0.0, y), _reference_rhs(kernel, y)
        n_th = kernel.layout.n_thermal
        _close(got[:n_th], want[:n_th])
        np.testing.assert_array_equal(got[n_th:], want[n_th:])


def test_flat_rhs_reports_invalid_states_like_the_per_element_path():
    kernel, _, y = _problem(multiple_ionization=False, cooling="ip", seed=0, **PROBLEMS[0])
    bad = y.copy()
    bad[kernel.layout.n_thermal + 2] = np.inf
    with pytest.raises(
        ValueError, match=r"Invalid plasma state during RHS evaluation.*contains non-finite"
    ):
        kernel(0.0, bad)
    with pytest.raises(ValueError, match="state vector must have length"):
        kernel(0.0, y[:-1])
