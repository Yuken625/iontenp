"""Analytic coupled Jacobian against central differences of the RHS kernel (CGS)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from iontenp.atomic_data import AtomicDatabaseIdentity
from iontenp.atomic_data.charge_transitions import ChargeTransitionRateTable
from iontenp.atomic_data.cooling_rates import CoolingRateTable
from iontenp.atomic_data.ionization_potential import IonizationPotentialTable
from iontenp.core.constants import ERG_PER_KEV, atomic_number
from iontenp.evolution.api import _evolve
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.cooling import (
    CompositeElectronCoolingModel,
    IonizationPotentialCoolingModel,
    NoCoolingModel,
)
from iontenp.evolution.jacobian import CoupledEvolutionJacobian
from iontenp.evolution.radiative_cooling import RadiativeCoolingModel
from iontenp.evolution.rhs import EvolutionRHSKernel
from iontenp.evolution.state import RUNTIME_ENERGY_FLOOR_ERG_CM3, build_plasma_composition
from iontenp.evolution.state_vector import build_state_vector_layout, pack_state_vector

COMPOSITION = {"H": 1.0, "He": 0.1, "C": 3e-4, "O": 7e-4, "Si": 3e-5, "Fe": 3e-5}
TE_GRID_KEV = np.array([1e-3, 0.1, 10.0, 100.0])
DATABASE = AtomicDatabaseIdentity("atomdb", "3.1.3").to_mapping()


def _tables(rng, symbols):
    src, dst, ion, rec, ip, photons = {}, {}, {}, {}, {}, {}
    for symbol in symbols:
        z = atomic_number(symbol)
        edges = [(q, d) for q in range(z) for d in range(q + 1, min(z, q + 3) + 1)]
        src[symbol] = np.asarray([e[0] for e in edges])
        dst[symbol] = np.asarray([e[1] for e in edges])
        ion[symbol] = 10.0 ** rng.uniform(-14, -9, size=(TE_GRID_KEV.size, len(edges)))
        rec[symbol] = 10.0 ** rng.uniform(-14, -11, size=(TE_GRID_KEV.size, z))
        ip[symbol] = np.sort(10.0 ** rng.uniform(-2, 1, size=z)) * ERG_PER_KEV
        photons[symbol] = 10.0 ** rng.uniform(-24, -21, size=(z + 1, TE_GRID_KEV.size))
    rates = ChargeTransitionRateTable(
        te_grid_K=TE_GRID_KEV * 1.160451812e7,
        source_charge=src,
        destination_charge=dst,
        ionization_cm3_s=ion,
        recombination_cm3_s=rec,
        metadata={"database": DATABASE},
    )
    cooling = CoolingRateTable(
        te_grid_keV=TE_GRID_KEV,
        energy_edges_keV=np.array([1e-5, 100.0]),
        components={"total": photons},
        metadata={"atomdb_version": "3.1.3", "energy_band_kind": "bolometric_equivalent"},
    )
    return rates, IonizationPotentialTable(ip, atomdb_version="3.1.3"), cooling


def _problem(
    *, multiple_ionization, cooling, n_ion_cm3, kt_keV_range, seed, exchange="stage_resolved"
):
    rng = np.random.default_rng(seed)
    composition = build_plasma_composition(COMPOSITION, n_ion_cm3)
    rates, ip, photons = _tables(rng, composition.element_symbols)
    provider = ChargeStateRateProvider(rates, multiple_ionization=True)
    if not multiple_ionization:
        provider = replace(provider, multiple_ionization=False)
    model = {
        "none": NoCoolingModel(),
        "ip": IonizationPotentialCoolingModel(),
        "ip+rad": CompositeElectronCoolingModel(
            (IonizationPotentialCoolingModel(), RadiativeCoolingModel(cooling_rate_table=photons))
        ),
    }[cooling]
    layout = build_state_vector_layout(composition, include_ion_fractions=True)
    fractions = {}
    for element in composition.elements:
        raw = rng.random(element.atomic_number + 1) ** 3 + 1e-3
        raw[0] *= 0.01
        fractions[element.symbol] = raw / raw.sum()
    n_e = sum(
        float(n) * float(np.dot(np.arange(f.size), f))
        for n, f in zip(composition.ion_densities_cm3, fractions.values(), strict=True)
    )
    species_density = np.r_[n_e, composition.ion_densities_cm3]
    kt = 10.0 ** rng.uniform(*np.log10(kt_keV_range), size=species_density.size)
    y = pack_state_vector(1.5 * species_density * kt * ERG_PER_KEV, fractions, layout)
    kwargs = dict(
        composition=composition,
        layout=layout,
        rate_provider=provider,
        cooling_model=model,
        ionization_potential_table=ip,
        coulomb_exchange_model=exchange,
        prescribed_ln_lambda=20.0 if exchange == "prescribed_ln_lambda" else None,
    )
    return EvolutionRHSKernel(**kwargs), CoupledEvolutionJacobian(**kwargs), y


def _central_difference(kernel, y):
    n_th = kernel.layout.n_thermal
    out = np.zeros((y.size, y.size))
    for col in range(y.size):
        h = 1e-6 * abs(y[col]) if col < n_th else 1e-7
        plus, minus = y.copy(), y.copy()
        plus[col] += h
        minus[col] -= h
        out[:, col] = (kernel(0.0, plus) - kernel(0.0, minus)) / (2.0 * h)
    return out


def _assert_blocks_close(actual, expected, n_th, tolerance):
    for rows in (slice(0, n_th), slice(n_th, None)):
        for cols in (slice(0, n_th), slice(n_th, None)):
            a, b = actual[rows, cols], expected[rows, cols]
            scale = np.max(np.abs(b), axis=1, keepdims=True)
            scale[scale == 0.0] = 1e-300
            assert np.max(np.abs(a - b) / scale) < tolerance, (rows, cols)


def _count_fallback(monkeypatch):
    calls = []
    original = CoupledEvolutionJacobian._thermal_block

    def spy(self, **kwargs):
        calls.append(1)
        return original(self, **kwargs)

    monkeypatch.setattr(CoupledEvolutionJacobian, "_thermal_block", spy)
    return calls


@pytest.mark.parametrize("multiple_ionization", [False, True])
@pytest.mark.parametrize("cooling", ["none", "ip", "ip+rad"])
def test_analytic_jacobian_matches_central_differences(monkeypatch, multiple_ionization, cooling):
    calls = _count_fallback(monkeypatch)
    for seed in range(3):
        kernel, jacobian, y = _problem(
            multiple_ionization=multiple_ionization,
            cooling=cooling,
            n_ion_cm3=1.0,
            kt_keV_range=(0.05, 20.0),
            seed=seed,
        )
        _assert_blocks_close(
            jacobian(0.0, y), _central_difference(kernel, y), kernel.layout.n_thermal, 1e-5
        )
    assert calls == []


def test_prescribed_logarithm_is_analytic(monkeypatch):
    calls = _count_fallback(monkeypatch)
    kernel, jacobian, y = _problem(
        multiple_ionization=False,
        cooling="ip",
        n_ion_cm3=1.0,
        kt_keV_range=(0.05, 20.0),
        seed=4,
        exchange="prescribed_ln_lambda",
    )
    _assert_blocks_close(
        jacobian(0.0, y), _central_difference(kernel, y), kernel.layout.n_thermal, 1e-5
    )
    assert calls == []


@pytest.mark.parametrize(
    ("exchange", "n_ion_cm3", "kt_keV_range"),
    [
        ("stage_resolved", 1e22, (2e-3, 1e-2)),  # ln Lambda floor active
        ("ohshiro2024", 1.0, (0.05, 20.0)),
    ],
)
def test_unsupported_states_fall_back_to_finite_difference(
    monkeypatch, exchange, n_ion_cm3, kt_keV_range
):
    calls = _count_fallback(monkeypatch)
    kernel, jacobian, y = _problem(
        multiple_ionization=False,
        cooling="ip",
        n_ion_cm3=n_ion_cm3,
        kt_keV_range=kt_keV_range,
        seed=5,
        exchange=exchange,
    )
    # Both sides are finite differences here, so compare at FD accuracy.
    _assert_blocks_close(
        jacobian(0.0, y), _central_difference(kernel, y), kernel.layout.n_thermal, 1e-3
    )
    assert calls == [1]


def test_coulomb_rows_conserve_energy_and_floor_columns_vanish():
    kernel, jacobian, y = _problem(
        multiple_ionization=True, cooling="none", n_ion_cm3=1.0, kt_keV_range=(0.05, 20.0), seed=6
    )
    n_th = kernel.layout.n_thermal
    jac = jacobian(0.0, y)
    column_scale = np.max(np.abs(jac[:n_th]), axis=0)
    assert np.all(np.abs(jac[:n_th].sum(axis=0)) <= 1e-12 * np.maximum(column_scale, 1e-300))

    below = y.copy()
    below[kernel.composition.electron_index] = 0.5 * RUNTIME_ENERGY_FLOOR_ERG_CM3
    np.testing.assert_array_equal(jacobian(0.0, below)[:, kernel.composition.electron_index], 0.0)


def test_thermal_derivative_option_is_validated():
    kernel, _, _ = _problem(
        multiple_ionization=False, cooling="none", n_ion_cm3=1.0, kt_keV_range=(0.05, 20.0), seed=7
    )
    with pytest.raises(ValueError, match="thermal_derivative"):
        CoupledEvolutionJacobian(
            composition=kernel.composition,
            layout=kernel.layout,
            rate_provider=kernel.rate_provider,
            cooling_model=kernel.cooling_model,
            thermal_derivative="exact",  # type: ignore[arg-type]
        )


def test_public_evolve_analytic_mode_matches_numerical():
    from iontenp.core.plasma import make_plasma_state_from_temperatures
    from iontenp.evolution import PhysicsOptions, SolverOptions
    from iontenp.evolution.atomic_data import EvolutionAtomicData
    from iontenp.evolution.problem import _prepare_problem

    rng = np.random.default_rng(8)
    composition = build_plasma_composition({"H": 1.0, "He": 0.1, "O": 7e-4}, 1.0)
    rates, ip, photons = _tables(rng, composition.element_symbols)
    data = EvolutionAtomicData(rates, ip, photons)
    initial = make_plasma_state_from_temperatures(
        composition=composition,
        ion_fractions={
            "H": [0.5, 0.5],
            "He": [0.2, 0.5, 0.3],
            "O": np.r_[0.1, 0.9, np.zeros(7)],
        },
        kt_keV={"e": 0.05, "H": 2.0, "He": 2.0, "O": 2.0},
    )
    problem = _prepare_problem(
        initial=initial,
        physics=PhysicsOptions(
            atomic_data="atomdb:3.1.3",
            electron_energy_losses="ionization_and_radiation",
            multiple_ionization=True,
        ),
    )
    results = {
        mode: _evolve(
            problem,
            t_span_s=(0.0, 1e11),
            t_eval_s=np.geomspace(1e3, 1e11, 30),
            atomic_data=data,
            solver=SolverOptions(rtol=1e-8, atol=1e-14, jacobian_mode=mode),
        )
        for mode in ("numerical", "analytic")
    }
    numerical, analytic = results["numerical"], results["analytic"]
    assert analytic.meta["solver_options"]["jacobian_mode"] == "analytic"
    assert analytic.meta["result_id"] != numerical.meta["result_id"]
    for species in numerical.kt_keV:
        np.testing.assert_allclose(analytic.kt_keV[species], numerical.kt_keV[species], rtol=1e-6)
    for element in numerical.ion_fractions:
        np.testing.assert_allclose(
            analytic.ion_fractions[element], numerical.ion_fractions[element], atol=1e-7
        )
