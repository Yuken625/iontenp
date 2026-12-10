"""Conservation, branching, schema and derivative checks for non-adjacent NEI."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.atomic_data.charge_transitions import (
    ChargeTransitionRateTable,
    load_charge_transition_table,
    write_charge_transition_table,
)
from iontenp.evolution.api import _evolve
from iontenp.evolution.atomic_data import EvolutionAtomicData
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.config import PhysicsOptions
from iontenp.evolution.ionization import (
    element_ionization_jacobian_local,
    element_ionization_rhs,
    element_ionization_rhs_derivatives,
)


def table():
    return ChargeTransitionRateTable(
        te_grid_K=np.array([1.0, 2.0]) * K_PER_KEV,
        source_charge={"He": [0, 0, 1]},
        destination_charge={"He": [1, 2, 2]},
        ionization_cm3_s={"He": np.array([[1.0, 3.0, 2.0], [2.0, 6.0, 4.0]]) * 1e-10},
        recombination_cm3_s={"He": np.array([[4.0, 5.0], [8.0, 10.0]]) * 1e-10},
        metadata={"database": {"family": "spex", "release": "3.08.03"}},
    )


def test_full_branch_generator_and_conservation():
    provider = ChargeStateRateProvider(table(), multiple_ionization=True)
    ion, rec = provider.interpolate("He", 1.0)
    f = np.array([1.0, 0.0, 0.0])
    matrix = element_ionization_jacobian_local(f, 1.0, ion, rec)
    np.testing.assert_allclose(
        matrix, np.array([[-4.0, 4.0, 0.0], [1.0, -6.0, 5.0], [3.0, 2.0, -5.0]]) * 1e-10
    )
    np.testing.assert_allclose(matrix.sum(axis=0), 0, atol=1e-25)
    np.testing.assert_allclose(element_ionization_rhs(f, 2.0, ion, rec), [-8e-10, 2e-10, 6e-10])
    assert matrix[2, 0] == 3e-10
    # At short tau the double-ionized population has a direct, first-order term.
    assert (expm(matrix * 1e4) @ f)[2] == pytest.approx(3e-6, rel=1e-5)


def test_adjacent_projection_does_not_lump_multi_rates():
    full = table()
    adjacent = ChargeStateRateProvider(full)
    legacy = ChargeStateRateProvider(full.single_ionization_table())
    for t in [0.5, 1.0, 1.5, 2.0, 3.0]:
        for a, b in zip(adjacent.interpolate("He", t), legacy.interpolate("He", t), strict=True):
            np.testing.assert_array_equal(a, b)
    assert adjacent.interpolate("He", 1.0)[0][0] == 1e-10


@pytest.mark.parametrize("multiple_ionization", [False, True])
@pytest.mark.parametrize("te", [0.5, 1.0, 1.5, 2.0, 3.0])
def test_batched_transition_rates_preserve_layout_and_derivatives(multiple_ionization, te):
    provider = ChargeStateRateProvider(table(), multiple_ionization=multiple_ionization)
    for value, reference in zip(
        provider.interpolate_many(["He"], te)["He"],
        provider.interpolate("He", te),
        strict=True,
    ):
        np.testing.assert_array_equal(value, reference)
    for value, reference in zip(
        provider.interpolate_many_with_derivative(["He"], te)["He"],
        provider.interpolate_with_derivative("He", te),
        strict=True,
    ):
        np.testing.assert_array_equal(value, reference)


def test_transition_temperature_and_density_chain_derivatives():
    provider = ChargeStateRateProvider(table(), multiple_ionization=True)
    ion, rec, di, dr = provider.interpolate_with_derivative("He", 1.5)
    f, ne = np.array([0.2, 0.3, 0.5]), 1.7
    jac, dne, dt = element_ionization_rhs_derivatives(f, ne, ion, rec, di, dr)
    np.testing.assert_allclose(jac @ f, element_ionization_rhs(f, ne, ion, rec))
    h = 1e-5
    a, b = provider.interpolate("He", 1.5 + h), provider.interpolate("He", 1.5 - h)
    np.testing.assert_allclose(
        dt,
        (element_ionization_rhs(f, ne, *a) - element_ionization_rhs(f, ne, *b)) / (2 * h),
        rtol=1e-9,
    )
    np.testing.assert_allclose(dne, element_ionization_rhs(f, 1.0, ion, rec))
    for t in [0.5, 3.0]:
        _, _, di, dr = provider.interpolate_with_derivative("He", t)
        assert not np.any(di) and not np.any(dr)
    one = replace(
        table(),
        te_grid_K=table().te_grid_K[:1],
        ionization_cm3_s={"He": table().ionization_cm3_s["He"][:1]},
        recombination_cm3_s={"He": table().recombination_cm3_s["He"][:1]},
    )
    assert ChargeStateRateProvider(one, multiple_ionization=True).interpolate_with_derivative(
        "He", 1.0
    )[3].shape == (2,)


def test_roundtrip_identity_and_invalid_edges(tmp_path):
    full = table()
    path = write_charge_transition_table(full, tmp_path / "rates.npz")
    loaded = load_charge_transition_table(path)
    assert loaded.content_digest() == full.content_digest()
    assert (
        loaded.component_identity().kind != full.single_ionization_table().component_identity().kind
    )
    with pytest.raises(FileExistsError):
        write_charge_transition_table(full, path)
    with pytest.raises(ValueError, match="unique"):
        replace(full, source_charge={"He": [0, 0, 0]}, destination_charge={"He": [1, 1, 2]})
    with pytest.raises(ValueError, match="upward"):
        replace(full, destination_charge={"He": [1, 2, 3]})
    with pytest.raises(ValueError, match="nonnegative"):
        replace(full, recombination_cm3_s={"He": -full.recombination_cm3_s["He"]})
    assert (
        EvolutionAtomicData(full).content_digest()
        != EvolutionAtomicData(full.single_ionization_table()).content_digest()
    )


def test_evolution_identity_includes_edge_destinations_and_sources():
    original = table()
    full = replace(
        original,
        source_charge={"He": [0, 0]},
        destination_charge={"He": [1, 2]},
        ionization_cm3_s={"He": original.ionization_cm3_s["He"][:, :2]},
    )
    different_graph = replace(full, source_charge={"He": [0, 1]})
    assert (
        EvolutionAtomicData(full).content_digest()
        != EvolutionAtomicData(different_graph).content_digest()
    )


def test_scope_accepts_both_databases_and_cooling_but_rejects_legacy_table():
    legacy = PhysicsOptions(atomic_data="spex:3.08.03")
    assert legacy.multiple_ionization is False
    physics = PhysicsOptions(
        atomic_data="spex:3.08.03", electron_energy_losses="none", multiple_ionization=True
    )
    assert replace(physics, atomic_data="atomdb:3.1.3").multiple_ionization is True
    for losses in ("ionization", "ionization_and_radiation"):
        assert replace(physics, electron_energy_losses=losses).multiple_ionization is True
    with pytest.raises(ValueError, match="multiple-ionization transition table"):
        ChargeStateRateProvider(table().single_ionization_table(), multiple_ionization=True)


@pytest.mark.parametrize("family,release", [("spex", "3.08.03"), ("atomdb", "3.1.3")])
def test_public_evolution_multiple_ionization_and_hybrid_chain_rule(family, release):
    from iontenp.core import get_element
    from iontenp.core.plasma import PlasmaComposition, make_plasma_state_from_temperatures
    from iontenp.evolution.config import SolverOptions
    from iontenp.evolution.cooling import NoCoolingModel
    from iontenp.evolution.jacobian import CoupledEvolutionJacobian
    from iontenp.evolution.problem import _prepare_problem
    from iontenp.evolution.rhs import EvolutionRHSKernel
    from iontenp.evolution.state_vector import build_state_vector_layout

    composition = PlasmaComposition(
        elements=(get_element("He"),), ion_densities_cm3=np.array([1.0])
    )
    initial = make_plasma_state_from_temperatures(
        composition=composition,
        ion_fractions={"He": np.array([0.2, 0.3, 0.5])},
        kt_keV={"e": 1.5, "He": 1.5},
    )
    physics = PhysicsOptions(
        atomic_data=f"{family}:{release}", electron_energy_losses="none", multiple_ionization=True
    )
    problem = _prepare_problem(initial=initial, physics=physics)
    with pytest.raises(ValueError, match="custom cooling"):
        _evolve(problem, t_span_s=(0.0, 1.0), cooling_model=object())
    rates = replace(table(), metadata={"database": {"family": family, "release": release}})
    provider = ChargeStateRateProvider(rates, multiple_ionization=True)
    layout = build_state_vector_layout(composition, include_ion_fractions=True)
    kernel = EvolutionRHSKernel(
        composition=composition,
        layout=layout,
        rate_provider=provider,
        cooling_model=NoCoolingModel(),
    )
    jacobian = CoupledEvolutionJacobian(
        composition=composition,
        layout=layout,
        rate_provider=provider,
        cooling_model=NoCoolingModel(),
    )
    y = np.r_[initial.eps_erg_cm3, initial.ion_fractions["He"]]
    actual = jacobian(0.0, y)
    for col in range(len(y)):
        step = max(abs(y[col]), 1e-30) * 1e-5
        delta = np.zeros_like(y)
        delta[col] = step
        expected = (kernel(0.0, y + delta) - kernel(0.0, y - delta)) / (2 * step)
        rows = slice(layout.n_thermal, None)
        scale = np.max(np.abs(expected[rows]))
        assert np.max(np.abs(actual[rows, col] - expected[rows])) <= 1e-7 * scale
    execution = dict(
        atomic_data=EvolutionAtomicData(rates), solver=SolverOptions(rtol=1e-8, atol=1e-12)
    )
    full = _evolve(problem, t_span_s=(0.0, 1e8), t_eval_s=np.linspace(0, 1e8, 10), **execution)
    adjacent_problem = _prepare_problem(
        initial=initial, physics=replace(physics, multiple_ionization=False)
    )
    adjacent = _evolve(
        adjacent_problem, t_span_s=(0.0, 1e8), t_eval_s=np.linspace(0, 1e8, 10), **execution
    )
    np.testing.assert_allclose(full.ion_fractions["He"].sum(axis=1), 1.0, atol=1e-10)
    assert np.max(abs(full.ion_fractions["He"] - adjacent.ion_fractions["He"])) > 1e-4
    assert full.meta["result_id"] != adjacent.meta["result_id"]
