from __future__ import annotations

import numpy as np
import pytest

import iontenp.evolution.problem as evolution_problem
from iontenp.core import (
    ERG_PER_KEV,
    PlasmaComposition,
    PlasmaState,
    get_element,
    make_plasma_state_from_temperatures,
)
from iontenp.evolution import PhysicsOptions, SolverOptions, evolve
from iontenp.evolution.identity import evolution_run_identity
from iontenp.evolution.problem import _prepare_problem


@pytest.fixture
def initial_state():
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("He"), get_element("O")),
        ion_densities_cm3=np.asarray([0.8, 0.15, 0.05], dtype=np.float64),
    )
    return make_plasma_state_from_temperatures(
        composition=composition,
        ion_fractions={
            "H": [0.0, 1.0],
            "He": [0.0, 1.0, 0.0],
            "O": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        kt_keV={"e": 15.0, "H": 43.0, "He": 200.0, "O": 1500.0},
    )


@pytest.fixture
def physics():
    return PhysicsOptions(atomic_data="atomdb:3.1.3")


def _identity(problem):
    return evolution_run_identity(
        problem,
        t_span_s=(0.0, 1.0e3),
        t_eval_s=np.asarray([0.0, 1.0e3]),
        atomic_data_identity={"test": "same"},
        solver=SolverOptions(),
    )


def test_prepare_from_state_preserves_arbitrary_initial_temperatures(
    initial_state,
    physics,
    monkeypatch,
):
    monkeypatch.setattr(
        evolution_problem,
        "resolve_atomdb_version",
        lambda selector, *, allow_latest: (selector, "3.1.3"),
    )
    problem = _prepare_problem(initial=initial_state, physics=physics)

    assert problem.initial is initial_state
    assert problem.composition is initial_state.composition
    np.testing.assert_allclose(
        problem.initial.kt_erg / ERG_PER_KEV,
        [15.0, 43.0, 200.0, 1500.0],
    )
    assert problem.summary()["initial_eps_erg_cm3"] == pytest.approx(initial_state.eps_erg_cm3)


def test_identity_excludes_explanatory_metadata(initial_state, physics, monkeypatch):
    monkeypatch.setattr(
        evolution_problem,
        "resolve_atomdb_version",
        lambda selector, *, allow_latest: (selector, "3.1.3"),
    )
    first = _prepare_problem(
        initial=initial_state, physics=physics, initial_state={"factory": "temperatures"}
    )
    second = _prepare_problem(
        initial=initial_state, physics=physics, initial_state={"factory": "shock"}
    )

    assert _identity(first) == _identity(second)

    direct_copy = PlasmaState(
        composition=initial_state.composition,
        eps_erg_cm3=initial_state.eps_erg_cm3.copy(),
        ion_fractions={
            symbol: fractions.copy() for symbol, fractions in initial_state.ion_fractions.items()
        },
    )
    direct_problem = _prepare_problem(initial=direct_copy, physics=physics)
    assert _identity(direct_problem) == _identity(first)


def test_identity_changes_with_canonical_initial_state(initial_state, physics, monkeypatch):
    monkeypatch.setattr(
        evolution_problem,
        "resolve_atomdb_version",
        lambda selector, *, allow_latest: (selector, "3.1.3"),
    )
    baseline = _prepare_problem(initial=initial_state, physics=physics)
    changed_state = PlasmaState(
        composition=initial_state.composition,
        eps_erg_cm3=initial_state.eps_erg_cm3 * np.asarray([1.01, 1.0, 1.0, 1.0]),
        ion_fractions=initial_state.ion_fractions,
    )
    changed = _prepare_problem(initial=changed_state, physics=physics)

    assert _identity(changed) != _identity(baseline)

    changed_fractions = dict(initial_state.ion_fractions)
    changed_fractions["H"] = np.asarray([0.1, 0.9], dtype=np.float64)
    changed_ionization_state = make_plasma_state_from_temperatures(
        composition=initial_state.composition,
        ion_fractions=changed_fractions,
        kt_keV={"e": 15.0, "H": 43.0, "He": 200.0, "O": 1500.0},
    )
    changed_ionization = _prepare_problem(initial=changed_ionization_state, physics=physics)
    assert _identity(changed_ionization) != _identity(baseline)

    changed_density_basis = PlasmaComposition(
        elements=initial_state.composition.elements,
        ion_densities_cm3=initial_state.composition.ion_densities_cm3
        * np.asarray([1.01, 1.0, 1.0]),
    )
    changed_density_state = make_plasma_state_from_temperatures(
        composition=changed_density_basis,
        ion_fractions=initial_state.ion_fractions,
        kt_keV={"e": 15.0, "H": 43.0, "He": 200.0, "O": 1500.0},
    )
    changed_density = _prepare_problem(initial=changed_density_state, physics=physics)
    assert _identity(changed_density) != _identity(baseline)

    changed_physics = _prepare_problem(
        initial=initial_state,
        physics=PhysicsOptions(atomic_data="atomdb:3.1.3", electron_energy_losses="none"),
    )
    assert _identity(changed_physics) != _identity(baseline)


def test_prepare_rejects_non_json_metadata(initial_state, physics, monkeypatch):
    monkeypatch.setattr(
        evolution_problem,
        "resolve_atomdb_version",
        lambda selector, *, allow_latest: (selector, "3.1.3"),
    )
    with pytest.raises(TypeError, match="JSON-compatible"):
        _prepare_problem(
            initial=initial_state, physics=physics, initial_state={"invalid": object()}
        )


def test_arbitrary_temperature_state_evolves_without_shock_initializer(
    physics,
    isolated_evolution_atomic_data,
):
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("Fe")),
        ion_densities_cm3=np.asarray([0.99, 0.01], dtype=np.float64),
    )
    initial_state = make_plasma_state_from_temperatures(
        composition=composition,
        ion_fractions={
            "H": [0.0, 1.0],
            "Fe": np.eye(27, dtype=np.float64)[1],
        },
        kt_keV={"e": 15.0, "H": 43.0, "Fe": 1500.0},
    )
    problem = _prepare_problem(initial=initial_state, physics=physics)
    result = evolve(
        problem,
        t_span_s=(0.0, 1.0e-3),
        t_eval_s=np.asarray([0.0, 1.0e-3]),
    )

    assert result.t_s[-1] == pytest.approx(1.0e-3)
    for symbol in initial_state.composition.species_symbols:
        assert np.all(np.isfinite(result.kt_keV[symbol]))
        assert result.kt_keV[symbol][0] == pytest.approx(
            initial_state.kt_erg[initial_state.composition.species_symbols.index(symbol)]
            / ERG_PER_KEV
        )
    for fractions in result.ion_fractions.values():
        np.testing.assert_allclose(np.sum(fractions, axis=1), 1.0, atol=1.0e-8)
    assert np.all(np.diff(result.tau_cm3_s) >= 0.0)
