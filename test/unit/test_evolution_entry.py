from __future__ import annotations

import numpy as np
import pytest

import iontenp
import iontenp.evolution.api as evolution_api
from iontenp.atomic_data import AtomicDataSelection
from iontenp.atomic_data.identity import AtomicDatabaseIdentity
from iontenp.evolution import PhysicsOptions
from iontenp.evolution.api import solver_options_from_mapping
from iontenp.evolution.electron_energy_losses import atomic_data_needs
from iontenp.evolution.entry import (
    InitialIonization,
    composition_from_arguments,
    physics_from_arguments,
)
from iontenp.evolution.initial import _make_plasma_state_from_shock_with_diagnostics
from iontenp.evolution.problem import _prepare_problem


def problem_database():
    return AtomicDatabaseIdentity(family="atomdb", release="3.1.3")


@pytest.mark.parametrize("text", ["atomdb:3.1.3", " atomdb : 3.1.3 ", "AtomDB:3.1.3"])
def test_atomic_data_parse_accepts_family_and_concrete_release(text):
    selection = AtomicDataSelection.parse(text)
    assert (selection.family, selection.release) == ("atomdb", "3.1.3")
    assert selection.identifier == "atomdb:3.1.3"


@pytest.mark.parametrize(
    "text", ["3.1.3", "atomdb:", ":3.1.3", "atomdb:latest", "foo:1.0.0", "atomdb:3.1"]
)
def test_atomic_data_parse_rejects_incomplete_or_unknown_selection(text):
    with pytest.raises(ValueError):
        AtomicDataSelection.parse(text)


@pytest.mark.parametrize(
    ("losses", "ionization", "radiation"),
    [
        ("none", False, False),
        ("ionization", True, False),
        ("ionization_and_radiation", True, True),
    ],
)
def test_electron_energy_losses_maps_to_cooling_flags(losses, ionization, radiation):
    physics = physics_from_arguments(electron_energy_losses=losses)
    needs = atomic_data_needs(physics.electron_energy_losses)
    assert needs.ionization_potentials is ionization
    assert needs.cooling_rates is radiation
    assert needs.load_arguments() == {
        "require_ionization_potentials": ionization,
        "require_cooling": radiation,
    }
    assert needs.identity_arguments() == {
        "include_ionization_potentials": ionization,
        "include_cooling_rate_table": radiation,
    }


def test_electron_energy_losses_rejects_unknown_value():
    with pytest.raises(ValueError, match="electron_energy_losses"):
        physics_from_arguments(electron_energy_losses="radiation")


def test_coulomb_exchange_accepts_models_and_fixed_logarithm():
    assert physics_from_arguments(coulomb_exchange="ohshiro2024").coulomb_kernel == (
        "ohshiro2024",
        None,
    )
    fixed = physics_from_arguments(coulomb_exchange=20)
    assert fixed.coulomb_exchange == 20.0
    assert fixed.coulomb_kernel == ("prescribed_ln_lambda", 20.0)


@pytest.mark.parametrize("value", [True, False, 0.0, -1.0, float("nan"), "spitzer"])
def test_coulomb_exchange_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        physics_from_arguments(coulomb_exchange=value)


def test_multiple_ionization_defaults_to_false():
    assert physics_from_arguments().multiple_ionization is False
    assert physics_from_arguments(multiple_ionization=True).multiple_ionization is True
    with pytest.raises(TypeError):
        physics_from_arguments(multiple_ionization="yes")


def test_initial_ionization_arguments_are_validated():
    with pytest.raises(ValueError, match="initial_cie_kt_keV"):
        InitialIonization.from_arguments("cie", None)
    with pytest.raises(ValueError, match="initial_cie_kt_keV"):
        InitialIonization.from_arguments("singly_ionized", 1.0)
    with pytest.raises(ValueError, match="initial_ionization"):
        InitialIonization.from_arguments("neutral", None)
    fractions = InitialIonization.from_arguments({"H": np.array([0.5, 0.5])}, None)
    assert fractions.mode == "fractions"
    assert InitialIonization.from_arguments("cie", 0.3).record() == {
        "initial_ionization": "cie",
        "initial_cie_kt_keV": 0.3,
    }


def test_composition_arguments_are_validated():
    with pytest.raises(ValueError, match="elements"):
        composition_from_arguments(elements="H")
    with pytest.raises(ValueError, match="duplicates"):
        composition_from_arguments(elements=("H", "H"))
    with pytest.raises(ValueError, match="Unknown element"):
        composition_from_arguments(elements=("H", "Xx"))
    with pytest.raises(ValueError, match="not in elements"):
        composition_from_arguments(elements=("H",), abundance={"Fe": 2.0})
    composition = composition_from_arguments(
        elements=("H", "O"), abundance={"O": 0.0}, n_ion_cm3=2.0
    )
    assert composition.element_symbols == ("H",)
    assert float(np.sum(composition.ion_densities_cm3)) == pytest.approx(2.0)


def test_prepare_from_shock_matches_the_internal_construction():
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"), n_ion_cm3=1.0, v_shock_km_s=1000.0
    )
    composition = composition_from_arguments(elements=("H", "He", "O"), n_ion_cm3=1.0)
    fractions = InitialIonization(mode="singly_ionized").resolve(
        composition, problem.atomic_database
    )
    state = _make_plasma_state_from_shock_with_diagnostics(
        composition=composition, ion_fractions=fractions, v_shock_km_s=1000.0, beta="min"
    ).state
    reference = _prepare_problem(initial=state, physics=PhysicsOptions(atomic_data="atomdb:3.1.3"))
    np.testing.assert_array_equal(problem.initial.eps_erg_cm3, reference.initial.eps_erg_cm3)
    for symbol in problem.composition.element_symbols:
        np.testing.assert_array_equal(
            problem.initial.ion_fractions[symbol], reference.initial.ion_fractions[symbol]
        )
    assert problem.physics == reference.physics
    assert problem.metadata["initial_state"]["shock_jump_condition"] == (
        "strong_shock_mass_proportional"
    )
    assert problem.metadata["physics"]["atomic_data"] == "atomdb:3.1.3"
    a = iontenp.evolve(problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2])
    b = iontenp.evolve(reference, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2])
    assert a.meta["result_id"] == b.meta["result_id"]


def test_prepare_from_temperatures_accepts_scalar_and_mapping():
    scalar = iontenp.prepare_evolution_from_temperatures(
        elements=("H", "He"), n_ion_cm3=1.0, kt_keV=0.5
    )
    mapping = iontenp.prepare_evolution_from_temperatures(
        elements=("H", "He"), n_ion_cm3=1.0, kt_keV={"e": 0.5, "H": 0.5, "He": 0.5}
    )
    np.testing.assert_allclose(scalar.initial.eps_erg_cm3, mapping.initial.eps_erg_cm3)
    with pytest.raises(ValueError, match="kt_keV"):
        iontenp.prepare_evolution_from_temperatures(
            elements=("H", "He"), n_ion_cm3=1.0, kt_keV={"e": 0.5, "H": 0.5}
        )


def test_overionized_start_uses_cie_temperature_independent_of_electrons():
    problem = iontenp.prepare_evolution_from_temperatures(
        elements=("H", "He", "O"),
        n_ion_cm3=1.0,
        kt_keV=0.2,
        initial_ionization="cie",
        initial_cie_kt_keV=3.0,
    )
    oxygen = problem.initial.ion_fractions["O"]
    assert float(np.arange(oxygen.size) @ oxygen) > 7.5


def test_beta_min_depends_only_on_composition():
    value = iontenp.beta_min(elements=("H", "He", "O"))
    composition = composition_from_arguments(elements=("H", "He", "O"))
    fractions = InitialIonization(mode="singly_ionized").resolve(composition, problem_database())
    shock = _make_plasma_state_from_shock_with_diagnostics(
        composition=composition, ion_fractions=fractions, v_shock_km_s=1.0, beta="min"
    )
    assert value == pytest.approx(shock.beta_min, rel=1e-12)
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"), n_ion_cm3=3.0, v_shock_km_s=500.0
    )
    assert problem.metadata["initial_state"]["beta_min"] == pytest.approx(value, rel=1e-12)


def test_evolve_cache_dir_reuses_result_and_warns_on_version_change(tmp_path, monkeypatch):
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He"), n_ion_cm3=1.0, v_shock_km_s=1000.0
    )
    first = iontenp.evolve(
        problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2], cache_dir=tmp_path
    )
    assert "runtime_s" in first.meta
    second = iontenp.evolve(
        problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2], cache_dir=tmp_path
    )
    assert second.meta["result_id"] == first.meta["result_id"]
    assert "loaded_from" in second.meta

    original = evolution_api.software_versions

    def other_version():
        versions = original()
        versions["iontenp"] = "0.0.0"
        return versions

    monkeypatch.setattr(evolution_api, "software_versions", other_version)
    with pytest.warns(UserWarning, match="iontenp"):
        iontenp.evolve(problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2], cache_dir=tmp_path)


def test_solver_options_are_validated():
    with pytest.raises(ValueError, match="Unknown solver_options"):
        solver_options_from_mapping({"tolerance": 1e-6})
    with pytest.raises(ValueError, match="not allowed"):
        solver_options_from_mapping(
            {"stop_below_electron_temperature_keV": 0.3}, allow_stop_conditions=False
        )
    solver = solver_options_from_mapping({"rtol": 1e-7, "method": "BDF"})
    assert (solver.rtol, solver.method) == (1e-7, "BDF")


def test_top_level_exports_are_the_redesigned_entry_points():
    assert "prepare_evolution_from_shock" in iontenp.__all__
    assert "PlasmaInput" not in iontenp.__all__
    assert "available_abundance_tables" in iontenp.__all__
    assert "angr" in iontenp.available_abundance_tables()


def test_entries_record_the_composition_and_temperature_arguments():
    from_temperatures = iontenp.prepare_evolution_from_temperatures(
        elements=("H", "O"), n_ion_cm3=2.0, kt_keV=1.5, abundance={"O": 3.0}
    )
    record = from_temperatures.metadata["initial_state"]
    assert record["from"] == "temperatures"
    assert record["kt_keV"] == {"e": 1.5, "H": 1.5, "O": 1.5}
    assert record["abundance_table"] == "angr"
    assert record["abundance"] == {"O": 3.0}
    assert record["n_ion_cm3"] == 2.0

    from_shock = iontenp.prepare_evolution_from_shock(
        elements=("H",), n_ion_cm3=1.0, v_shock_km_s=1000.0
    )
    assert from_shock.metadata["initial_state"]["abundance"] is None
    assert from_shock.metadata["initial_state"]["n_ion_cm3"] == 1.0


def test_cached_result_carries_the_initial_state_of_this_call(tmp_path):
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He"), n_ion_cm3=1.0, v_shock_km_s=1000.0
    )
    first = iontenp.evolve(problem, t_span_s=(0.0, 1.0e8), cache_dir=tmp_path)
    relabelled = _prepare_problem(
        initial=problem.initial, physics=problem.physics, initial_state={"from": "test"}
    )
    second = iontenp.evolve(relabelled, t_span_s=(0.0, 1.0e8), cache_dir=tmp_path)

    assert second.meta["result_id"] == first.meta["result_id"]
    assert "loaded_from" in second.meta
    assert second.meta["initial_state"] == {"from": "test"}
