from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

import iontenp
import iontenp.evolution.api as evolution_api
import iontenp.evolution.identity as evolution_identity
import iontenp.evolution.problem as evolution_problem
from iontenp.atomic_data import (
    ChargeStateRateTable,
    CoolingRateTable,
    IonizationPotentialTable,
)
from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.core.constants import element_name, get_element
from iontenp.core.plasma import PlasmaComposition, PlasmaState
from iontenp.core.result import EvolutionResult
from iontenp.evolution import PhysicsOptions, SolverOptions, evolve
from iontenp.evolution.api import _evolve
from iontenp.evolution.atomic_data import EvolutionAtomicData
from iontenp.evolution.charge_state_rates import ChargeStateRatePolicy, ChargeStateRateProvider
from iontenp.evolution.cooling import NoCoolingModel
from iontenp.evolution.entry import InitialIonization, composition_from_arguments
from iontenp.evolution.initial import _make_plasma_state_from_shock_with_diagnostics
from iontenp.evolution.postprocess import build_evolution_result
from iontenp.evolution.problem import _prepare_problem
from iontenp.evolution.rhs import EvolutionRHSKernel
from iontenp.evolution.solvers.coupled import DEFAULT_T_EVAL_COUNT, resolve_time_grid
from iontenp.evolution.state import (
    runtime_electron_density_cm3_from_ion_fractions,
    runtime_plasma_state_from_ion_fractions,
)
from iontenp.evolution.state_vector import build_state_vector_layout, pack_state_vector

_ION_FRACTION_ATOL = 1.0e-7


def _prepare_shock_problem(
    *,
    v_shock_km_s,
    beta="min",
    solar_abundance_table="angr",
    abundance=None,
    active_elements=None,
    initial_ionization="singly_ionized",
    initial_ion_fractions=None,
    initial_cie_kT_keV=None,
    n_ion_cm3=1.0,
    atomic_data=None,
    coulomb_exchange="stage_resolved",
    electron_energy_losses="ionization",
):
    composition = composition_from_arguments(
        elements=active_elements,
        abundance_table=solar_abundance_table,
        abundance=abundance,
        n_ion_cm3=n_ion_cm3,
    )
    ionization = InitialIonization.from_arguments(
        initial_ion_fractions if initial_ionization == "fractions" else initial_ionization,
        initial_cie_kT_keV,
    )
    physics = PhysicsOptions(
        atomic_data="atomdb:3.1.3" if atomic_data is None else atomic_data,
        electron_energy_losses=electron_energy_losses,
        coulomb_exchange=coulomb_exchange,
    )
    database = evolution_problem._resolve_atomic_database(physics)
    ion_fractions = ionization.resolve(composition, database)
    initial = _make_plasma_state_from_shock_with_diagnostics(
        composition=composition,
        ion_fractions=ion_fractions,
        v_shock_km_s=v_shock_km_s,
        beta="min" if beta is None else beta,
    ).state
    return _prepare_problem(initial=initial, physics=physics)


def _explicit_problem(**kwargs):
    return _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="fractions",
        initial_ion_fractions={
            "H": [0.1, 0.9],
            "He": [0.0, 0.6, 0.4],
            "O": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.3],
        },
        **kwargs,
    )


def _ion_fraction_test_result(
    ion_fractions: np.ndarray,
    *,
    element_symbol: str = "H",
) -> EvolutionResult:
    element = get_element(element_symbol)
    return EvolutionResult(
        t_s=np.asarray([0.0, 2.0], dtype=np.float64),
        tau_cm3_s=np.asarray([0.0, 2.0], dtype=np.float64),
        composition=PlasmaComposition(
            elements=(element,),
            ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
        ),
        density_cm3={
            "e": np.asarray([2.0, 4.0], dtype=np.float64),
            element_symbol: np.asarray([1.0, 1.0], dtype=np.float64),
        },
        kt_keV={
            "e": np.asarray([1.0, 3.0], dtype=np.float64),
            element_symbol: np.asarray([5.0, 7.0], dtype=np.float64),
        },
        eps_erg_cm3={
            "e": np.asarray([10.0, 14.0], dtype=np.float64),
            element_symbol: np.asarray([20.0, 24.0], dtype=np.float64),
        },
        ion_fractions={element_symbol: np.asarray(ion_fractions, dtype=np.float64)},
    )


def _final_max_relative_thermal_nonequilibrium(result: EvolutionResult) -> float:
    electron_temperature = float(result.kt_keV["e"][-1])
    scale = max(electron_temperature, 1.0e-30)
    return max(
        abs(float(temperature[-1]) - electron_temperature) / scale
        for species, temperature in result.kt_keV.items()
        if species != "e"
    )


def _toy_rate_table(*, elements: tuple[str, ...] = ("H",)) -> ChargeStateRateTable:
    return ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={
            element: np.full((2, get_element(element).atomic_number), 1.0e-10, dtype=np.float64)
            for element in elements
        },
        recombination_cm3_s={
            element: np.full((2, get_element(element).atomic_number), 1.0e-10, dtype=np.float64)
            for element in elements
        },
        atomdb_version="3.1.3",
        metadata={"source": "unit-test"},
    )


def _toy_ionization_potential_table(
    *, elements: tuple[str, ...] = ("H",)
) -> IonizationPotentialTable:
    return IonizationPotentialTable(
        ionization_potential_erg_by_element={
            element: np.full(
                get_element(element).atomic_number,
                1.0e-9 if element == "Fe" else 1.0e-8,
                dtype=np.float64,
            )
            for element in elements
        },
        atomdb_version="3.1.3",
    )


def _toy_cooling_table(
    *,
    elements: tuple[str, ...] = ("H",),
    value: float = 1.0e-30,
) -> CoolingRateTable:
    components = {}
    total = {}
    for element in elements:
        total[element] = np.full(
            (get_element(element).atomic_number + 1, 2),
            float(value),
            dtype=np.float64,
        )
    components["total"] = total
    return CoolingRateTable(
        te_grid_keV=np.asarray([1.0e-4, 1.0e2], dtype=np.float64),
        energy_edges_keV=np.asarray([1.0e-5, 1.0e3], dtype=np.float64),
        components=components,
        metadata={"atomdb_version": "3.1.3", "energy_band_kind": "bolometric_equivalent"},
    )


@pytest.fixture(autouse=True)
def _isolated_default_atomic_data(monkeypatch):
    elements = ("H", "He", "O", "Fe")

    def fake_resolve(selector, *, allow_latest):
        assert allow_latest is False
        return selector, selector or "3.1.3"

    def fake_load(
        atomdb_version,
        *,
        family="atomdb",
        require_ionization_potentials=True,
        require_cooling=False,
        data_dir=None,
    ):
        del data_dir, require_ionization_potentials
        assert family == "atomdb"
        assert atomdb_version == "3.1.3"
        return EvolutionAtomicData(
            charge_state_rate_table=_toy_rate_table(elements=elements),
            ionization_potential_table=_toy_ionization_potential_table(elements=elements),
            cooling_rate_table=(_toy_cooling_table(elements=elements) if require_cooling else None),
            atomdb_version="3.1.3",
            source="installed_registry",
            metadata={
                "atomic_data_source_format": "installed_registry_npz",
                "atomic_data_registry_schema_version": 1,
                "atomic_data_cooling_rate_table_path": "test-registry/cooling_rates.npz",
            },
        )

    monkeypatch.setattr(evolution_problem, "resolve_atomdb_version", fake_resolve)
    monkeypatch.setattr(evolution_api, "load_evolution_atomic_data", fake_load)


def test_prepare_evolution_builds_initial_plasma_state():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )

    assert isinstance(problem.initial, PlasmaState)
    assert problem.initial.electron_density_cm3 > 0.0
    assert problem.initial.ion_fractions["H"].tolist() == [0.0, 1.0]

    summary = problem.summary()
    assert summary["species_symbols"] == ["e", "H", "He", "O"]
    assert summary["physics"]["coulomb_exchange"] == "stage_resolved"
    assert summary["initial_eps_erg_cm3"] == pytest.approx(problem.initial.eps_erg_cm3)


def test_element_reference_data_includes_name():
    oxygen = get_element("O")
    assert oxygen.name == "oxygen"
    assert element_name("Fe") == "iron"


def test_prepare_evolution_accepts_beta_min_keyword():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta="min",
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )

    ion_indices = problem.initial.ion_indices
    mean_ion_kt = np.average(
        problem.initial.kt_erg[ion_indices],
        weights=problem.initial.densities_cm3[ion_indices],
    )
    beta_used = problem.initial.kt_erg[problem.initial.electron_index] / mean_ion_kt
    assert beta_used == pytest.approx(iontenp.beta_min(elements=("H", "He", "O")))


def test_solver_options_accept_electron_temperature_stop_threshold():
    solver = SolverOptions(stop_below_electron_temperature_keV=0.1)
    solver.validate()
    assert solver.to_mapping()["stop_below_electron_temperature_keV"] == pytest.approx(0.1)


def test_solver_config_defaults_preserve_result_integrity_margin():
    solver = SolverOptions()

    assert solver.rtol == pytest.approx(1.0e-6)
    # Below the electron internal energy at beta_min (~2.6e-12 erg cm^-3).
    assert solver.atol == pytest.approx(1.0e-13)


def test_solver_options_accept_thermal_equilibrium_stop_tolerance():
    solver = SolverOptions(
        stop_below_electron_temperature_keV=0.1,
        stop_require_thermal_equilibrium_rtol=0.05,
    )
    solver.validate()
    assert solver.stop_require_thermal_equilibrium_rtol == pytest.approx(0.05)


def test_physics_options_fields_are_the_public_physics_arguments():
    assert {field.name for field in fields(PhysicsOptions)} == {
        "atomic_data",
        "electron_energy_losses",
        "coulomb_exchange",
        "multiple_ionization",
    }


def test_physics_options_validate_coulomb_exchange():
    assert PhysicsOptions().coulomb_kernel == ("stage_resolved", None)
    assert PhysicsOptions(coulomb_exchange="ohshiro2024").coulomb_kernel == ("ohshiro2024", None)
    assert PhysicsOptions(coulomb_exchange=20).coulomb_kernel == ("prescribed_ln_lambda", 20.0)

    with pytest.raises(ValueError, match="must be positive"):
        PhysicsOptions(coulomb_exchange=0.0)
    with pytest.raises(ValueError, match="must be one of"):
        PhysicsOptions(coulomb_exchange="prescribed_ln_lambda")
    with pytest.raises(TypeError, match="not a bool"):
        PhysicsOptions(coulomb_exchange=True)
    with pytest.raises(ValueError, match="electron_energy_losses"):
        PhysicsOptions(electron_energy_losses="radiation")


def _assert_positive_offsets_are_log_spaced(t_eval, *, t0):
    positive_offsets = np.asarray(t_eval, dtype=np.float64)[1:] - float(t0)
    ratios = positive_offsets[1:] / positive_offsets[:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1.0e-12, atol=0.0)


def test_default_time_grid_is_log_spaced_with_1000_samples():
    t_eval = resolve_time_grid(t_span_s=(0.0, 5.0e14), t_eval_s=None)

    assert t_eval.shape == (DEFAULT_T_EVAL_COUNT,)
    assert t_eval[0] == pytest.approx(0.0)
    assert t_eval[1] == pytest.approx(1.0)
    assert t_eval[-1] == pytest.approx(5.0e14)
    assert np.all(np.diff(t_eval) > 0.0)
    _assert_positive_offsets_are_log_spaced(t_eval, t0=0.0)


def test_default_time_grid_handles_short_spans_without_duplicates():
    t_eval = resolve_time_grid(t_span_s=(0.0, 1.0), t_eval_s=None)

    assert t_eval.shape == (DEFAULT_T_EVAL_COUNT,)
    assert t_eval[0] == pytest.approx(0.0)
    assert t_eval[1] == pytest.approx(1.0 / (DEFAULT_T_EVAL_COUNT - 1))
    assert t_eval[-1] == pytest.approx(1.0)
    assert np.all(np.diff(t_eval) > 0.0)
    _assert_positive_offsets_are_log_spaced(t_eval, t0=0.0)


def test_default_time_grid_uses_log_offsets_for_nonzero_start():
    t_eval = resolve_time_grid(t_span_s=(10.0, 20.0), t_eval_s=None)

    assert t_eval.shape == (DEFAULT_T_EVAL_COUNT,)
    assert t_eval[0] == pytest.approx(10.0)
    assert t_eval[-1] == pytest.approx(20.0)
    assert np.all(np.diff(t_eval) > 0.0)
    _assert_positive_offsets_are_log_spaced(t_eval, t0=10.0)


def test_prepare_evolution_rejects_duplicate_active_elements():
    with pytest.raises(ValueError, match="elements must not contain duplicates"):
        _prepare_shock_problem(
            v_shock_km_s=1000.0,
            active_elements=("H", "H"),
        )


def test_prepare_evolution_rejects_fully_neutral_initial_state():
    with pytest.raises(ValueError, match="Electron density is zero"):
        _prepare_shock_problem(
            v_shock_km_s=1000.0,
            beta=0.1,
            active_elements=("H", "He"),
            initial_ionization="fractions",
            initial_ion_fractions={
                "H": [1.0, 0.0],
                "He": [1.0, 0.0, 0.0],
            },
        )


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        ("stage_resolved", {}),
        ("ohshiro2024", {"coulomb_exchange": "ohshiro2024"}),
        (20.0, {"coulomb_exchange": 20.0}),
    ],
)
def test_evolve_supports_coulomb_exchange_models(model, kwargs):
    problem = _explicit_problem(**kwargs)
    result = evolve(
        problem,
        t_span_s=(0.0, 1.0e4),
        t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4],
    )

    assert result.species_symbols == ("e", "H", "He", "O")
    assert result.species_names == ("electron", "hydrogen", "helium", "oxygen")
    assert float(result.tau_cm3_s[-1]) > 0.0
    assert result.meta["physics"]["coulomb_exchange"] == model
    assert result.meta["scheme"]["coulomb_exchange"] == "charge_stage_kernel_v2"


def test_evolve_records_default_installed_registry_atomic_data_metadata():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )

    result = evolve(
        problem,
        t_span_s=(0.0, 1.0e4),
        t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4],
    )

    provenance = result.meta["atomic_data_provenance"]
    identity = result.meta["atomic_data_identity"]
    assert provenance["atomic_data_source"] == "installed_registry"
    assert provenance["atomic_data_atomdb_version"] == "3.1.3"
    assert provenance["atomic_data_source_format"] == "installed_registry_npz"
    assert "calculation_content_sha256" in identity
    assert result.meta["charge_state_rate_interpolation"] == "linear"
    assert result.meta["charge_state_rate_nan_policy"] == "zero"
    assert result.meta["charge_state_rate_temperature_policy"] == "endpoint"
    assert "rate_table_source" not in result.meta
    assert "charge_state_rate_table_path" not in result.meta
    assert "charge_state_rate_table_atomdb_version" not in result.meta


def test_evolve_records_software_versions_outside_result_identity():
    from importlib.metadata import version

    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )
    result = evolve(problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2])

    versions = result.meta["software_versions"]
    assert set(versions) == {"python", "iontenp", "iontenp_source", "numpy", "scipy", "pyatomdb"}
    assert versions["scipy"] == version("scipy")
    assert versions["iontenp"] == version("iontenp")
    again = evolve(problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2])
    assert again.meta["result_id"] == result.meta["result_id"]


def test_evolve_accepts_execution_atomic_data_bundle():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="none",
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=_toy_rate_table(elements=("H",)),
        atomdb_version="3.1.3",
    )

    result = _evolve(
        problem, t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0, 1.0e2], atomic_data=atomic_data
    )

    provenance = result.meta["atomic_data_provenance"]
    assert provenance["atomic_data_source"] == "object"
    assert provenance["atomic_data_atomdb_version"] == "3.1.3"
    assert provenance["atomic_data_has_ionization_potentials"] is False


def test_evolve_requires_cooling_table_when_radiative_cooling_enabled():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="ionization_and_radiation",
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=_toy_rate_table(elements=("H",)),
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        atomdb_version="3.1.3",
    )

    with pytest.raises(ValueError, match="Radiative cooling is enabled"):
        _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=atomic_data)


def test_evolve_uses_installed_registry_cooling_table_for_radiative_cooling():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="ionization_and_radiation",
    )

    result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )

    provenance = result.meta["atomic_data_provenance"]
    assert provenance["atomic_data_source"] == "installed_registry"
    assert provenance["atomic_data_has_cooling_rate_table"] is True
    assert result.meta["physics"]["electron_energy_losses"] == "ionization_and_radiation"
    assert "cooling_model" not in result.meta and "cooling_model_override" not in result.meta
    assert "atomic_data_cooling_rate_table_path" in provenance
    assert np.all(result.diagnostics["radiative_cooling_erg_cm3_s"] >= 0.0)


def test_evolve_records_radiative_cooling_diagnostics_with_explicit_atomic_data(tmp_path):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="ionization_and_radiation",
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=_toy_rate_table(elements=("H",)),
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        cooling_rate_table=_toy_cooling_table(elements=("H",)),
        atomdb_version="3.1.3",
    )

    result = _evolve(
        problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 0.5, 1.0], atomic_data=atomic_data
    )

    assert result.meta["atomic_data_provenance"]["atomic_data_has_cooling_rate_table"] is True
    assert result.meta["physics"]["electron_energy_losses"] == "ionization_and_radiation"
    assert (
        result.meta["scheme"]["cooling_diagnostic_integration"]
        == "solver_internal_breakpoint_trapezoid_dense_interpolation_v1"
    )
    assert result.meta["cooling_diagnostic_integration_point_count"] >= 2
    assert "radiative_cooling_erg_cm3_s" in result.diagnostics
    assert "total_electron_cooling_integrated_erg_cm3" in result.diagnostics
    assert np.all(result.diagnostics["radiative_cooling_erg_cm3_s"] > 0.0)
    # The ionization-potential term returns energy on recombination, so only the
    # radiative part of the integrated cooling must be nondecreasing.
    assert np.all(np.diff(result.diagnostics["radiative_cooling_integrated_erg_cm3"]) >= 0.0)

    path = tmp_path / "radiative_result.npz"
    result.save_npz(path)
    loaded = EvolutionResult.load_npz(path)
    assert np.allclose(
        loaded.diagnostics["radiative_cooling_erg_cm3_s"],
        result.diagnostics["radiative_cooling_erg_cm3_s"],
    )


def test_integrated_cooling_diagnostic_is_independent_of_output_grid():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="ionization_and_radiation",
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=_toy_rate_table(elements=("H",)),
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        cooling_rate_table=_toy_cooling_table(elements=("H",)),
        atomdb_version="3.1.3",
    )

    sparse = _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=atomic_data)
    dense = _evolve(
        problem, t_span_s=(0.0, 1.0), t_eval_s=np.linspace(0.0, 1.0, 101), atomic_data=atomic_data
    )

    key = "total_electron_cooling_integrated_erg_cm3"
    assert sparse.diagnostics[key][-1] == dense.diagnostics[key][-1]
    assert (
        sparse.meta["cooling_diagnostic_integration_point_count"]
        == dense.meta["cooling_diagnostic_integration_point_count"]
    )


def test_solver_config_rejects_hybrid_jacobian_for_v1():
    with pytest.raises(
        ValueError,
        match="jacobian_mode='hybrid' is not supported in v1.0.0; use 'numerical' or 'analytic'",
    ):
        SolverOptions(jacobian_mode="hybrid").validate()  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["RK45", "DOP853", "LSODA", "radau"])
def test_solver_config_rejects_non_stiff_or_unknown_method(method):
    with pytest.raises(ValueError, match="method must be one of"):
        SolverOptions(method=method).validate()


@pytest.mark.parametrize("method", ["Radau", "BDF"])
def test_solver_config_accepts_stiff_methods(method):
    SolverOptions(method=method).validate()


def test_solver_config_rejects_unknown_jacobian_mode():
    with pytest.raises(ValueError, match="jacobian_mode must be 'numerical'"):
        SolverOptions(jacobian_mode="unknown").validate()  # type: ignore[arg-type]


def test_evolution_run_identity_ignores_unused_atomic_data_artefacts():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="none",
    )
    charge_state_rate_table = _toy_rate_table(elements=("H",))
    base_atomic_data = EvolutionAtomicData(
        charge_state_rate_table=charge_state_rate_table,
        atomdb_version="3.1.3",
    )
    with_unused_artefacts = EvolutionAtomicData(
        charge_state_rate_table=charge_state_rate_table,
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        cooling_rate_table=_toy_cooling_table(elements=("H",)),
        atomdb_version="3.1.3",
    )

    base = _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=base_atomic_data)
    with_unused = _evolve(
        problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=with_unused_artefacts
    )

    assert base.meta["result_id"] == with_unused.meta["result_id"]
    assert (
        base.meta["atomic_data_provenance"]["atomic_data_content_digest"]
        != with_unused.meta["atomic_data_provenance"]["atomic_data_content_digest"]
    )
    assert base.meta["atomic_data_provenance"]["atomic_data_has_cooling_rate_table"] is False
    assert with_unused.meta["atomic_data_provenance"]["atomic_data_has_cooling_rate_table"] is True


def test_evolution_run_identity_includes_used_cooling_table_content():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
        electron_energy_losses="ionization_and_radiation",
    )
    charge_state_rate_table = _toy_rate_table(elements=("H",))
    first_atomic_data = EvolutionAtomicData(
        charge_state_rate_table=charge_state_rate_table,
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        cooling_rate_table=_toy_cooling_table(elements=("H",), value=1.0e-30),
        atomdb_version="3.1.3",
    )
    second_atomic_data = EvolutionAtomicData(
        charge_state_rate_table=charge_state_rate_table,
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        cooling_rate_table=_toy_cooling_table(elements=("H",), value=2.0e-30),
        atomdb_version="3.1.3",
    )

    first = _evolve(
        problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=first_atomic_data
    )
    second = _evolve(
        problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=second_atomic_data
    )

    assert first.meta["result_id"] != second.meta["result_id"]


def test_evolution_result_save_load_roundtrip(tmp_path):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )
    result = evolve(
        problem,
        t_span_s=(0.0, 1.0e4),
        t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4],
    )

    path = tmp_path / "result.npz"
    result.save_npz(path)
    loaded = EvolutionResult.load_npz(path)

    assert path.is_file()
    assert loaded.species_symbols == result.species_symbols
    assert loaded.species_names == result.species_names
    assert tuple(element.symbol for element in loaded.elements) == ("H", "He", "O")
    assert np.allclose(loaded.tau_cm3_s, result.tau_cm3_s)
    assert loaded.meta["result_id"] == result.meta["result_id"]
    assert loaded.has_internal_state


def test_evolution_result_accepts_ion_fraction_tolerance_boundaries():
    sum_at_upper_boundary = np.nextafter(
        1.0 + _ION_FRACTION_ATOL,
        1.0,
    )
    result = _ion_fraction_test_result(
        np.asarray(
            [
                [-_ION_FRACTION_ATOL, 1.0 + _ION_FRACTION_ATOL],
                [0.5, sum_at_upper_boundary - 0.5],
            ],
            dtype=np.float64,
        )
    )

    result.validate()


@pytest.mark.parametrize(
    "ion_fractions",
    [
        np.asarray([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5]], dtype=np.float64),
        np.asarray([[np.nan, 1.0], [0.0, 1.0]], dtype=np.float64),
        np.asarray([[np.inf, 0.0], [0.0, 1.0]], dtype=np.float64),
        np.asarray(
            [
                [-1.1 * _ION_FRACTION_ATOL, 1.0 + 1.1 * _ION_FRACTION_ATOL],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                [-_ION_FRACTION_ATOL, 1.0 + 1.1 * _ION_FRACTION_ATOL],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                [
                    0.5,
                    np.nextafter(1.0 + _ION_FRACTION_ATOL, np.inf) - 0.5,
                ],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        ),
    ],
    ids=[
        "wrong-stage-count",
        "nan-component",
        "infinite-component",
        "below-component-bound",
        "above-component-bound",
        "row-sum-outside-tolerance",
    ],
)
def test_evolution_result_rejects_invalid_ion_fraction_history(ion_fractions):
    result = _ion_fraction_test_result(ion_fractions)

    with pytest.raises(ValueError, match="ion_fractions"):
        result.validate()


def test_evolution_result_rejects_high_z_aggregate_negative_fraction_mass():
    n_charge_states = get_element("Fe").atomic_number + 1
    row = np.zeros(n_charge_states, dtype=np.float64)
    row[:7] = -0.2 * _ION_FRACTION_ATOL
    row[7:] = (1.0 + 1.4 * _ION_FRACTION_ATOL) / (n_charge_states - 7)
    result = _ion_fraction_test_result(
        np.vstack([row, np.eye(1, n_charge_states, dtype=np.float64)[0]]),
        element_symbol="Fe",
    )

    with pytest.raises(ValueError, match="ion_fractions"):
        result.validate()


def test_evolution_result_rejects_extra_element_ion_fraction_history():
    result = _ion_fraction_test_result(np.asarray([[0.0, 1.0], [0.5, 0.5]], dtype=np.float64))
    result.ion_fractions["He"] = np.asarray(
        [[0.0, 1.0, 0.0], [0.0, 0.5, 0.5]],
        dtype=np.float64,
    )

    with pytest.raises(ValueError, match="exactly the non-electron elements"):
        result.validate()


def test_solver_postprocess_rejects_invalid_ion_fraction_history():
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    history = np.ones((2, 2), dtype=np.float64)
    invalid = np.asarray(
        [
            [-2.0 * _ION_FRACTION_ATOL, 1.0 + 2.0 * _ION_FRACTION_ATOL],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )

    with pytest.raises(ValueError, match="ion_fractions"):
        build_evolution_result(
            t_s=np.asarray([0.0, 1.0], dtype=np.float64),
            tau_cm3_s=np.asarray([0.0, 1.0], dtype=np.float64),
            composition=composition,
            eps_hist=history,
            density_hist=history,
            species_names=composition.species_symbols,
            ion_fractions={"H": invalid},
            state_vector=None,
            state_layout={},
            meta={},
        )


def test_invalid_evolution_result_save_does_not_overwrite_existing_file(tmp_path):
    result = _ion_fraction_test_result(
        np.asarray([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5]], dtype=np.float64)
    )
    path = tmp_path / "existing.npz"
    original_bytes = b"existing-result-must-survive"
    path.write_bytes(original_bytes)

    with pytest.raises(ValueError, match="ion_fractions"):
        result.save_npz(path)

    assert path.read_bytes() == original_bytes


def test_evolution_result_load_rejects_corrupt_schema_v7_ion_fractions(tmp_path):
    valid = _ion_fraction_test_result(np.asarray([[0.0, 1.0], [0.5, 0.5]], dtype=np.float64))
    valid_path = valid.save_npz(tmp_path / "valid.npz")
    with np.load(valid_path, allow_pickle=False) as npz:
        arrays = {key: np.asarray(npz[key]).copy() for key in npz.files}
    assert int(arrays["__evolution_result_schema_version__"].item()) == 7
    arrays["ion__H"][0] = np.asarray([-2.0 * _ION_FRACTION_ATOL, 1.0 + 2.0 * _ION_FRACTION_ATOL])
    corrupt_path = tmp_path / "corrupt-v6.npz"
    np.savez_compressed(corrupt_path, **arrays)

    with pytest.raises(ValueError, match="ion_fractions"):
        EvolutionResult.load_npz(corrupt_path)


def test_valid_near_tolerance_ion_fractions_roundtrip_raw_with_schema_v7(tmp_path):
    near_tolerance = 0.75 * _ION_FRACTION_ATOL
    raw = np.asarray(
        [
            [-near_tolerance, 1.0 + near_tolerance],
            [0.4, 0.6],
        ],
        dtype=np.float64,
    )
    result = _ion_fraction_test_result(raw)

    path = result.save_npz(tmp_path / "near-tolerance.npz")
    with np.load(path, allow_pickle=False) as npz:
        assert int(np.asarray(npz["__evolution_result_schema_version__"]).item()) == 7
    loaded = EvolutionResult.load_npz(path)

    np.testing.assert_array_equal(loaded.ion_fractions["H"], raw)


def test_snapshot_at_tau_projects_ion_fractions_without_mutating_raw_history():
    raw = np.asarray(
        [
            [-0.75 * _ION_FRACTION_ATOL, 1.0 + 0.75 * _ION_FRACTION_ATOL],
            [-0.25 * _ION_FRACTION_ATOL, 1.0 + 0.25 * _ION_FRACTION_ATOL],
        ],
        dtype=np.float64,
    )
    result = _ion_fraction_test_result(raw)
    raw_before = np.asarray(result.ion_fractions["H"]).copy()

    snapshot = result.snapshot_at_tau(1.0)

    np.testing.assert_array_equal(result.ion_fractions["H"], raw_before)
    assert np.all(snapshot.ion_fractions["H"] >= 0.0)
    assert float(np.sum(snapshot.ion_fractions["H"])) == pytest.approx(1.0)
    assert snapshot.t_s == pytest.approx(1.0)
    assert snapshot.ne_cm3 == pytest.approx(3.0)
    assert snapshot.density_cm3 == pytest.approx({"e": 3.0, "H": 1.0})
    assert snapshot.kt_keV == pytest.approx({"e": 2.0, "H": 6.0})
    assert snapshot.eps_erg_cm3 == pytest.approx({"e": 12.0, "H": 22.0})


@pytest.mark.parametrize("element_symbol", ["H", "O", "Fe"])
def test_snapshot_projection_error_is_bounded_and_spectral_safe(element_symbol):
    from iontenp.spectral.atomdb.adapters import to_pyatomdb_snapshot_input

    atomic_number = get_element(element_symbol).atomic_number
    raw_row = np.zeros(atomic_number + 1, dtype=np.float64)
    raw_row[0] = 1.0 + 0.75 * _ION_FRACTION_ATOL
    raw_row[-1] = -0.75 * _ION_FRACTION_ATOL
    result = _ion_fraction_test_result(
        np.vstack([raw_row, raw_row]),
        element_symbol=element_symbol,
    )

    snapshot = result.snapshot_at_tau(1.0)
    projected = np.asarray(snapshot.ion_fractions[element_symbol])
    charges = np.arange(atomic_number + 1, dtype=np.float64)
    l1_change = float(np.sum(np.abs(projected - raw_row)))
    mean_charge_change = float(abs(np.dot(charges, projected - raw_row)))
    electron_density_equivalent_change = (
        float(result.composition.ion_densities_cm3[0]) * mean_charge_change
    )

    assert np.all(projected >= 0.0)
    assert float(np.sum(projected)) == pytest.approx(1.0)
    assert l1_change <= 3.0 * _ION_FRACTION_ATOL
    assert mean_charge_change <= 3.0 * atomic_number * _ION_FRACTION_ATOL
    assert electron_density_equivalent_change <= (
        3.0 * float(result.composition.ion_densities_cm3[0]) * atomic_number * _ION_FRACTION_ATOL
    )
    to_pyatomdb_snapshot_input(snapshot)


def test_snapshot_at_tau_rejects_invalid_result_before_projection():
    invalid = _ion_fraction_test_result(
        np.asarray(
            [
                [-2.0 * _ION_FRACTION_ATOL, 1.0 + 2.0 * _ION_FRACTION_ATOL],
                [-2.0 * _ION_FRACTION_ATOL, 1.0 + 2.0 * _ION_FRACTION_ATOL],
            ],
            dtype=np.float64,
        )
    )

    with pytest.raises(ValueError, match="ion_fractions"):
        invalid.snapshot_at_tau(1.0)


def test_single_and_batch_tau_sampling_match_and_each_validate_once(monkeypatch):
    result = _ion_fraction_test_result(np.asarray([[0.25, 0.75], [0.75, 0.25]], dtype=np.float64))
    original_validate = result.validate
    validation_count = 0

    def counted_validate():
        nonlocal validation_count
        validation_count += 1
        original_validate()

    monkeypatch.setattr(result, "validate", counted_validate)
    single = result.snapshot_at_tau(1.0)
    assert validation_count == 1

    validation_count = 0
    batch = result.snapshots_at_tau([0.5, 1.0, 1.5])
    assert validation_count == 1
    batch_middle = batch[1.0]
    assert batch_middle.t_s == pytest.approx(single.t_s)
    assert batch_middle.ne_cm3 == pytest.approx(single.ne_cm3)
    assert batch_middle.density_cm3 == pytest.approx(single.density_cm3)
    assert batch_middle.kt_keV == pytest.approx(single.kt_keV)
    assert batch_middle.eps_erg_cm3 == pytest.approx(single.eps_erg_cm3)
    np.testing.assert_allclose(batch_middle.ion_fractions["H"], single.ion_fractions["H"])


@pytest.mark.parametrize("tau_query", [np.nan, np.inf, -np.inf], ids=["nan", "+inf", "-inf"])
def test_evolution_result_tau_queries_reject_non_finite_values(tau_query):
    result = _ion_fraction_test_result(np.asarray([[0.25, 0.75], [0.75, 0.25]], dtype=np.float64))

    with pytest.raises(ValueError, match="finite"):
        result.time_at_tau(tau_query)
    with pytest.raises(ValueError, match="finite"):
        result.snapshot_at_tau(tau_query)
    with pytest.raises(ValueError, match="finite"):
        result.snapshots_at_tau([tau_query])


@pytest.mark.parametrize("legacy_version", [4, 5, 6])
def test_evolution_result_rejects_legacy_npz_schema(tmp_path, legacy_version):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )
    result = evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0])
    current_path = result.save_npz(tmp_path / "current.npz")
    with np.load(current_path, allow_pickle=False) as npz:
        arrays = {key: np.asarray(npz[key]) for key in npz.files}
    arrays["__evolution_result_schema_version__"] = np.asarray(legacy_version, dtype=np.int64)
    legacy_path = tmp_path / f"legacy-v{legacy_version}.npz"
    np.savez_compressed(legacy_path, **arrays)

    with pytest.raises(ValueError, match="regenerate"):
        EvolutionResult.load_npz(legacy_path)


def test_evolution_result_rejects_npz_without_schema_version(tmp_path):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )
    result = evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0])
    current_path = result.save_npz(tmp_path / "current.npz")
    with np.load(current_path, allow_pickle=False) as npz:
        arrays = {
            key: np.asarray(npz[key])
            for key in npz.files
            if key != "__evolution_result_schema_version__"
        }
    missing_path = tmp_path / "missing-schema.npz"
    np.savez_compressed(missing_path, **arrays)

    with pytest.raises(ValueError, match="schema version is missing.*regenerate"):
        EvolutionResult.load_npz(missing_path)


def test_evolution_result_rejects_negative_tau():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )
    result = evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0])
    result.tau_cm3_s = np.asarray([-1.0, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="non-negative"):
        result.validate()


def test_evolution_result_rejects_missing_element_ion_fractions():
    with pytest.raises(ValueError, match="must contain exactly the non-electron elements"):
        EvolutionResult(
            t_s=np.asarray([0.0, 1.0], dtype=np.float64),
            tau_cm3_s=np.asarray([0.0, 1.0], dtype=np.float64),
            composition=PlasmaComposition(
                elements=(get_element("H"), get_element("He")),
                ion_densities_cm3=np.asarray([1.0, 1.0], dtype=np.float64),
            ),
            density_cm3={
                "e": np.asarray([1.0, 1.0], dtype=np.float64),
                "H": np.asarray([1.0, 1.0], dtype=np.float64),
                "He": np.asarray([1.0, 1.0], dtype=np.float64),
            },
            kt_keV={
                "e": np.asarray([1.0, 1.0], dtype=np.float64),
                "H": np.asarray([1.0, 1.0], dtype=np.float64),
                "He": np.asarray([1.0, 1.0], dtype=np.float64),
            },
            eps_erg_cm3={
                "e": np.asarray([1.0, 1.0], dtype=np.float64),
                "H": np.asarray([1.0, 1.0], dtype=np.float64),
                "He": np.asarray([1.0, 1.0], dtype=np.float64),
            },
            ion_fractions={
                "H": np.asarray([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64),
            },
        ).validate()


def test_plasma_basis_precomputes_read_only_static_arrays():
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("He")),
        ion_densities_cm3=np.asarray([1.0, 2.0], dtype=np.float64),
    )

    assert composition.element_symbols == ("H", "He")
    assert composition.species_symbols == ("e", "H", "He")
    assert composition.masses_g.flags.writeable is False
    assert composition.ion_indices.flags.writeable is False
    assert composition.ion_densities_cm3.flags.writeable is False
    assert composition.masses_g is composition.masses_g
    assert composition.ion_indices is composition.ion_indices


def test_plasma_basis_does_not_modify_input_array_writeability():
    ion_densities = np.asarray([1.0, 2.0], dtype=np.float64)
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("He")),
        ion_densities_cm3=ion_densities,
    )

    assert ion_densities.flags.writeable is True
    assert composition.ion_densities_cm3.flags.writeable is False
    assert composition.ion_densities_cm3 is not ion_densities


def test_evolve_result_dir_reuses_saved_result(tmp_path):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )

    first = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4], cache_dir=tmp_path
    )
    second = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4], cache_dir=tmp_path
    )

    expected_path = tmp_path / f"{first.meta['result_id']}.npz"
    assert expected_path.is_file()
    assert second.meta["loaded_from"] == str(expected_path)
    assert second.meta["result_id"] == first.meta["result_id"]


def test_extrapolated_rates_are_recorded_and_warned_after_solve_and_cache_load(tmp_path):
    import warnings

    from iontenp.core.plasma import make_plasma_state_from_temperatures

    table = _toy_rate_table(elements=("H",))
    table = ChargeStateRateTable(
        te_grid_K=table.te_grid_K,
        ionization_cm3_s=table.ionization_cm3_s,
        recombination_cm3_s=table.recombination_cm3_s,
        atomdb_version="3.1.3",
        metadata={
            "extrapolated_rates": {
                "H": [
                    {
                        "process": "recombination",
                        "source_charge": 1,
                        "destination_charge": 0,
                        "extrapolated_K": [[2.0 * K_PER_KEV, 2.0 * K_PER_KEV]],
                    }
                ]
            }
        },
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=table,
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
    )
    composition = PlasmaComposition(elements=(get_element("H"),), ion_densities_cm3=np.array([1.0]))
    initial = make_plasma_state_from_temperatures(
        composition=composition, ion_fractions={"H": [0.0, 1.0]}, kt_keV={"e": 1.5, "H": 1.5}
    )
    problem = _prepare_problem(
        initial=initial, physics=PhysicsOptions(electron_energy_losses="none")
    )
    run = dict(t_span_s=(0.0, 1.0e2), t_eval_s=[0.0, 1.0e2], atomic_data=atomic_data)

    with pytest.warns(UserWarning, match="H 1\\+ -> H 0 \\(neutral\\) recombination"):
        first = _evolve(problem, cache_dir=tmp_path, **run)
    record = first.meta["extrapolated_rates"]
    assert record["warning_fraction"] == 1e-3
    assert [(r["element"], r["source_charge"]) for r in record["ions"]] == [("H", 1)]
    assert record["ions"][0]["temperature_range_K"] == [K_PER_KEV, None]
    # H+ -> H0 at equal ionization and recombination coefficients supplies all of H0.
    assert record["ions"][0]["max_impact_estimate"] == pytest.approx(1.0)
    with pytest.warns(UserWarning, match="extrapolated rate"):
        cached = _evolve(problem, cache_dir=tmp_path, **run)
    assert "loaded_from" in cached.meta
    assert cached.meta["extrapolated_rates"] == record

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = _evolve(problem, extrapolation_warning_fraction=2.0, **run)
    assert quiet.meta["extrapolated_rates"]["ions"] == record["ions"]
    assert quiet.meta["result_id"] == first.meta["result_id"]
    with pytest.raises(ValueError, match="extrapolation_warning_fraction"):
        _evolve(problem, extrapolation_warning_fraction=-1.0, **run)


def _radiating_equilibrated_hydrogen():
    """Isolate stop-event behavior from ionization/recombination heating."""
    from iontenp.core.plasma import make_plasma_state_from_temperatures

    composition = PlasmaComposition(elements=(get_element("H"),), ion_densities_cm3=np.array([1.0]))
    initial = make_plasma_state_from_temperatures(
        composition=composition, ion_fractions={"H": [0.0, 1.0]}, kt_keV={"e": 1.0, "H": 1.0}
    )
    problem = _prepare_problem(
        initial=initial, physics=PhysicsOptions(electron_energy_losses="ionization_and_radiation")
    )
    rates = ChargeStateRateTable(
        te_grid_K=np.array([1e4, 1e9]),
        ionization_cm3_s={"H": np.zeros((2, 1))},
        recombination_cm3_s={"H": np.zeros((2, 1))},
        atomdb_version="3.1.3",
    )
    bundle = EvolutionAtomicData(
        rates,
        _toy_ionization_potential_table(elements=("H",)),
        _toy_cooling_table(elements=("H",), value=1e-20),
    )
    return problem, bundle


def test_evolve_stops_at_electron_temperature_threshold():
    threshold_keV = 0.226
    problem, bundle = _radiating_equilibrated_hydrogen()

    result = _evolve(
        problem,
        t_span_s=(0.0, 5.0e11),
        t_eval_s=np.concatenate(([0.0], np.geomspace(1.0, 5.0e11, 400))),
        atomic_data=bundle,
        solver=SolverOptions(stop_below_electron_temperature_keV=threshold_keV),
    )

    assert result.meta["terminated_early"] is True
    assert result.meta["termination_reason"] == "electron_temperature_floor"
    assert float(result.t_s[-1]) < 5.0e11
    assert result.meta["termination_time_s"] == pytest.approx(float(result.t_s[-1]))
    assert float(result.kt_keV["e"][-1]) == pytest.approx(threshold_keV, rel=5.0e-3, abs=5.0e-5)


def test_evolve_stops_at_electron_temperature_threshold_with_thermal_equilibrium():
    threshold_keV = 0.3
    equilibrium_rtol = 0.05
    problem, bundle = _radiating_equilibrated_hydrogen()

    result = _evolve(
        problem,
        t_span_s=(0.0, 5.0e12),
        t_eval_s=np.concatenate(([0.0], np.geomspace(1.0, 5.0e12, 1000))),
        atomic_data=bundle,
        solver=SolverOptions(
            stop_below_electron_temperature_keV=threshold_keV,
            stop_require_thermal_equilibrium_rtol=equilibrium_rtol,
        ),
    )

    assert result.meta["terminated_early"] is True
    assert result.meta["termination_reason"] == "electron_temperature_floor_and_thermal_equilibrium"
    assert float(result.t_s[-1]) < 5.0e12
    assert result.meta["termination_time_s"] == pytest.approx(float(result.t_s[-1]))
    assert float(result.kt_keV["e"][-1]) <= threshold_keV + 1.0e-9
    assert _final_max_relative_thermal_nonequilibrium(result) <= equilibrium_rtol * (1.0 + 1.0e-2)


def test_evolution_run_identity_changes_with_temperature_stop_threshold():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )
    base_execution = dict()
    stopped_execution = dict(solver=SolverOptions(stop_below_electron_temperature_keV=0.226))

    base_result = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4], **base_execution
    )
    stopped_result = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4], **stopped_execution
    )

    assert base_result.meta["result_id"] != stopped_result.meta["result_id"]


def test_evolution_run_identity_changes_with_thermal_equilibrium_stop_tolerance():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )
    base_execution = dict(solver=SolverOptions(stop_below_electron_temperature_keV=0.226))
    equilibrated_execution = dict(
        solver=SolverOptions(
            stop_below_electron_temperature_keV=0.226,
            stop_require_thermal_equilibrium_rtol=0.05,
        )
    )

    base_result = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4], **base_execution
    )
    equilibrated_result = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4], **equilibrated_execution
    )

    assert base_result.meta["result_id"] != equilibrated_result.meta["result_id"]


def test_evolution_default_jacobian_mode_is_analytic_and_separates_numerical_identity():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )
    t_eval_s = [0.0, 1.0, 1.0e2, 1.0e4]

    default_result = _evolve(
        problem, t_span_s=(0.0, 1.0e4), t_eval_s=t_eval_s, solver=SolverOptions()
    )
    analytic_result = _evolve(
        problem,
        t_span_s=(0.0, 1.0e4),
        t_eval_s=t_eval_s,
        solver=SolverOptions(jacobian_mode="analytic"),
    )
    numerical_result = _evolve(
        problem,
        t_span_s=(0.0, 1.0e4),
        t_eval_s=t_eval_s,
        solver=SolverOptions(jacobian_mode="numerical"),
    )

    assert default_result.meta["solver_options"]["jacobian_mode"] == "analytic"
    assert default_result.meta["result_id"] == analytic_result.meta["result_id"]
    np.testing.assert_array_equal(default_result.state_vector, analytic_result.state_vector)
    assert numerical_result.meta["result_id"] != default_result.meta["result_id"]


def test_evolution_run_identity_changes_with_tau_integration_scheme(monkeypatch):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )
    base_result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )
    monkeypatch.setattr(
        evolution_identity,
        "TAU_INTEGRATION_SCHEME",
        "normalized_auxiliary_ode_test_variant",
    )
    changed_result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )

    assert changed_result.meta["result_id"] != base_result.meta["result_id"]


def test_evolution_run_identity_changes_with_cooling_diagnostic_scheme(monkeypatch):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )
    base_result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )
    monkeypatch.setattr(
        evolution_identity,
        "COOLING_DIAGNOSTIC_INTEGRATION_SCHEME",
        "solver_internal_breakpoint_test_variant",
    )
    changed_result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )

    assert changed_result.meta["result_id"] != base_result.meta["result_id"]


def test_evolution_run_identity_changes_with_coulomb_exchange_scheme(monkeypatch):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )
    base_result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )
    monkeypatch.setattr(
        evolution_identity,
        "COULOMB_EXCHANGE_SCHEME",
        "charge_stage_kernel_test_variant",
    )
    changed_result = evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
    )

    assert changed_result.meta["result_id"] != base_result.meta["result_id"]


def test_evolution_run_identity_separates_coulomb_models_and_prescribed_values():
    model_kwargs = (
        {"coulomb_exchange": "ohshiro2024"},
        {"coulomb_exchange": 20.0},
        {"coulomb_exchange": 21.0},
        {"coulomb_exchange": "stage_resolved"},
    )
    result_ids = set()
    for kwargs in model_kwargs:
        problem = _prepare_shock_problem(
            v_shock_km_s=1000.0,
            beta=0.1,
            active_elements=("H",),
            initial_ionization="singly_ionized",
            **kwargs,
        )
        result = evolve(
            problem,
            t_span_s=(0.0, 1.0),
            t_eval_s=[0.0, 1.0],
        )
        result_ids.add(result.meta["result_id"])

    assert len(result_ids) == len(model_kwargs)


def test_evolve_rejects_hybrid_jacobian_before_solving():
    problem = _explicit_problem(
        electron_energy_losses="none",
    )
    with pytest.raises(ValueError, match="not supported in v1.0.0"):
        _evolve(
            problem,
            t_span_s=(0.0, 1.0e3),
            t_eval_s=[0.0, 1.0, 1.0e2, 1.0e3],
            solver=SolverOptions(jacobian_mode="hybrid"),
        )


def test_rhs_invalid_state_error_includes_context():
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He", "O"),
        initial_ionization="singly_ionized",
    )
    layout = build_state_vector_layout(problem.composition, include_ion_fractions=True)
    kernel = EvolutionRHSKernel(
        composition=problem.composition,
        layout=layout,
        rate_provider=ChargeStateRateProvider(
            table=_toy_rate_table(elements=("H", "He", "O")),
        ),
        cooling_model=NoCoolingModel(),
        coulomb_exchange_model=problem.physics.coulomb_kernel[0],
        prescribed_ln_lambda=problem.physics.coulomb_kernel[1],
    )
    y = pack_state_vector(problem.initial.eps_erg_cm3, problem.initial.ion_fractions, layout)
    y[layout.ion_fraction_slices["H"].start] = np.nan

    with pytest.raises(ValueError) as excinfo:
        kernel(123.0, y)
    message = str(excinfo.value)
    assert "Invalid plasma state during RHS evaluation" in message
    assert "t_s=123" in message
    assert "eps_e_erg_cm3=" in message
    assert "ion_fraction_debug=" in message
    assert "Original error: ion_fractions['H'] contains non-finite values." in message


def test_runtime_plasma_state_matches_public_plasma_state():
    problem = _explicit_problem()

    runtime = runtime_plasma_state_from_ion_fractions(
        problem.composition,
        problem.initial.eps_erg_cm3,
        problem.initial.ion_fractions,
    )
    public = problem.initial

    assert runtime.element_symbols == public.element_symbols
    assert runtime.electron_density_cm3 == pytest.approx(public.electron_density_cm3)
    assert np.allclose(runtime.ion_charge_states, public.ion_charge_states)
    assert np.allclose(
        runtime.ion_charge_second_moments,
        public.ion_charge_second_moments,
    )
    assert np.allclose(runtime.densities_cm3, public.densities_cm3)
    assert np.allclose(runtime.charge_states, public.charge_states)
    assert np.allclose(runtime.charge_second_moments, public.charge_second_moments)
    assert np.allclose(runtime.kt_erg, public.kt_erg)
    for element in runtime.element_symbols:
        assert np.allclose(runtime.ion_fractions[element], public.ion_fractions[element])


def test_runtime_plasma_state_does_not_renormalize_ion_fractions():
    problem = _explicit_problem()
    ion_fractions = dict(problem.initial.ion_fractions)
    ion_fractions["H"] = np.asarray([0.0, 1.1], dtype=np.float64)

    runtime = runtime_plasma_state_from_ion_fractions(
        problem.composition,
        problem.initial.eps_erg_cm3,
        ion_fractions,
    )

    assert np.allclose(runtime.ion_fractions["H"], [0.0, 1.1])
    expected_ne = runtime_electron_density_cm3_from_ion_fractions(
        problem.composition, ion_fractions
    )
    assert runtime.electron_density_cm3 == pytest.approx(expected_ne)
    assert runtime.ion_charge_states[0] == pytest.approx(1.1)
    assert runtime.ion_charge_second_moments[0] == pytest.approx(1.1)


def test_strict_log_interpolation_raises_for_nonpositive_table_values():
    charge_state_rate_table = ChargeStateRateTable(
        te_grid_K=np.asarray([1.0, 2.0], dtype=np.float64) * K_PER_KEV,
        ionization_cm3_s={"H": np.asarray([[0.0], [1.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[1.0], [1.0]], dtype=np.float64)},
    )
    rate_provider = ChargeStateRateProvider(
        table=charge_state_rate_table,
        policy=ChargeStateRatePolicy(interpolation="log"),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        rate_provider.interpolate("H", 1.0)


def test_custom_cooling_model_rejects_result_cache(tmp_path):

    class Custom:
        name = "custom"

    with pytest.raises(ValueError, match="custom cooling_model"):
        _evolve(
            _prepare_shock_problem(v_shock_km_s=1000.0, beta=0.1, active_elements=("H",)),
            t_span_s=(0.0, 1.0),
            cooling_model=Custom(),
            cache_dir=tmp_path,
        )


@pytest.mark.parametrize(
    ("value", "message"), [("atomdb", "family:release"), ("atomdb:latest", "concrete release")]
)
def test_physics_options_require_concrete_atomic_data_release(value, message):
    assert PhysicsOptions().atomic_data == "atomdb:3.1.3"
    with pytest.raises(ValueError, match=message):
        PhysicsOptions(atomic_data=value)


def test_iontenp_source_records_commit_and_uncommitted_changes():
    from iontenp.evolution.identity import iontenp_source

    value = iontenp_source()
    if value is None:
        pytest.skip("iontenp is not imported from a git working tree")
    commit, _, dirty = value.partition("+dirty.")
    assert len(commit) == 12 and all(c in "0123456789abcdef" for c in commit)
    assert dirty == "" or len(dirty) == 12


def test_cache_from_other_source_commit_warns(tmp_path, monkeypatch):
    from iontenp.evolution import api as evolution_api

    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0, beta=0.1, active_elements=("H",), initial_ionization="singly_ionized"
    )
    execution = dict(cache_dir=tmp_path)
    _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], **execution)
    real = evolution_api.software_versions()
    monkeypatch.setattr(
        evolution_api, "software_versions", lambda: {**real, "iontenp_source": "0123456789ab"}
    )
    with pytest.warns(UserWarning, match="source commit"):
        _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], **execution)


def test_custom_cooling_model_is_recorded_as_an_override():
    class ZeroSource:
        name = "zero_source"

        def energy_source_rhs(
            self, t_s, plasma, rate_provider, *, prepared=None, interpolated_rates=None
        ):
            return np.zeros_like(plasma.eps_erg_cm3)

    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0, beta=0.1, active_elements=("H",), initial_ionization="singly_ionized"
    )
    atomic_data = EvolutionAtomicData(
        charge_state_rate_table=_toy_rate_table(elements=("H",)),
        ionization_potential_table=_toy_ionization_potential_table(elements=("H",)),
        atomdb_version="3.1.3",
    )
    plain = _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], atomic_data=atomic_data)
    custom = _evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
        atomic_data=atomic_data,
        cooling_model=ZeroSource(),
    )

    assert "cooling_model_override" not in plain.meta
    assert custom.meta["cooling_model_override"] == "custom_source_terms"


def test_no_cooling_model_with_cooling_physics_rejects_result_cache(tmp_path):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0, beta=0.1, active_elements=("H",), electron_energy_losses="ionization"
    )
    with pytest.raises(ValueError, match="custom cooling_model"):
        _evolve(
            problem,
            t_span_s=(0.0, 1.0),
            t_eval_s=[0.0, 1.0],
            cooling_model=NoCoolingModel(),
            cache_dir=tmp_path,
        )


def test_no_cooling_model_matching_physics_keeps_result_cache(tmp_path):
    problem = _prepare_shock_problem(
        v_shock_km_s=1000.0, beta=0.1, active_elements=("H",), electron_energy_losses="none"
    )
    result = _evolve(
        problem,
        t_span_s=(0.0, 1.0),
        t_eval_s=[0.0, 1.0],
        cooling_model=NoCoolingModel(),
        cache_dir=tmp_path,
    )
    assert result.meta["result_id"]


def test_ionization_potential_energy_is_recorded_only_when_the_physics_reads_it(tmp_path):
    keys = {}
    for losses in ("none", "ionization"):
        problem = _prepare_shock_problem(
            v_shock_km_s=1000.0, beta=0.1, active_elements=("H",), electron_energy_losses=losses
        )
        result = _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], cache_dir=tmp_path)
        cached = _evolve(problem, t_span_s=(0.0, 1.0), t_eval_s=[0.0, 1.0], cache_dir=tmp_path)
        assert set(cached.diagnostics) == set(result.diagnostics)
        keys[losses] = set(result.diagnostics)
    assert "ionization_potential_energy_erg_cm3" not in keys["none"]
    assert "ionization_potential_energy_erg_cm3" in keys["ionization"]


def test_iontenp_source_is_none_inside_a_repository_that_does_not_track_it(tmp_path, monkeypatch):
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is not available")
    package = tmp_path / "env" / "site-packages" / "iontenp"
    (package / "evolution").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("env/\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("research\n", encoding="utf-8")
    for args in (
        ["init", "-q"],
        ["add", ".gitignore", "notes.txt"],
        ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    monkeypatch.setattr(evolution_identity, "__file__", str(package / "evolution" / "identity.py"))
    evolution_identity.iontenp_source.cache_clear()
    try:
        assert evolution_identity.iontenp_source() is None
    finally:
        evolution_identity.iontenp_source.cache_clear()
