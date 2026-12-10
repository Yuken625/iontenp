from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import numpy as np
import pytest

import iontenp.evolution.initial_ionization as initial_ionization
import iontenp.evolution.problem as evolution_problem
from iontenp.atomic_data import AtomicDataSelection
from iontenp.evolution.config import PhysicsOptions, SolverOptions
from iontenp.evolution.entry import composition_from_arguments
from iontenp.evolution.identity import evolution_run_identity
from iontenp.evolution.initial import _make_plasma_state_from_shock_with_diagnostics
from iontenp.evolution.initial_ionization import InitialIonization


@pytest.fixture(autouse=True)
def _isolated_atomdb_activation(monkeypatch):
    @contextmanager
    def fake_activation(atomdb_version, *, allow_download):
        assert allow_download is False
        yield atomdb_version

    def fake_resolve(selector, *, allow_latest):
        assert allow_latest is False
        return selector, selector or "3.1.3"

    monkeypatch.setattr(initial_ionization, "activated_atomdb_version", fake_activation)
    monkeypatch.setattr(evolution_problem, "resolve_atomdb_version", fake_resolve)


def _prepare_cie_or_shock_problem(
    *,
    v_shock_km_s,
    beta="min",
    active_elements=None,
    initial_ionization="singly_ionized",
    initial_cie_kT_keV=None,
    atomic_data=None,
):
    composition = composition_from_arguments(elements=active_elements)
    physics = PhysicsOptions(atomic_data="atomdb:3.1.3" if atomic_data is None else atomic_data)
    database = evolution_problem._resolve_atomic_database(physics)
    ionization = InitialIonization.from_arguments(initial_ionization, initial_cie_kT_keV)
    ion_fractions = ionization.resolve(composition, database)
    initial = _make_plasma_state_from_shock_with_diagnostics(
        composition=composition,
        ion_fractions=ion_fractions,
        v_shock_km_s=v_shock_km_s,
        beta="min" if beta is None else beta,
    ).state
    return evolution_problem._prepare_problem(
        initial=initial,
        physics=physics,
        atomic_database=database,
        initial_state={
            "initial_ionization": initial_ionization,
            "initial_cie_kT_keV": initial_cie_kT_keV,
            "initial_cie_atomdb_version": (
                database.release if initial_ionization == "cie" else None
            ),
        },
    )


def test_cie_helper_calls_return_ionbal_after_external_version_activation(monkeypatch):
    calls: list[tuple[str, object]] = []
    pyatomdb_module = types.ModuleType("pyatomdb")
    apec_module = types.ModuleType("pyatomdb.apec")

    def fake_return_ionbal(Z, kT_keV, teunit):
        calls.append(("return_ionbal", (Z, kT_keV, teunit)))
        return np.asarray([0.25, 0.75], dtype=np.float64)

    apec_module.return_ionbal = fake_return_ionbal
    pyatomdb_module.apec = apec_module
    monkeypatch.setitem(sys.modules, "pyatomdb", pyatomdb_module)
    monkeypatch.setitem(sys.modules, "pyatomdb.apec", apec_module)

    ionbal = initial_ionization._return_pyatomdb_cie_ionbal(
        Z=1,
        kT_keV=0.2,
        atomdb_version="3.1.3",
    )

    assert np.allclose(ionbal, [0.25, 0.75])
    assert calls == [("return_ionbal", (1, 0.2, "keV"))]


def test_prepare_evolution_uses_cie_ion_balance_and_records_metadata(monkeypatch):
    seen: list[tuple[int, float, str]] = []

    def fake_cie_ionbal(*, Z, kT_keV, atomdb_version):
        seen.append((Z, kT_keV, atomdb_version))
        if Z == 1:
            return np.asarray([2.0, 6.0], dtype=np.float64)
        if Z == 2:
            return np.asarray([0.0, 1.0, 1.0], dtype=np.float64)
        raise AssertionError(f"unexpected Z={Z}")

    monkeypatch.setattr(initial_ionization, "_return_pyatomdb_cie_ionbal", fake_cie_ionbal)

    problem = _prepare_cie_or_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H", "He"),
        initial_ionization="cie",
        initial_cie_kT_keV=0.2,
        atomic_data="atomdb:3.1.3",
    )

    assert seen == [(1, 0.2, "3.1.3"), (2, 0.2, "3.1.3")]
    assert np.allclose(problem.initial.ion_fractions["H"], [0.25, 0.75])
    assert np.allclose(problem.initial.ion_fractions["He"], [0.0, 0.5, 0.5])

    summary = problem.summary()
    assert summary["initial_ion_fractions"]["H"] == pytest.approx([0.25, 0.75])
    initial_state = problem.metadata["initial_state"]
    assert initial_state["initial_ionization"] == "cie"
    assert initial_state["initial_cie_kT_keV"] == pytest.approx(0.2)
    assert initial_state["initial_cie_atomdb_version"] == "3.1.3"


def test_default_run_level_atomdb_version_is_resolved_once_for_all_modes(monkeypatch):
    def fake_cie_ionbal(*, Z, kT_keV, atomdb_version):
        del kT_keV
        assert atomdb_version == "3.1.3"
        return np.eye(Z + 1, dtype=np.float64)[-1]

    monkeypatch.setattr(initial_ionization, "_return_pyatomdb_cie_ionbal", fake_cie_ionbal)

    cie_problem = _prepare_cie_or_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="cie",
        initial_cie_kT_keV=0.2,
    )
    non_cie_problem = _prepare_cie_or_shock_problem(
        v_shock_km_s=1000.0,
        beta=0.1,
        active_elements=("H",),
        initial_ionization="singly_ionized",
    )

    assert cie_problem.metadata["initial_state"]["initial_cie_atomdb_version"] == "3.1.3"
    assert non_cie_problem.metadata["initial_state"]["initial_cie_atomdb_version"] is None
    assert cie_problem.atomic_database.release == "3.1.3"
    assert non_cie_problem.atomic_database.release == "3.1.3"


def test_atomdb_version_selector_belongs_to_physics_config():
    physics = PhysicsOptions(atomic_data="atomdb:3.1.3")
    assert physics.atomic_data == "atomdb:3.1.3"
    assert physics.atomic_data_selection == AtomicDataSelection(family="atomdb", release="3.1.3")


@pytest.mark.parametrize(
    ("returned", "match"),
    [
        ([1.0], "must have shape"),
        ([np.nan, 1.0], "non-finite"),
        ([1.0, -1.0], "non-negative"),
        ([0.0, 0.0], "non-positive total"),
    ],
)
def test_cie_ion_balance_validation(monkeypatch, returned, match):
    def fake_cie_ionbal(*, Z, kT_keV, atomdb_version):
        del Z, kT_keV, atomdb_version
        return np.asarray(returned, dtype=np.float64)

    monkeypatch.setattr(initial_ionization, "_return_pyatomdb_cie_ionbal", fake_cie_ionbal)

    with pytest.raises(ValueError, match=match):
        _prepare_cie_or_shock_problem(
            v_shock_km_s=1000.0,
            beta=0.1,
            active_elements=("H",),
            initial_ionization="cie",
            initial_cie_kT_keV=0.2,
        )


def test_cie_initial_state_with_zero_electron_density_is_rejected(monkeypatch):
    def fake_cie_ionbal(*, Z, kT_keV, atomdb_version):
        del Z, kT_keV, atomdb_version
        return np.asarray([1.0, 0.0], dtype=np.float64)

    monkeypatch.setattr(initial_ionization, "_return_pyatomdb_cie_ionbal", fake_cie_ionbal)

    with pytest.raises(ValueError, match="Electron density is zero"):
        _prepare_cie_or_shock_problem(
            v_shock_km_s=1000.0,
            beta=0.1,
            active_elements=("H",),
            initial_ionization="cie",
            initial_cie_kT_keV=0.2,
        )


def test_run_identity_uses_resolved_state_instead_of_cie_recipe(monkeypatch):
    def fake_cie_ionbal(*, Z, kT_keV, atomdb_version):
        del kT_keV, atomdb_version
        return np.eye(Z + 1, dtype=np.float64)[-1]

    monkeypatch.setattr(initial_ionization, "_return_pyatomdb_cie_ionbal", fake_cie_ionbal)

    base_kwargs = {
        "v_shock_km_s": 1000.0,
        "beta": 0.1,
        "active_elements": ("H",),
        "initial_ionization": "cie",
    }
    problem_a = _prepare_cie_or_shock_problem(
        **base_kwargs,
        initial_cie_kT_keV=0.2,
        atomic_data="atomdb:3.1.3",
    )
    problem_b = _prepare_cie_or_shock_problem(
        **base_kwargs,
        initial_cie_kT_keV=0.3,
        atomic_data="atomdb:3.1.3",
    )
    problem_c = _prepare_cie_or_shock_problem(
        **base_kwargs,
        initial_cie_kT_keV=0.2,
        atomic_data="atomdb:3.2.0",
    )

    identity_kwargs = {
        "t_span_s": (0.0, 1.0),
        "t_eval_s": None,
        "solver": SolverOptions(),
        "atomic_data_identity": {"charge_state_rate_table": "same"},
    }
    identity_a = evolution_run_identity(problem=problem_a, **identity_kwargs)

    assert evolution_run_identity(problem=problem_b, **identity_kwargs) == identity_a
    assert evolution_run_identity(problem=problem_c, **identity_kwargs) != identity_a


def test_fraction_initial_ionization_records_the_given_fractions():
    ionization = InitialIonization.from_arguments({"H": [0.25, 0.75]}, None)
    assert ionization.record() == {"initial_ionization": {"H": [0.25, 0.75]}}
    assert InitialIonization.from_arguments("singly_ionized", None).record() == {
        "initial_ionization": "singly_ionized"
    }
