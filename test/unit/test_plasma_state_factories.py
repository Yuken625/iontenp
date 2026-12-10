from __future__ import annotations

import numpy as np
import pytest

import iontenp
from iontenp.core import (
    ERG_PER_KEV,
    PlasmaComposition,
    get_element,
    make_plasma_state_from_temperatures,
)
from iontenp.evolution.initial import _make_plasma_state_from_shock_with_diagnostics


def _basis_and_fractions():
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("Fe")),
        ion_densities_cm3=np.asarray([0.9, 0.1], dtype=np.float64),
    )
    fractions = {
        "H": np.asarray([0.0, 1.0], dtype=np.float64),
        "Fe": np.eye(27, dtype=np.float64)[1],
    }
    return composition, fractions


def test_top_level_exports_only_the_argument_based_entry_points():
    assert callable(iontenp.prepare_evolution_from_shock)
    assert callable(iontenp.prepare_evolution_from_temperatures)
    for internal in (
        "make_plasma_state_from_temperatures",
        "make_plasma_state_from_shock",
        "prepare_evolution_from_state",
        "PlasmaInput",
    ):
        with pytest.raises(AttributeError):
            getattr(iontenp, internal)
    with pytest.raises(AttributeError):
        getattr(iontenp, "prepare_evolution")
    with pytest.raises(AttributeError):
        getattr(iontenp, "ShockInput")


def test_temperature_factory_converts_species_temperatures_to_canonical_energy():
    composition, fractions = _basis_and_fractions()
    temperatures = {"Fe": 1500.0, "e": 15.0, "H": 43.0}

    state = make_plasma_state_from_temperatures(
        composition=composition,
        ion_fractions=fractions,
        kt_keV=temperatures,
    )

    np.testing.assert_allclose(state.kt_erg / ERG_PER_KEV, [15.0, 43.0, 1500.0])
    expected = 1.5 * state.densities_cm3 * np.asarray([15.0, 43.0, 1500.0]) * ERG_PER_KEV
    np.testing.assert_allclose(state.eps_erg_cm3, expected)
    assert state.electron_density_cm3 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kt_keV",
    [
        {"e": 1.0, "H": 2.0},
        {"e": 1.0, "H": 2.0, "Fe": 3.0, "O": 4.0},
    ],
)
def test_temperature_factory_requires_exact_species_keys(kt_keV):
    composition, fractions = _basis_and_fractions()
    with pytest.raises(ValueError, match="keys must match"):
        make_plasma_state_from_temperatures(
            composition=composition,
            ion_fractions=fractions,
            kt_keV=kt_keV,
        )


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf])
def test_temperature_factory_rejects_nonpositive_or_nonfinite_temperature(invalid):
    composition, fractions = _basis_and_fractions()
    with pytest.raises(ValueError, match="positive finite"):
        make_plasma_state_from_temperatures(
            composition=composition,
            ion_fractions=fractions,
            kt_keV={"e": 1.0, "H": 2.0, "Fe": invalid},
        )


def test_temperature_factory_does_not_normalize_ion_fractions():
    composition, fractions = _basis_and_fractions()
    fractions["H"] = np.asarray([0.2, 0.7], dtype=np.float64)
    with pytest.raises(ValueError, match="must sum to 1.0"):
        make_plasma_state_from_temperatures(
            composition=composition,
            ion_fractions=fractions,
            kt_keV={"e": 1.0, "H": 2.0, "Fe": 3.0},
        )


@pytest.mark.parametrize("beta", ["min", 0.5, 1.0])
def test_shock_entry_uses_the_shock_initializer(beta):
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"), n_ion_cm3=2.0, v_shock_km_s=1000.0, beta=beta
    )
    expected = _make_plasma_state_from_shock_with_diagnostics(
        composition=problem.composition,
        ion_fractions=problem.initial.ion_fractions,
        v_shock_km_s=1000.0,
        beta=beta,
    ).state
    np.testing.assert_array_equal(problem.initial.eps_erg_cm3, expected.eps_erg_cm3)
    assert float(np.sum(problem.composition.ion_densities_cm3)) == pytest.approx(2.0)


@pytest.mark.parametrize("v_shock_km_s", [0.0, -1.0, np.nan, np.inf])
def test_shock_factory_rejects_invalid_shock_speed(v_shock_km_s):
    composition, fractions = _basis_and_fractions()
    with pytest.raises(ValueError, match="positive and finite"):
        _make_plasma_state_from_shock_with_diagnostics(
            composition=composition,
            ion_fractions=fractions,
            v_shock_km_s=v_shock_km_s,
        )


@pytest.mark.parametrize("beta", [0.0, -1.0, np.nan, np.inf, 1.01])
def test_shock_factory_rejects_invalid_beta(beta):
    composition, fractions = _basis_and_fractions()
    with pytest.raises(ValueError, match="beta"):
        _make_plasma_state_from_shock_with_diagnostics(
            composition=composition,
            ion_fractions=fractions,
            v_shock_km_s=1000.0,
            beta=beta,
        )
