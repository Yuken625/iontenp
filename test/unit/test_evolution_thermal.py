from __future__ import annotations

import numpy as np
import pytest

from iontenp.core.constants import E_CHARGE_ESU, HBAR_ERG_S, get_element
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.collisions import (
    coulomb_logarithm_ohshiro2024,
    debye_length_cm,
)
from iontenp.evolution.state import runtime_plasma_state_from_ion_fractions
from iontenp.evolution.thermal import (
    _coulomb_exchange_kernel,
    _internal_energy_rhs_with_kernel,
    internal_energy_rhs,
    prepare_thermal_exchange,
)


def _build_runtime_plasma():
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("He"), get_element("O")),
        ion_densities_cm3=np.asarray([1.0, 0.3, 0.1], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([8.0, 2.0, 1.5, 1.0], dtype=np.float64),
        ion_fractions={
            "H": np.asarray([0.2, 0.8], dtype=np.float64),
            "He": np.asarray([0.1, 0.6, 0.3], dtype=np.float64),
            "O": np.asarray(
                [0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.2, 0.1, 0.1],
                dtype=np.float64,
            ),
        },
    )
    return composition, plasma


def _manual_debye_length_cm(plasma) -> float:
    densities = np.asarray(plasma.densities_cm3, dtype=np.float64)
    temperatures = np.asarray(plasma.kt_erg, dtype=np.float64)
    second_moments = np.asarray(plasma.charge_second_moments, dtype=np.float64)
    inverse_length_sq = (
        4.0 * np.pi * E_CHARGE_ESU**2 * np.sum(densities * second_moments / temperatures)
    )
    return float(1.0 / np.sqrt(inverse_length_sq))


def _manual_stage_resolved_kernel(plasma) -> np.ndarray:
    temperatures = np.asarray(plasma.kt_erg, dtype=np.float64)
    masses = np.asarray(plasma.composition.masses_g, dtype=np.float64)
    debye_cm = _manual_debye_length_cm(plasma)
    fractions = (
        np.ones(1, dtype=np.float64),
        *(np.asarray(plasma.ion_fractions[symbol]) for symbol in plasma.element_symbols),
    )
    charges = (
        np.ones(1, dtype=np.float64),
        *(
            np.arange(element.atomic_number + 1, dtype=np.float64)
            for element in plasma.composition.elements
        ),
    )

    kernel = np.zeros((len(fractions), len(fractions)), dtype=np.float64)
    for i in range(len(fractions)):
        for j in range(len(fractions)):
            value = 0.0
            for q_index, q in enumerate(charges[i]):
                if q == 0.0:
                    continue
                for r_index, r in enumerate(charges[j]):
                    if r == 0.0:
                        continue
                    m_i, m_j = masses[i], masses[j]
                    mu = m_i * m_j / (m_i + m_j)
                    u2 = temperatures[i] / m_i + temperatures[j] / m_j
                    # Reduced-mass classical distance or the quantum limit.
                    b_min_cm = max(
                        abs(float(q * r)) * E_CHARGE_ESU**2 / (3.0 * mu * u2),
                        HBAR_ERG_S / (2.0 * mu * np.sqrt(3.0 * u2)),
                    )
                    ln_lambda = max(
                        np.log(max(debye_cm / max(b_min_cm, 1e-30), 1.0000001)),
                        2.0,
                    )
                    value += (
                        float(fractions[i][q_index])
                        * float(fractions[j][r_index])
                        * float(q**2 * r**2)
                        * float(ln_lambda)
                    )
            kernel[i, j] = value
    return kernel


@pytest.mark.parametrize(
    ("element", "fractions", "expected_mean", "expected_second"),
    [
        ("H", np.asarray([1.0, 0.0]), 0.0, 0.0),
        ("H", np.asarray([0.0, 1.0]), 1.0, 1.0),
        ("He", np.asarray([0.0, 0.5, 0.5]), 1.5, 2.5),
    ],
)
def test_runtime_charge_moments_cover_neutral_single_and_mixed_states(
    element,
    fractions,
    expected_mean,
    expected_second,
):
    composition = PlasmaComposition(
        elements=(get_element(element),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([2.0, 1.0], dtype=np.float64),
        ion_fractions={element: fractions},
    )

    assert plasma.ion_charge_states[0] == pytest.approx(expected_mean)
    assert plasma.ion_charge_second_moments[0] == pytest.approx(expected_second)
    assert plasma.charge_states.tolist() == pytest.approx([1.0, expected_mean])
    assert plasma.charge_second_moments.tolist() == pytest.approx([1.0, expected_second])


def test_debye_length_uses_all_species_second_charge_moments():
    _basis, plasma = _build_runtime_plasma()

    actual = debye_length_cm(plasma, np.asarray(plasma.kt_erg, dtype=np.float64))

    assert actual == pytest.approx(_manual_debye_length_cm(plasma), rel=1e-15)


def test_ohshiro2024_kernel_preserves_mean_charge_squared_approximation():
    composition, plasma = _build_runtime_plasma()
    prepared = prepare_thermal_exchange(composition)
    temperatures = np.asarray(plasma.kt_erg, dtype=np.float64)

    actual = _coulomb_exchange_kernel(
        plasma=plasma,
        kt_erg=temperatures,
        coulomb_exchange_model="ohshiro2024",
        prescribed_ln_lambda=None,
        prepared=prepared,
    )

    ion_density = plasma.densities_cm3[plasma.ion_indices]
    ion_mean_charge = plasma.charge_states[plasma.ion_indices]
    composition_mean_charge = float(np.sum(ion_density * ion_mean_charge) / np.sum(ion_density))
    ln_lambda = coulomb_logarithm_ohshiro2024(
        temperatures[plasma.electron_index],
        plasma.densities_cm3[plasma.electron_index],
        composition_mean_charge,
    )
    charge_sq = np.asarray(plasma.charge_states) ** 2
    expected = np.multiply.outer(charge_sq, charge_sq) * ln_lambda
    assert np.allclose(actual, expected, rtol=1e-15, atol=0.0)


def test_prescribed_hydrogen_half_ionized_is_twice_historical_kernel():
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([2.0, 1.0], dtype=np.float64),
        ion_fractions={"H": np.asarray([0.5, 0.5], dtype=np.float64)},
    )
    prepared = prepare_thermal_exchange(composition)
    temperatures = np.asarray(plasma.kt_erg, dtype=np.float64)
    prescribed = _coulomb_exchange_kernel(
        plasma=plasma,
        kt_erg=temperatures,
        coulomb_exchange_model="prescribed_ln_lambda",
        prescribed_ln_lambda=20.0,
        prepared=prepared,
    )
    historical_charge_sq = np.asarray(plasma.charge_states) ** 2
    historical = np.multiply.outer(historical_charge_sq, historical_charge_sq) * 20.0

    assert prescribed[0, 1] == pytest.approx(2.0 * historical[0, 1])
    prescribed_rhs = _internal_energy_rhs_with_kernel(
        plasma=plasma,
        kt_erg=temperatures,
        coulomb_kernel=prescribed,
        prepared=prepared,
    )
    historical_rhs = _internal_energy_rhs_with_kernel(
        plasma=plasma,
        kt_erg=temperatures,
        coulomb_kernel=historical,
        prepared=prepared,
    )
    assert np.allclose(prescribed_rhs, 2.0 * historical_rhs, rtol=1e-15, atol=0.0)


def test_stage_resolved_kernel_matches_independent_double_loop_and_is_symmetric():
    composition, plasma = _build_runtime_plasma()
    prepared = prepare_thermal_exchange(composition)

    actual = _coulomb_exchange_kernel(
        plasma=plasma,
        kt_erg=np.asarray(plasma.kt_erg, dtype=np.float64),
        coulomb_exchange_model="stage_resolved",
        prescribed_ln_lambda=None,
        prepared=prepared,
    )
    expected = _manual_stage_resolved_kernel(plasma)

    assert np.allclose(actual, expected, rtol=1e-14, atol=0.0)
    assert np.array_equal(actual, actual.T)


def test_stage_resolved_kernel_floor_fallback_matches_independent_double_loop():
    composition, reference_plasma = _build_runtime_plasma()
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.full(len(composition.species_symbols), 1.0e-30, dtype=np.float64),
        ion_fractions=reference_plasma.ion_fractions,
    )
    prepared = prepare_thermal_exchange(composition)

    actual = _coulomb_exchange_kernel(
        plasma=plasma,
        kt_erg=np.asarray(plasma.kt_erg, dtype=np.float64),
        coulomb_exchange_model="stage_resolved",
        prescribed_ln_lambda=None,
        prepared=prepared,
    )
    expected = _manual_stage_resolved_kernel(plasma)

    assert np.allclose(actual, expected, rtol=1e-14, atol=0.0)
    assert actual[1, 2] == pytest.approx(
        2.0 * plasma.charge_second_moments[1] * plasma.charge_second_moments[2],
        rel=1e-14,
    )


def test_stage_resolved_kernel_does_not_project_negative_charged_stage_fraction():
    composition = PlasmaComposition(
        elements=(get_element("He"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([2.0, 1.0], dtype=np.float64),
        ion_fractions={"He": np.asarray([0.1, -0.05, 0.95], dtype=np.float64)},
    )
    prepared = prepare_thermal_exchange(composition)

    actual = _coulomb_exchange_kernel(
        plasma=plasma,
        kt_erg=np.asarray(plasma.kt_erg, dtype=np.float64),
        coulomb_exchange_model="stage_resolved",
        prescribed_ln_lambda=None,
        prepared=prepared,
    )

    assert plasma.ion_fractions["He"][1] == -0.05
    assert np.allclose(
        actual,
        _manual_stage_resolved_kernel(plasma),
        rtol=1e-14,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("model", "prescribed_ln_lambda"),
    [
        ("ohshiro2024", None),
        ("prescribed_ln_lambda", 20.0),
        ("stage_resolved", None),
    ],
)
def test_internal_energy_exchange_is_pairwise_conservative(
    model,
    prescribed_ln_lambda,
):
    composition, plasma = _build_runtime_plasma()
    rhs = internal_energy_rhs(
        0.0,
        plasma,
        coulomb_exchange_model=model,
        prescribed_ln_lambda=prescribed_ln_lambda,
        prepared=prepare_thermal_exchange(composition),
    )

    exchange_scale = float(np.sum(np.abs(rhs)))
    assert exchange_scale > 0.0
    assert abs(float(np.sum(rhs))) / exchange_scale <= 1e-12


def test_prescribed_model_requires_scalar_logarithm():
    composition, plasma = _build_runtime_plasma()
    with pytest.raises(ValueError, match="requires prescribed_ln_lambda"):
        internal_energy_rhs(
            0.0,
            plasma,
            coulomb_exchange_model="prescribed_ln_lambda",
            prescribed_ln_lambda=None,
            prepared=prepare_thermal_exchange(composition),
        )
