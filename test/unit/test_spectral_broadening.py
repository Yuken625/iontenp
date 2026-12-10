from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr

from iontenp.core import get_element
from iontenp.spectral.broadening import (
    broaden_spectrum_per_bin_log_energy,
    integrate_gaussian_lines_to_bins,
    thermal_sigma_ln_energy,
)


def test_thermal_sigma_scales_as_sqrt_temperature_over_ion_mass():
    sigma_o_cold = thermal_sigma_ln_energy(element="O", ion_kt_keV=0.5)
    sigma_o_hot = thermal_sigma_ln_energy(element="O", ion_kt_keV=2.0)
    sigma_fe_hot = thermal_sigma_ln_energy(element="Fe", ion_kt_keV=2.0)

    assert sigma_o_hot / sigma_o_cold == pytest.approx(np.sqrt(2.0 / 0.5))

    mass_o = get_element("O").atomic_mass_amu
    mass_fe = get_element("Fe").atomic_mass_amu
    assert sigma_o_hot / sigma_fe_hot == pytest.approx(np.sqrt(mass_fe / mass_o))


def test_log_energy_broadening_preserves_line_centroid_and_integrated_photons():
    energy_edges_keV = np.geomspace(0.5, 2.0, 4001)
    energy_centers_keV = 0.5 * (energy_edges_keV[:-1] + energy_edges_keV[1:])
    line_bin = int(np.argmin(np.abs(energy_centers_keV - 1.0)))
    spectrum_per_bin = np.zeros_like(energy_centers_keV)
    spectrum_per_bin[line_bin] = 7.5

    broadened = broaden_spectrum_per_bin_log_energy(
        spectrum_per_bin=spectrum_per_bin,
        energy_edges_keV=energy_edges_keV,
        sigma_ln_energy=0.01,
    )

    assert np.sum(broadened) == pytest.approx(np.sum(spectrum_per_bin), rel=1.0e-12)
    input_centroid_keV = energy_centers_keV[line_bin]
    output_centroid_keV = float(np.sum(broadened * energy_centers_keV) / np.sum(broadened))
    assert output_centroid_keV == pytest.approx(input_centroid_keV, rel=1.0e-4)


def test_zero_width_broadening_is_an_exact_copy():
    spectrum_per_bin = np.asarray([1.0, 3.0, 2.0], dtype=np.float64)
    energy_edges_keV = np.asarray([0.5, 0.75, 1.0, 2.0], dtype=np.float64)

    broadened = broaden_spectrum_per_bin_log_energy(
        spectrum_per_bin=spectrum_per_bin,
        energy_edges_keV=energy_edges_keV,
        sigma_ln_energy=0.0,
    )

    np.testing.assert_array_equal(broadened, spectrum_per_bin)
    assert not np.shares_memory(broadened, spectrum_per_bin)


@pytest.mark.parametrize(
    ("energy_edges_keV", "message"),
    [
        (np.asarray([0.5, 0.8, 0.7, 1.0]), "strictly increasing"),
        (np.asarray([0.5, 0.8, np.nan, 1.0]), "non-finite"),
        (np.asarray([0.5, 0.8, np.inf, 1.0]), "non-finite"),
    ],
)
def test_positive_width_broadening_rejects_invalid_energy_grid(energy_edges_keV, message):
    spectrum_per_bin = np.ones(energy_edges_keV.size - 1, dtype=np.float64)

    with pytest.raises(ValueError, match=message):
        broaden_spectrum_per_bin_log_energy(
            spectrum_per_bin=spectrum_per_bin,
            energy_edges_keV=energy_edges_keV,
            sigma_ln_energy=0.01,
        )


def _single_bin_line(energy_edges_keV, line_energy_keV, photons):
    centers = 0.5 * (energy_edges_keV[:-1] + energy_edges_keV[1:])
    line_bin = int(np.argmin(np.abs(centers - line_energy_keV)))
    spectrum = np.zeros_like(centers)
    spectrum[line_bin] = photons
    return spectrum, centers[line_bin]


def test_broadening_matches_exact_gaussian_bin_integral_at_bin_scale_width():
    energy_edges_keV = np.geomspace(6.0, 7.5, 301)
    spectrum, center_keV = _single_bin_line(energy_edges_keV, 6.7, 3.0)
    bin_width_keV = float(np.interp(center_keV, energy_edges_keV[:-1], np.diff(energy_edges_keV)))
    sigma_ln = bin_width_keV / center_keV

    broadened = broaden_spectrum_per_bin_log_energy(
        spectrum_per_bin=spectrum,
        energy_edges_keV=energy_edges_keV,
        sigma_ln_energy=sigma_ln,
    )

    expected = 3.0 * np.diff(ndtr((energy_edges_keV - center_keV) / (sigma_ln * center_keV)))
    np.testing.assert_allclose(broadened, expected, rtol=1.0e-12, atol=1.0e-15)
    # No interpolation width: the second moment is the physical variance only.
    centers = 0.5 * (energy_edges_keV[:-1] + energy_edges_keV[1:])
    mean = np.sum(broadened * centers) / np.sum(broadened)
    variance = np.sum(broadened * (centers - mean) ** 2) / np.sum(broadened)
    assert variance == pytest.approx((sigma_ln * center_keV) ** 2 + bin_width_keV**2 / 12, rel=2e-2)


def test_broadening_lets_photons_escape_band_edges_without_renormalization():
    energy_edges_keV = np.linspace(1.0, 2.0, 201)
    spectrum, center_keV = _single_bin_line(energy_edges_keV, 1.9975, 5.0)
    sigma_ln = 0.01

    broadened = broaden_spectrum_per_bin_log_energy(
        spectrum_per_bin=spectrum,
        energy_edges_keV=energy_edges_keV,
        sigma_ln_energy=sigma_ln,
    )

    retained = ndtr((2.0 - center_keV) / (sigma_ln * center_keV)) - ndtr(
        (1.0 - center_keV) / (sigma_ln * center_keV)
    )
    assert retained < 0.6
    assert np.sum(broadened) == pytest.approx(5.0 * retained, rel=1.0e-12)
    assert np.all(broadened[:100] == 0.0)


def test_sub_bin_width_reproduces_input_spectrum():
    energy_edges_keV = np.geomspace(0.5, 2.0, 41)
    spectrum = np.linspace(1.0, 2.0, 40)

    broadened = broaden_spectrum_per_bin_log_energy(
        spectrum_per_bin=spectrum,
        energy_edges_keV=energy_edges_keV,
        sigma_ln_energy=1.0e-5,
    )

    np.testing.assert_allclose(broadened, spectrum, rtol=1.0e-12)


def test_non_positive_energy_bins_pass_through_unbroadened():
    energy_edges_keV = np.asarray([-1.0, 0.0, 1.0, 1.01, 1.02, 3.0])
    spectrum = np.asarray([4.0, 0.0, 1.0, 0.0, 0.0])

    broadened = broaden_spectrum_per_bin_log_energy(
        spectrum_per_bin=spectrum,
        energy_edges_keV=energy_edges_keV,
        sigma_ln_energy=0.01,
    )

    assert broadened[0] == 4.0
    # The positive-center bins [0, 1] .. [1.02, 3] keV contain the whole profile.
    assert np.sum(broadened[1:]) == pytest.approx(1.0, rel=1e-12)
    assert broadened[1] > 0.0
    assert broadened[3] > 0.0


def test_gaussian_line_integral_is_linear_and_keeps_signed_values():
    edges = np.linspace(0.9, 1.1, 81)
    energies = np.asarray([0.95, 1.0, 1.05])
    photons = np.asarray([2.0, -1.0e-20, 0.5])
    sigma = np.asarray([0.0, 0.002, 0.004])

    total = integrate_gaussian_lines_to_bins(
        line_energies_keV=energies,
        line_photons=photons,
        sigma_keV=sigma,
        energy_edges_keV=edges,
    )
    parts = sum(
        integrate_gaussian_lines_to_bins(
            line_energies_keV=energies[i : i + 1],
            line_photons=photons[i : i + 1],
            sigma_keV=sigma[i : i + 1],
            energy_edges_keV=edges,
        )
        for i in range(3)
    )

    np.testing.assert_allclose(total, parts, rtol=1e-14, atol=1e-30)
    assert np.min(total) < 0.0
    assert total[np.searchsorted(edges, 0.95, side="right") - 1] == pytest.approx(2.0)
