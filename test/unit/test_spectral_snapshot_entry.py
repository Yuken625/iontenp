from __future__ import annotations

import numpy as np
import pytest

import iontenp
from iontenp.atomic_data import SpectralAtomicData
from iontenp.core import PlasmaComposition, get_element
from iontenp.spectral import ElementSpectrum, SnapshotSpectrum
from iontenp.spectral.api import _synthesize_spectra, thermal_broadening_settings
from iontenp.spectral.atomdb import AtomDBLineTransition, synthesize_line_emissivity
from iontenp.spectral.atomdb.api import _synthesize_line_emissivities


def test_thermal_broadening_argument_translation():
    assert thermal_broadening_settings(False) == (False, None)
    assert thermal_broadening_settings(True) == (True, None)
    assert thermal_broadening_settings({"Fe": 10}) == (True, {"Fe": 10.0})
    with pytest.raises(TypeError):
        thermal_broadening_settings("yes")


def _spectrum(*, ne=2.0, eebrems=None) -> SnapshotSpectrum:
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("O")),
        ion_densities_cm3=np.asarray([1.0, 0.1], dtype=np.float64),
    )
    edges = np.asarray([0.5, 1.0, 2.0])
    by_element = {
        symbol: ElementSpectrum(
            element=get_element(symbol),
            energy_edges_keV=edges,
            continuum=np.asarray([1.0, 2.0]),
            line=np.asarray([3.0, 4.0]),
            pseudocontinuum=np.asarray([5.0, 6.0]),
        )
        for symbol in ("H", "O")
    }
    return SnapshotSpectrum(
        composition=composition,
        energy_edges_keV=edges,
        by_element=by_element,
        electron_electron_bremsstrahlung=eebrems,
        ne_cm3=ne,
    )


def test_kernel_divides_volume_emissivity_by_density_product():
    spectrum = _spectrum()
    np.testing.assert_allclose(spectrum.kernel("O"), np.asarray([9.0, 12.0]) / (2.0 * 0.1))
    np.testing.assert_allclose(spectrum.kernel("H", "line"), np.asarray([3.0, 4.0]) / 2.0)
    with pytest.raises(ValueError, match="component"):
        spectrum.kernel("H", "lines")
    with pytest.raises(KeyError):
        spectrum.kernel("Fe")
    with pytest.raises(ValueError, match="ne_cm3"):
        _spectrum(ne=None).kernel("H")


def test_electron_electron_kernel_divides_by_electron_density_squared():
    spectrum = _spectrum(eebrems=np.asarray([8.0, 12.0]))
    np.testing.assert_allclose(spectrum.electron_electron_kernel(), np.asarray([8.0, 12.0]) / 4.0)
    with pytest.raises(ValueError, match="no electron-electron"):
        _spectrum().electron_electron_kernel()
    with pytest.raises(ValueError, match="ne_cm3"):
        _spectrum(ne=None, eebrems=np.asarray([8.0, 12.0])).electron_electron_kernel()


@pytest.fixture(scope="module")
def evolved():
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"), n_ion_cm3=1.0, v_shock_km_s=1000.0
    )
    return iontenp.evolve(problem, t_span_s=(0.0, 2.0e11), tau_eval_cm3_s=[1.0e11])


def test_snapshot_spectrum_is_physical_volume_emissivity(evolved):
    edges = np.geomspace(0.3, 3.0, 61)
    spectrum = iontenp.synthesize_snapshot_spectrum(
        evolved, tau_cm3_s=1.0e11, energy_edges_keV=edges
    )
    with SpectralAtomicData.from_result_metadata(evolved.meta) as atomic_data:
        reference = next(
            _synthesize_spectra([evolved.snapshot_at_tau(1.0e11)], edges, atomic_data=atomic_data)
        )
    np.testing.assert_array_equal(spectrum.total, reference.total)
    assert spectrum.metadata["spectrum_units"] == "photons cm^-3 s^-1 bin^-1"
    assert spectrum.ne_cm3 == pytest.approx(float(evolved.snapshot_at_tau(1.0e11).ne_cm3))
    n_oxygen = float(
        spectrum.composition.ion_densities_cm3[spectrum.composition.element_symbols.index("O")]
    )
    np.testing.assert_allclose(
        spectrum.kernel("O") * spectrum.ne_cm3 * n_oxygen, spectrum.by_element["O"].total
    )


def test_snapshot_spectra_equal_the_single_age_entry(evolved):
    edges = np.geomspace(0.3, 3.0, 61)
    taus = [1.0e11, 5.0e10]
    spectra = iontenp.synthesize_snapshot_spectra(evolved, taus, edges)

    assert list(spectra) == taus
    for tau, spectrum in spectra.items():
        single = iontenp.synthesize_snapshot_spectrum(evolved, tau, edges)
        assert spectrum.metadata["tau_cm3_s"] == tau
        assert spectrum.metadata == single.metadata
        np.testing.assert_array_equal(spectrum.total, single.total)
        for symbol in spectrum.element_symbols:
            np.testing.assert_array_equal(
                spectrum.by_element[symbol].line, single.by_element[symbol].line
            )


def test_line_emissivity_entry_matches_internal_path(evolved):
    transition = AtomDBLineTransition(Z=8, z1=8, upper_level=4, lower_level=1)
    value = synthesize_line_emissivity(evolved, tau_cm3_s=1.0e11, transition=transition)
    reference = next(
        _synthesize_line_emissivities(
            [evolved.snapshot_at_tau(1.0e11)],
            transition,
            atomic_data=SpectralAtomicData.from_result_metadata(evolved.meta),
        )
    )
    assert value.emissivity_photons_cm3_s == reference.emissivity_photons_cm3_s
    assert value.kernel_photons_cm3_s == reference.kernel_photons_cm3_s


def test_thermal_broadening_record_matches_the_public_argument():
    from iontenp.spectral.broadening import thermal_broadening_record

    for argument in (False, True, {"Fe": 10.0}):
        assert thermal_broadening_record(*thermal_broadening_settings(argument)) == argument
