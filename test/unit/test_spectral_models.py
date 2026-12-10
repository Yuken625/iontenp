from __future__ import annotations

import numpy as np
import pytest

from iontenp.core import PlasmaComposition, get_element
from iontenp.spectral import ElementSpectrum, SnapshotSpectrum


def _basis() -> PlasmaComposition:
    return PlasmaComposition(
        elements=(get_element("H"), get_element("O")),
        ion_densities_cm3=np.asarray([1.0, 0.1], dtype=np.float64),
    )


def test_element_spectrum_energy_centers_and_total():
    spec = ElementSpectrum(
        element=get_element("O"),
        energy_edges_keV=np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
        continuum=np.asarray([1.0, 2.0], dtype=np.float64),
        line=np.asarray([3.0, 4.0], dtype=np.float64),
        pseudocontinuum=np.asarray([5.0, 6.0], dtype=np.float64),
    )

    spec.validate()
    assert np.allclose(spec.energy_centers_keV, [0.75, 1.5])
    assert np.allclose(spec.total, [9.0, 12.0])


def test_snapshot_spectrum_total_components():
    composition = _basis()
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)
    spectrum = SnapshotSpectrum(
        composition=composition,
        energy_edges_keV=edges,
        by_element={
            "H": ElementSpectrum(
                element=get_element("H"),
                energy_edges_keV=edges,
                continuum=np.asarray([1.0, 2.0], dtype=np.float64),
                line=np.asarray([0.5, 0.5], dtype=np.float64),
                pseudocontinuum=np.asarray([0.1, 0.2], dtype=np.float64),
            ),
            "O": ElementSpectrum(
                element=get_element("O"),
                energy_edges_keV=edges,
                continuum=np.asarray([3.0, 4.0], dtype=np.float64),
                line=np.asarray([1.5, 1.0], dtype=np.float64),
                pseudocontinuum=np.asarray([0.3, 0.4], dtype=np.float64),
            ),
        },
    )

    spectrum.validate()
    assert spectrum.element_symbols == ("H", "O")
    assert spectrum.element_names == ("hydrogen", "oxygen")
    assert spectrum.atomic_numbers == (1, 8)
    assert np.allclose(spectrum.energy_centers_keV, [0.75, 1.5])
    assert np.allclose(spectrum.total_continuum, [4.0, 6.0])
    assert np.allclose(spectrum.total_line, [2.0, 1.5])
    assert np.allclose(spectrum.total_pseudocontinuum, [0.4, 0.6])
    assert np.allclose(spectrum.total, [6.4, 8.1])


def test_snapshot_spectrum_adds_global_electron_electron_component_once():
    composition = _basis()
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)
    by_element = {
        symbol: ElementSpectrum(
            element=get_element(symbol),
            energy_edges_keV=edges,
            continuum=np.asarray([1.0, 2.0], dtype=np.float64),
            line=np.zeros(2, dtype=np.float64),
            pseudocontinuum=np.zeros(2, dtype=np.float64),
        )
        for symbol in composition.element_symbols
    }
    spectrum = SnapshotSpectrum(
        composition=composition,
        energy_edges_keV=edges,
        by_element=by_element,
        electron_electron_bremsstrahlung=np.asarray([0.5, 1.5]),
    )

    spectrum.validate()
    np.testing.assert_allclose(spectrum.total_continuum, [2.5, 5.5])
    np.testing.assert_allclose(spectrum.total, [2.5, 5.5])


def test_snapshot_spectrum_rejects_out_of_order_mapping():
    composition = _basis()
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)
    spectrum = SnapshotSpectrum(
        composition=composition,
        energy_edges_keV=edges,
        by_element={
            "O": ElementSpectrum(
                element=get_element("O"),
                energy_edges_keV=edges,
                continuum=np.asarray([1.0, 1.0], dtype=np.float64),
                line=np.asarray([1.0, 1.0], dtype=np.float64),
                pseudocontinuum=np.asarray([1.0, 1.0], dtype=np.float64),
            ),
            "H": ElementSpectrum(
                element=get_element("H"),
                energy_edges_keV=edges,
                continuum=np.asarray([1.0, 1.0], dtype=np.float64),
                line=np.asarray([1.0, 1.0], dtype=np.float64),
                pseudocontinuum=np.asarray([1.0, 1.0], dtype=np.float64),
            ),
        },
    )

    with pytest.raises(ValueError, match="composition.element_symbols order exactly"):
        spectrum.validate()
