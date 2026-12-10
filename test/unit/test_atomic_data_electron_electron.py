from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

import iontenp.atomic_data.pyatomdb.electron_electron as adapter_module
from iontenp.atomic_data import ElectronElectronBremsstrahlungRequest
from iontenp.atomic_data.pyatomdb import (
    PyAtomDBElectronElectronBremsstrahlungProvider,
    PyAtomDBSessionManager,
)


def test_electron_electron_request_validates_temperature_and_grid():
    with pytest.raises(ValueError, match="positive and finite"):
        ElectronElectronBremsstrahlungRequest(
            electron_temperature_keV=0.0,
            energy_edges_keV=np.asarray([0.1, 0.2]),
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        ElectronElectronBremsstrahlungRequest(
            electron_temperature_keV=1.0,
            energy_edges_keV=np.asarray([0.2, 0.1]),
        )


def test_pyatomdb_electron_electron_provider_uses_unit_density(monkeypatch):
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3")
    manager.switched_version = "3.1.3"
    seen: dict[str, object] = {}

    @contextmanager
    def activation_context():
        yield

    def fake_calc(edges, temperature, density, *, teunit):
        seen.update(
            edges=np.asarray(edges),
            temperature=temperature,
            density=density,
            teunit=teunit,
        )
        return np.asarray([1.0, 2.0], dtype=np.float64)

    monkeypatch.setattr(manager, "activation_context", activation_context)
    monkeypatch.setattr(adapter_module, "calc_ee_brems_spec", fake_calc)
    provider = PyAtomDBElectronElectronBremsstrahlungProvider(manager)

    kernel = provider.evaluate_electron_electron_bremsstrahlung(
        ElectronElectronBremsstrahlungRequest(
            electron_temperature_keV=2.0,
            energy_edges_keV=np.asarray([0.1, 0.2, 0.4]),
        )
    )

    np.testing.assert_allclose(seen["edges"], [0.1, 0.2, 0.4])
    assert seen["temperature"] == pytest.approx(2.0)
    assert seen["density"] == pytest.approx(1.0)
    assert seen["teunit"] == "keV"
    np.testing.assert_allclose(kernel.photon_emissivity_coefficient, [1.0, 2.0])
    assert kernel.metadata["density_scaling"] == "none"


def test_pyatomdb_low_temperature_domain_returns_zero_kernel():
    from pyatomdb.spectrum import calc_ee_brems_spec

    values = calc_ee_brems_spec(
        np.asarray([0.1, 0.2, 0.4], dtype=np.float64),
        1.0e-3,
        1.0,
        teunit="keV",
    )

    np.testing.assert_array_equal(values, np.zeros(2, dtype=np.float64))
