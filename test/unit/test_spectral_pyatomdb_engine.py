from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from iontenp.atomic_data.electron_electron import (
    ElectronElectronBremsstrahlungKernel,
)
from iontenp.core import PlasmaComposition, PlasmaSnapshot, get_element
from iontenp.spectral.atomdb.adapters import to_pyatomdb_snapshot_input
from iontenp.spectral.atomdb.engine import PyAtomDBSnapshotSpectrumEngine
from iontenp.spectral.atomdb.session_manager import PyAtomDBSessionManager


class _RecordingSpectrumSession:
    def __init__(self, component_outputs):
        self.component_outputs = component_outputs
        self.calls: list[dict[str, object]] = []
        self.abundance_calls: list[tuple[int, float]] = []
        self.elements = [1, 8]
        self.do_eebrems = True
        self.docont = True
        self.dolines = False
        self.dopseudo = True

    def set_abund(self, z_nuclear, abundance):
        self.abundance_calls.append((int(z_nuclear), float(abundance)))

    def return_spectrum(self, **kwargs):
        flags = {
            "do_eebrems": self.do_eebrems,
            "docont": self.docont,
            "dolines": self.dolines,
            "dopseudo": self.dopseudo,
        }
        self.calls.append({**kwargs, "flags": flags})
        active_components = [name for name in ("docont", "dolines", "dopseudo") if flags[name]]
        assert len(active_components) == 1
        output = self.component_outputs[active_components[0]]
        if isinstance(output, Exception):
            raise output
        return np.asarray(output, dtype=np.float64)


def _snapshot() -> PlasmaSnapshot:
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("O")),
        ion_densities_cm3=np.asarray([1.0, 0.1], dtype=np.float64),
    )
    return PlasmaSnapshot(
        t_s=1.0,
        tau_cm3_s=2.0,
        composition=composition,
        kt_keV={"e": 0.5, "H": 1.0, "O": 2.0},
        eps_erg_cm3={"e": 1.0, "H": 2.0, "O": 3.0},
        density_cm3={"e": 1.1, "H": 1.0, "O": 0.1},
        ion_fractions={
            "H": np.asarray([0.0, 1.0], dtype=np.float64),
            "O": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.3], dtype=np.float64),
        },
        ne_cm3=1.1,
    )


def test_synthesize_snapshot_spectrum_assembles_spectrum_model(monkeypatch):
    snapshot = _snapshot()
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)
    engine = PyAtomDBSnapshotSpectrumEngine(
        session_manager=PyAtomDBSessionManager(atomdb_version=None, include_eebrems=False)
    )

    @contextmanager
    def fake_activation_context():
        engine.session_manager.resolved_atomdb_version = "3.1.3"
        engine.session_manager.switched_version = "3.1.3"
        yield

    monkeypatch.setattr(engine.session_manager, "activation_context", fake_activation_context)

    def fake_components(*, payload, element, energy_edges_keV):
        del payload, energy_edges_keV
        if element.symbol == "H":
            return (
                np.asarray([1.0, 2.0], dtype=np.float64),
                np.asarray([0.5, 0.5], dtype=np.float64),
                np.asarray([0.1, 0.2], dtype=np.float64),
            )
        return (
            np.asarray([3.0, 4.0], dtype=np.float64),
            np.asarray([1.5, 1.0], dtype=np.float64),
            np.asarray([0.3, 0.4], dtype=np.float64),
        )

    engine._element_components_per_bin = fake_components  # type: ignore[method-assign]

    spectrum = engine.synthesize_snapshot_spectrum(
        snapshot=snapshot,
        energy_edges_keV=edges,
        apply_thermal_broadening=False,
    )

    spectrum.validate()
    assert spectrum.element_symbols == ("H", "O")
    assert spectrum.metadata["backend"] == "pyatomdb"
    assert spectrum.metadata["atomic_data"] == "atomdb:3.1.3"
    assert spectrum.metadata["thermal_broadening"] is False
    assert spectrum.metadata["spectrum_units"] == "photons cm^-3 s^-1 bin^-1"
    assert spectrum.metadata["raw_spectrum_units"] == "photons cm^3 s^-1 bin^-1"
    for removed in ("normalization_mode", "spectrum_value_scale", "density_scaling"):
        assert removed not in spectrum.metadata
    assert np.allclose(spectrum.total, [6.4, 8.1])


def test_synthesize_snapshot_spectrum_adds_eebrems_once_with_ne_squared_scaling(
    monkeypatch,
):
    snapshot = _snapshot()
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)

    class FakeElectronElectronProvider:
        def evaluate_electron_electron_bremsstrahlung(self, request):
            return ElectronElectronBremsstrahlungKernel(
                energy_edges_keV=request.energy_edges_keV,
                photon_emissivity_coefficient=np.asarray([2.0, 4.0]),
            )

    engine = PyAtomDBSnapshotSpectrumEngine(
        session_manager=PyAtomDBSessionManager(atomdb_version="3.1.3"),
        electron_electron_provider=FakeElectronElectronProvider(),
    )

    @contextmanager
    def fake_activation_context():
        yield

    monkeypatch.setattr(engine.session_manager, "activation_context", fake_activation_context)
    engine._element_components_per_bin = (  # type: ignore[method-assign]
        lambda **kwargs: (
            np.zeros(2, dtype=np.float64),
            np.zeros(2, dtype=np.float64),
            np.zeros(2, dtype=np.float64),
        )
    )

    spectrum = engine.synthesize_snapshot_spectrum(
        snapshot=snapshot,
        energy_edges_keV=edges,
        include_eebrems=True,
    )

    expected = np.asarray([2.0, 4.0]) * snapshot.ne_cm3**2
    np.testing.assert_allclose(spectrum.electron_electron_bremsstrahlung, expected)
    np.testing.assert_allclose(spectrum.total, expected)
    assert spectrum.metadata["include_eebrems"] is True


def test_to_pyatomdb_snapshot_input_contains_thermodynamic_state():
    payload = to_pyatomdb_snapshot_input(_snapshot())

    assert payload.elements == (1, 8)
    assert np.isclose(payload.electron_temperature_keV, 0.5)
    assert np.isclose(payload.electron_density_cm3, 1.1)
    assert np.isclose(payload.element_density_cm3_by_z[1], 1.0)
    assert np.isclose(payload.element_density_cm3_by_z[8], 0.1)
    assert np.isclose(payload.ion_temperature_keV_by_z[1], 1.0)
    assert np.isclose(payload.ion_temperature_keV_by_z[8], 2.0)
    assert np.allclose(payload.init_pop_by_z[1], [0.0, 1.0])


def test_broadening_override_is_applied_to_payload():
    snapshot = _snapshot()
    payload = to_pyatomdb_snapshot_input(snapshot)

    updated = PyAtomDBSnapshotSpectrumEngine._payload_with_broadening_override(
        payload,
        apply_thermal_broadening=True,
        thermal_broadening_ion_kt_keV_by_element={"O": 5.0},
        snapshot=snapshot,
    )

    assert np.isclose(updated.ion_temperature_keV_by_z[1], 1.0)
    assert np.isclose(updated.ion_temperature_keV_by_z[8], 5.0)


def test_element_components_characterize_pyatomdb_calls_and_normalization(monkeypatch):
    session = _RecordingSpectrumSession(
        {
            "docont": [2.0, 4.0],
            "dolines": [6.0, 8.0],
            "dopseudo": [10.0, 12.0],
        }
    )
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3", include_eebrems=False)
    monkeypatch.setattr(manager, "session_for", lambda energy_edges_keV: session)
    monkeypatch.setattr(
        manager,
        "abundance_norm",
        lambda *, z_nuclear, energy_edges_keV: 2.0,
    )
    engine = PyAtomDBSnapshotSpectrumEngine(session_manager=manager)
    snapshot = _snapshot()
    payload = engine._payload_with_broadening_override(
        to_pyatomdb_snapshot_input(snapshot),
        apply_thermal_broadening=False,
        thermal_broadening_ion_kt_keV_by_element=None,
        snapshot=snapshot,
    )
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)

    continuum, line, pseudocontinuum = engine._element_components_per_bin(
        payload=payload,
        element=get_element("H"),
        energy_edges_keV=edges,
    )

    scale = 1.1
    np.testing.assert_allclose(continuum, np.asarray([1.0, 2.0]) * scale)
    np.testing.assert_allclose(line, np.asarray([3.0, 4.0]) * scale)
    np.testing.assert_allclose(pseudocontinuum, np.asarray([5.0, 6.0]) * scale)
    assert session.elements == [1]
    assert session.abundance_calls == [(1, 1.0)]
    assert [call["flags"] for call in session.calls] == [
        {
            "do_eebrems": False,
            "docont": True,
            "dolines": False,
            "dopseudo": False,
        },
        {
            "do_eebrems": False,
            "docont": False,
            "dolines": True,
            "dopseudo": False,
        },
        {
            "do_eebrems": False,
            "docont": False,
            "dolines": False,
            "dopseudo": True,
        },
    ]
    for call in session.calls:
        assert call["Te"] == pytest.approx(0.5)
        assert call["tau"] == 0.0
        assert call["teunit"] == "keV"
        assert call["freeze_ion_pop"] is True
        np.testing.assert_allclose(call["init_pop"][1], [0.0, 1.0])
    assert session.do_eebrems is True
    assert session.docont is True
    assert session.dolines is False
    assert session.dopseudo is True


@pytest.mark.parametrize(
    ("component_outputs", "match"),
    [
        (
            {
                "docont": [1.0],
                "dolines": [1.0, 2.0],
                "dopseudo": [1.0, 2.0],
            },
            "invalid shape",
        ),
        (
            {
                "docont": [1.0, 2.0],
                "dolines": [1.0, np.nan],
                "dopseudo": [1.0, 2.0],
            },
            "non-finite values",
        ),
    ],
)
def test_element_components_reject_invalid_backend_arrays(
    monkeypatch,
    component_outputs,
    match,
):
    session = _RecordingSpectrumSession(component_outputs)
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3")
    monkeypatch.setattr(manager, "session_for", lambda energy_edges_keV: session)
    monkeypatch.setattr(
        manager,
        "abundance_norm",
        lambda *, z_nuclear, energy_edges_keV: 1.0,
    )
    engine = PyAtomDBSnapshotSpectrumEngine(session_manager=manager)
    snapshot = _snapshot()
    payload = engine._payload_with_broadening_override(
        to_pyatomdb_snapshot_input(snapshot),
        apply_thermal_broadening=False,
        thermal_broadening_ion_kt_keV_by_element=None,
        snapshot=snapshot,
    )

    with pytest.raises(RuntimeError, match=match):
        engine._element_components_per_bin(
            payload=payload,
            element=get_element("H"),
            energy_edges_keV=np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
        )

    assert session.do_eebrems is True
    assert session.docont is True
    assert session.dolines is False
    assert session.dopseudo is True


def test_element_components_restore_flags_when_backend_raises(monkeypatch):
    session = _RecordingSpectrumSession(
        {
            "docont": [1.0, 2.0],
            "dolines": RuntimeError("backend failure"),
            "dopseudo": [1.0, 2.0],
        }
    )
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3")
    monkeypatch.setattr(manager, "session_for", lambda energy_edges_keV: session)
    engine = PyAtomDBSnapshotSpectrumEngine(session_manager=manager)
    snapshot = _snapshot()
    payload = engine._payload_with_broadening_override(
        to_pyatomdb_snapshot_input(snapshot),
        apply_thermal_broadening=False,
        thermal_broadening_ion_kt_keV_by_element=None,
        snapshot=snapshot,
    )

    with pytest.raises(RuntimeError, match="backend failure"):
        engine._element_components_per_bin(
            payload=payload,
            element=get_element("H"),
            energy_edges_keV=np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
        )

    assert session.do_eebrems is True
    assert session.docont is True
    assert session.dolines is False
    assert session.dopseudo is True
