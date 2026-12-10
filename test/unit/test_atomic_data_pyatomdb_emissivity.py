from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from iontenp.atomic_data.emissivity import (
    AtomicDataCapabilityError,
    ElementPhotonEmissivityKernel,
    ElementPhotonEmissivityRequest,
)
from iontenp.atomic_data.pyatomdb import (
    PyAtomDBPhotonEmissivityProvider,
    PyAtomDBSessionManager,
)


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


def _oxygen_request() -> ElementPhotonEmissivityRequest:
    fractions = np.zeros(9, dtype=np.float64)
    fractions[7] = 1.0
    return ElementPhotonEmissivityRequest(
        element_symbol="O",
        electron_temperature_keV=0.5,
        ion_fractions=fractions,
        energy_edges_keV=np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
    )


def _provider_with_fake_session(monkeypatch, component_outputs):
    session = _RecordingSpectrumSession(component_outputs)
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3")
    manager.switched_version = "3.1.3"
    monkeypatch.setattr(manager, "session_for", lambda energy_edges_keV: session)
    monkeypatch.setattr(
        manager,
        "abundance_norm",
        lambda *, z_nuclear, energy_edges_keV: 2.0,
    )
    return PyAtomDBPhotonEmissivityProvider(manager), session


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"electron_temperature_keV": 0.0}, "positive and finite"),
        ({"ion_fractions": np.ones(8)}, "must have shape"),
        ({"ion_fractions": np.full(9, 0.2)}, "must sum to 1.0"),
        ({"energy_edges_keV": np.asarray([0.5, 0.5])}, "strictly increasing"),
    ],
)
def test_element_photon_emissivity_request_validates_physical_inputs(kwargs, match):
    values = {
        "element_symbol": "O",
        "electron_temperature_keV": 0.5,
        "ion_fractions": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        "energy_edges_keV": np.asarray([0.5, 1.0, 2.0]),
    }
    values.update(kwargs)

    with pytest.raises(ValueError, match=match):
        ElementPhotonEmissivityRequest(**values)


def test_kernel_requires_decomposed_components_explicitly():
    kernel = ElementPhotonEmissivityKernel(
        element_symbol="O",
        energy_edges_keV=np.asarray([0.5, 1.0, 2.0]),
        total=np.asarray([1.0, 2.0]),
    )

    with pytest.raises(AtomicDataCapabilityError, match="does not expose"):
        kernel.require_components()


def test_kernel_requires_total_component():
    with pytest.raises(ValueError, match="total photon-emissivity kernel is required"):
        ElementPhotonEmissivityKernel(
            element_symbol="O",
            energy_edges_keV=np.asarray([0.5, 1.0, 2.0]),
            total=None,  # type: ignore[arg-type]
        )


def test_pyatomdb_provider_rejects_element_decomposed_eebrems():
    provider = PyAtomDBPhotonEmissivityProvider(
        PyAtomDBSessionManager(atomdb_version="3.1.3", include_eebrems=True)
    )

    with pytest.raises(AtomicDataCapabilityError, match="include_eebrems=True"):
        provider.evaluate_element_photon_emissivity_activated(_oxygen_request())


def test_pyatomdb_provider_characterizes_raw_kernel_contract(monkeypatch):
    provider, session = _provider_with_fake_session(
        monkeypatch,
        {
            "docont": [2.0, 4.0],
            "dolines": [6.0, 8.0],
            "dopseudo": [10.0, 12.0],
        },
    )

    kernel = provider.evaluate_element_photon_emissivity_activated(_oxygen_request())

    np.testing.assert_allclose(kernel.continuum, [1.0, 2.0])
    np.testing.assert_allclose(kernel.line, [3.0, 4.0])
    np.testing.assert_allclose(kernel.pseudocontinuum, [5.0, 6.0])
    np.testing.assert_allclose(kernel.total, [9.0, 12.0])
    assert kernel.metadata["kernel_units"] == "photons cm^3 s^-1 bin^-1"
    assert kernel.metadata["density_scaling"] == "none"
    assert kernel.metadata["abundance_reference_removed"] is True
    assert kernel.metadata["atomdb_version_active"] == "3.1.3"
    assert session.elements == [8]
    assert session.abundance_calls == [(8, 1.0)]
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
        np.testing.assert_allclose(
            call["init_pop"][8],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )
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
def test_pyatomdb_provider_rejects_invalid_backend_arrays(
    monkeypatch,
    component_outputs,
    match,
):
    provider, session = _provider_with_fake_session(monkeypatch, component_outputs)

    with pytest.raises(RuntimeError, match=match):
        provider.evaluate_element_photon_emissivity_activated(_oxygen_request())

    assert session.do_eebrems is True
    assert session.docont is True
    assert session.dolines is False
    assert session.dopseudo is True


def test_pyatomdb_provider_restores_flags_when_backend_raises(monkeypatch):
    provider, session = _provider_with_fake_session(
        monkeypatch,
        {
            "docont": [1.0, 2.0],
            "dolines": RuntimeError("backend failure"),
            "dopseudo": [1.0, 2.0],
        },
    )

    with pytest.raises(RuntimeError, match="backend failure"):
        provider.evaluate_element_photon_emissivity_activated(_oxygen_request())

    assert session.do_eebrems is True
    assert session.docont is True
    assert session.dolines is False
    assert session.dopseudo is True


def test_atomic_data_package_does_not_import_spectral():
    atomic_data_root = Path(__file__).parents[2] / "src" / "iontenp" / "atomic_data"
    offenders: list[str] = []
    for path in atomic_data_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [] if node.module is None else [node.module]
            else:
                continue
            if any(
                name == "iontenp.spectral" or name.startswith("iontenp.spectral.") for name in names
            ):
                offenders.append(str(path.relative_to(atomic_data_root)))

    assert offenders == []
