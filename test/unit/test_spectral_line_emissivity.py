from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

import iontenp.spectral.atomdb.line_emissivity as line_module
from iontenp.core import PlasmaComposition, PlasmaSnapshot, get_element
from iontenp.spectral.atomdb import AtomDBLineTransition
from iontenp.spectral.atomdb.line_emissivity import PyAtomDBLineEmissivityEngine
from iontenp.spectral.atomdb.session_manager import PyAtomDBSessionManager


def _oxygen_sample() -> PlasmaSnapshot:
    frac = np.zeros(9, dtype=np.float64)
    frac[8] = 1.0
    return PlasmaSnapshot(
        t_s=4.0,
        tau_cm3_s=12.0,
        composition=PlasmaComposition(
            elements=(get_element("O"),),
            ion_densities_cm3=np.asarray([0.2], dtype=np.float64),
        ),
        kt_keV={"e": 0.5, "O": 1.0},
        eps_erg_cm3={"e": 1.0e-9, "O": 2.0e-9},
        density_cm3={"e": 3.0, "O": 0.2},
        ion_fractions={"O": frac},
        ne_cm3=3.0,
    )


def test_atomdb_line_transition_validates_indices():
    transition = AtomDBLineTransition(
        Z=8,
        z1=8,
        upper_level=3,
        lower_level=1,
        label="O VIII Ly alpha",
    )

    assert transition.element_symbol == "O"
    assert transition.display_label == "O VIII Ly alpha"
    assert transition.metadata()["line_identifier"] == "atomdb_Z_z1_upper_lower"

    with pytest.raises(ValueError, match="z1"):
        AtomDBLineTransition(Z=8, z1=10, upper_level=3, lower_level=1).validate()
    with pytest.raises(ValueError, match="upper_level"):
        AtomDBLineTransition(Z=8, z1=8, upper_level=1, lower_level=1).validate()


def test_pyatomdb_line_emissivity_uses_frozen_population_and_physical_scaling(monkeypatch):
    captured: dict[str, object] = {}

    class FakeSession:
        def __init__(self, elements):
            captured["elements"] = tuple(elements)
            self.elements = list(elements)

        def return_line_emissivity(self, Telist, taulist, Z, z1, up, lo, **kwargs):
            captured["call"] = {
                "Telist": Telist,
                "taulist": taulist,
                "Z": Z,
                "z1": z1,
                "up": up,
                "lo": lo,
                **kwargs,
            }
            return {
                "wavelength": 18.9725,
                "energy": 0.6535,
                "epsilon": 2.5,
            }

    monkeypatch.setattr(line_module, "NEISession", FakeSession)
    engine = PyAtomDBLineEmissivityEngine(session_manager=PyAtomDBSessionManager())

    @contextmanager
    def fake_activation_context():
        captured["activation_context"] = True
        engine.session_manager.resolved_atomdb_version = "3.1.3"
        engine.session_manager.switched_version = "3.1.3"
        yield

    monkeypatch.setattr(engine.session_manager, "activation_context", fake_activation_context)

    out = engine.synthesize_snapshot_line_emissivity(
        snapshot=_oxygen_sample(),
        transition=AtomDBLineTransition(Z=8, z1=8, upper_level=3, lower_level=1),
    )

    assert captured["elements"] == (8,)
    assert captured["activation_context"] is True
    call = captured["call"]
    assert call["Telist"] == pytest.approx(0.5)
    assert call["taulist"] == 0.0
    assert call["specunit"] == "keV"
    assert call["teunit"] == "keV"
    assert call["apply_aeff"] is False
    assert call["apply_abund"] is False
    assert call["log_interp"] is True
    assert call["freeze_ion_pop"] is True
    np.testing.assert_allclose(
        call["init_pop"][8],
        np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    )
    np.testing.assert_allclose(out.kernel_photons_cm3_s, 2.5)
    np.testing.assert_allclose(out.emissivity_photons_cm3_s, 2.5 * 3.0 * 0.2)
    assert out.metadata["density_scaling"] == "n_e_cm3*n_element_cm3"
    assert out.metadata["line_units"] == "photons cm^-3 s^-1"
    assert out.metadata["line_value_scale"] == 1.0
    assert out.metadata["line_value_scale_convention"] == "physical"
    assert out.metadata["atomdb_version_requested"] is None
    assert out.metadata["atomdb_version_active"] == "3.1.3"
