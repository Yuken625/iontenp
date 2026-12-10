from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from iontenp.atomic_data import AtomicDatabaseIdentity, SpectralAtomicData
from iontenp.core import PlasmaComposition, PlasmaSnapshot, get_element
from iontenp.spectral.api import (
    _synthesize_spectra,
    synthesize_snapshot_spectra,
    synthesize_snapshot_spectrum,
)


def _sample(tau_cm3_s: float = 2.0) -> PlasmaSnapshot:
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("O")),
        ion_densities_cm3=np.asarray([1.0, 0.1], dtype=np.float64),
    )
    return PlasmaSnapshot(
        t_s=float(tau_cm3_s) / 2.0,
        tau_cm3_s=float(tau_cm3_s),
        composition=composition,
        kt_keV={"e": 0.5, "H": 1.0, "O": 2.0},
        eps_erg_cm3={"e": 1.0, "H": 2.0, "O": 3.0},
        density_cm3={"e": 1.1, "H": 1.0, "O": 0.1},
        ion_fractions={
            "H": np.asarray([0.0, 1.0], dtype=np.float64),
            "O": np.asarray(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.3],
                dtype=np.float64,
            ),
        },
        ne_cm3=1.1,
    )


def _identity_mapping(release: str) -> dict[str, object]:
    return {
        "schema_version": 2,
        "database": {"family": "atomdb", "release": release},
        "components": [],
        "calculation_content_sha256": "a" * 64,
    }


class _FakeResult:
    def __init__(self, release: str = "3.0.9"):
        self.meta = {"atomic_data_identity": _identity_mapping(release), "result_id": "evo_fake"}

    def snapshot_at_tau(self, tau_cm3_s: float) -> PlasmaSnapshot:
        return _sample(tau_cm3_s=float(tau_cm3_s))

    def snapshots_at_tau(self, tau_cm3_s_values):
        arr = np.asarray(tau_cm3_s_values, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.asarray([float(arr)], dtype=np.float64)
        return {float(tau): self.snapshot_at_tau(float(tau)) for tau in arr}


def _install_fake_engine(monkeypatch, calls: list[dict[str, object]]) -> None:
    class FakeEngine:
        def __init__(self, *, session_manager, electron_electron_provider):
            self.session_manager = session_manager
            self.electron_electron_provider = electron_electron_provider
            calls.append({"engine": id(self)})

        def synthesize_snapshot_spectrum(self, **kwargs):
            calls.append({**kwargs, "atomdb_version": self.session_manager.atomdb_version})
            return SimpleNamespace(tau_cm3_s=kwargs["snapshot"].tau_cm3_s, metadata={})

    monkeypatch.setattr("iontenp.spectral.api.PyAtomDBSnapshotSpectrumEngine", FakeEngine)


def test_synthesize_spectra_uses_one_engine_and_the_context_database(monkeypatch):
    calls: list[dict[str, object]] = []
    _install_fake_engine(monkeypatch, calls)
    context = SpectralAtomicData.from_database(
        AtomicDatabaseIdentity(family="atomdb", release="3.0.9")
    )

    out = list(
        _synthesize_spectra(
            [_sample(1.0), _sample(3.0)],
            np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
            atomic_data=context,
            thermal_broadening={"O": 5.0},
        )
    )

    assert [spectrum.tau_cm3_s for spectrum in out] == [1.0, 3.0]
    engines = [call for call in calls if "engine" in call]
    spectra = [call for call in calls if "engine" not in call]
    assert len(engines) == 1
    assert [call["atomdb_version"] for call in spectra] == ["3.0.9", "3.0.9"]
    assert spectra[0]["apply_thermal_broadening"] is True
    assert spectra[0]["thermal_broadening_ion_kt_keV_by_element"] == {"O": 5.0}


def test_synthesize_spectra_rejects_a_bare_database():
    with pytest.raises(TypeError, match="SpectralAtomicData"):
        next(_synthesize_spectra([_sample()], [0.5, 1.0], atomic_data="atomdb:3.1.3"))


def test_snapshot_spectrum_inherits_nested_database_identity(monkeypatch):
    calls: list[dict[str, object]] = []
    _install_fake_engine(monkeypatch, calls)

    out = synthesize_snapshot_spectrum(
        _FakeResult("3.1.3"),  # type: ignore[arg-type]
        4.0,
        np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
    )

    assert out.tau_cm3_s == pytest.approx(4.0)
    assert out.metadata["evolution_result_id"] == "evo_fake"
    assert [call["atomdb_version"] for call in calls if "engine" not in call] == ["3.1.3"]


def test_snapshot_spectrum_rejects_missing_identity():
    result = _FakeResult()
    result.meta = {}

    with pytest.raises(ValueError, match="atomic_data_identity"):
        synthesize_snapshot_spectrum(
            result,  # type: ignore[arg-type]
            4.0,
            np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
        )


def test_snapshot_spectra_share_one_engine_and_keep_the_requested_order(monkeypatch):
    calls: list[dict[str, object]] = []
    _install_fake_engine(monkeypatch, calls)

    out = synthesize_snapshot_spectra(
        _FakeResult("3.1.3"),  # type: ignore[arg-type]
        [4.0, 1.0, 2.0],
        np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
        thermal_broadening=True,
    )

    assert list(out) == [4.0, 1.0, 2.0]
    assert all(type(tau) is float for tau in out)
    assert [spectrum.tau_cm3_s for spectrum in out.values()] == [4.0, 1.0, 2.0]
    assert all(spectrum.metadata["evolution_result_id"] == "evo_fake" for spectrum in out.values())
    engines = [call for call in calls if "engine" in call]
    spectra = [call for call in calls if "engine" not in call]
    assert len(engines) == 1
    assert [call["atomdb_version"] for call in spectra] == ["3.1.3"] * 3
    assert all(call["apply_thermal_broadening"] is True for call in spectra)


def test_snapshot_spectra_accept_a_scalar_tau(monkeypatch):
    calls: list[dict[str, object]] = []
    _install_fake_engine(monkeypatch, calls)

    out = synthesize_snapshot_spectra(
        _FakeResult(),  # type: ignore[arg-type]
        np.float64(4.0),
        np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
    )

    assert list(out) == [4.0]
    assert type(next(iter(out))) is float


@pytest.mark.parametrize(
    ("taus", "message"),
    [
        ([], "at least one"),
        ([[1.0, 2.0]], "one-dimensional"),
        ([1.0, 2.0, 1.0], "repeat"),
    ],
)
def test_snapshot_spectra_reject_invalid_tau_requests(monkeypatch, taus, message):
    calls: list[dict[str, object]] = []
    _install_fake_engine(monkeypatch, calls)

    with pytest.raises(ValueError, match=message):
        synthesize_snapshot_spectra(
            _FakeResult(),  # type: ignore[arg-type]
            taus,
            np.asarray([0.5, 1.0, 2.0], dtype=np.float64),
        )
    assert calls == []
