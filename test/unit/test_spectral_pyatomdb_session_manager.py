from __future__ import annotations

from contextlib import contextmanager

import pytest

from iontenp.atomic_data.pyatomdb import session as session_module
from iontenp.atomic_data.pyatomdb.session import (
    PyAtomDBSessionManager as CanonicalPyAtomDBSessionManager,
)
from iontenp.atomic_data.pyatomdb.session import shared_session_manager
from iontenp.spectral.atomdb.session_manager import PyAtomDBSessionManager


def test_spectral_session_manager_is_canonical_atomic_data_class():
    assert PyAtomDBSessionManager is CanonicalPyAtomDBSessionManager


def test_activation_context_resolves_default_once_and_holds_concrete_version(monkeypatch):
    resolutions: list[str | None] = []
    activations: list[str] = []

    def fake_resolve(selector, *, allow_latest):
        assert allow_latest is True
        resolutions.append(selector)
        return selector, "3.1.3"

    @contextmanager
    def fake_activate(version, *, allow_download):
        assert allow_download is False
        activations.append(version)
        yield version

    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.session.resolve_atomdb_version",
        fake_resolve,
    )
    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.session.activated_atomdb_version",
        fake_activate,
    )
    manager = PyAtomDBSessionManager(atomdb_version=None)

    with manager.activation_context():
        assert manager.resolved_atomdb_version == "3.1.3"
        assert manager.switched_version == "3.1.3"
    with manager.activation_context():
        pass

    assert resolutions == [None]
    assert activations == ["3.1.3", "3.1.3"]


def test_ensure_version_uses_resolved_version(monkeypatch):
    ensured: list[str] = []

    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.session.resolve_atomdb_version",
        lambda selector, *, allow_latest: (selector, "3.1.3"),
    )
    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.session.ensure_atomdb_version_active",
        lambda version, *, allow_download: ensured.append(version),
    )
    manager = PyAtomDBSessionManager(atomdb_version="latest")

    manager.ensure_version()
    manager.ensure_version()

    assert manager.atomdb_version == "latest"
    assert manager.resolved_atomdb_version == "3.1.3"
    assert manager.switched_version == "3.1.3"
    assert ensured == ["3.1.3"]


class _AbundanceSession:
    abundset = "AG89"

    def __init__(self):
        self.elements: list[int] = []

    def set_abund(self, z_nuclear, abundance):
        pass


def _manager_with_abundances(monkeypatch, table):
    reads: list[str] = []

    def fake_get_abundance(*, abundset):
        reads.append(abundset)
        return table

    monkeypatch.setattr("pyatomdb.atomdb.get_abundance", fake_get_abundance)
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3")
    monkeypatch.setattr(manager, "session_for", lambda energy_edges_keV: _AbundanceSession())
    return manager, reads


def test_abundance_norm_reads_the_abundance_set_once_for_all_elements(monkeypatch):
    manager, reads = _manager_with_abundances(monkeypatch, {1: 1.0, 8: 4.9e-4, 26: 4.7e-5})
    edges = [0.5, 1.0, 2.0]

    norms = [manager.abundance_norm(z_nuclear=z, energy_edges_keV=edges) for z in (8, 1, 26, 8)]

    assert norms == [4.9e-4, 1.0, 4.7e-5, 4.9e-4]
    assert reads == ["AG89"]

    manager.abund_norm_cache.clear()  # cleared with the session, as on a version switch
    manager.abundance_norm(z_nuclear=26, energy_edges_keV=edges)
    assert reads == ["AG89", "AG89"]


def test_abundance_norm_rejects_missing_and_nonpositive_references(monkeypatch):
    manager, _ = _manager_with_abundances(monkeypatch, {1: 1.0, 8: 0.0})
    edges = [0.5, 1.0, 2.0]

    with pytest.raises(RuntimeError, match="Z=8"):
        manager.abundance_norm(z_nuclear=8, energy_edges_keV=edges)
    with pytest.raises(RuntimeError, match="Z=31"):
        manager.abundance_norm(z_nuclear=31, energy_edges_keV=edges)


def test_abundance_norm_rejects_an_unknown_abundance_set(monkeypatch):
    manager, _ = _manager_with_abundances(monkeypatch, -1)

    with pytest.raises(RuntimeError, match="no abundance set 'AG89'"):
        manager.abundance_norm(z_nuclear=8, energy_edges_keV=[0.5, 1.0, 2.0])
    assert manager.abund_norm_cache == {}


@pytest.fixture
def no_shared_sessions(monkeypatch):
    # Each test sees an empty registry; monkeypatch restores the real one after.
    monkeypatch.setattr(session_module, "_SHARED_MANAGERS", {})


def test_shared_manager_is_one_lazy_manager_per_release(no_shared_sessions):
    first = shared_session_manager("3.1.3")

    assert shared_session_manager("3.1.3") is first
    assert shared_session_manager("3.0.9") is not first
    assert first.session is None  # the NEISession is built on first use, not here
    assert first.include_eebrems is False
    for selector in (None, "", "latest"):
        with pytest.raises(ValueError, match="concrete"):
            shared_session_manager(selector)  # type: ignore[arg-type]

    session_module._SHARED_MANAGERS.clear()
    assert shared_session_manager("3.1.3") is not first


def test_spectral_contexts_share_the_manager_and_lines_take_a_fresh_one(
    monkeypatch, no_shared_sessions
):
    from iontenp.atomic_data import AtomicDatabaseIdentity, SpectralAtomicData
    from iontenp.spectral.atomdb import api as line_api

    database = AtomicDatabaseIdentity(family="atomdb", release="3.1.3")
    first = SpectralAtomicData.from_database(database)
    second = SpectralAtomicData.from_database(database)
    shared = first.require_pyatomdb_session_manager()
    assert second.require_pyatomdb_session_manager() is shared

    managers = []

    class RecordingLineEngine:
        def __init__(self, *, session_manager):
            managers.append(session_manager)

        def synthesize_snapshot_line_emissivity(self, **kwargs):
            return None

    monkeypatch.setattr(line_api, "PyAtomDBLineEmissivityEngine", RecordingLineEngine)
    list(line_api._synthesize_line_emissivities([object()], object(), atomic_data=first))

    assert len(managers) == 1
    assert managers[0] is not shared
    assert managers[0].atomdb_version == "3.1.3"


class _FakeNEISession:
    instances: list["_FakeNEISession"] = []

    def __init__(self, *, elements):
        self.elements = list(elements)
        self.abund = {z: 1.0 for z in elements}
        self.dolines = self.docont = self.dopseudo = self.do_eebrems = True
        self.responses: list[tuple[float, ...]] = []
        self.fail_next_response = False
        _FakeNEISession.instances.append(self)

    def set_response(self, *, rmf, raw):
        assert raw is True
        if self.fail_next_response:
            self.fail_next_response = False
            raise RuntimeError("response failed")
        self.responses.append(tuple(rmf))

    def set_abund(self, elements, abundance):
        for z in elements if isinstance(elements, list) else [elements]:
            self.abund[int(z)] = float(abundance)


def _manager_with_fake_sessions(monkeypatch):
    _FakeNEISession.instances = []
    monkeypatch.setattr("pyatomdb.spectrum.NEISession", _FakeNEISession)
    manager = PyAtomDBSessionManager(atomdb_version="3.1.3")
    monkeypatch.setattr(manager, "ensure_version", lambda: None)
    return manager


def test_session_for_restores_the_initial_state_on_every_use(monkeypatch):
    manager = _manager_with_fake_sessions(monkeypatch)
    supported = list(manager.all_supported_z())
    edges = [0.5, 1.0, 2.0]

    session = manager.session_for(edges)
    session.elements = [26]
    session.set_abund(26, 0.25)
    session.dolines = session.docont = session.dopseudo = False
    session.do_eebrems = True

    again = manager.session_for(edges)

    assert again is session and len(_FakeNEISession.instances) == 1
    assert session.elements == supported
    assert all(session.abund[z] == 1.0 for z in supported)
    assert (session.dolines, session.docont, session.dopseudo) == (True, True, True)
    assert session.do_eebrems is False
    assert session.responses == [tuple(edges)]  # same grid: no new response


def test_session_for_retries_the_response_after_a_failure(monkeypatch):
    manager = _manager_with_fake_sessions(monkeypatch)
    session = manager.session_for([0.5, 1.0, 2.0])

    session.fail_next_response = True
    with pytest.raises(RuntimeError, match="response failed"):
        manager.session_for([0.5, 1.0, 4.0])
    assert manager.session_grid_key is None

    manager.session_for([0.5, 1.0, 4.0])
    assert session.responses == [(0.5, 1.0, 2.0), (0.5, 1.0, 4.0)]


def test_shared_manager_holds_the_lock_during_a_calculation(monkeypatch, no_shared_sessions):
    import threading

    from iontenp.atomic_data.pyatomdb import session as session_module

    @contextmanager
    def fake_activate(version, *, allow_download):
        yield version

    monkeypatch.setattr(session_module, "activated_atomdb_version", fake_activate)
    shared = shared_session_manager("3.1.3")
    private = PyAtomDBSessionManager(atomdb_version="3.1.3")
    acquired: list[bool] = []

    def try_lock():
        got = session_module._SHARED_LOCK.acquire(timeout=0.05)
        acquired.append(got)
        if got:
            session_module._SHARED_LOCK.release()

    for manager in (shared, private):
        with manager.activation_context():
            thread = threading.Thread(target=try_lock)
            thread.start()
            thread.join()

    assert acquired == [False, True]
