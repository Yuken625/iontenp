from __future__ import annotations

import builtins
import importlib.util
import io
import subprocess

import pytest

from iontenp.atomic_data import registry


def _initialized_root(monkeypatch, tmp_path, version="3.1.3"):
    monkeypatch.setenv("ATOMDB", str(tmp_path))
    (tmp_path / "userdata").write_text("USERID = 12345678\nCUSTOM = preserve\n")
    (tmp_path / "VERSION").write_text(version + "\n")
    return tmp_path


@pytest.mark.parametrize("markers", [(), ("userdata",), ("VERSION",)])
def test_uninitialized_prepare_guides_official_setup_without_mutation(
    monkeypatch, tmp_path, markers
):
    root = tmp_path / "atomdb"
    monkeypatch.setenv("ATOMDB", str(root))
    if markers:
        root.mkdir()
        for marker in markers:
            (root / marker).write_text("3.1.3\n" if marker == "VERSION" else "USERID = 42\n")
    before = {p.name: p.read_bytes() for p in root.iterdir()} if root.exists() else {}
    original_import = builtins.__import__

    def reject_import(name, *args, **kwargs):
        if name == "pyatomdb" or name.startswith("pyatomdb."):
            pytest.fail("Uninitialized preparation must not import PyAtomDB")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_import)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Started setup"))
    with pytest.raises(RuntimeError, match="official interactive setup") as exc:
        registry.prepare_atomdb_installation("3.1.3")
    assert str(root) in str(exc.value)
    assert "usage-statistics" in str(exc.value)
    assert "3.1.3" in str(exc.value)
    assert "Non-interactive" in str(exc.value)
    after = {p.name: p.read_bytes() for p in root.iterdir()} if root.exists() else {}
    assert before == after
    assert root.exists() == bool(markers)


def test_version_resolution_without_initialization(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMDB", str(tmp_path / "not-created"))
    assert registry.resolve_atomdb_version(
        "3.1.3", allow_latest=True, require_initialized=False
    ) == ("3.1.3", "3.1.3")
    with pytest.raises(ValueError, match="requires an explicit atomdb:X.Y.Z"):
        registry.resolve_atomdb_version(None, allow_latest=True, require_initialized=False)
    with pytest.raises(RuntimeError, match="not initialized"):
        registry.resolve_atomdb_version("3.1.3", allow_latest=True)
    calls = []

    def latest(url, **kwargs):
        calls.append(url)
        return io.BytesIO(b"3.1.3\n")

    monkeypatch.setattr(registry, "urlopen", latest)
    assert registry.resolve_atomdb_version(
        "latest", allow_latest=True, require_initialized=False
    ) == ("latest", "3.1.3")
    assert calls == [registry.ATOMDB_LATEST_URL]


def test_prepared_release_reuses_files_and_preserves_preferences(monkeypatch, tmp_path):
    root = _initialized_root(monkeypatch, tmp_path)
    before = (root / "userdata").read_bytes()
    for path in registry._required_pyatomdb_files(root, "3.1.3"):
        path.touch()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Re-downloaded"))
    assert registry.prepare_atomdb_installation("3.1.3") == root
    assert (root / "userdata").read_bytes() == before
    assert registry.resolve_atomdb_version(None, allow_latest=True) == (None, "3.1.3")


@pytest.mark.parametrize("active", ["3.1.2", "3.1.3"])
def test_prepare_switches_or_repairs_without_stdin(monkeypatch, tmp_path, active):
    root = _initialized_root(monkeypatch, tmp_path, active)
    before = (root / "userdata").read_bytes()
    calls = []

    def activate(args, **kwargs):
        calls.append(args)
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["check"] is True
        assert kwargs["env"]["ATOMDB"] == str(root)
        assert args[-2:] == ["3.1.3", str(active == "3.1.3")]
        (root / "VERSION").write_text("3.1.3\n")
        for path in registry._required_pyatomdb_files(root, "3.1.3"):
            path.touch()

    monkeypatch.setattr(subprocess, "run", activate)
    registry.prepare_atomdb_installation("3.1.3")
    assert len(calls) == 1
    assert (root / "userdata").read_bytes() == before


@pytest.mark.parametrize("failure", ["exception", "incomplete"])
def test_prepare_does_not_hide_download_failure(monkeypatch, tmp_path, failure):
    root = _initialized_root(monkeypatch, tmp_path)
    before = (root / "userdata").read_bytes()

    def fail(args, **kwargs):
        if failure == "exception":
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
        registry.prepare_atomdb_installation("3.1.3")
    assert (root / "userdata").read_bytes() == before


def test_official_switch_version_activates_local_release_without_network(monkeypatch, tmp_path):
    # Exercise the installed official API with dummy source files. This checks
    # initialization markers and version activation, not the scientific contents.
    if importlib.util.find_spec("pyatomdb") is None:
        pytest.skip("PyAtomDB is not installed in this environment")
    root = _initialized_root(monkeypatch, tmp_path, "3.1.2")
    for path in registry._required_pyatomdb_files(root, "3.1.3"):
        path.touch()
    for suffix in (".par", "_nei.par"):
        (root / f"apec_v3.1.3{suffix}").touch()
    before = (root / "userdata").read_bytes()
    registry.prepare_atomdb_installation("3.1.3")
    assert registry.read_active_atomdb_version(root) == "3.1.3"
    assert (root / "apec_line.fits").is_symlink()
    assert (root / "userdata").read_bytes() == before
