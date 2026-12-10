"""Availability errors for optional atomic-data backend modules."""

import sys

import pytest

from iontenp.atomic_data.optional_backends import (
    AtomicDataBackendUnavailableError,
    import_spex_module,
)


def test_missing_spex_adapter_reports_unavailable_backend():
    with pytest.raises(AtomicDataBackendUnavailableError, match="not included"):
        import_spex_module("iontenp.atomic_data._absent_spex_adapter")


def test_missing_dependency_inside_adapter_is_not_masked(tmp_path, monkeypatch):
    (tmp_path / "fake_spex_adapter.py").write_text("import _absent_native_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "fake_spex_adapter", raising=False)
    with pytest.raises(ModuleNotFoundError) as error:
        import_spex_module("fake_spex_adapter")
    assert not isinstance(error.value, AtomicDataBackendUnavailableError)
    assert error.value.name == "_absent_native_dependency"
