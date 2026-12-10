"""Import optional atomic-data sources with an explicit availability error."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType


class AtomicDataBackendUnavailableError(ImportError):
    """Raised when a selected atomic-data source is not part of this iontenp distribution."""


def import_spex_module(module_name: str) -> ModuleType:
    """Import an iontenp module that reads SPEX.

    Distributions may omit the SPEX modules. Only that omission is
    converted into ``AtomicDataBackendUnavailableError``; a missing dependency
    inside an installed SPEX module propagates unchanged.
    """
    try:
        return import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise AtomicDataBackendUnavailableError(
            "The SPEX atomic-data backend is not included in this iontenp "
            "distribution. Select AtomicDataSelection(family='atomdb')."
        ) from error
