"""Public API for the ``iontenp`` package.

Top-level exports are resolved lazily so importing ``iontenp`` stays light.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EvolutionResult": ("iontenp.core", "EvolutionResult"),
    "available_abundance_tables": ("iontenp.core", "available_abundance_tables"),
    "beta_min": ("iontenp.evolution", "beta_min"),
    "evolve": ("iontenp.evolution", "evolve"),
    "plot_element_spectra": ("iontenp.visualization", "plot_element_spectra"),
    "plot_evolution": ("iontenp.visualization", "plot_evolution"),
    "plot_spectra": ("iontenp.visualization", "plot_spectra"),
    "plot_spectrum": ("iontenp.visualization", "plot_spectrum"),
    "prepare_evolution_from_shock": ("iontenp.evolution", "prepare_evolution_from_shock"),
    "prepare_evolution_from_temperatures": (
        "iontenp.evolution",
        "prepare_evolution_from_temperatures",
    ),
    "synthesize_snapshot_spectra": ("iontenp.spectral", "synthesize_snapshot_spectra"),
    "synthesize_snapshot_spectrum": ("iontenp.spectral", "synthesize_snapshot_spectrum"),
    "write_snapshot_table_model": ("iontenp.table_model", "write_snapshot_table_model"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve top-level public exports lazily."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
