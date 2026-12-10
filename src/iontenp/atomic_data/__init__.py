"""AtomDB-derived atomic-data generation and table helpers.

Exports are resolved lazily so that listing or checking the prepared tables
and the environment never imports pyatomdb or triggers its interactive
initialization path.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SpectralAtomicData": ("context", "SpectralAtomicData"),
    "ELECTRON_ELECTRON_BREMSSTRAHLUNG_KERNEL_UNITS": (
        "electron_electron",
        "ELECTRON_ELECTRON_BREMSSTRAHLUNG_KERNEL_UNITS",
    ),
    "ElectronElectronBremsstrahlungKernel": (
        "electron_electron",
        "ElectronElectronBremsstrahlungKernel",
    ),
    "ElectronElectronBremsstrahlungRequest": (
        "electron_electron",
        "ElectronElectronBremsstrahlungRequest",
    ),
    "CHARGE_STATE_RATE_TABLE_CUSTOM_TEMPERATURE_GRID_KIND": (
        "charge_state_rates",
        "CHARGE_STATE_RATE_TABLE_CUSTOM_TEMPERATURE_GRID_KIND",
    ),
    "CHARGE_STATE_RATE_TABLE_KIND": ("charge_state_rates", "CHARGE_STATE_RATE_TABLE_KIND"),
    "CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION": (
        "charge_state_rates",
        "CHARGE_STATE_RATE_TABLE_SCHEMA_VERSION",
    ),
    "CHARGE_STATE_RATE_TABLE_STANDARD_TEMPERATURE_GRID_KIND": (
        "charge_state_rates",
        "CHARGE_STATE_RATE_TABLE_STANDARD_TEMPERATURE_GRID_KIND",
    ),
    "CHARGE_STATE_RATE_TABLE_TE_MAX_K": ("charge_state_rates", "CHARGE_STATE_RATE_TABLE_TE_MAX_K"),
    "CHARGE_STATE_RATE_TABLE_TE_MIN_K": ("charge_state_rates", "CHARGE_STATE_RATE_TABLE_TE_MIN_K"),
    "DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE": (
        "charge_state_rates",
        "DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE",
    ),
    "ChargeStateRateTable": ("charge_state_rates", "ChargeStateRateTable"),
    "ChargeTransitionRateTable": ("charge_transitions", "ChargeTransitionRateTable"),
    "build_atomdb_charge_transition_table": (
        "atomdb_transitions",
        "build_atomdb_charge_transition_table",
    ),
    "load_atomdb_charge_transition_bundle": (
        "atomdb_transitions",
        "load_atomdb_charge_transition_bundle",
    ),
    "load_charge_transition_table": ("charge_transitions", "load_charge_transition_table"),
    "write_charge_transition_table": ("charge_transitions", "write_charge_transition_table"),
    "default_charge_state_rate_temperature_grid_K": (
        "charge_state_rates",
        "default_charge_state_rate_temperature_grid_K",
    ),
    "is_standard_charge_state_rate_temperature_grid_K": (
        "charge_state_rates",
        "is_standard_charge_state_rate_temperature_grid_K",
    ),
    "load_charge_state_rate_table_npz": ("charge_state_rates", "load_charge_state_rate_table_npz"),
    "write_charge_state_rate_table_npz": (
        "charge_state_rates",
        "write_charge_state_rate_table_npz",
    ),
    "BOLOMETRIC_COOLING_ENERGY_MAX_KEV": ("cooling_rates", "BOLOMETRIC_COOLING_ENERGY_MAX_KEV"),
    "BOLOMETRIC_COOLING_ENERGY_MIN_KEV": ("cooling_rates", "BOLOMETRIC_COOLING_ENERGY_MIN_KEV"),
    "COOLING_KERNEL_UNITS": ("cooling_rates", "COOLING_KERNEL_UNITS"),
    "COOLING_RATE_TABLE_KIND": ("cooling_rates", "COOLING_RATE_TABLE_KIND"),
    "COOLING_RATE_TABLE_SCHEMA_VERSION": ("cooling_rates", "COOLING_RATE_TABLE_SCHEMA_VERSION"),
    "COOLING_RATE_TABLE_TE_MAX_K": ("cooling_rates", "COOLING_RATE_TABLE_TE_MAX_K"),
    "COOLING_RATE_TABLE_TE_MIN_K": ("cooling_rates", "COOLING_RATE_TABLE_TE_MIN_K"),
    "DEFAULT_BOLOMETRIC_COOLING_MAX_ATOMIC_NUMBER": (
        "cooling_rates",
        "DEFAULT_BOLOMETRIC_COOLING_MAX_ATOMIC_NUMBER",
    ),
    "DEFAULT_BOLOMETRIC_COOLING_N_ENERGY_EDGES": (
        "cooling_rates",
        "DEFAULT_BOLOMETRIC_COOLING_N_ENERGY_EDGES",
    ),
    "DEFAULT_BOLOMETRIC_COOLING_N_TEMPERATURE": (
        "cooling_rates",
        "DEFAULT_BOLOMETRIC_COOLING_N_TEMPERATURE",
    ),
    "CoolingRatePolicy": ("cooling_rates", "CoolingRatePolicy"),
    "CoolingRateProvider": ("cooling_rates", "CoolingRateProvider"),
    "CoolingRateTable": ("cooling_rates", "CoolingRateTable"),
    "build_spex_cooling_rate_table": ("spex_cooling", "build_spex_cooling_rate_table"),
    "prepare_spex_cooling_data": ("spex_cooling", "prepare_spex_cooling_data"),
    "load_spex_cooling_data": ("spex_cooling", "load_spex_cooling_data"),
    "build_cooling_rate_table": ("cooling_rates", "build_cooling_rate_table"),
    "build_default_bolometric_cooling_table": (
        "cooling_rates",
        "build_default_bolometric_cooling_table",
    ),
    "default_bolometric_cooling_elements": ("cooling_rates", "default_bolometric_cooling_elements"),
    "default_bolometric_cooling_energy_edges_keV": (
        "cooling_rates",
        "default_bolometric_cooling_energy_edges_keV",
    ),
    "default_bolometric_cooling_temperature_grid_keV": (
        "cooling_rates",
        "default_bolometric_cooling_temperature_grid_keV",
    ),
    "evaluate_cooling_rate": ("cooling_rates", "evaluate_cooling_rate"),
    "load_cooling_rate_table": ("cooling_rates", "load_cooling_rate_table"),
    "write_cooling_rate_table_npz": ("cooling_rates", "write_cooling_rate_table_npz"),
    "IONIZATION_POTENTIAL_TABLE_KIND": ("ionization_potential", "IONIZATION_POTENTIAL_TABLE_KIND"),
    "IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION": (
        "ionization_potential",
        "IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION",
    ),
    "IonizationPotentialTable": ("ionization_potential", "IonizationPotentialTable"),
    "build_atomdb_ionization_potential_table": (
        "ionization_potential",
        "build_atomdb_ionization_potential_table",
    ),
    "load_ionization_potential_table_npz": (
        "ionization_potential",
        "load_ionization_potential_table_npz",
    ),
    "write_ionization_potential_table_npz": (
        "ionization_potential",
        "write_ionization_potential_table_npz",
    ),
    "ATOMIC_DATA_IDENTITY_SCHEMA_VERSION": (
        "identity",
        "ATOMIC_DATA_IDENTITY_SCHEMA_VERSION",
    ),
    "AtomicDataComponentIdentity": ("identity", "AtomicDataComponentIdentity"),
    "AtomicDatabaseIdentity": ("identity", "AtomicDatabaseIdentity"),
    "AtomicDataSelection": ("identity", "AtomicDataSelection"),
    "ResolvedAtomicDataIdentity": ("identity", "ResolvedAtomicDataIdentity"),
    "DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER": ("official", "DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER"),
    "default_atomic_data_elements": ("official", "default_atomic_data_elements"),
}


def _export_available(module_name: str) -> bool:
    # Optional backend modules may be absent from a distribution; keep their
    # names out of ``__all__`` so ``import *`` does not raise.
    if not module_name.startswith("spex"):
        return True
    from importlib.util import find_spec

    return find_spec(f"{__name__}.{module_name}") is not None


__all__ = sorted(name for name, (module, _) in _LAZY_EXPORTS.items() if _export_available(module))


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    if module_name.startswith("spex"):
        from iontenp.atomic_data.optional_backends import import_spex_module

        module = import_spex_module(f"{__name__}.{module_name}")
    else:
        module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
