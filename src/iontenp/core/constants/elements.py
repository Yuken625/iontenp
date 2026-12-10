"""Element reference data loaded from package data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Mapping

_DATA_RESOURCE = files("iontenp.data").joinpath("elements.json")


@dataclass(frozen=True)
class Element:
    """Reference data for one chemical element."""

    symbol: str
    name: str
    atomic_number: int
    atomic_mass_amu: float


@lru_cache(maxsize=1)
def _load_element_table() -> dict[str, Element]:
    """Load and validate element reference data."""
    data = json.loads(_DATA_RESOURCE.read_text(encoding="utf-8"))

    elements = data.get("elements") if isinstance(data, dict) else None
    if not isinstance(elements, dict):
        raise ValueError(f"Invalid elements dataset format: {_DATA_RESOURCE}")

    table: dict[str, Element] = {}
    for symbol_raw, element_data in elements.items():
        symbol = str(symbol_raw)
        if not symbol:
            raise ValueError("Element symbol must not be empty.")
        if not isinstance(element_data, dict):
            raise ValueError(f"Invalid element payload for {symbol!r}.")

        name = str(element_data["name"]).strip()
        atomic_number = int(element_data["atomic_number"])
        atomic_mass_amu = float(element_data["atomic_mass_amu"])
        if not name:
            raise ValueError(f"name for {symbol!r} must not be empty.")
        if atomic_number <= 0:
            raise ValueError(f"atomic_number for {symbol!r} must be positive.")
        if atomic_mass_amu <= 0.0:
            raise ValueError(f"atomic_mass_amu for {symbol!r} must be positive.")

        table[symbol] = Element(
            symbol=symbol,
            name=name,
            atomic_number=atomic_number,
            atomic_mass_amu=atomic_mass_amu,
        )
    return table


def get_element_table() -> Mapping[str, Element]:
    """Return reference data for all supported elements."""
    return dict(_load_element_table())


def get_element(symbol: str) -> Element:
    """Return reference data for one element symbol."""
    table = _load_element_table()
    if symbol not in table:
        raise KeyError(f"Unsupported element symbol: {symbol!r}.")
    return table[symbol]


def atomic_number(symbol: str) -> int:
    """Return atomic number Z for one element."""
    return int(get_element(symbol).atomic_number)


def atomic_mass_amu(symbol: str) -> float:
    """Return atomic mass in amu for one element."""
    return float(get_element(symbol).atomic_mass_amu)


def element_name(symbol: str) -> str:
    """Return the lower-case name of one element."""
    return str(get_element(symbol).name)


__all__ = [
    "Element",
    "atomic_mass_amu",
    "atomic_number",
    "element_name",
    "get_element",
    "get_element_table",
]
