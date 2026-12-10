"""Default element coverage of the atomic-data tables prepared from AtomDB."""

from __future__ import annotations

from iontenp.core import get_element_table

DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER = 30


def default_atomic_data_elements(
    max_atomic_number: int = DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER,
) -> tuple[str, ...]:
    """Return the default element set of the prepared tables, by atomic number.

    The AtomDB version is deliberately not fixed here.  It is a run-level
    selector resolved during explicit atomic-data preparation; this function
    controls only the default ``Z=1--30`` coverage of each generated version.
    """
    max_z = int(max_atomic_number)
    if max_z <= 0:
        raise ValueError("max_atomic_number must be positive.")
    selected = [
        element for element in get_element_table().values() if int(element.atomic_number) <= max_z
    ]
    if not selected:
        raise ValueError(f"No elements found for max_atomic_number={max_z}.")
    return tuple(
        element.symbol for element in sorted(selected, key=lambda item: item.atomic_number)
    )


__all__ = ["DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER", "default_atomic_data_elements"]
