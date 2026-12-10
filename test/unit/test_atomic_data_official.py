from __future__ import annotations

import pytest

from iontenp.atomic_data import (
    DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER,
    default_atomic_data_elements,
)


def test_default_atomic_data_elements_are_z_1_to_30_without_fixing_atomdb_version():
    elements = default_atomic_data_elements()

    assert DEFAULT_ATOMIC_DATA_MAX_ATOMIC_NUMBER == 30
    assert elements[:5] == ("H", "He", "Li", "Be", "B")
    assert elements[-5:] == ("Fe", "Co", "Ni", "Cu", "Zn")
    assert len(elements) == 30


def test_default_atomic_data_elements_can_be_subset_by_atomic_number():
    assert default_atomic_data_elements(2) == ("H", "He")

    with pytest.raises(ValueError, match="positive"):
        default_atomic_data_elements(0)
