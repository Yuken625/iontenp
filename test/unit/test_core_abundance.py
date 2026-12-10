from __future__ import annotations

import math

import pytest

from iontenp.core.constants import (
    available_abundance_tables,
    get_solar_abundance_table,
    solar_abundance_dataset_metadata,
    validate_solar_abundance_release_provenance,
)


def test_solar_abundance_dataset_preserves_xspec_values_and_hash():
    assert available_abundance_tables() == (
        "angr",
        "aspl",
        "grsa",
        "lodd",
        "lpgp",
        "lpgs",
        "wilm",
    )
    assert get_solar_abundance_table("angr")["Fe"] == 4.68e-5
    assert get_solar_abundance_table("wilm")["Li"] == 0.0

    metadata = solar_abundance_dataset_metadata("angr")
    assert metadata["solar_abundance_dataset_id"] == ("iontenp.xspec_solar_abundance_tables")
    assert metadata["solar_abundance_dataset_version"] == "2026-07-19"
    assert metadata["solar_abundance_tables_sha256"] == (
        "fed9946a5b8e01686a21a9ca04a24e408bfe4addba0ab10ad80c0f0c649d8f03"
    )
    assert metadata["solar_abundance_primary_source_location_verified"] is True


def test_grsa_matches_primary_photosphere_column_at_printed_precision():
    log_abundance = {
        "H": 12.00,
        "He": 10.93,
        "Li": 1.10,
        "Be": 1.40,
        "B": 2.55,
        "C": 8.52,
        "N": 7.92,
        "O": 8.83,
        "F": 4.56,
        "Ne": 8.08,
        "Na": 6.33,
        "Mg": 7.58,
        "Al": 6.47,
        "Si": 7.55,
        "P": 5.45,
        "S": 7.33,
        "Cl": 5.50,
        "Ar": 6.40,
        "K": 5.12,
        "Ca": 6.36,
        "Sc": 3.17,
        "Ti": 5.02,
        "V": 4.00,
        "Cr": 5.67,
        "Mn": 5.39,
        "Fe": 7.50,
        "Co": 4.92,
        "Ni": 6.25,
        "Cu": 4.21,
        "Zn": 4.60,
    }
    table = get_solar_abundance_table("grsa")

    assert set(table) == set(log_abundance)
    for element, dex in log_abundance.items():
        assert table[element] == pytest.approx(10.0 ** (dex - 12.0), rel=5.0e-3)

    metadata = solar_abundance_dataset_metadata("grsa")
    assert metadata["solar_abundance_source_location"] == "Table 1, Photosphere column"
    assert metadata["solar_abundance_primary_source_location_verified"] is True


def test_wilm_matches_primary_ism_column_and_explicit_missing_rule():
    log_abundance = {
        "H": 12.00,
        "He": 10.99,
        "C": 8.38,
        "N": 7.88,
        "O": 8.69,
        "Ne": 7.94,
        "Na": 6.16,
        "Mg": 7.40,
        "Al": 6.33,
        "Si": 7.27,
        "P": 5.42,
        "S": 7.09,
        "Cl": 5.12,
        "Ar": 6.41,
        "Ca": 6.20,
        "Ti": 4.81,
        "Cr": 5.51,
        "Mn": 5.34,
        "Fe": 7.43,
        "Co": 4.92,
        "Ni": 6.05,
    }
    omitted_elements = {"Li", "Be", "B", "F", "K", "Sc", "V", "Cu", "Zn"}
    table = get_solar_abundance_table("wilm")

    assert set(table) == set(log_abundance) | omitted_elements
    for element, dex in log_abundance.items():
        assert table[element] == pytest.approx(10.0 ** (dex - 12.0), rel=5.0e-3)
    assert all(math.isclose(table[element], 0.0, abs_tol=0.0) for element in omitted_elements)

    metadata = solar_abundance_dataset_metadata("wilm")
    assert metadata["solar_abundance_source_location"] == "Table 2, ISM column"
    assert metadata["solar_abundance_primary_source_location_verified"] is True


@pytest.mark.parametrize("name", ["aneb", "feld"])
def test_unverified_solar_abundance_tables_are_not_public(name: str):
    with pytest.raises(KeyError, match="Unknown solar abundance table"):
        get_solar_abundance_table(name)
    with pytest.raises(KeyError, match="Unknown solar abundance table"):
        solar_abundance_dataset_metadata(name)


def test_solar_abundance_primary_source_release_gate_is_explicit():
    validate_solar_abundance_release_provenance()
