from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from iontenp.atomic_data import (
    CoolingRateTable,
    evaluate_cooling_rate,
    load_cooling_rate_table,
    write_cooling_rate_table_npz,
)
from iontenp.atomic_data.cooling_rates import (
    BOLOMETRIC_COOLING_ENERGY_MAX_KEV,
    BOLOMETRIC_COOLING_ENERGY_MIN_KEV,
    COOLING_RATE_TABLE_KIND,
    COOLING_RATE_TABLE_TE_MAX_K,
    COOLING_RATE_TABLE_TE_MIN_K,
    K_PER_KEV,
    CoolingRateProvider,
    build_cooling_rate_table,
    build_default_bolometric_cooling_table,
    default_bolometric_cooling_elements,
    default_bolometric_cooling_energy_edges_keV,
    default_bolometric_cooling_temperature_grid_keV,
)
from iontenp.atomic_data.emissivity import ElementPhotonEmissivityKernel
from iontenp.core import ERG_PER_KEV


def _table() -> CoolingRateTable:
    te = np.asarray([1.0, 3.0], dtype=np.float64)
    edges = np.asarray([0.5, 1.0, 2.0], dtype=np.float64)
    continuum_h = np.asarray([[1.0, 3.0], [10.0, 30.0]], dtype=np.float64)
    line_h = np.asarray([[2.0, 4.0], [20.0, 40.0]], dtype=np.float64)
    pseudo_h = np.asarray([[0.5, 1.5], [5.0, 15.0]], dtype=np.float64)
    continuum_o = np.ones((9, 2), dtype=np.float64)
    line_o = np.full((9, 2), 2.0, dtype=np.float64)
    pseudo_o = np.full((9, 2), 3.0, dtype=np.float64)
    return CoolingRateTable(
        te_grid_keV=te,
        energy_edges_keV=edges,
        components={
            "continuum": {"H": continuum_h, "O": continuum_o},
            "line": {"H": line_h, "O": line_o},
            "pseudocontinuum": {"H": pseudo_h, "O": pseudo_o},
            "total": {
                "H": continuum_h + line_h + pseudo_h,
                "O": continuum_o + line_o + pseudo_o,
            },
        },
        metadata={"atomdb_version": "3.1.3", "units": "erg cm^3 s^-1"},
    )


def test_cooling_table_round_trips_npz(tmp_path):
    table = _table()
    path = write_cooling_rate_table_npz(table, tmp_path / "cooling.npz")

    loaded = load_cooling_rate_table(path)

    with np.load(path, allow_pickle=False) as npz:
        assert str(np.asarray(npz["kind"]).item()) == COOLING_RATE_TABLE_KIND
    assert loaded.element_symbols == ("H", "O")
    assert loaded.metadata["atomdb_version"] == "3.1.3"
    assert np.allclose(loaded.energy_edges_keV, [0.5, 1.0, 2.0])
    assert np.allclose(loaded.components["line"]["H"], table.components["line"]["H"])


def test_default_bolometric_cooling_grids_are_log_spaced_and_exact_at_edges():
    te = default_bolometric_cooling_temperature_grid_keV(121)
    edges = default_bolometric_cooling_energy_edges_keV(512)

    assert te[0] == pytest.approx(COOLING_RATE_TABLE_TE_MIN_K / K_PER_KEV)
    assert te[-1] == pytest.approx(COOLING_RATE_TABLE_TE_MAX_K / K_PER_KEV)
    assert edges[0] == pytest.approx(BOLOMETRIC_COOLING_ENERGY_MIN_KEV)
    assert edges[-1] == pytest.approx(BOLOMETRIC_COOLING_ENERGY_MAX_KEV)
    assert np.allclose(np.diff(np.log10(te)), np.diff(np.log10(te))[0])
    assert np.allclose(np.diff(np.log10(edges)), np.diff(np.log10(edges))[0])


def test_default_bolometric_cooling_elements_are_z_1_to_30():
    elements = default_bolometric_cooling_elements()

    assert elements[:5] == ("H", "He", "Li", "Be", "B")
    assert elements[-5:] == ("Fe", "Co", "Ni", "Cu", "Zn")
    assert len(elements) == 30


def test_cooling_table_rejects_wrong_npz_kind(tmp_path):
    table = _table()
    path = write_cooling_rate_table_npz(table, tmp_path / "cooling.npz")
    with np.load(path, allow_pickle=False) as npz:
        arrays = {key: np.asarray(npz[key]) for key in npz.files}
    arrays["kind"] = np.asarray("atomdb_charge_state_rate_table")
    wrong_path = tmp_path / "wrong_kind.npz"
    np.savez_compressed(wrong_path, **arrays)

    with pytest.raises(ValueError, match="Unsupported cooling-rate table kind"):
        load_cooling_rate_table(wrong_path)


def test_evaluate_cooling_rate_matches_weighted_sum():
    table = _table()

    value = evaluate_cooling_rate(
        table,
        te_keV=2.0,
        electron_density_cm3=4.0,
        ion_densities_cm3={"H": 2.0},
        ion_fractions={"H": np.asarray([0.25, 0.75], dtype=np.float64)},
    )

    interpolated = np.asarray([6.0, 60.0], dtype=np.float64)
    assert value == pytest.approx(4.0 * 2.0 * float(np.dot([0.25, 0.75], interpolated)))


def test_evaluate_cooling_rate_can_use_component():
    table = _table()

    value = evaluate_cooling_rate(
        table,
        te_keV=2.0,
        electron_density_cm3=1.0,
        ion_densities_cm3={"H": 1.0},
        ion_fractions={"H": np.asarray([1.0, 0.0], dtype=np.float64)},
        component="line",
    )

    assert value == pytest.approx(3.0)


def test_cooling_table_preserves_raw_nan_and_provider_reports_contributing_gap():
    raw_total = np.asarray([[1.0, 2.0], [np.nan, np.nan]], dtype=np.float64)
    table = CoolingRateTable(
        te_grid_keV=np.asarray([1.0, 2.0], dtype=np.float64),
        energy_edges_keV=np.asarray([0.5, 1.0], dtype=np.float64),
        components={"total": {"H": raw_total}},
    )
    provider = CoolingRateProvider(table)

    assert np.isnan(table.interpolate_element("H", 1.0)[1])
    assert provider.cooling_rate_erg_cm3_s(
        te_keV=1.0,
        electron_density_cm3=2.0,
        ion_densities_cm3={"H": 3.0},
        ion_fractions={"H": np.asarray([1.0, 0.0], dtype=np.float64)},
    ) == pytest.approx(6.0)
    with pytest.raises(ValueError, match="non-finite values for contributing charge states"):
        provider.cooling_rate_erg_cm3_s(
            te_keV=1.0,
            electron_density_cm3=2.0,
            ion_densities_cm3={"H": 3.0},
            ion_fractions={"H": np.asarray([0.0, 1.0], dtype=np.float64)},
        )


def test_cooling_table_temperature_policy_is_explicit():
    table = _table()

    with pytest.raises(ValueError, match="outside the cooling-rate table grid"):
        table.interpolate_element("H", 0.5)

    endpoint = table.interpolate_element("H", 0.5, temperature_policy="endpoint")

    assert np.allclose(endpoint, table.components["total"]["H"][:, 0])


def test_cooling_table_rejects_wrong_charge_state_shape():
    with pytest.raises(ValueError, match="must have shape"):
        CoolingRateTable(
            te_grid_keV=np.asarray([1.0], dtype=np.float64),
            energy_edges_keV=np.asarray([0.5, 1.0], dtype=np.float64),
            components={"total": {"O": np.zeros((8, 1), dtype=np.float64)}},
        )


def test_evaluate_cooling_rate_rejects_bad_fraction_shape():
    table = _table()

    with pytest.raises(ValueError, match="must have shape"):
        evaluate_cooling_rate(
            table,
            te_keV=1.0,
            electron_density_cm3=1.0,
            ion_densities_cm3={"H": 1.0},
            ion_fractions={"H": np.asarray([1.0, 0.0, 0.0], dtype=np.float64)},
        )


def test_build_cooling_table_assembles_ion_state_kernels(monkeypatch):
    calls: list[dict[str, object]] = []

    @contextmanager
    def fake_activation_context(self):
        del self
        yield

    def fake_evaluate(self, request):
        symbol = request.element_symbol
        charge_state = int(np.argmax(request.ion_fractions))
        te = float(request.electron_temperature_keV)
        edges = np.asarray(request.energy_edges_keV, dtype=np.float64)
        scale = charge_state + te
        calls.append(
            {
                "symbol": symbol,
                "charge_state": charge_state,
                "te_keV": te,
                "session_include_eebrems": self.session_manager.include_eebrems,
            }
        )
        return ElementPhotonEmissivityKernel(
            element_symbol=symbol,
            energy_edges_keV=edges,
            total=scale * np.asarray([9.0, 12.0], dtype=np.float64),
            continuum=scale * np.asarray([1.0, 2.0], dtype=np.float64),
            line=scale * np.asarray([3.0, 4.0], dtype=np.float64),
            pseudocontinuum=scale * np.asarray([5.0, 6.0], dtype=np.float64),
            metadata={"backend": "fake"},
        )

    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.emissivity."
        "PyAtomDBPhotonEmissivityProvider.activation_context",
        fake_activation_context,
    )
    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.emissivity."
        "PyAtomDBPhotonEmissivityProvider.evaluate_element_photon_emissivity_activated",
        fake_evaluate,
    )

    table = build_cooling_rate_table(
        atomdb_version="3.1.3",
        elements=("H",),
        te_grid_keV=np.asarray([1.0, 2.0], dtype=np.float64),
        energy_edges_keV=np.asarray([1.0, 2.0, 4.0], dtype=np.float64),
    )

    centers_keV = np.asarray([1.5, 3.0], dtype=np.float64)
    state_temperature_scale = np.asarray([[1.0, 2.0], [2.0, 3.0]], dtype=np.float64)
    photon_components = {
        "continuum": np.asarray([1.0, 2.0], dtype=np.float64),
        "line": np.asarray([3.0, 4.0], dtype=np.float64),
        "pseudocontinuum": np.asarray([5.0, 6.0], dtype=np.float64),
    }
    expected = {
        component: state_temperature_scale
        * float(np.dot(values_per_bin, centers_keV))
        * ERG_PER_KEV
        for component, values_per_bin in photon_components.items()
    }
    expected["total"] = expected["continuum"] + expected["line"] + expected["pseudocontinuum"]

    for component, values in expected.items():
        np.testing.assert_allclose(
            table.components[component]["H"],
            values,
            rtol=1.0e-15,
            atol=0.0,
        )
    assert [(call["symbol"], call["charge_state"], call["te_keV"]) for call in calls] == [
        ("H", 0, 1.0),
        ("H", 0, 2.0),
        ("H", 1, 1.0),
        ("H", 1, 2.0),
    ]
    for call in calls:
        assert call["session_include_eebrems"] is False
    assert table.metadata["kind"] == COOLING_RATE_TABLE_KIND
    assert table.metadata["kernel_units"] == "erg cm^3 s^-1"
    assert table.metadata["raw_nan_policy"] == "preserve"
    assert table.metadata["runtime_missing_kernel_policy"] == "raise_if_contributing"


def test_build_cooling_table_preserves_unsupported_eebrems_failure():
    with pytest.raises(ValueError, match="include_eebrems=True is not supported"):
        build_cooling_rate_table(
            atomdb_version="3.1.3",
            elements=("H",),
            te_grid_keV=np.asarray([1.0], dtype=np.float64),
            energy_edges_keV=np.asarray([1.0, 2.0], dtype=np.float64),
            include_eebrems=True,
        )


def test_build_default_bolometric_cooling_table_records_generation_contract(monkeypatch):
    @contextmanager
    def fake_activation_context(self):
        del self
        yield

    def fake_evaluate(self, request):
        del self
        symbol = request.element_symbol
        edges = np.asarray(request.energy_edges_keV, dtype=np.float64)
        return ElementPhotonEmissivityKernel(
            element_symbol=symbol,
            energy_edges_keV=edges,
            total=np.asarray([6.0], dtype=np.float64),
            continuum=np.asarray([1.0], dtype=np.float64),
            line=np.asarray([2.0], dtype=np.float64),
            pseudocontinuum=np.asarray([3.0], dtype=np.float64),
            metadata={"backend": "fake"},
        )

    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.emissivity."
        "PyAtomDBPhotonEmissivityProvider.activation_context",
        fake_activation_context,
    )
    monkeypatch.setattr(
        "iontenp.atomic_data.pyatomdb.emissivity."
        "PyAtomDBPhotonEmissivityProvider.evaluate_element_photon_emissivity_activated",
        fake_evaluate,
    )

    table = build_default_bolometric_cooling_table(
        atomdb_version="3.1.3",
        elements=("H",),
        n_temperature=2,
        n_energy_edges=2,
        metadata={"validation": "unit"},
    )

    assert table.element_symbols == ("H",)
    assert table.metadata["artefact_role"] == "evolution_radiative_cooling_source"
    assert table.metadata["energy_band_kind"] == "bolometric_equivalent"
    assert table.metadata["temperature_grid_kind"] == "standard_1e4_1e9_K"
    assert table.metadata["energy_grid_kind"] == "wide_1e-5_1e3_keV"
    assert table.metadata["validation"] == "unit"
    assert table.te_grid_keV.shape == (2,)
    assert table.energy_edges_keV.shape == (2,)
