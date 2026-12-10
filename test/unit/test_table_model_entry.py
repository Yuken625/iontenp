from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from test_table_model_astropy import _records, _template

import iontenp
from iontenp.table_model.astropy import AstropyTableWriter
from iontenp.table_model.grid import ParameterAxis, SnapshotParameterGrid


@pytest.fixture
def captured(monkeypatch):
    store: dict[str, object] = {}

    def fake_write_tables(
        self, *, output_dir, model_name, writer=None, model_units=" ", overwrite=False, workers=None
    ):
        store["builder"] = self
        return {"line": Path(output_dir) / "l.mod", "continuum": Path(output_dir) / "c.mod"}

    monkeypatch.setattr("iontenp.table_model.api.TableModelBuilder.write_tables", fake_write_tables)
    return store


def _write(tmp_path, **kwargs):
    arguments = dict(
        model_name="demo",
        output_dir=tmp_path,
        elements=("H", "He"),
        n_ion_cm3=1.0,
        grid={"v_shock": np.array([1000.0, 2000.0]), "tau": np.array([1e9, 1e10, 1e11])},
        energy_edges_keV=np.array([0.1, 0.2, 0.3]),
        t_span_s=(0.0, 1e12),
    )
    arguments.update(kwargs)
    return iontenp.write_snapshot_table_model(**arguments)


def test_fixed_beta_builds_two_dimensional_grid(tmp_path, captured):
    result = _write(tmp_path)
    assert result.grid.parameter_names == ("v_shock", "tau")
    assert result.grid.shape() == (2, 3)
    expected = iontenp.beta_min(elements=("H", "He"))
    assert result.grid.fixed_beta == pytest.approx(expected)
    assert result.template.metadata["beta_requested"] == "min"
    assert result.template.metadata["parameter_interpolation_method"] == {"v_shock": 0, "tau": 1}
    builder = captured["builder"]
    assert list(builder.template.grid.beta_values) == [pytest.approx(expected)]


def test_beta_axis_and_interpolation_override(tmp_path, captured):
    beta_min = iontenp.beta_min(elements=("H", "He"))
    result = _write(
        tmp_path,
        grid={
            "v_shock": {"values": np.array([1000.0, 2000.0]), "interpolation": "log"},
            "beta": np.geomspace(beta_min, 1.0, 4),
            "tau": np.array([1e9, 1e10]),
        },
    )
    assert result.grid.parameter_names == ("v_shock", "beta", "tau")
    assert result.grid.shape() == (2, 4, 2)
    assert result.template.metadata["parameter_interpolation_method"] == {
        "v_shock": 1,
        "beta": 1,
        "tau": 1,
    }


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ({"tau": np.array([1e9])}, "v_shock"),
        (
            {"v_shock": np.array([1e3]), "tau": np.array([1e9]), "kT": np.array([1.0])},
            "Unknown grid",
        ),
        ({"v_shock": {"values": [1e3], "spacing": "log"}, "tau": np.array([1e9])}, "mapping"),
        ({"v_shock": np.array([2e3, 1e3]), "tau": np.array([1e9])}, "increasing"),
        ({"v_shock": np.array([1e3]), "tau": np.array([0.0, 1e9])}, "interpolated in log"),
    ],
)
def test_grid_is_validated(tmp_path, captured, grid, message):
    with pytest.raises(ValueError, match=message):
        _write(tmp_path, grid=grid)


def test_beta_given_twice_is_rejected(tmp_path, captured):
    with pytest.raises(ValueError, match="not both"):
        _write(
            tmp_path,
            grid={
                "v_shock": np.array([1e3]),
                "beta": np.array([0.01, 1.0]),
                "tau": np.array([1e9]),
            },
            beta=0.1,
        )


def test_hydrogen_free_plasma_requires_total_ion_convention(tmp_path, captured):
    with pytest.raises(ValueError, match="total_ion_squared"):
        _write(tmp_path, elements=("O", "Fe"))
    result = _write(tmp_path, elements=("O", "Fe"), emission_measure_convention="total_ion_squared")
    assert result.template.element_symbols == ("O", "Fe")


def test_stop_conditions_are_rejected_for_tables(tmp_path, captured):
    with pytest.raises(ValueError, match="not allowed"):
        _write(tmp_path, solver_options={"stop_below_electron_temperature_keV": 0.3})


def test_two_dimensional_table_round_trip_through_writer(tmp_path):
    base = _template()
    template = replace(
        base,
        grid=SnapshotParameterGrid(
            v_shock=base.grid.v_shock,
            beta=None,
            tau=ParameterAxis("tau", np.asarray([1e9, 1e10, 1e11])),
            fixed_beta=0.1,
        ),
    )
    records = _records(template)
    path = AstropyTableWriter().write_table(
        template=template,
        records=records,
        output_dir=tmp_path,
        model_name="flat",
        spectrum_kind="continuum",
        overwrite=True,
    )
    AstropyTableWriter().validate_written_table(
        path=path, template=template, records=records, model_name="flat", spectrum_kind="continuum"
    )
    with fits.open(path) as hdul:
        assert hdul[0].header["GRIDSHAP"] == "2,3"
        assert hdul[0].header["BETAFIX"] == pytest.approx(0.1)
        assert hdul["PARAMETERS"].header["NINTPARM"] == 2
        names = [str(name).strip() for name in hdul["PARAMETERS"].data["NAME"]]
        assert names[:2] == ["v_shock", "tau"]
        assert len(hdul["SPECTRA"].data) == 6


def test_public_table_build_writes_valid_two_dimensional_files(tmp_path):
    result = iontenp.write_snapshot_table_model(
        model_name="real",
        output_dir=tmp_path,
        elements=("H", "He", "O"),
        n_ion_cm3=1.0,
        grid={"v_shock": np.array([800.0, 1200.0]), "tau": np.array([1e10, 1e11])},
        energy_edges_keV=np.geomspace(0.3, 3.0, 11),
        t_span_s=(0.0, 2e11),
        cache_dir=tmp_path / "cache",
    )
    for path in result.output_paths.values():
        with fits.open(path) as hdul:
            assert hdul[0].header["GRIDSHAP"] == "2,2"
            assert hdul["PARAMETERS"].header["NINTPARM"] == 2
            assert np.all(np.isfinite(hdul["SPECTRA"].data["INTPSPEC"]))
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2


def test_linear_tau_axis_may_start_at_zero(tmp_path, captured):
    result = _write(
        tmp_path,
        grid={
            "v_shock": np.array([1e3]),
            "tau": {"values": np.array([0.0, 1e9]), "interpolation": "linear"},
        },
    )
    assert result.grid.tau.values[0] == 0.0
