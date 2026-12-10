from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import iontenp


def test_write_snapshot_table_model_hides_template_and_builder(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_write_tables(
        self, *, output_dir, model_name, writer=None, model_units=" ", overwrite=False, workers=None
    ):
        del writer, model_units, overwrite
        captured["builder"] = self
        return {
            "line": Path(output_dir) / f"{model_name}_line.mod",
            "continuum": Path(output_dir) / f"{model_name}_cont.mod",
        }

    monkeypatch.setattr("iontenp.table_model.api.TableModelBuilder.write_tables", fake_write_tables)
    beta_min = iontenp.beta_min(elements=("H", "He"))
    result = iontenp.write_snapshot_table_model(
        model_name="demo",
        output_dir=tmp_path,
        elements=("H", "He"),
        n_ion_cm3=1.0,
        grid={
            "v_shock": [1000.0, 2000.0],
            "beta": np.geomspace(beta_min, 1.0, 3),
            "tau": [1.0e9, 1.0e10],
        },
        energy_edges_keV=[0.1, 0.2, 0.3],
        t_span_s=(0.0, 1.0e10),
        cache_dir=tmp_path / "cache",
        overwrite=True,
    )

    builder = captured["builder"]
    assert result.grid.shape() == (2, 3, 2)
    assert result.beta_min == pytest.approx(beta_min)
    # The returned template is the one written to both tables, for every backend.
    assert result.template.grid is builder.template.grid
    assert result.template.metadata == builder.output_template().metadata
    assert result.template.metadata["spectral_backend"] == "pyatomdb"
    assert result.template.metadata["include_eebrems"] is False
    assert builder.composition.element_symbols == ("H", "He")
    assert builder.cache_dir == tmp_path / "cache"
    assert builder.emission_measure_convention == "apec_hydrogen"
    assert result.template.metadata["physics"]["atomic_data"] == "atomdb:3.1.3"


def test_write_snapshot_table_model_rejects_bad_arguments(tmp_path):
    common = dict(
        model_name="demo",
        output_dir=tmp_path,
        elements=("H", "He"),
        n_ion_cm3=1.0,
        energy_edges_keV=[0.1, 0.2],
        t_span_s=(0.0, 1.0e10),
    )
    grid = {"v_shock": [1000.0], "tau": [1.0e9]}
    with pytest.raises(ValueError, match="emission_measure_convention"):
        iontenp.write_snapshot_table_model(
            **common,
            grid=grid,
            emission_measure_convention="bad",  # type: ignore[arg-type]
        )
    beta_min = iontenp.beta_min(elements=("H", "He"))
    with pytest.raises(ValueError, match="beta must lie in"):
        iontenp.write_snapshot_table_model(**common, grid=grid, beta=0.5 * beta_min)
    with pytest.raises(ValueError, match="beta must lie in"):
        iontenp.write_snapshot_table_model(**common, grid={**grid, "beta": [0.5 * beta_min, 1.0]})
