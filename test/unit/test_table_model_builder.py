from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import iontenp
from iontenp.atomic_data import AtomicDatabaseIdentity
from iontenp.core import PlasmaComposition, get_element
from iontenp.evolution.entry import composition_beta_min, composition_from_arguments
from iontenp.spectral.models import ElementSpectrum, SnapshotSpectrum
from iontenp.table_model.builder import TableModelBuilder
from iontenp.table_model.grid import ParameterAxis, SnapshotParameterGrid
from iontenp.table_model.models import (
    GridPointSpectrumRecord,
    TableModelTemplate,
)


def _composition() -> PlasmaComposition:
    return composition_from_arguments(elements=("H", "He"), n_ion_cm3=1.0)


def _template() -> TableModelTemplate:
    composition = _composition()
    beta_min = composition_beta_min(composition)
    return TableModelTemplate(
        grid=SnapshotParameterGrid(
            v_shock=ParameterAxis("v_shock", np.asarray([1000.0, 2000.0], dtype=np.float64)),
            beta=ParameterAxis("beta", np.asarray([beta_min, 1.0], dtype=np.float64)),
            tau=ParameterAxis("tau", np.asarray([1.0, 2.0], dtype=np.float64)),
        ),
        energy_edges_keV=np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        elements=composition.elements,
        metadata={"beta_min": beta_min},
    )


NE_CM3 = 1.2


def _snapshot(tau_value: float) -> SimpleNamespace:
    """Stand-in for PlasmaSnapshot with the fields the builder reads."""
    return SimpleNamespace(
        tau_cm3_s=float(tau_value), ne_cm3=NE_CM3, density_cm3={"e": NE_CM3, "H": 1.0, "He": 0.1}
    )


def _spectrum_for_tau(template: TableModelTemplate, tau_value: float) -> SnapshotSpectrum:
    composition = PlasmaComposition(
        elements=template.elements,
        ion_densities_cm3=np.asarray([1.0, 0.1], dtype=np.float64),
    )
    h_scale, he_scale = NE_CM3 * 1.0, NE_CM3 * 0.1
    h = ElementSpectrum(
        element=get_element("H"),
        energy_edges_keV=np.asarray(template.energy_edges_keV, dtype=np.float64),
        continuum=h_scale * np.asarray([tau_value, tau_value + 1.0], dtype=np.float64),
        line=h_scale * np.asarray([10.0 * tau_value, 20.0 * tau_value], dtype=np.float64),
        pseudocontinuum=h_scale * np.asarray([1.0, 2.0], dtype=np.float64),
    )
    he = ElementSpectrum(
        element=get_element("He"),
        energy_edges_keV=np.asarray(template.energy_edges_keV, dtype=np.float64),
        continuum=he_scale * np.asarray([2.0 * tau_value, 2.0 * tau_value + 1.0], dtype=np.float64),
        line=he_scale * np.asarray([30.0 * tau_value, 40.0 * tau_value], dtype=np.float64),
        pseudocontinuum=he_scale * np.asarray([3.0, 4.0], dtype=np.float64),
    )
    return SnapshotSpectrum(
        composition=composition,
        energy_edges_keV=np.asarray(template.energy_edges_keV, dtype=np.float64),
        by_element={"H": h, "He": he},
        ne_cm3=NE_CM3,
        metadata={
            "backend": "pyatomdb",
            "thermal_broadening": False,
            "t_s": float(tau_value) / 10.0,
            "tau_cm3_s": float(tau_value),
            "ne_cm3": 1.2,
        },
    )


def test_builder_resolves_atomic_data_once_and_prepares_state_based_problems(monkeypatch):
    calls = []

    def fake_resolve(physics):
        calls.append(physics)
        return AtomicDatabaseIdentity(family="atomdb", release="3.1.3")

    monkeypatch.setattr("iontenp.table_model.builder._resolve_atomic_database", fake_resolve)
    builder = TableModelBuilder(
        template=_template(),
        composition=_composition(),
        t_span_s=(0.0, 10.0),
    )

    first = builder._prepare_problem(v_shock=1000.0, beta=0.1)
    second = builder._prepare_problem(v_shock=2000.0, beta=1.0)

    assert len(calls) == 1
    assert first.composition is first.initial.composition
    assert second.composition is second.initial.composition
    assert first.metadata["initial_state"]["v_shock_km_s"] == pytest.approx(1000.0)
    assert second.metadata["initial_state"]["beta_used"] == pytest.approx(1.0)


def test_iter_record_pairs_scopes_one_atomic_data_context_per_build(monkeypatch):
    template = _template()
    builder = TableModelBuilder(
        template=template,
        composition=_composition(),
        t_span_s=(0.0, 10.0),
    )
    identity = {
        "schema_version": 2,
        "database": {"family": "atomdb", "release": "3.1.3"},
    }
    events: list[str] = []

    class _FakeContext:
        database = AtomicDatabaseIdentity(family="atomdb", release="3.1.3")

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("exit")

    def fake_from_result_metadata(meta):
        assert meta["atomic_data_identity"] == identity
        events.append("create")
        return _FakeContext()

    class _FakeResult:
        tau_cm3_s = np.asarray([0.0, 2.0], dtype=np.float64)
        meta = {"atomic_data_identity": identity}

        def snapshot_at_tau(self, tau_cm3_s: float):
            return _snapshot(float(tau_cm3_s))

    def fake_synthesize_spectra(snapshots, energy_edges_keV, *, atomic_data, **kwargs):
        assert isinstance(atomic_data, _FakeContext)
        for snapshot in snapshots:
            events.append("synthesize")
            yield _spectrum_for_tau(template, float(snapshot.tau_cm3_s))

    monkeypatch.setattr(builder, "_prepare_problem", lambda **kwargs: kwargs)
    monkeypatch.setattr("iontenp.table_model.builder._evolve", lambda *a, **k: _FakeResult())
    monkeypatch.setattr(
        "iontenp.table_model.builder.SpectralAtomicData.from_result_metadata",
        fake_from_result_metadata,
    )
    monkeypatch.setattr("iontenp.table_model.builder._synthesize_spectra", fake_synthesize_spectra)

    assert len(list(builder.iter_record_pairs())) == 8
    assert events == ["create", "enter", *(["synthesize"] * 8), "exit"]

    events.clear()
    pairs = builder.iter_record_pairs()
    next(pairs)
    pairs.close()
    assert events == ["create", "enter", "synthesize", "exit"]


def test_iter_record_pairs_reuses_one_spectrum_per_grid_point(monkeypatch):
    template = _template()
    composition = _composition()
    builder = TableModelBuilder(
        emission_measure_convention="total_ion_squared",
        template=template,
        composition=composition,
        t_span_s=(0.0, 10.0),
    )

    calls: dict[str, list[object]] = {"prepare": [], "evolve": [], "spectrum": []}

    def fake_prepare_problem(*, v_shock, beta):
        calls["prepare"].append((v_shock, beta))
        return {"v_shock": v_shock, "beta": beta}

    class _FakeResult:
        def __init__(self):
            self.tau_cm3_s = np.asarray([0.0, 2.0], dtype=np.float64)
            self.meta = {
                "atomic_data_identity": {
                    "schema_version": 2,
                    "database": {"family": "atomdb", "release": "3.1.3"},
                    "components": [],
                    "calculation_content_sha256": "a" * 64,
                }
            }

        def snapshot_at_tau(self, tau_cm3_s: float):
            return _snapshot(float(tau_cm3_s))

    def fake_evolve(problem, t_span_s, **kwargs):
        calls["evolve"].append(
            (
                problem["v_shock"],
                problem["beta"],
                t_span_s,
                kwargs,
            )
        )
        return _FakeResult()

    def fake_synthesize_spectra(snapshots, energy_edges_keV, *, atomic_data, **kwargs):
        for snapshot in snapshots:
            tau_value = float(snapshot.tau_cm3_s)
            calls["spectrum"].append((tau_value, atomic_data.database.release))
            yield _spectrum_for_tau(template, tau_value)

    monkeypatch.setattr(builder, "_prepare_problem", fake_prepare_problem)
    monkeypatch.setattr("iontenp.table_model.builder._evolve", fake_evolve)
    monkeypatch.setattr("iontenp.table_model.builder._synthesize_spectra", fake_synthesize_spectra)

    pairs = list(builder.iter_record_pairs())

    assert len(calls["prepare"]) == 4
    assert len(calls["evolve"]) == 4
    assert len(calls["spectrum"]) == 8
    assert all(version == "3.1.3" for _tau, version in calls["spectrum"])
    assert len(pairs) == 8

    line_record, continuum_record = pairs[0]
    line_record.validate_against(template)
    continuum_record.validate_against(template)
    scale_h = 1.0e14 * (1.2 / 1.1) * (1.0 / 1.1)
    scale_he = 1.0e14 * (1.2 / 1.1) * (0.1 / 1.1)

    assert line_record.spectrum_kind == "line"
    assert continuum_record.spectrum_kind == "continuum"
    assert tuple(line_record.parameter_values.keys()) == ("v_shock", "beta", "tau")
    assert np.allclose(
        line_record.spectra_by_element[0],
        scale_h * np.asarray([11.0, 22.0]),
    )
    assert np.allclose(
        line_record.spectra_by_element[1],
        scale_he * np.asarray([33.0, 44.0]),
    )
    assert np.allclose(
        continuum_record.spectra_by_element[0],
        scale_h * np.asarray([1.0, 2.0]),
    )
    assert np.allclose(
        continuum_record.spectra_by_element[1],
        scale_he * np.asarray([2.0, 3.0]),
    )


def test_builder_passes_evolution_cache_options_to_evolve(monkeypatch):
    template = _template()
    composition = _composition()
    builder = TableModelBuilder(
        template=template,
        composition=composition,
        t_span_s=(0.0, 10.0),
        cache_dir=Path("/tmp/evolution_cache"),
    )

    monkeypatch.setattr(builder, "_prepare_problem", lambda **kwargs: kwargs)

    captured: dict[str, object] = {}

    class _FakeResult:
        tau_cm3_s = np.asarray([0.0, 2.0], dtype=np.float64)
        meta = {
            "result_id": "demo-result",
            "loaded_from": "/tmp/evolution_cache/demo.npz",
            "atomic_data_identity": {
                "schema_version": 2,
                "database": {"family": "atomdb", "release": "3.1.3"},
                "components": [],
                "calculation_content_sha256": "a" * 64,
            },
        }

        def snapshot_at_tau(self, tau_cm3_s: float):
            return _snapshot(float(tau_cm3_s))

    def fake_evolve(problem, t_span_s, **kwargs):
        captured["problem"] = problem
        captured["t_span_s"] = t_span_s
        captured["kwargs"] = kwargs
        return _FakeResult()

    monkeypatch.setattr("iontenp.table_model.builder._evolve", fake_evolve)
    monkeypatch.setattr(
        "iontenp.table_model.builder._synthesize_spectra",
        lambda snapshots, edges, **kwargs: (
            _spectrum_for_tau(template, float(snapshot.tau_cm3_s)) for snapshot in snapshots
        ),
    )

    next(builder.iter_record_pairs())

    kwargs = captured["kwargs"]
    assert "atomic_data" not in kwargs
    assert "t_eval_s" not in kwargs
    assert kwargs["cache_dir"] == Path("/tmp/evolution_cache")
    np.testing.assert_allclose(kwargs["tau_eval_cm3_s"], [1.0, 2.0])


@pytest.mark.parametrize(
    ("convention", "density_factor"),
    [
        ("total_ion_squared", (1.2 / 1.1) ** 2),
        ("apec_hydrogen", 1.2 / 1.0),
    ],
)
def test_eebrems_is_continuum_base_spectrum_with_emission_measure_scaling(
    convention,
    density_factor,
):
    template = _template()
    builder = TableModelBuilder(
        template=template,
        composition=_composition(),
        t_span_s=(0.0, 10.0),
        emission_measure_convention=convention,
        include_eebrems=True,
    )
    spectrum = replace(
        _spectrum_for_tau(template, 1.0),
        # Volume emissivity n_e^2 * kernel with the kernel [2, 4].
        electron_electron_bremsstrahlung=NE_CM3**2 * np.asarray([2.0, 4.0]),
    )
    parameter_values = {"v_shock": 1000.0, "beta": 0.1, "tau": 1.0}

    line = builder._record_from_spectrum(
        parameter_values=parameter_values,
        snapshot=_snapshot(1.0),
        spectrum=spectrum,
        spectrum_kind="line",
    )
    continuum = builder._record_from_spectrum(
        parameter_values=parameter_values,
        snapshot=_snapshot(1.0),
        spectrum=spectrum,
        spectrum_kind="continuum",
    )

    np.testing.assert_array_equal(line.base_spectrum, np.zeros(2))
    np.testing.assert_allclose(
        continuum.base_spectrum,
        1.0e14 * density_factor * np.asarray([2.0, 4.0]),
    )
    np.testing.assert_allclose(
        continuum.spectra_by_element,
        builder._spectra_matrix(
            snapshot=_snapshot(1.0),
            spectrum=spectrum,
            spectrum_kind="continuum",
        ),
    )


def test_apec_hydrogen_convention_scales_kernel_by_element_over_hydrogen():
    template = _template()
    builder = TableModelBuilder(
        template=template,
        composition=_composition(),
        t_span_s=(0.0, 10.0),
        emission_measure_convention="apec_hydrogen",
    )
    spectrum = _spectrum_for_tau(template, 1.0)

    matrix = builder._spectra_matrix(
        snapshot=_snapshot(1.0),
        spectrum=spectrum,
        spectrum_kind="continuum",
    )

    np.testing.assert_allclose(matrix[0], 1.0e14 * np.asarray([1.0, 2.0]))
    np.testing.assert_allclose(matrix[1], 1.0e13 * np.asarray([2.0, 3.0]))


def test_apec_hydrogen_convention_requires_hydrogen():
    composition = composition_from_arguments(elements=("O",), n_ion_cm3=1.0)
    beta_min = composition_beta_min(composition)
    template = TableModelTemplate(
        grid=SnapshotParameterGrid(
            v_shock=ParameterAxis("v_shock", np.asarray([1000.0], dtype=np.float64)),
            beta=ParameterAxis("beta", np.asarray([beta_min], dtype=np.float64)),
            tau=ParameterAxis("tau", np.asarray([1.0], dtype=np.float64)),
        ),
        energy_edges_keV=np.asarray([0.1, 0.2], dtype=np.float64),
        elements=composition.elements,
        metadata={"beta_min": beta_min},
    )
    builder = TableModelBuilder(
        template=template,
        composition=composition,
        t_span_s=(0.0, 10.0),
        emission_measure_convention="apec_hydrogen",
    )

    with pytest.raises(ValueError, match="requires H"):
        builder.validate()


def test_iter_record_pairs_raises_if_evolution_tau_range_is_too_short(monkeypatch):
    template = _template()
    composition = _composition()
    builder = TableModelBuilder(
        template=template,
        composition=composition,
        t_span_s=(0.0, 10.0),
    )

    monkeypatch.setattr(builder, "_prepare_problem", lambda **kwargs: kwargs)

    class _ShortResult:
        tau_cm3_s = np.asarray([0.0, 1.5], dtype=np.float64)

        def snapshot_at_tau(self, tau_cm3_s: float):
            return _snapshot(float(tau_cm3_s))

    monkeypatch.setattr(
        "iontenp.table_model.builder._evolve",
        lambda *args, **kwargs: _ShortResult(),
    )

    with pytest.raises(ValueError, match="does not reach the maximum tabulated tau"):
        next(builder.iter_record_pairs())


def test_write_tables_routes_two_record_streams(monkeypatch, tmp_path):
    template = _template()
    composition = _composition()
    builder = TableModelBuilder(
        emission_measure_convention="total_ion_squared",
        template=template,
        composition=composition,
        t_span_s=(0.0, 10.0),
    )

    line_record = GridPointSpectrumRecord(
        parameter_values={"v_shock": 1000.0, "beta": 0.1, "tau": 1.0},
        spectrum_kind="line",
        spectra_by_element=np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
    )
    cont_record = GridPointSpectrumRecord(
        parameter_values={"v_shock": 1000.0, "beta": 0.1, "tau": 1.0},
        spectrum_kind="continuum",
        spectra_by_element=np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64),
    )

    call_count = {"pairs": 0}

    def fake_iter_record_pairs(*, workers=None):
        call_count["pairs"] += 1
        yield (line_record, cont_record)

    monkeypatch.setattr(builder, "iter_record_pairs", fake_iter_record_pairs)

    class _FakeWriter:
        def __init__(self):
            self.calls: list[
                tuple[str, list[GridPointSpectrumRecord], str, TableModelTemplate]
            ] = []

        def write_table(
            self,
            *,
            template,
            records,
            output_dir,
            model_name,
            spectrum_kind,
            model_units=" ",
            overwrite=False,
        ):
            written_template = template
            del model_units, overwrite
            materialized = list(records)
            self.calls.append((spectrum_kind, materialized, model_name, written_template))
            suffix = "line" if spectrum_kind == "line" else "cont"
            return Path(output_dir) / f"{model_name}_{suffix}.mod"

    fake_writer = _FakeWriter()
    out = builder.write_tables(
        output_dir=tmp_path,
        model_name="demo",
        writer=fake_writer,
        overwrite=True,
    )

    assert tuple(out.keys()) == ("line", "continuum")
    assert out["line"].name == "demo_total_ion_squared_line.mod"
    assert out["continuum"].name == "demo_total_ion_squared_cont.mod"
    assert len(fake_writer.calls) == 2
    assert call_count["pairs"] == 1
    assert fake_writer.calls[0][0] == "line"
    assert fake_writer.calls[1][0] == "continuum"
    assert fake_writer.calls[0][1] == [line_record]
    assert fake_writer.calls[1][1] == [cont_record]
    written_template = fake_writer.calls[0][3]
    assert written_template.metadata["emission_measure_convention"] == "total_ion_squared"
    assert written_template.metadata["source_kernel_units"] == "photons cm^3 s^-1 bin^-1"
    assert "normalization_mode" not in written_template.metadata
    assert written_template.metadata["table_value_scale"] == 1.0e14
    assert written_template.metadata["additive_parameter_role"] == "element_emissivity_scale"
    assert written_template.metadata["element_scale_parameter_convention"] == "scale_<symbol>"
    assert written_template.metadata["abundance_fit_exact"] is False


def test_template_spectral_metadata_overrides_stale_user_metadata():
    template = replace(
        _template(),
        metadata={
            "spectral_backend": "stale",
            "include_eebrems": "wrong",
        },
    )
    builder = TableModelBuilder(
        emission_measure_convention="total_ion_squared",
        template=template,
        composition=_composition(),
        t_span_s=(0.0, 10.0),
    )

    output_template = builder.output_template()

    assert output_template.metadata["emission_measure_convention"] == "total_ion_squared"
    assert output_template.metadata["spectral_backend"] == "pyatomdb"
    assert output_template.metadata["include_eebrems"] is False


def test_builder_rejects_template_composition_mismatch():
    template = _template()
    builder = TableModelBuilder(
        template=template,
        composition=composition_from_arguments(elements=("H", "He", "O")),
        t_span_s=(0.0, 10.0),
    )
    with pytest.raises(ValueError, match="template.elements must match"):
        builder.validate()


def test_builder_shock_problem_matches_the_public_entry():
    from iontenp.evolution.problem import _composition_record

    builder = TableModelBuilder(
        template=_template(),
        composition=_composition(),
        t_span_s=(0.0, 10.0),
        composition_record=_composition_record(
            abundance_table="angr", abundance=None, n_ion_cm3=1.0
        ),
    )
    from_builder = builder._prepare_problem(v_shock=1000.0, beta=0.1)
    from_entry = iontenp.prepare_evolution_from_shock(
        elements=("H", "He"), n_ion_cm3=1.0, v_shock_km_s=1000.0, beta=0.1
    )

    assert from_builder.metadata["initial_state"] == from_entry.metadata["initial_state"]
    assert from_builder.metadata["initial_state"]["shock_jump_condition"] == (
        "strong_shock_mass_proportional"
    )
    np.testing.assert_array_equal(from_builder.initial.eps_erg_cm3, from_entry.initial.eps_erg_cm3)
    for symbol in ("H", "He"):
        np.testing.assert_array_equal(
            from_builder.initial.ion_fractions[symbol], from_entry.initial.ion_fractions[symbol]
        )


def _two_record_builder(monkeypatch):
    builder = TableModelBuilder(
        emission_measure_convention="total_ion_squared",
        template=_template(),
        composition=_composition(),
        t_span_s=(0.0, 10.0),
    )
    values = {"v_shock": 1000.0, "beta": 0.1, "tau": 1.0}
    pair = tuple(
        GridPointSpectrumRecord(
            parameter_values=values,
            spectrum_kind=kind,
            spectra_by_element=np.ones((2, 2), dtype=np.float64),
        )
        for kind in ("line", "continuum")
    )
    calls = {"pairs": 0}

    def fake_iter_record_pairs(*, workers=None):
        calls["pairs"] += 1
        yield pair

    monkeypatch.setattr(builder, "iter_record_pairs", fake_iter_record_pairs)
    return builder, calls


class _FileWriter:
    """Writes a text stub per table and can fail on one spectrum kind."""

    def __init__(self, fail_on=None):
        self.fail_on = fail_on

    def default_output_path(self, *, output_dir, model_name, spectrum_kind):
        suffix = "line" if spectrum_kind == "line" else "cont"
        return Path(output_dir) / f"{model_name}_{suffix}.mod"

    def write_table(self, *, template, records, output_dir, model_name, spectrum_kind, **kwargs):
        if spectrum_kind == self.fail_on:
            raise RuntimeError("validation failed")
        path = self.default_output_path(
            output_dir=output_dir, model_name=model_name, spectrum_kind=spectrum_kind
        )
        path.write_text("new", encoding="utf-8")
        return path


def test_write_tables_refuses_existing_output_before_evolution(monkeypatch, tmp_path):
    builder, calls = _two_record_builder(monkeypatch)
    existing = tmp_path / "demo_total_ion_squared_cont.mod"
    existing.write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        builder.write_tables(output_dir=tmp_path, model_name="demo", writer=_FileWriter())

    assert calls["pairs"] == 0
    assert existing.read_text(encoding="utf-8") == "old"


def test_write_tables_keeps_old_pair_when_second_table_fails(monkeypatch, tmp_path):
    builder, _ = _two_record_builder(monkeypatch)
    paths = [tmp_path / f"demo_total_ion_squared_{suffix}.mod" for suffix in ("line", "cont")]
    for path in paths:
        path.write_text("old", encoding="utf-8")

    with pytest.raises(RuntimeError, match="validation failed"):
        builder.write_tables(
            output_dir=tmp_path,
            model_name="demo",
            writer=_FileWriter(fail_on="continuum"),
            overwrite=True,
        )

    assert [path.read_text(encoding="utf-8") for path in paths] == ["old", "old"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in paths)

    out = builder.write_tables(
        output_dir=tmp_path, model_name="demo", writer=_FileWriter(), overwrite=True
    )
    assert out == {"line": paths[0], "continuum": paths[1]}
    assert [path.read_text(encoding="utf-8") for path in paths] == ["new", "new"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in paths)
