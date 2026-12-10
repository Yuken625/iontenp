from __future__ import annotations

import numpy as np
import pytest

import iontenp
from iontenp.table_model.parallel_settings import ParallelWorkers, parallel_workers_from_argument

_KW = dict(
    elements=("H", "He", "O"),
    n_ion_cm3=1.0,
    grid={"v_shock": np.array([800.0, 1200.0, 1600.0]), "tau": np.geomspace(1.0e9, 1.0e11, 3)},
    energy_edges_keV=np.geomspace(0.3, 3.0, 31),
    t_span_s=(0.0, 2.0e11),
)


def test_workers_argument_translation():
    assert parallel_workers_from_argument(None) is None
    assert parallel_workers_from_argument(3) == ParallelWorkers(evolution=3, spectra=1)
    assert parallel_workers_from_argument({"evolution": 4, "spectra": 2}) == ParallelWorkers(4, 2)
    assert parallel_workers_from_argument({"evolution": 2}) == ParallelWorkers(2, 1)
    for bad in (0, -1, {"evolution": 0}, {"evolution": 2, "spectra": 0}, {"evolution": 1.5}):
        with pytest.raises(ValueError):
            parallel_workers_from_argument(bad)
    with pytest.raises(ValueError, match="Unknown"):
        parallel_workers_from_argument({"evolution": 2, "threads": 1})
    with pytest.raises(ValueError, match="evolution"):
        parallel_workers_from_argument({"spectra": 2})
    for bad in (True, 2.0, "2"):
        with pytest.raises(TypeError):
            parallel_workers_from_argument(bad)


def _table_values(model) -> dict[str, dict[str, np.ndarray]]:
    from astropy.io import fits

    out = {}
    for kind, path in model.output_paths.items():
        with fits.open(path) as hdus:
            spectra = hdus["SPECTRA"].data
            out[kind] = {name: np.array(spectra[name]) for name in spectra.dtype.names}
    return out


def test_parallel_build_writes_the_serial_rows_in_the_serial_order(tmp_path):
    serial = iontenp.write_snapshot_table_model(
        model_name="t", output_dir=tmp_path / "serial", **_KW
    )
    parallel = iontenp.write_snapshot_table_model(
        model_name="t",
        output_dir=tmp_path / "parallel",
        workers={"evolution": 2, "spectra": 1},
        **_KW,
    )

    expected = _table_values(serial)
    got = _table_values(parallel)
    for kind in ("line", "continuum"):
        np.testing.assert_array_equal(got[kind]["PARAMVAL"], expected[kind]["PARAMVAL"])
        for name, values in expected[kind].items():
            # Equal bit for bit to a serial build with one BLAS thread; the
            # test process may use more threads, which changes solver roundoff.
            np.testing.assert_allclose(got[kind][name], values, rtol=1e-5, atol=0.0)


def test_parallel_build_failure_names_the_row_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="does not reach the requested tau") as info:
        iontenp.write_snapshot_table_model(
            model_name="t",
            output_dir=tmp_path,
            workers=2,
            **{**_KW, "t_span_s": (0.0, 1.0e9)},
        )
    assert any("v_shock=800.0" in note for note in getattr(info.value, "__notes__", []))
    assert not list(tmp_path.glob("*.mod"))


@pytest.fixture
def fresh_rate_caches(monkeypatch):
    """Give the test empty rate caches; monkeypatch restores the real ones after."""
    from collections import OrderedDict

    from iontenp.evolution import charge_state_rates

    monkeypatch.setattr(charge_state_rates, "_PROVIDERS", OrderedDict())
    monkeypatch.setattr(charge_state_rates, "_PRELOADED", {})

    def clear() -> None:
        charge_state_rates._PROVIDERS.clear()
        charge_state_rates._PRELOADED.clear()

    return clear


def test_memory_mapped_joined_rates_are_used_and_change_nothing(tmp_path, fresh_rate_caches):
    from iontenp.evolution.atomic_data import load_evolution_atomic_data
    from iontenp.evolution.charge_state_rates import shared_rate_provider
    from iontenp.table_model import parallel
    from iontenp.table_model.builder import TableModelBuilder  # noqa: F401  (import check)

    problem = iontenp.prepare_evolution_from_shock(
        elements=_KW["elements"], n_ion_cm3=1.0, v_shock_km_s=1000.0
    )
    taus = np.geomspace(1.0e9, 1.0e11, 3)
    reference = iontenp.evolve(problem, t_span_s=(0.0, 2.0e11), tau_eval_cm3_s=taus)

    class _Builder:
        composition = problem.composition
        physics = problem.physics
        _resolved_plasma_setup = (None, problem.atomic_database)

    parallel._init_worker(_Builder())
    try:
        fresh_rate_caches()
        descriptor = parallel._export_joined_rates(str(tmp_path))
        data = load_evolution_atomic_data(problem.atomic_database.release)
        provider = shared_rate_provider(data.charge_state_rate_table, multiple_ionization=False)
        rates = provider.concatenated_rates(problem.composition.element_symbols)
        assert isinstance(rates.values, np.memmap) and not rates.values.flags.writeable
        assert descriptor["key"] == provider.preloaded_key(problem.composition.element_symbols)

        mapped = iontenp.evolve(problem, t_span_s=(0.0, 2.0e11), tau_eval_cm3_s=taus)
        for element in problem.composition.element_symbols:
            np.testing.assert_array_equal(
                mapped.ion_fractions[element], reference.ion_fractions[element]
            )
    finally:
        parallel._STATE.stack.close()
