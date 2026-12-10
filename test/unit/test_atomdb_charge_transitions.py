"""Edge, extrapolation-record and prepare tests with a synthetic AtomDB, without a download."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from iontenp.atomic_data import atomdb_transitions as full
from iontenp.atomic_data import cli
from iontenp.atomic_data.charge_transitions import (
    load_charge_transition_table,
    write_charge_transition_table,
)
from iontenp.atomic_data.ionization_potential import IonizationPotentialTable


@pytest.fixture
def fake_atomdb(monkeypatch, tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    (root / "filemap_v3.1.3").write_text("test filemap")
    paths = {}
    for q in range(2):
        rows = [("CI", q + 1, q + 2), ("RR", q + 2, q + 1), ("DR", q + 2, q + 1)]
        if q == 0:
            rows += [("CI", 1, 3)]
        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="TR_TYPE", format="2A", array=[r[0] for r in rows]),
                fits.Column(name="ION_INIT", format="J", array=[r[1] for r in rows]),
                fits.Column(name="ION_FINAL", format="J", array=[r[2] for r in rows]),
                fits.Column(name="PAR_TYPE", format="J", array=[53] * len(rows)),
                fits.Column(name="RATE_REF", format="16A", array=["test reference"] * len(rows)),
            ]
        )
        hdu.header["ELEMENT"], hdu.header["ION_STAT"] = 2, q
        for kind in ("IR", "LV"):
            path = root / f"He_{q + 1}_{kind}.fits"
            fits.HDUList([fits.PrimaryHDU(), hdu.copy()]).writeto(path)
            paths[2, q + 1, kind] = path
    calls = []

    def get_data(z, z1, kind, *, offline, **kwargs):
        assert offline is True
        path = paths.get((z, z1, kind))
        value = fits.open(path) if path else False
        kwargs["datacache"].setdefault("data", {}).setdefault(z, {}).setdefault(z1, {})[kind] = (
            value
        )
        return value

    def rates(*, Te_in, Z, z1, datacache, extrap, **kwargs):
        irdat_in = datacache["data"][Z][z1]["IR"]
        assert kwargs["separate"] and kwargs["multiion"]
        assert kwargs["Te_unit"] == "K"
        q = irdat_in[1].header["ION_STAT"]
        calls.append((q, extrap))
        one = np.ones_like(Te_in) * 1e-10
        rr, dr = one * 4, one * 5
        if not extrap:
            # Synthetic fit limit: RR and DR fits end below 1e8 K.
            rr, dr = np.where(Te_in > 1e8, np.nan, rr), np.where(Te_in > 1e8, np.nan, dr)
        return one * (q + 1), one * 0, rr, dr, ({2: one * 3} if q == 0 else {})

    backend = SimpleNamespace(
        get_data=get_data,
        get_ionrec_rate=rates,
        get_filemap_file=lambda kind, z, z1, **kw: str(paths.get((z, z1, kind), "")),
    )
    monkeypatch.setitem(sys.modules, "pyatomdb", SimpleNamespace(atomdb=backend))
    monkeypatch.setattr(full, "activated_atomdb_version", lambda *a, **k: nullcontext())
    monkeypatch.setattr(full, "resolve_atomdb_root", lambda: root)
    monkeypatch.setattr(full, "version", lambda name: "1.1.0")
    return backend, paths, calls


def build(tmp_path, **kwargs):
    return full.build_atomdb_charge_transition_table(
        atomdb_version="3.1.3", elements=["He"], te_grid_K=[1e4, 1e9], **kwargs
    )


def test_standard_components_edges_recombination_and_identity(fake_atomdb, tmp_path):
    table = build(tmp_path)
    np.testing.assert_array_equal(table.source_charge["He"], [0, 0, 1])
    np.testing.assert_array_equal(table.destination_charge["He"], [1, 2, 2])
    np.testing.assert_allclose(table.ionization_cm3_s["He"][0], [1e-10, 3e-10, 2e-10])
    np.testing.assert_allclose(table.recombination_cm3_s["He"][0], [9e-10, 9e-10])
    adjacent = table.single_ionization_table()
    assert adjacent.atomdb_version == "3.1.3"
    assert adjacent.database == table.database
    np.testing.assert_allclose(adjacent.ionization_cm3_s["He"][0], [1e-10, 2e-10])
    # Above the synthetic fit limit the extrapolated value is kept and recorded.
    np.testing.assert_allclose(table.recombination_cm3_s["He"][1], [9e-10, 9e-10])
    assert table.metadata["extrapolated_rates"]["He"] == [
        {
            "process": "recombination",
            "source_charge": q + 1,
            "destination_charge": q,
            "extrapolated_K": [[1e9, 1e9]],
        }
        for q in range(2)
    ]
    assert adjacent.metadata["extrapolated_rates"] == table.metadata["extrapolated_rates"]
    path = write_charge_transition_table(table, tmp_path / "rates.npz")
    loaded = load_charge_transition_table(path)
    assert loaded.component_identity() == table.component_identity()
    assert (
        replace(
            table, metadata={**table.metadata, "database": {"family": "spex", "release": "3.08.03"}}
        ).content_digest()
        != table.content_digest()
    )
    # A zero fit with a record and a process without a record are distinguished.
    ea = [r for r in table.metadata["component_inventory"]["He"] if r["process"] == "EA"]
    assert all(r["status"] == "not_recorded" for r in ea)
    assert len(table.metadata["input_sha256"]) == 5
    with pytest.raises(FileExistsError):
        write_charge_transition_table(table, path)


@pytest.mark.parametrize("failure", ["missing", "nan", "negative", "inventory"])
def test_failed_acquisition_is_never_silently_zero(fake_atomdb, tmp_path, failure):
    backend, paths, _ = fake_atomdb
    original = backend.get_ionrec_rate
    if failure == "missing":
        paths.pop((2, 1, "IR"))
    else:

        def bad(**kwargs):
            values = list(original(**kwargs))
            if failure == "inventory":
                values[4] = {}
            else:
                values[0][:] = np.nan if failure == "nan" else -1
            return tuple(values)

        backend.get_ionrec_rate = bad
    with pytest.raises((ValueError, FileNotFoundError)):
        build(tmp_path)


def test_extrapolated_intervals_are_grid_runs():
    grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert full.extrapolated_intervals_K(grid, [False, True, True, False, True], label="test") == [
        [2.0, 3.0],
        [5.0, 5.0],
    ]
    assert full.extrapolated_intervals_K(grid, [False] * 5, label="test") == []
    with pytest.raises(ValueError, match="mask shape"):
        full.extrapolated_intervals_K(grid, [True], label="test")


def test_cli_prepare_list_and_evolve_roundtrip(fake_atomdb, tmp_path, monkeypatch, capsys):
    from iontenp.atomic_data import ionization_potential, official

    monkeypatch.setattr(cli, "resolve_atomdb_version", lambda *a, **k: ("3.1.3", "3.1.3"))
    monkeypatch.setattr(cli, "prepare_atomdb_installation", lambda *a: None)
    monkeypatch.setattr(cli, "_installed_version", lambda name: "1.1.0")
    monkeypatch.setattr(official, "default_atomic_data_elements", lambda: ("He",))
    original = full.build_atomdb_charge_transition_table
    monkeypatch.setattr(
        full, "build_atomdb_charge_transition_table", lambda **kw: original(n_temperature=2, **kw)
    )
    monkeypatch.setattr(
        ionization_potential,
        "build_atomdb_ionization_potential_table",
        lambda **kw: IonizationPotentialTable(
            {"He": np.array([1e-11, 2e-11])},
            atomdb_version="3.1.3",
            metadata=kw["metadata"],
        ),
    )
    root = tmp_path / "data"
    assert cli.main(["atomic-data", "prepare", "atomdb:3.1.3", "--data-dir", str(root)]) == 0
    installed = root / "atomdb" / "3.1.3"
    assert sorted(p.name for p in installed.iterdir()) == [
        "charge_state_rates.npz",
        "ionization_potentials.npz",
        "manifest.json",
    ]
    bundle = full.load_atomdb_charge_transition_bundle(atomdb_version="3.1.3", data_dir=root)
    assert bundle.charge_state_rate_table.database == bundle.ionization_potential_table.database
    from iontenp.evolution.atomic_data import EvolutionAtomicData, load_evolution_atomic_data

    resolved = load_evolution_atomic_data("3.1.3", data_dir=root)
    assert resolved.charge_state_rate_table.component_identity() == (
        bundle.charge_state_rate_table.component_identity()
    )
    external = EvolutionAtomicData.from_paths(
        installed / "charge_state_rates.npz", installed / "ionization_potentials.npz"
    )
    assert resolved.content_digest() == external.content_digest()
    # Both single and multiple ionization read the same prepared table through
    # the public evolution API.
    from iontenp.core import get_element
    from iontenp.core.plasma import PlasmaComposition, make_plasma_state_from_temperatures
    from iontenp.evolution import PhysicsOptions, evolve
    from iontenp.evolution.problem import _prepare_problem

    monkeypatch.setenv("IONTENP_DATA_DIR", str(root))
    initial = make_plasma_state_from_temperatures(
        composition=PlasmaComposition(
            elements=(get_element("He"),), ion_densities_cm3=np.array([1.0])
        ),
        ion_fractions={"He": np.array([0.2, 0.3, 0.5])},
        kt_keV={"e": 1.5, "He": 1.5},
    )
    for multiple_ionization in (False, True):
        problem = _prepare_problem(
            initial=initial,
            physics=PhysicsOptions(
                atomic_data="atomdb:3.1.3",
                electron_energy_losses="none",
                multiple_ionization=multiple_ionization,
            ),
        )
        # On this 2-point grid the 1e9 K point is extrapolated, so every Te
        # above 1e4 K interpolates towards an extrapolated value.
        with pytest.warns(UserWarning, match="extrapolated rate"):
            result = evolve(problem, t_span_s=(0.0, 1e7), t_eval_s=np.array([0.0, 1e7]))
        assert result.meta["physics"]["multiple_ionization"] is multiple_ionization
        ions = result.meta["extrapolated_rates"]["ions"]
        assert {(r["element"], r["source_charge"]) for r in ions} == {("He", 1), ("He", 2)}
        assert all(r["temperature_range_K"] == [1e4, None] for r in ions)
        np.testing.assert_allclose(result.ion_fractions["He"].sum(axis=1), 1.0, atol=1e-9)
    with pytest.raises(FileNotFoundError, match="prepare atomdb:3.1.3 --cooling`"):
        load_evolution_atomic_data("3.1.3", data_dir=root, require_cooling=True)
    capsys.readouterr()
    assert cli.main(["atomic-data", "list", "--data-dir", str(root)]) == 0
    assert capsys.readouterr().out == "atomdb:3.1.3\tionrec,ionpot\n"


def test_roundoff_policy_zeroes_and_records_roundoff_negatives(fake_atomdb, tmp_path):
    backend, _, _ = fake_atomdb
    original = backend.get_ionrec_rate

    def tiny_negative(**kwargs):
        result = original(**kwargs)
        if 2 in result[4]:
            result[4][2][0] = -1e-200
        return result

    backend.get_ionrec_rate = tiny_negative
    with pytest.raises(ValueError, match="Negative AtomDB"):
        build(tmp_path, negative_rate_policy="raise")
    table = build(tmp_path)  # roundoff_zero is the default
    assert table.ionization_cm3_s["He"][0, 1] == 0
    correction = table.metadata["component_inventory"]["He"][4]["negative_rate_correction"]
    assert correction["negative_count"] == 1
    assert correction["max_abs_change_cm3_s"] == 1e-200
    assert correction["roundoff_threshold_cm3_s"] == np.finfo(float).eps * 3e-10


def test_roundoff_policy_rejects_material_negative_values():
    with pytest.raises(ValueError, match="Negative AtomDB"):
        full._finite_component_rate([-1e-10, 1e-10], negative_rate_policy="roundoff_zero")


def test_filemap_listed_missing_lv_is_rejected(fake_atomdb, tmp_path):
    _, paths, _ = fake_atomdb
    paths[2, 1, "LV"] = tmp_path / "not-installed.fits"
    with pytest.raises(FileNotFoundError):
        build(tmp_path)


def test_recorded_zero_is_distinct_from_unrecorded_process(fake_atomdb, tmp_path):
    backend, _, _ = fake_atomdb
    original = backend.get_ionrec_rate

    def zero(**kwargs):
        result = original(**kwargs)
        result[0][0] = 0
        return result

    backend.get_ionrec_rate = zero
    table = build(tmp_path)
    assert table.ionization_cm3_s["He"][0, 0] == 0
    record = table.metadata["component_inventory"]["He"][0]
    assert record["process"] == "CI" and record["status"] == "recorded"
    assert table.metadata["component_inventory"]["He"][1]["status"] == "not_recorded"
