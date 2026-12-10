from __future__ import annotations

import io
import threading

import numpy as np
import pytest

from iontenp.atomic_data import cli


def test_cli_help_exits_successfully(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])

    assert exc_info.value.code == 0
    assert "atomic-data" in capsys.readouterr().out


def test_cli_list_accepts_empty_registry(tmp_path, capsys):
    exit_code = cli.main(["atomic-data", "list", "--data-dir", str(tmp_path)])

    assert exit_code == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("flags", "components"),
    [
        ([], ("charge_state_rates", "ionization_potentials")),
        (["--cooling"], ["cooling_rates"]),
        (["--ionrec", "--cooling"], ["charge_state_rates", "cooling_rates"]),
        (["--ionpot"], ["ionization_potentials"]),
    ],
)
def test_cli_prepare_dispatches_arguments_without_loading_atomdb(
    monkeypatch, tmp_path, capsys, flags, components
):
    installed = tmp_path / "atomdb" / "3.1.3"
    captured: dict[str, object] = {}

    def fake_prepare_atomic_data(selector, *, components, data_dir, negative_rate_policy):
        print("Backend preparation diagnostic")
        captured.update(
            selector=selector,
            components=components,
            data_dir=data_dir,
            negative_rate_policy=negative_rate_policy,
        )
        return installed

    monkeypatch.setattr(cli, "prepare_atomic_data", fake_prepare_atomic_data)

    exit_code = cli.main(
        ["atomic-data", "prepare", "atomdb:3.1.3", "--data-dir", str(tmp_path), *flags]
    )

    assert exit_code == 0
    assert captured == {
        "selector": "atomdb:3.1.3",
        "components": components,
        "data_dir": tmp_path,
        "negative_rate_policy": "roundoff_zero",
    }
    output = capsys.readouterr()
    assert output.out.strip() == str(installed)
    assert "Backend preparation diagnostic" in output.err


@pytest.mark.parametrize("removed", ["--atomdb-version", "--with-cooling", "--multiple-ionization"])
def test_cli_prepare_rejects_removed_options(removed):
    with pytest.raises(SystemExit):
        cli.main(["atomic-data", "prepare", "atomdb:3.1.3", removed])


def test_cli_prepare_requires_a_source():
    with pytest.raises(SystemExit):
        cli.main(["atomic-data", "prepare"])


@pytest.mark.parametrize("selector", ["3.1.3", "spex:3.08.03", "atomdb:", "atomdb"])
def test_prepare_rejects_selector_without_atomdb_family(tmp_path, selector):
    with pytest.raises(ValueError, match="atomdb:X.Y.Z or atomdb:latest"):
        cli.prepare_atomic_data(selector, data_dir=tmp_path)


def test_parse_atomdb_selector_keeps_latest():
    assert cli.parse_atomdb_selector("atomdb:latest") == "latest"
    assert cli.parse_atomdb_selector("atomdb:3.1.3") == "3.1.3"


def test_cli_list_formats_validated_manifest(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        cli,
        "list_atomic_data",
        lambda *, data_dir: [
            {
                "database": {"family": "atomdb", "release": "3.1.3"},
                "components": [
                    {"name": "charge_state_rates"},
                    {"name": "cooling_rates"},
                    {"name": "ionization_potentials"},
                ],
            }
        ],
    )

    exit_code = cli.main(["atomic-data", "list", "--data-dir", str(tmp_path)])

    assert exit_code == 0
    output = capsys.readouterr()
    assert output.out == "atomdb:3.1.3\tionrec,ionpot,cooling\n"
    assert f"Atomic-data directory: {tmp_path}" in output.err


def test_cli_list_skips_corrupt_manifest_with_reason(tmp_path, capsys):
    version_dir = tmp_path / "atomdb" / "3.1.3"
    version_dir.mkdir(parents=True)
    (version_dir / "manifest.json").write_text("{not-json", encoding="utf-8")

    exit_code = cli.main(["atomic-data", "list", "--data-dir", str(tmp_path)])

    assert exit_code == 0
    output = capsys.readouterr()
    assert output.out == ""
    assert f"Skipping {version_dir}" in output.err
    assert "Cannot read atomic-data manifest" in output.err


def test_cli_prepare_reports_missing_atomdb_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("ATOMDB", raising=False)

    with pytest.raises(RuntimeError, match=r"\$ATOMDB|ATOMDB"):
        cli.main(["atomic-data", "prepare", "atomdb:3.1.3", "--data-dir", str(tmp_path)])


def test_prepare_rejects_unknown_package_version_before_atomdb_activation(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        cli,
        "resolve_atomdb_version",
        lambda *args, **kwargs: ("3.1.3", "3.1.3"),
    )
    monkeypatch.setattr(
        cli,
        "_installed_version",
        lambda name: "unknown" if name == "iontenp" else "1.1.0",
    )

    def reject_expensive_setup(*args, **kwargs):
        raise AssertionError("AtomDB activation must not run with unknown provenance")

    monkeypatch.setattr(cli, "prepare_atomdb_installation", reject_expensive_setup)

    with pytest.raises(RuntimeError, match="unknown package versions.*iontenp"):
        cli.prepare_atomic_data("atomdb:3.1.3", data_dir=tmp_path)


def test_prepare_refuses_existing_release_with_older_schema_before_generation(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cli, "resolve_atomdb_version", lambda *a, **k: ("3.1.3", "3.1.3"))
    monkeypatch.setattr(cli, "_installed_version", lambda name: "1.0.0")

    def reject_expensive_setup(*args, **kwargs):
        raise AssertionError("AtomDB activation must happen after the existing-record check")

    monkeypatch.setattr(cli, "prepare_atomdb_installation", reject_expensive_setup)
    version_dir = tmp_path / "atomdb" / "3.1.3"
    version_dir.mkdir(parents=True)
    (version_dir / "manifest.json").write_text('{"schema_version": 2}', encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version 2"):
        cli.prepare_atomic_data("atomdb:3.1.3", components=["cooling_rates"], data_dir=tmp_path)


@pytest.fixture
def fake_generators(monkeypatch):
    import iontenp.atomic_data.atomdb_transitions as atomdb_transitions
    import iontenp.atomic_data.cooling_rates as cooling_rates
    import iontenp.atomic_data.ionization_potential as ionization_potential
    import iontenp.atomic_data.official as official
    from iontenp.atomic_data.charge_transitions import ChargeTransitionRateTable
    from iontenp.atomic_data.cooling_rates import CoolingRateTable
    from iontenp.atomic_data.ionization_potential import IonizationPotentialTable

    calls: list[str] = []
    versions = {"iontenp": "1.2.3"}
    monkeypatch.setattr(cli, "resolve_atomdb_version", lambda *a, **k: ("3.1.3", "3.1.3"))
    monkeypatch.setattr(cli, "_installed_version", lambda name: versions.get(name, "1.2.3"))
    monkeypatch.setattr(cli, "prepare_atomdb_installation", lambda *args, **kwargs: None)
    monkeypatch.setattr(official, "default_atomic_data_elements", lambda: ("H",))

    def fake_rate_builder(*, atomdb_version, elements, metadata, negative_rate_policy):
        assert tuple(elements) == ("H",)
        assert negative_rate_policy == "roundoff_zero"
        calls.append("ionrec")
        return ChargeTransitionRateTable(
            te_grid_K=np.array([1.0e4, 1.0e5]),
            source_charge={"H": np.array([0])},
            destination_charge={"H": np.array([1])},
            ionization_cm3_s={"H": np.array([[1.0e-12], [2.0e-12]])},
            recombination_cm3_s={"H": np.array([[2.0e-12], [1.0e-12]])},
            metadata={
                **metadata,
                "database": {"family": "atomdb", "release": atomdb_version},
                "atomdb_version": atomdb_version,
            },
        )

    def fake_ionpot_builder(*, atomdb_version, elements, metadata):
        calls.append("ionpot")
        return IonizationPotentialTable(
            ionization_potential_erg_by_element={"H": np.array([2.0e-11])},
            atomdb_version=atomdb_version,
            metadata=metadata,
        )

    def fake_cooling_builder(*, atomdb_version, elements, metadata):
        calls.append("cooling")
        return CoolingRateTable(
            te_grid_keV=np.array([0.1, 1.0]),
            energy_edges_keV=np.array([0.01, 0.1, 1.0]),
            components={"total": {"H": np.ones((2, 2)) * 1.0e-23}},
            metadata={"atomdb_version": atomdb_version, **metadata},
        )

    monkeypatch.setattr(
        atomdb_transitions, "build_atomdb_charge_transition_table", fake_rate_builder
    )
    monkeypatch.setattr(
        ionization_potential, "build_atomdb_ionization_potential_table", fake_ionpot_builder
    )
    monkeypatch.setattr(
        cooling_rates, "build_default_bolometric_cooling_table", fake_cooling_builder
    )
    return calls, versions


def test_prepare_publishes_schema_3_record_with_per_table_generation(
    fake_generators, tmp_path, capsys
):
    from iontenp.atomic_data.registry import (
        ATOMIC_DATA_GENERATOR,
        read_atomic_data_manifest,
    )

    calls, _ = fake_generators
    installed = cli.prepare_atomic_data("atomdb:3.1.3", data_dir=tmp_path)
    output = capsys.readouterr()
    assert output.out == ""
    assert f"Atomic-data directory: {tmp_path}" in output.err
    for phase in (
        "Resolving AtomDB version",
        "Checking and preparing AtomDB installation",
        "Loading atomic-data generators",
        "Generating ionization/recombination rates",
        "Generating ionization potentials",
        "Validating and publishing atomic data",
    ):
        assert f"{phase}..." in output.err
        assert f"{phase}: completed (elapsed:" in output.err
    assert "radiative cooling" not in output.err
    assert f"Completed: {installed}" in output.err
    assert calls == ["ionrec", "ionpot"]
    assert installed == tmp_path / "atomdb" / "3.1.3"
    assert installed.stat().st_mode & 0o055  # not left private by mkdtemp
    manifest = read_atomic_data_manifest("3.1.3", data_dir=tmp_path)
    assert manifest["schema_version"] == 3
    assert manifest["database"] == {"family": "atomdb", "release": "3.1.3"}
    assert [c["name"] for c in manifest["components"]] == [
        "charge_state_rates",
        "ionization_potentials",
    ]
    assert all(
        c["generation"]["generator"] == ATOMIC_DATA_GENERATOR for c in manifest["components"]
    )
    assert sorted(p.name for p in installed.iterdir()) == [
        "charge_state_rates.npz",
        "ionization_potentials.npz",
        "manifest.json",
    ]


def test_prepare_adds_and_replaces_tables_without_touching_the_others(fake_generators, tmp_path):
    from iontenp.atomic_data.registry import read_atomic_data_manifest

    calls, versions = fake_generators
    cli.prepare_atomic_data("atomdb:3.1.3", data_dir=tmp_path)
    first = {
        c["name"]: c for c in read_atomic_data_manifest("3.1.3", data_dir=tmp_path)["components"]
    }

    versions["iontenp"] = "1.2.4"
    cli.prepare_atomic_data("atomdb:3.1.3", components=["cooling_rates"], data_dir=tmp_path)
    second = {
        c["name"]: c
        for c in read_atomic_data_manifest("3.1.3", data_dir=tmp_path, require=["cooling_rates"])[
            "components"
        ]
    }
    assert calls == ["ionrec", "ionpot", "cooling"]
    assert second["charge_state_rates"] == first["charge_state_rates"]
    assert second["ionization_potentials"] == first["ionization_potentials"]
    assert second["cooling_rates"]["generation"]["iontenp_version"] == "1.2.4"

    cli.prepare_atomic_data("atomdb:3.1.3", components=["charge_state_rates"], data_dir=tmp_path)
    third = {
        c["name"]: c for c in read_atomic_data_manifest("3.1.3", data_dir=tmp_path)["components"]
    }
    assert third["cooling_rates"] == second["cooling_rates"]
    assert third["ionization_potentials"] == first["ionization_potentials"]
    assert third["charge_state_rates"]["generation"]["iontenp_version"] == "1.2.4"
    assert not [p for p in (tmp_path / "atomdb").iterdir() if p.name.startswith(".3.1.3")]


def test_cli_list_reads_prepared_releases(fake_generators, tmp_path, capsys):
    cli.prepare_atomic_data("atomdb:3.1.3", data_dir=tmp_path)
    capsys.readouterr()

    assert cli.main(["atomic-data", "list", "--data-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "atomdb:3.1.3\tionrec,ionpot\n"


def test_progress_reports_elapsed_time_while_operation_is_running(monkeypatch):
    heartbeat_seen = threading.Event()

    class ProgressStream(io.StringIO):
        def write(self, message):
            result = super().write(message)
            if "still running" in message:
                heartbeat_seen.set()
            return result

    stream = ProgressStream()
    monkeypatch.setattr(cli.sys, "stderr", stream)
    monkeypatch.setattr(cli, "_PROGRESS_INTERVAL_SECONDS", 0.01)
    with cli._progress_phase("Slow preparation"):
        assert heartbeat_seen.wait(timeout=2), "No progress was reported during the operation"
    output = stream.getvalue()
    assert "Slow preparation..." in output
    assert "Slow preparation: still running (elapsed:" in output
    assert "Slow preparation: completed (elapsed:" in output


def test_progress_preserves_failure_and_does_not_report_completion(capsys):
    failure = ValueError("Generation failed")
    with pytest.raises(ValueError) as exc:
        with cli._progress_phase("Generating rates"):
            raise failure
    assert exc.value is failure
    output = capsys.readouterr()
    assert output.out == ""
    assert "Generating rates: failed (elapsed:" in output.err
    assert "completed" not in output.err
