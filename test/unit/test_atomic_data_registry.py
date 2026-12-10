from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from iontenp.atomic_data import registry
from iontenp.atomic_data.charge_transitions import (
    ChargeTransitionRateTable,
    write_charge_transition_table,
)

ATOMDB_VERSION = "3.1.3"
TIMESTAMP = "2026-07-21T00:00:00+00:00"


def _load_evolution_atomic_data(*args, **kwargs):
    # Keep registry preflight importable without importing pyatomdb-backed
    # evolution components.
    from iontenp.evolution.atomic_data import load_evolution_atomic_data

    return load_evolution_atomic_data(*args, **kwargs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generation(atomdb_version: str = ATOMDB_VERSION, **changes) -> dict[str, object]:
    return {
        "requested_atomdb_version": atomdb_version,
        "resolved_atomdb_version": atomdb_version,
        "generator": registry.ATOMIC_DATA_GENERATOR,
        "iontenp_version": "1.0.0",
        "pyatomdb_version": "1.2.0-test",
        "generation_started_at_utc": TIMESTAMP,
        **changes,
    }


def _write_rate_table(path: Path, *, atomdb_version: str, generation: dict[str, object]):
    write_charge_transition_table(
        ChargeTransitionRateTable(
            te_grid_K=np.array([1.0e4, 1.0e9]),
            source_charge={"H": np.array([0])},
            destination_charge={"H": np.array([1])},
            ionization_cm3_s={"H": np.array([[1.0e-12], [2.0e-12]])},
            recombination_cm3_s={"H": np.array([[3.0e-12], [4.0e-12]])},
            metadata={
                **generation,
                "database": {"family": "atomdb", "release": atomdb_version},
                "atomdb_version": atomdb_version,
            },
        ),
        path,
    )


def _write_ionization_potential_table(
    path: Path, *, atomdb_version: str, generation: dict[str, object]
):
    np.savez_compressed(
        path,
        schema_version=np.asarray(1, dtype=np.int64),
        kind=np.asarray("atomdb_ionization_potential_table"),
        atomdb_version=np.asarray(atomdb_version),
        elements=np.asarray(["H"]),
        metadata_json=np.asarray(json.dumps(generation)),
        ip_H_erg=np.asarray([2.17896022224e-11], dtype=np.float64),
    )


def _component(path: Path, name: str, generation: dict[str, object]) -> dict[str, object]:
    return {
        "name": name,
        "filename": path.name,
        "sha256": _sha256(path),
        "schema_version": 1,
        "generation": generation,
    }


def _write_base_registry(
    data_dir: Path, *, atomdb_version: str = ATOMDB_VERSION
) -> tuple[Path, Path]:
    version_dir = data_dir / "atomdb" / atomdb_version
    version_dir.mkdir(parents=True)
    rate_path = version_dir / "charge_state_rates.npz"
    ionpot_path = version_dir / "ionization_potentials.npz"
    rate_generation = _generation(atomdb_version)
    ionpot_generation = _generation(atomdb_version)
    _write_rate_table(rate_path, atomdb_version=atomdb_version, generation=rate_generation)
    _write_ionization_potential_table(
        ionpot_path, atomdb_version=atomdb_version, generation=ionpot_generation
    )
    manifest = {
        "schema_version": registry.ATOMIC_DATA_REGISTRY_SCHEMA_VERSION,
        "database": {"family": "atomdb", "release": atomdb_version},
        "updated_at_utc": "2026-07-21T00:00:01+00:00",
        "components": [
            _component(rate_path, "charge_state_rates", rate_generation),
            _component(ionpot_path, "ionization_potentials", ionpot_generation),
        ],
    }
    manifest_path = version_dir / "manifest.json"
    _write_manifest(manifest_path, manifest)
    return version_dir, manifest_path


def _read_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


def _components(manifest):
    return {item["name"]: item for item in manifest["components"]}


def test_resolve_atomic_data_dir_precedence(monkeypatch, tmp_path):
    explicit_dir = tmp_path / "explicit"
    environment_dir = tmp_path / "environment"
    monkeypatch.setenv("IONTENP_DATA_DIR", str(environment_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert registry.resolve_atomic_data_dir(explicit_dir) == explicit_dir
    assert registry.resolve_atomic_data_dir() == environment_dir

    monkeypatch.delenv("IONTENP_DATA_DIR")
    assert registry.resolve_atomic_data_dir() == tmp_path / "home" / "iontenp-data"
    assert registry.atomic_data_version_dir(ATOMDB_VERSION, data_dir=explicit_dir) == (
        explicit_dir / "atomdb" / ATOMDB_VERSION
    )


def test_load_evolution_atomic_data_validates_manifest_and_sha256(tmp_path):
    version_dir, _ = _write_base_registry(tmp_path)

    manifest = registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)
    atomic_data = _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)

    assert manifest["database"] == {"family": "atomdb", "release": ATOMDB_VERSION}
    assert atomic_data.atomdb_version == ATOMDB_VERSION
    assert atomic_data.element_symbols == ("H",)
    assert atomic_data.ionization_potential_table is not None
    assert atomic_data.cooling_rate_table is None
    assert atomic_data.metadata["atomic_data_directory"] == str(version_dir)
    assert atomic_data.metadata["atomic_data_generation"]["charge_state_rates"] == _generation()


def test_load_evolution_atomic_data_rejects_latest_selector(tmp_path):
    with pytest.raises(ValueError, match="latest.*prepare|prepare.*latest"):
        _load_evolution_atomic_data("latest", data_dir=tmp_path)


def test_unprepared_release_names_the_prepare_command(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"iontenp atomic-data prepare atomdb:3\.1\.3`"):
        _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)


def test_load_evolution_atomic_data_rejects_missing_component_file(tmp_path):
    version_dir, _ = _write_base_registry(tmp_path)
    (version_dir / "ionization_potentials.npz").unlink()

    with pytest.raises(FileNotFoundError, match="ionization_potentials"):
        _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)


def test_load_evolution_atomic_data_rejects_checksum_mismatch(tmp_path):
    version_dir, _ = _write_base_registry(tmp_path)
    with (version_dir / "charge_state_rates.npz").open("ab") as handle:
        handle.write(b"corrupt")

    with pytest.raises(ValueError, match="checksum"):
        _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)


def test_load_evolution_atomic_data_rejects_manifest_version_mismatch(tmp_path):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["database"]["release"] = "3.0.9"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match=r"3\.0\.9"):
        _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_registry_rejects_older_schema_with_reprepare_command(tmp_path, schema_version):
    version_dir, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["schema_version"] = schema_version
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="prepare atomdb:3.1.3") as exc_info:
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)
    assert str(version_dir) in str(exc_info.value)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("generation_started_at_utc", "2026-07-21T00:00:00", "timezone-aware UTC"),
        ("generator", "unofficial-generator", "generator"),
        ("iontenp_version", "unknown", "known package version"),
    ],
)
def test_registry_rejects_invalid_generation_record(tmp_path, field, value, match):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["components"][0]["generation"][field] = value
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match=match):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_registry_rejects_invalid_updated_at(tmp_path):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["updated_at_utc"] = "yesterday"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="updated_at_utc"):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_registry_rejects_component_concrete_requested_resolved_mismatch(tmp_path):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["components"][0]["generation"]["requested_atomdb_version"] = "3.0.9"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="concrete requested AtomDB version.*resolved"):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_registry_allows_latest_requested_version_to_resolve_concretely(tmp_path):
    version_dir = tmp_path / "atomdb" / ATOMDB_VERSION
    version_dir.mkdir(parents=True)
    generation = _generation(requested_atomdb_version="latest")
    rate_path = version_dir / "charge_state_rates.npz"
    _write_rate_table(rate_path, atomdb_version=ATOMDB_VERSION, generation=generation)
    _write_manifest(
        version_dir / "manifest.json",
        {
            "schema_version": registry.ATOMIC_DATA_REGISTRY_SCHEMA_VERSION,
            "database": {"family": "atomdb", "release": ATOMDB_VERSION},
            "updated_at_utc": TIMESTAMP,
            "components": [_component(rate_path, "charge_state_rates", generation)],
        },
    )

    manifest = registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)
    assert (
        _components(manifest)["charge_state_rates"]["generation"]["requested_atomdb_version"]
        == "latest"
    )


def test_components_keep_independent_generation_records(tmp_path):
    """Tables added later to a release keep their own, later, generation record."""
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    later = _generation(
        iontenp_version="1.0.1", generation_started_at_utc="2026-08-01T00:00:00+00:00"
    )
    version_dir = manifest_path.parent
    ionpot_path = version_dir / "ionization_potentials.npz"
    ionpot_path.unlink()
    _write_ionization_potential_table(ionpot_path, atomdb_version=ATOMDB_VERSION, generation=later)
    manifest["components"][1] = _component(ionpot_path, "ionization_potentials", later)
    _write_manifest(manifest_path, manifest)

    atomic_data = _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)
    generation = atomic_data.metadata["atomic_data_generation"]
    assert generation["ionization_potentials"]["iontenp_version"] == "1.0.1"
    assert generation["charge_state_rates"]["iontenp_version"] == "1.0.0"


def test_registry_rejects_npz_generation_metadata_mismatch(tmp_path):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["components"][0]["generation"]["pyatomdb_version"] = "9.9.9"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="metadata 'pyatomdb_version'.*manifest"):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_registry_rejects_noncanonical_component_filename(tmp_path):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["components"][0]["filename"] = "rates.npz"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="Invalid atomic-data component filename"):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_registry_rejects_unknown_component(tmp_path):
    _, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["components"][0]["name"] = "charge_transition_components"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="Unknown atomic-data component"):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_registry_rejects_single_ionization_rate_table(tmp_path):
    """charge_state_rates must be the table of every ionization edge."""
    version_dir, manifest_path = _write_base_registry(tmp_path)
    rate_path = version_dir / "charge_state_rates.npz"
    rate_path.unlink()
    te_K = np.asarray([1.0e4, 1.0e9])
    np.savez_compressed(
        rate_path,
        schema_version=np.asarray(1),
        kind=np.asarray("atomdb_charge_state_rate_table"),
        atomdb_version=np.asarray(ATOMDB_VERSION),
        te_K=te_K,
        elements=np.asarray(["H"]),
        metadata_json=np.asarray(json.dumps(_generation())),
        ion_H=np.ones((2, 1)),
        rec_H=np.ones((2, 1)),
    )
    manifest = _read_manifest(manifest_path)
    manifest["components"][0]["sha256"] = _sha256(rate_path)
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="NPZ schema mismatch"):
        registry.read_atomic_data_manifest(ATOMDB_VERSION, data_dir=tmp_path)


def test_rate_only_release_reports_the_command_that_adds_ionization_potentials(tmp_path):
    version_dir, manifest_path = _write_base_registry(tmp_path)
    manifest = _read_manifest(manifest_path)
    manifest["components"] = manifest["components"][:1]
    (version_dir / "ionization_potentials.npz").unlink()
    _write_manifest(manifest_path, manifest)

    rates_only = _load_evolution_atomic_data(
        ATOMDB_VERSION, data_dir=tmp_path, require_ionization_potentials=False
    )
    assert rates_only.ionization_potential_table is None
    with pytest.raises(
        FileNotFoundError, match=r"iontenp atomic-data prepare atomdb:3\.1\.3 --ionpot`"
    ):
        _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path)


def test_base_only_release_reports_the_command_that_adds_cooling(tmp_path):
    _write_base_registry(tmp_path)

    with pytest.raises(FileNotFoundError) as exc_info:
        _load_evolution_atomic_data(ATOMDB_VERSION, data_dir=tmp_path, require_cooling=True)

    assert f"iontenp atomic-data prepare atomdb:{ATOMDB_VERSION} --cooling`" in str(exc_info.value)


def test_uninitialized_atomdb_preflight_does_not_import_pyatomdb(
    monkeypatch,
    tmp_path,
):
    original_import = builtins.__import__

    def reject_pyatomdb_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pyatomdb" or name.startswith("pyatomdb."):
            raise AssertionError("preflight imported pyatomdb before validating $ATOMDB")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", reject_pyatomdb_import)

    with pytest.raises(RuntimeError) as exc_info:
        registry.preflight_atomdb_environment(tmp_path / "uninitialized")

    message = str(exc_info.value)
    assert "$ATOMDB" in message or "ATOMDB" in message
    assert "userdata" in message
    assert "initialize" in message.lower() or "初期化" in message


def test_initialized_atomdb_preflight_accepts_userdata_file(tmp_path):
    atomdb_root = tmp_path / "atomdb"
    atomdb_root.mkdir()
    (atomdb_root / "userdata").write_text("USERID = 00000000\n", encoding="utf-8")
    (atomdb_root / "VERSION").write_text(f"{ATOMDB_VERSION}\n", encoding="utf-8")

    assert registry.preflight_atomdb_environment(atomdb_root) == atomdb_root


def test_failed_publish_preserves_existing_version(tmp_path):
    data_dir = tmp_path / "registry"
    existing_dir = data_dir / "atomdb" / ATOMDB_VERSION
    existing_dir.mkdir(parents=True)
    sentinel = existing_dir / "existing.txt"
    sentinel.write_text("known-good", encoding="utf-8")

    invalid_staging = tmp_path / "invalid-staging"
    invalid_staging.mkdir()

    with pytest.raises((FileNotFoundError, ValueError)):
        registry.publish_atomic_data_version(
            invalid_staging,
            version=ATOMDB_VERSION,
            data_dir=data_dir,
        )

    assert sentinel.read_text(encoding="utf-8") == "known-good"
    assert existing_dir.is_dir()
