"""Prepared iontenp atomic-data tables and selection of the AtomDB release."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

ATOMIC_DATA_REGISTRY_SCHEMA_VERSION = 3
DEFAULT_ATOMIC_DATA_DIR = Path("~/iontenp-data")
ATOMDB_LATEST_URL = "https://hea-www.cfa.harvard.edu/AtomDB/releases/LATEST"
ATOMIC_DATA_GENERATOR = "iontenp atomic-data prepare"
_CONCRETE_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_COMPONENT_FILENAMES = {
    "charge_state_rates": "charge_state_rates.npz",
    "ionization_potentials": "ionization_potentials.npz",
    "cooling_rates": "cooling_rates.npz",
}
COMPONENT_PREPARE_FLAGS = {
    "charge_state_rates": "--ionrec",
    "ionization_potentials": "--ionpot",
    "cooling_rates": "--cooling",
}
_GENERATION_FIELDS = (
    "requested_atomdb_version",
    "resolved_atomdb_version",
    "generator",
    "iontenp_version",
    "pyatomdb_version",
    "generation_started_at_utc",
)


def _initialization_error(root: Path | None = None) -> RuntimeError:
    location = "the directory named by $ATOMDB" if root is None else str(root)
    return RuntimeError(
        "pyatomdb is not initialized at "
        f"{location}. Set $ATOMDB to a writable AtomDB directory and run "
        "`iontenp atomic-data prepare atomdb:X.Y.Z` before using iontenp. "
        "The initialized directory must contain the userdata and VERSION files."
    )


def validate_concrete_atomdb_version(version: str) -> str:
    """Validate and return an ``X.Y.Z`` AtomDB version string."""
    resolved = str(version).strip()
    if not _CONCRETE_VERSION_PATTERN.fullmatch(resolved):
        raise ValueError(
            f"AtomDB version must be a concrete X.Y.Z version, got {version!r}. "
            "Use `iontenp atomic-data prepare atomdb:latest` to resolve latest."
        )
    return resolved


def resolve_atomdb_root(atomdb_root: str | Path | None = None) -> Path:
    """Resolve an explicitly selected AtomDB directory without requiring initialization."""
    if atomdb_root is None:
        raw_root = os.environ.get("ATOMDB")
        if raw_root is None or raw_root.strip() == "":
            raise _initialization_error()
        root = Path(raw_root).expanduser()
    else:
        root = Path(atomdb_root).expanduser()
    return root


def preflight_atomdb_environment(atomdb_root: str | Path | None = None) -> Path:
    """Validate pyatomdb initialization without importing pyatomdb."""
    root = resolve_atomdb_root(atomdb_root)
    if not root.is_dir() or not (root / "userdata").is_file() or not (root / "VERSION").is_file():
        raise _initialization_error(root)
    return root


def read_active_atomdb_version(atomdb_root: str | Path | None = None) -> str:
    """Read the concrete version recorded by an AtomDB tree's VERSION file."""
    if atomdb_root is None:
        raw_root = os.environ.get("ATOMDB")
        if raw_root is None or raw_root.strip() == "":
            raise _initialization_error()
        root = Path(raw_root).expanduser()
    else:
        root = Path(atomdb_root).expanduser()
    if not root.is_dir() or not (root / "VERSION").is_file():
        raise _initialization_error(root)
    value = (root / "VERSION").read_text(encoding="utf-8").strip()
    return validate_concrete_atomdb_version(value)


def resolve_atomdb_version(
    selector: str | None,
    *,
    allow_latest: bool,
    atomdb_root: str | Path | None = None,
    require_initialized: bool = True,
) -> tuple[str | None, str]:
    """Resolve a user selector once and return ``(requested, concrete)``."""
    if require_initialized:
        preflight_atomdb_environment(atomdb_root)
    else:
        root = resolve_atomdb_root(atomdb_root)
        if selector is None and not (root / "VERSION").is_file():
            raise ValueError(
                "An uninitialized AtomDB directory requires an explicit atomdb:X.Y.Z or atomdb:latest."
            )
    if selector is None:
        return None, read_active_atomdb_version(atomdb_root)
    requested = str(selector).strip()
    if requested == "latest":
        if not allow_latest:
            raise ValueError(
                "atomdb_version='latest' is resolved only by the explicit prepare/run setup; "
                "use `iontenp atomic-data prepare atomdb:latest`."
            )
        with urlopen(ATOMDB_LATEST_URL, timeout=30.0) as response:  # noqa: S310
            concrete = response.read().decode("ascii").strip()
        return requested, validate_concrete_atomdb_version(concrete)
    return requested, validate_concrete_atomdb_version(requested)


def resolve_atomic_data_dir(data_dir: str | Path | None = None) -> Path:
    """Return ``data_dir``, else ``$IONTENP_DATA_DIR``, else ``~/iontenp-data``."""
    if data_dir is not None:
        return Path(data_dir).expanduser()
    configured = os.environ.get("IONTENP_DATA_DIR")
    if configured is not None and configured.strip() != "":
        return Path(configured).expanduser()
    return DEFAULT_ATOMIC_DATA_DIR.expanduser()


def atomic_data_version_dir(
    version: str, *, family: str = "atomdb", data_dir: str | Path | None = None
) -> Path:
    """Return ``<data directory>/<family>/<release>`` for one concrete release."""
    if family != "atomdb":
        raise ValueError(f"Unsupported atomic-data family: {family!r}.")
    concrete = validate_concrete_atomdb_version(version)
    return resolve_atomic_data_dir(data_dir) / family / concrete


def file_sha256(path: str | Path) -> str:
    """Return a lowercase SHA256 digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _component_contracts() -> dict[str, tuple[str, int]]:
    """Return each component's expected kind and schema without importing pyatomdb."""
    from iontenp.atomic_data.charge_transitions import (
        CHARGE_TRANSITION_TABLE_KIND,
        CHARGE_TRANSITION_TABLE_SCHEMA_VERSION,
    )
    from iontenp.atomic_data.cooling_rates import (
        COOLING_RATE_TABLE_KIND,
        COOLING_RATE_TABLE_SCHEMA_VERSION,
    )
    from iontenp.atomic_data.ionization_potential import (
        IONIZATION_POTENTIAL_TABLE_KIND,
        IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
    )

    return {
        "charge_state_rates": (
            CHARGE_TRANSITION_TABLE_KIND,
            CHARGE_TRANSITION_TABLE_SCHEMA_VERSION,
        ),
        "ionization_potentials": (
            IONIZATION_POTENTIAL_TABLE_KIND,
            IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
        ),
        "cooling_rates": (COOLING_RATE_TABLE_KIND, COOLING_RATE_TABLE_SCHEMA_VERSION),
    }


def _parse_utc_timestamp(value: object, *, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Atomic-data manifest {field} must be a UTC timestamp string.")
    raw = value.strip()
    try:
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    except ValueError as exc:
        raise ValueError(f"Invalid atomic-data manifest UTC timestamp {field}: {value!r}.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"Atomic-data manifest {field} must use timezone-aware UTC.")
    return parsed.astimezone(timezone.utc)


def _validate_requested_version(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Atomic-data manifest {field} must be null, 'latest', or an X.Y.Z version."
        )
    requested = value.strip()
    if requested == "latest":
        return requested
    return validate_concrete_atomdb_version(requested)


def _validate_version_resolution(
    requested: str | None,
    resolved: str,
    *,
    field: str,
) -> None:
    if requested not in (None, "latest") and requested != resolved:
        raise ValueError(
            f"Atomic-data manifest {field} concrete requested AtomDB version "
            f"{requested!r} does not match resolved version {resolved!r}."
        )


def _validate_recorded_version(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.strip().lower() == "unknown":
        raise ValueError(f"Atomic-data manifest {field} must record a known package version.")
    return value.strip()


def _read_component_header(path: Path) -> tuple[str, int, str, dict[str, object]]:
    """Read scalar NPZ schema/provenance fields without materializing payload arrays."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            metadata_key = (
                "metadata"
                if "kind" in npz
                and str(npz["kind"].item()) == "electron_charge_transition_rate_table"
                else "metadata_json"
            )
            missing = [key for key in ("kind", "schema_version", metadata_key) if key not in npz]
            if missing:
                raise ValueError(
                    f"Atomic-data component {path.name} is missing fields: {missing!r}."
                )
            kind = str(np.asarray(npz["kind"]).item())
            schema_version = int(np.asarray(npz["schema_version"]).item())
            metadata_raw = str(np.asarray(npz[metadata_key]).item())
            metadata = json.loads(metadata_raw)
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Atomic-data component {path.name} metadata_json must be an object."
                )
            scalar_version = (
                str(np.asarray(npz["atomdb_version"]).item())
                if "atomdb_version" in npz
                else str(metadata.get("atomdb_version", ""))
            )
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read atomic-data component metadata {path}: {exc}") from exc
    return kind, schema_version, scalar_version, metadata


def _validated_generation(
    generation: object,
    *,
    field: str,
    expected_version: str,
) -> dict[str, object]:
    if not isinstance(generation, Mapping):
        raise ValueError(f"Atomic-data manifest {field} must be an object.")
    missing = [key for key in _GENERATION_FIELDS if key not in generation]
    if missing:
        raise ValueError(f"Atomic-data manifest {field} is missing fields: {missing!r}.")
    requested = _validate_requested_version(
        generation["requested_atomdb_version"],
        field=f"{field}.requested_atomdb_version",
    )
    resolved = validate_concrete_atomdb_version(str(generation["resolved_atomdb_version"]))
    _validate_version_resolution(requested, resolved, field=field)
    if resolved != expected_version:
        raise ValueError(
            f"Atomic-data manifest {field}.resolved_atomdb_version does not match "
            f"{expected_version!r}."
        )
    if generation["generator"] != ATOMIC_DATA_GENERATOR:
        raise ValueError(
            f"Atomic-data manifest {field}.generator must be {ATOMIC_DATA_GENERATOR!r}."
        )
    _validate_recorded_version(generation["iontenp_version"], field=f"{field}.iontenp_version")
    _validate_recorded_version(generation["pyatomdb_version"], field=f"{field}.pyatomdb_version")
    _parse_utc_timestamp(
        generation["generation_started_at_utc"],
        field=f"{field}.generation_started_at_utc",
    )
    return {key: generation[key] for key in _GENERATION_FIELDS}


def missing_component_message(release: str, names: Iterable[str]) -> str:
    """Return the prepare command that adds the named components."""
    flags = " ".join(COMPONENT_PREPARE_FLAGS[name] for name in sorted(names))
    return f"Run `iontenp atomic-data prepare atomdb:{release} {flags}`."


def validate_atomic_data_manifest(
    manifest: Mapping[str, Any],
    *,
    version_dir: str | Path,
    expected_version: str,
    require: Iterable[str] = ("charge_state_rates",),
) -> dict[str, Path]:
    """Check the record, then each listed table's file, checksum, and generation record.

    Returns the path of every listed table.  ``require`` names the tables the
    caller needs; a missing one raises with the ``prepare`` command that adds it.
    """
    version_dir = Path(version_dir)
    concrete = validate_concrete_atomdb_version(expected_version)
    schema_version = manifest.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != ATOMIC_DATA_REGISTRY_SCHEMA_VERSION:
        raise ValueError(
            f"{version_dir / 'manifest.json'} has schema_version {schema_version!r}; this "
            f"iontenp reads schema_version {ATOMIC_DATA_REGISTRY_SCHEMA_VERSION}. Remove "
            f"{version_dir} and run `iontenp atomic-data prepare atomdb:{concrete}` again."
        )
    if manifest.get("database") != {"family": "atomdb", "release": concrete}:
        raise ValueError(
            f"Atomic-data manifest database {manifest.get('database')!r} does not match "
            f"atomdb:{concrete}."
        )
    _parse_utc_timestamp(manifest.get("updated_at_utc"), field="updated_at_utc")
    raw_components = manifest.get("components")
    if not isinstance(raw_components, list):
        raise ValueError("Atomic-data manifest components must be a list.")
    contracts = _component_contracts()
    components: dict[str, Path] = {}
    for item in raw_components:
        if not isinstance(item, Mapping):
            raise ValueError("Atomic-data manifest component entries must be objects.")
        name = str(item.get("name", ""))
        filename = str(item.get("filename", ""))
        checksum = str(item.get("sha256", "")).lower()
        schema = item.get("schema_version")
        if name not in contracts:
            raise ValueError(f"Unknown atomic-data component name: {name!r}.")
        if name in components:
            raise ValueError(f"Duplicate atomic-data component name: {name!r}.")
        if filename != _COMPONENT_FILENAMES[name]:
            raise ValueError(f"Invalid atomic-data component filename: {filename!r}.")
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError(f"Invalid SHA256 for atomic-data component {name!r}.")
        expected_kind, expected_schema = contracts[name]
        if isinstance(schema, bool) or schema != expected_schema:
            raise ValueError(
                f"Invalid schema_version for atomic-data component {name!r}: {schema!r}."
            )
        generation = _validated_generation(
            item.get("generation"),
            field=f"components[{name!r}].generation",
            expected_version=concrete,
        )
        path = version_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Atomic-data component {name!r} is missing: {path}.")
        actual = file_sha256(path)
        if actual != checksum:
            raise ValueError(
                f"Atomic-data component {name!r} checksum mismatch: {actual} != {checksum}."
            )
        kind, npz_schema, npz_version, metadata = _read_component_header(path)
        if kind != expected_kind or npz_schema != expected_schema:
            raise ValueError(
                f"Atomic-data component {name!r} NPZ schema mismatch: "
                f"kind={kind!r}, schema_version={npz_schema!r}."
            )
        if npz_version != concrete:
            raise ValueError(
                f"Atomic-data component {name!r} AtomDB version mismatch: {npz_version!r}."
            )
        for key, value in generation.items():
            if metadata.get(key) != value:
                raise ValueError(
                    f"Atomic-data component {name!r} metadata {key!r} does not match manifest."
                )
        components[name] = path
    missing = set(require) - components.keys()
    if missing:
        raise FileNotFoundError(
            f"The prepared tables for atomdb:{concrete} at {version_dir} do not include "
            f"{sorted(missing)!r}. " + missing_component_message(concrete, missing)
        )
    return components


def read_atomic_data_manifest(
    atomdb_version: str,
    *,
    data_dir: str | Path | None = None,
    require: Iterable[str] = ("charge_state_rates",),
) -> dict[str, Any]:
    """Read and fully check the ``manifest.json`` of one prepared release."""
    version = validate_concrete_atomdb_version(atomdb_version)
    version_dir = atomic_data_version_dir(version, data_dir=data_dir)
    manifest_path = version_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Atomic data for atomdb:{version} are not prepared at {version_dir}. Run "
            f"`iontenp atomic-data prepare atomdb:{version}`."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read atomic-data manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Atomic-data manifest must contain a JSON object.")
    validate_atomic_data_manifest(
        manifest, version_dir=version_dir, expected_version=version, require=require
    )
    return manifest


@contextlib.contextmanager
def atomdb_lock(*, atomdb_root: str | Path | None = None) -> Iterator[None]:
    """Serialize iontenp operations that mutate pyatomdb global version state."""
    root = preflight_atomdb_environment(atomdb_root)
    with _atomdb_directory_lock(root):
        yield


@contextlib.contextmanager
def _atomdb_directory_lock(root: Path) -> Iterator[None]:
    """Serialize changes to files in the selected AtomDB directory."""
    with (root / ".iontenp-atomdb.lock").open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _required_pyatomdb_files(root: Path, version: str) -> tuple[Path, ...]:
    names = [
        f"apec_v{version}_line.fits",
        f"apec_v{version}_coco.fits",
        f"filemap_v{version}",
        f"apec_v{version}_linelist.fits",
    ]
    if version.startswith("3."):
        names.extend([f"apec_v{version}_nei_line.fits", f"apec_v{version}_nei_comp.fits"])
    return tuple(root / name for name in names)


def prepare_atomdb_installation(atomdb_version: str) -> Path:
    """Prepare a release while leaving initial user preferences to PyAtomDB.

    PyAtomDB's initialization API cannot select a concrete release and independent
    statistics preferences non-interactively. An uninitialized directory therefore
    receives official setup instructions before any filesystem mutation or import.
    Version switching runs with closed stdin to avoid waiting for overwrite input.
    """
    version = validate_concrete_atomdb_version(atomdb_version)
    root = resolve_atomdb_root().resolve()
    if not (root / "userdata").is_file() or not (root / "VERSION").is_file():
        raise RuntimeError(
            f"AtomDB is not initialized at {root}. Requested release: {version}. "
            "Choose the installation directory and anonymous usage-statistics setting "
            "using the official interactive setup: "
            '`python -c "import pyatomdb; pyatomdb.util.initialize()"`. '
            "PyAtomDB initialization downloads its latest release, not the requested "
            "release. After setup, set $ATOMDB to the chosen directory and rerun "
            f"`iontenp atomic-data prepare atomdb:{version}`. "
            "Non-interactive initialization with independent release and statistics "
            "choices is not supported by the official API; iontenp will not create "
            "userdata or choose these settings for you."
        )
    with _atomdb_directory_lock(root):
        required = _required_pyatomdb_files(root, version)
        missing = [path.name for path in required if not path.is_file()]
        active = read_active_atomdb_version(root) if (root / "VERSION").is_file() else None
        if active != version or missing:
            env = dict(os.environ, ATOMDB=str(root))
            # force repairs an incomplete release even when VERSION already matches.
            code = (
                "import sys; from pyatomdb.util import switch_version; "
                "switch_version(sys.argv[1], force=sys.argv[2] == 'True')"
            )
            subprocess.run(
                [sys.executable, "-c", code, version, str(active == version and bool(missing))],
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                check=True,
                cwd=root,
                env=env,
            )
        preflight_atomdb_environment(root)
        active = read_active_atomdb_version(root)
        missing = [path.name for path in required if not path.is_file()]
        if active != version or missing:
            raise RuntimeError(
                f"AtomDB preparation failed for {version}: active version is {active}; "
                f"missing raw files: {missing!r}."
            )
    return root


def ensure_atomdb_version_active(
    atomdb_version: str,
    *,
    allow_download: bool = False,
    atomdb_root: str | Path | None = None,
) -> str:
    """Apply a selected concrete version and verify pyatomdb's global state."""
    version = validate_concrete_atomdb_version(atomdb_version)
    root = preflight_atomdb_environment(atomdb_root)
    with atomdb_lock(atomdb_root=root):
        _ensure_atomdb_version_active_unlocked(
            version,
            root=root,
            allow_download=allow_download,
        )
    return version


def _ensure_atomdb_version_active_unlocked(
    version: str,
    *,
    root: Path,
    allow_download: bool,
) -> None:
    if read_active_atomdb_version(root) != version:
        if not allow_download:
            missing = [
                path.name for path in _required_pyatomdb_files(root, version) if not path.exists()
            ]
            if missing:
                raise FileNotFoundError(
                    f"AtomDB {version} raw files are not installed ({missing!r}). Run "
                    f"`iontenp atomic-data prepare atomdb:{version}` first."
                )
        from pyatomdb.util import switch_version

        switch_version(version)
    active = read_active_atomdb_version(root)
    if active != version:
        raise RuntimeError(
            f"pyatomdb failed to activate AtomDB {version}; $ATOMDB/VERSION is {active}."
        )


@contextlib.contextmanager
def activated_atomdb_version(
    atomdb_version: str,
    *,
    allow_download: bool = False,
    atomdb_root: str | Path | None = None,
) -> Iterator[str]:
    """Hold the cross-process lock while pyatomdb uses one concrete version."""
    version = validate_concrete_atomdb_version(atomdb_version)
    root = preflight_atomdb_environment(atomdb_root)
    with atomdb_lock(atomdb_root=root):
        _ensure_atomdb_version_active_unlocked(
            version,
            root=root,
            allow_download=allow_download,
        )
        yield version
        active = read_active_atomdb_version(root)
        if active != version:
            raise RuntimeError(
                f"AtomDB version changed during a locked operation: {version} -> {active}."
            )


def publish_atomic_data_version(
    staging_dir: str | Path,
    *,
    version: str,
    data_dir: str | Path | None = None,
) -> Path:
    """Validate and transactionally publish one complete version directory."""
    concrete = validate_concrete_atomdb_version(version)
    staging = Path(staging_dir)
    manifest_path = staging / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Staging manifest is missing: {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_atomic_data_manifest(
        manifest,
        version_dir=staging,
        expected_version=concrete,
        require=(),
    )
    target = atomic_data_version_dir(concrete, data_dir=data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / ".registry.lock"
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        backup: Path | None = None
        try:
            if target.exists():
                backup = target.parent / f".{concrete}.backup-{uuid.uuid4().hex}"
                os.replace(target, backup)
            try:
                os.replace(staging, target)
            except BaseException:
                if backup is not None:
                    os.replace(backup, target)
                raise
            if backup is not None:
                shutil.rmtree(backup)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return target


__all__ = [
    "COMPONENT_PREPARE_FLAGS",
    "DEFAULT_ATOMIC_DATA_DIR",
    "ATOMIC_DATA_REGISTRY_SCHEMA_VERSION",
    "ATOMIC_DATA_GENERATOR",
    "ATOMDB_LATEST_URL",
    "activated_atomdb_version",
    "atomic_data_version_dir",
    "atomdb_lock",
    "ensure_atomdb_version_active",
    "file_sha256",
    "missing_component_message",
    "preflight_atomdb_environment",
    "prepare_atomdb_installation",
    "publish_atomic_data_version",
    "read_active_atomdb_version",
    "read_atomic_data_manifest",
    "resolve_atomdb_version",
    "resolve_atomdb_root",
    "resolve_atomic_data_dir",
    "validate_atomic_data_manifest",
    "validate_concrete_atomdb_version",
]
