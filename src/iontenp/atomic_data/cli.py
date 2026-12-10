"""Command-line preparation of atomic-data tables from the user's AtomDB installation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Iterable, Sequence

from iontenp.atomic_data.registry import (
    ATOMIC_DATA_GENERATOR,
    ATOMIC_DATA_REGISTRY_SCHEMA_VERSION,
    COMPONENT_PREPARE_FLAGS,
    atomic_data_version_dir,
    file_sha256,
    prepare_atomdb_installation,
    publish_atomic_data_version,
    read_atomic_data_manifest,
    resolve_atomdb_version,
    resolve_atomic_data_dir,
)

_PROGRESS_INTERVAL_SECONDS = 10.0


@contextmanager
def _progress_phase(description: str) -> Iterator[None]:
    """Report a phase and elapsed time without changing its execution or exceptions."""
    started = time.monotonic()
    stopped = threading.Event()
    stream = sys.stderr

    def report(message: str) -> None:
        print(message, file=stream, flush=True)

    def heartbeat() -> None:
        while not stopped.wait(_PROGRESS_INTERVAL_SECONDS):
            report(f"{description}: still running (elapsed: {time.monotonic() - started:.1f}s)")

    report(f"{description}...")
    reporter = threading.Thread(target=heartbeat, daemon=True)
    reporter.start()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        stopped.set()
        reporter.join()
        outcome = "completed" if succeeded else "failed"
        report(f"{description}: {outcome} (elapsed: {time.monotonic() - started:.1f}s)")


def _installed_version(distribution: str) -> str:
    try:
        return package_version(distribution)
    except PackageNotFoundError:
        return "unknown"


_DEFAULT_COMPONENTS = ("charge_state_rates", "ionization_potentials")


def parse_atomdb_selector(selector: str) -> str:
    """Return ``X.Y.Z`` or ``latest`` from ``atomdb:X.Y.Z`` or ``atomdb:latest``."""
    family, sep, release = str(selector).strip().partition(":")
    if not sep or family != "atomdb" or not release:
        raise ValueError(
            f"Invalid atomic-data source {selector!r}; use atomdb:X.Y.Z or atomdb:latest."
        )
    return release


def _component(
    name: str,
    path: Path,
    schema_version: int,
    generation: dict[str, object],
) -> dict[str, object]:
    return {
        "name": name,
        "filename": path.name,
        "sha256": file_sha256(path),
        "schema_version": schema_version,
        "generation": generation,
    }


def _keep_existing_components(
    target: Path, staging: Path, *, release: str, replace: set[str], data_dir
) -> list[dict[str, object]]:
    """Copy the checked tables that this run does not regenerate into ``staging``."""
    if not (target / "manifest.json").is_file():
        return []
    manifest = read_atomic_data_manifest(release, data_dir=data_dir, require=())
    kept = [item for item in manifest["components"] if item["name"] not in replace]
    for item in kept:
        source = target / item["filename"]
        try:
            os.link(source, staging / item["filename"])
        except OSError:
            shutil.copy2(source, staging / item["filename"])
    return kept


def prepare_atomic_data(
    selector: str,
    *,
    components: Iterable[str] = _DEFAULT_COMPONENTS,
    data_dir: str | Path | None = None,
    negative_rate_policy: str = "roundoff_zero",
) -> Path:
    """Generate the requested tables for one AtomDB release and publish them at once.

    ``selector`` is ``atomdb:X.Y.Z`` or ``atomdb:latest``. Tables already prepared
    for the release and not named in ``components`` are kept unchanged.
    """
    requested_components = tuple(dict.fromkeys(components))
    unknown = sorted(set(requested_components) - COMPONENT_PREPARE_FLAGS.keys())
    if unknown or not requested_components:
        raise ValueError(f"Unsupported or empty atomic-data components: {unknown!r}.")
    if negative_rate_policy not in {"raise", "roundoff_zero"}:
        raise ValueError("Unsupported negative_rate_policy.")
    release_selector = parse_atomdb_selector(selector)
    print(
        f"Atomic-data directory: {resolve_atomic_data_dir(data_dir)}",
        file=sys.stderr,
        flush=True,
    )
    with _progress_phase("Resolving AtomDB version"):
        requested, resolved = resolve_atomdb_version(
            release_selector, allow_latest=True, require_initialized=False
        )
    print(f"Selected atomdb:{resolved}", file=sys.stderr, flush=True)
    iontenp_version = _installed_version("iontenp")
    pyatomdb_version = _installed_version("pyatomdb")
    missing_versions = [
        name
        for name, value in (("iontenp", iontenp_version), ("pyatomdb", pyatomdb_version))
        if value == "unknown"
    ]
    if missing_versions:
        raise RuntimeError(
            "Cannot generate provenance with unknown package versions: "
            f"{missing_versions!r}. Install the packages in the active environment first."
        )
    target = atomic_data_version_dir(resolved, data_dir=data_dir)
    if (target / "manifest.json").is_file():
        # Fail before the slow generation if the existing record cannot be kept.
        read_atomic_data_manifest(resolved, data_dir=data_dir, require=())
    with _progress_phase("Checking and preparing AtomDB installation"):
        prepare_atomdb_installation(resolved)

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{resolved}.staging-", dir=target.parent))
    # mkdtemp creates a private (0700) directory; publish with the usual umask instead.
    umask = os.umask(0)
    os.umask(umask)
    staging.chmod(0o777 & ~umask)
    try:
        with _progress_phase("Loading atomic-data generators"):
            # Import pyatomdb-backed generators only after non-interactive preflight.
            from iontenp.atomic_data.official import default_atomic_data_elements

        elements = default_atomic_data_elements()

        def generation_provenance() -> dict[str, object]:
            return {
                "requested_atomdb_version": requested,
                "resolved_atomdb_version": resolved,
                "generator": ATOMIC_DATA_GENERATOR,
                "iontenp_version": iontenp_version,
                "pyatomdb_version": pyatomdb_version,
                "generation_started_at_utc": datetime.now(timezone.utc).isoformat(),
            }

        records = []
        if "charge_state_rates" in requested_components:
            from iontenp.atomic_data.atomdb_transitions import (
                build_atomdb_charge_transition_table,
            )
            from iontenp.atomic_data.charge_transitions import (
                CHARGE_TRANSITION_TABLE_SCHEMA_VERSION,
                write_charge_transition_table,
            )

            generation = generation_provenance()
            path = staging / "charge_state_rates.npz"
            with _progress_phase("Generating ionization/recombination rates"):
                table = build_atomdb_charge_transition_table(
                    atomdb_version=resolved,
                    elements=elements,
                    metadata=generation,
                    negative_rate_policy=negative_rate_policy,
                )
                write_charge_transition_table(table, path)
            records.append(
                _component(
                    "charge_state_rates", path, CHARGE_TRANSITION_TABLE_SCHEMA_VERSION, generation
                )
            )
        if "ionization_potentials" in requested_components:
            from iontenp.atomic_data.ionization_potential import (
                IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
                build_atomdb_ionization_potential_table,
                write_ionization_potential_table_npz,
            )

            generation = generation_provenance()
            path = staging / "ionization_potentials.npz"
            with _progress_phase("Generating ionization potentials"):
                table = build_atomdb_ionization_potential_table(
                    atomdb_version=resolved, elements=elements, metadata=generation
                )
                write_ionization_potential_table_npz(table, path)
            records.append(
                _component(
                    "ionization_potentials",
                    path,
                    IONIZATION_POTENTIAL_TABLE_SCHEMA_VERSION,
                    generation,
                )
            )
        if "cooling_rates" in requested_components:
            from iontenp.atomic_data.cooling_rates import (
                COOLING_RATE_TABLE_SCHEMA_VERSION,
                build_default_bolometric_cooling_table,
                write_cooling_rate_table_npz,
            )

            generation = generation_provenance()
            path = staging / "cooling_rates.npz"
            with _progress_phase("Generating radiative cooling data"):
                table = build_default_bolometric_cooling_table(
                    atomdb_version=resolved, elements=elements, metadata=generation
                )
                write_cooling_rate_table_npz(table, path)
            records.append(
                _component("cooling_rates", path, COOLING_RATE_TABLE_SCHEMA_VERSION, generation)
            )

        kept = _keep_existing_components(
            target,
            staging,
            release=resolved,
            replace=set(requested_components),
            data_dir=data_dir,
        )
        manifest = {
            "schema_version": ATOMIC_DATA_REGISTRY_SCHEMA_VERSION,
            "database": {"family": "atomdb", "release": resolved},
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "components": sorted(kept + records, key=lambda item: item["name"]),
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with _progress_phase("Validating and publishing atomic data"):
            installed = publish_atomic_data_version(staging, version=resolved, data_dir=data_dir)
        print(f"Completed: {installed}", file=sys.stderr, flush=True)
        return installed
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def list_atomic_data(*, data_dir: str | Path | None = None) -> list[dict[str, object]]:
    """Return the checked ``manifest.json`` of every prepared AtomDB release, without pyatomdb."""
    parent = resolve_atomic_data_dir(data_dir) / "atomdb"
    if not parent.is_dir():
        return []
    manifests = []
    for path in sorted(parent.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        # One unreadable directory (an old record format, an interrupted copy)
        # must not hide the valid releases.
        try:
            manifests.append(read_atomic_data_manifest(path.name, data_dir=data_dir, require=()))
        except (OSError, ValueError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
    return manifests


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="iontenp")
    command = parser.add_subparsers(dest="command", required=True)
    atomic_data = command.add_parser(
        "atomic-data", help="prepare and list atomic-data tables from AtomDB"
    )
    action = atomic_data.add_subparsers(dest="atomic_data_command", required=True)
    prepare = action.add_parser(
        "prepare",
        help="generate the tables used by the charge-state evolution",
        description="Generate the tables used by the charge-state evolution. With none of "
        "--ionrec, --ionpot, --cooling, prepare --ionrec --ionpot. Tables already prepared "
        "for the release and not requested are kept.",
    )
    prepare.add_argument("source", help="atomdb:X.Y.Z or atomdb:latest")
    prepare.add_argument(
        "--ionrec", action="store_true", help="ionization and recombination rate coefficients"
    )
    prepare.add_argument("--ionpot", action="store_true", help="ionization potentials")
    prepare.add_argument("--cooling", action="store_true", help="radiative cooling rates")
    prepare.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="atomic-data directory (default: $IONTENP_DATA_DIR, else ~/iontenp-data)",
    )
    prepare.add_argument(
        "--negative-rate-policy",
        choices=("roundoff_zero", "raise"),
        default="roundoff_zero",
        help="roundoff_zero (default) sets negative rate values within float64 roundoff of "
        "zero to zero and stops on larger ones; raise stops on any negative value",
    )
    listing = action.add_parser("list", help="list the prepared AtomDB releases and their tables")
    listing.add_argument("--data-dir", type=Path, default=None)
    return parser


_FLAG_COMPONENTS = {
    "ionrec": "charge_state_rates",
    "ionpot": "ionization_potentials",
    "cooling": "cooling_rates",
}
_COMPONENT_LABELS = {name: flag for flag, name in _FLAG_COMPONENTS.items()}


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch an atomic-data command and return its process status."""
    args = _parser().parse_args(argv)
    if args.atomic_data_command == "prepare":
        components = [name for flag, name in _FLAG_COMPONENTS.items() if getattr(args, flag)]
        with redirect_stdout(sys.stderr):
            path = prepare_atomic_data(
                args.source,
                components=components or _DEFAULT_COMPONENTS,
                data_dir=args.data_dir,
                negative_rate_policy=args.negative_rate_policy,
            )
        print(path)
        return 0
    print(f"Atomic-data directory: {resolve_atomic_data_dir(args.data_dir)}", file=sys.stderr)
    for manifest in list_atomic_data(data_dir=args.data_dir):
        names = {item["name"] for item in manifest["components"]}
        labels = ",".join(_COMPONENT_LABELS[name] for name in _COMPONENT_LABELS if name in names)
        print(f"atomdb:{manifest['database']['release']}\t{labels}")
    return 0


__all__ = ["list_atomic_data", "main", "parse_atomdb_selector", "prepare_atomic_data"]
