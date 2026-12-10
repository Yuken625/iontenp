"""Stable identity helpers for prepared problems and evolution runs."""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Mapping

import numpy as np
import numpy.typing as npt

from iontenp.evolution.collisions import COULOMB_EXCHANGE_SCHEME
from iontenp.evolution.config import SolverOptions
from iontenp.evolution.cooling import COUPLED_COOLING_ENERGY_SCHEME
from iontenp.evolution.numerics import (
    COOLING_DIAGNOSTIC_INTEGRATION_SCHEME,
    TAU_EVAL_SAMPLING_SCHEME,
    TAU_INTEGRATION_SCHEME,
)
from iontenp.evolution.problem import EvolutionProblem

IDENTITY_SCHEMA_VERSION = 4
"""Version of the run-identity payload.  Raise it when a field is added or renamed."""


def _normalize_for_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_for_json(val)
            for key, val in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, np.ndarray):
        return _normalize_for_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_normalize_for_json(item) for item in value]
    if isinstance(value, np.generic):
        return _normalize_for_json(value.item())
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("Cannot build identity from non-finite float values.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _stable_digest(payload: Mapping[str, object]) -> str:
    text = json.dumps(
        _normalize_for_json(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evolution_schemes() -> dict[str, str]:
    """Return the names of the numerical and energy-accounting schemes in use.

    A name changes when the implementation of its method changes, so the
    names are part of the run identity.
    """
    return {
        "coulomb_exchange": COULOMB_EXCHANGE_SCHEME,
        "cooling_energy": COUPLED_COOLING_ENERGY_SCHEME,
        "tau_integration": TAU_INTEGRATION_SCHEME,
        "tau_eval_sampling": TAU_EVAL_SAMPLING_SCHEME,
        "cooling_diagnostic_integration": COOLING_DIAGNOSTIC_INTEGRATION_SCHEME,
    }


def evolution_run_identity(
    problem: EvolutionProblem,
    *,
    t_span_s: tuple[float, float],
    t_eval_s: npt.ArrayLike | None,
    atomic_data_identity: Mapping[str, object],
    solver: SolverOptions,
    tau_eval_cm3_s: npt.ArrayLike | None = None,
) -> str:
    """Return a stable content-derived identifier for one evolution run.

    Every field is always written, including those equal to their defaults.
    Adding or renaming a field requires raising :data:`IDENTITY_SCHEMA_VERSION`.
    The code version is not part of the identity; see :func:`software_versions`.
    """
    initial_state = problem.initial
    composition = problem.composition
    payload: dict[str, object] = {
        "identity_schema_version": IDENTITY_SCHEMA_VERSION,
        "initial_state": {
            "element_symbols": list(composition.element_symbols),
            "atomic_numbers": list(composition.atomic_numbers),
            "masses_g": composition.masses_g,
            "ion_densities_cm3": composition.ion_densities_cm3,
            "eps_erg_cm3": initial_state.eps_erg_cm3,
            "ion_fractions": initial_state.ion_fractions,
        },
        "physics": problem.physics.to_mapping(),
        "solver_options": solver.to_mapping(),
        "scheme": evolution_schemes(),
        "t_span_s": [float(t_span_s[0]), float(t_span_s[1])],
        "t_eval_s": None if t_eval_s is None else np.asarray(t_eval_s, dtype=np.float64).tolist(),
        "tau_eval_cm3_s": (
            None
            if tau_eval_cm3_s is None
            else np.asarray(tau_eval_cm3_s, dtype=np.float64).tolist()
        ),
        "atomic_data": dict(atomic_data_identity),
    }
    return f"evo_{_stable_digest(payload)[:16]}"


SOFTWARE_VERSION_PACKAGES = ("iontenp", "numpy", "scipy", "pyatomdb")


def _git(args: list[str], cwd: Path) -> bytes | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout


@functools.lru_cache(maxsize=1)
def iontenp_source() -> str | None:
    """Return the git commit of the imported iontenp source, or ``None``.

    When the package is imported from a git working tree, the value is the
    12-character ``HEAD`` commit, followed by ``+dirty.<hash>`` when the
    package source has uncommitted or untracked changes.  The hash covers that
    diff and the untracked files, so different uncommitted states give
    different values.  Without a git working tree (an installed wheel) the
    value is ``None``; so is an installation inside another git working tree
    (for example a virtual environment in a research repository) whose files
    that repository does not track.  It is computed once per process.
    """
    package_dir = Path(__file__).resolve().parents[1]
    top = _git(["rev-parse", "--show-toplevel"], package_dir)
    if top is None:
        return None
    root = Path(top.decode().strip())
    try:
        source = package_dir.relative_to(root).as_posix()
    except ValueError:
        return None
    # An environment inside an unrelated repository is usually ignored there;
    # its HEAD is then not the commit of this source.
    if _git(["ls-files", "--error-unmatch", "--", f"{source}/__init__.py"], root) is None:
        return None
    head = _git(["rev-parse", "--short=12", "HEAD"], root)
    if head is None:
        return None
    commit = head.decode().strip()
    status = _git(["status", "--porcelain", "--", source], root)
    if status is None or not status.strip():
        return commit
    digest = hashlib.sha256()
    digest.update(_git(["diff", "HEAD", "--binary", "--", source], root) or b"")
    untracked = _git(["ls-files", "--others", "--exclude-standard", "-z", "--", source], root)
    for name in sorted(filter(None, (untracked or b"").split(b"\0"))):
        digest.update(name)
        try:
            digest.update((root / name.decode()).read_bytes())
        except OSError:
            pass
    return f"{commit}+dirty.{digest.hexdigest()[:12]}"


def software_versions() -> dict[str, str | None]:
    """Return the versions of the software that determines a result.

    The versions are recorded for reference and are not part of ``result_id``.  A
    package that is not installed is reported as ``None``.  ``iontenp_source``
    is the git commit of the imported source (see :func:`iontenp_source`).
    """
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in SOFTWARE_VERSION_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    versions["iontenp_source"] = iontenp_source()
    return versions


__all__ = [
    "IDENTITY_SCHEMA_VERSION",
    "evolution_run_identity",
    "evolution_schemes",
    "iontenp_source",
    "software_versions",
]
