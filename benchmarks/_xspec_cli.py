"""Evaluate XSPEC models through the ``xspec`` command line of a separate HEASoft.

iontenp does not depend on HEASoft. This helper runs the ``xspec`` executable of
an existing HEASoft installation in a subprocess, so the benchmarks need neither
PyXspec nor a Python that matches the one HEASoft was built with. All requested
evaluations run in one XSPEC session, so data files such as the AtomDB
emissivities are loaded once.

Each evaluation defines its model anew with every parameter at its default,
then sets the requested parameters. After evaluating, the parameter names and
values are read back, and a value that differs from the request (or from the
parameter it is linked to) is an error. ``tclout modval`` (photons cm^-2 s^-1
per bin) prints ten significant digits, so the values differ from PyXspec's
``Model.values`` by at most about 5e-10 relative.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VNEI_PARAMETERS = (
    "kT", "H", "He", "C", "N", "O", "Ne", "Mg", "Si", "S", "Ar", "Ca", "Fe", "Ni",
    "Tau", "Redshift", "norm",
)  # fmt: skip
VNEI_ELEMENTS = VNEI_PARAMETERS[1:14]
_READBACK_RTOL = 1e-6
_LINK = re.compile(r"^=\s*p?(\d+)$")


class XspecNotAvailable(RuntimeError):
    """No usable HEASoft installation was given; the comparison was not executed."""


@dataclass(frozen=True)
class ModelEvaluation:
    """One model evaluation.

    ``parameters`` maps a 1-based parameter index to a value, or to a link
    ``"=pN"`` that ties it to parameter ``N``. ``model_strings`` are ``xset``
    settings applied just before this model is defined.
    """

    expression: str
    parameters: Mapping[int, float | str] = field(default_factory=dict)
    model_strings: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Evaluation:
    names: tuple[str, ...]
    parameters: np.ndarray  # parameter values read back from XSPEC
    values: np.ndarray  # photons cm^-2 s^-1 per bin


@dataclass(frozen=True)
class XspecRun:
    evaluations: tuple[Evaluation, ...]
    xspec_version: str
    headas: str


def resolve_headas(headas: str | os.PathLike | None) -> Path:
    """Return the HEASoft root, or raise ``XspecNotAvailable`` with the reason."""
    if not headas:
        raise XspecNotAvailable(
            "XSPEC comparison not executed: set HEADAS to the root of a HEASoft installation "
            "(the directory that contains headas-init.sh and bin/xspec)."
        )
    root = Path(headas).expanduser()
    missing = [p for p in ("headas-init.sh", "bin/xspec") if not (root / p).is_file()]
    if missing:
        raise XspecNotAvailable(
            f"XSPEC comparison not executed: {root} lacks {', '.join(missing)}."
        )
    return root


def _energies_command(edges_keV: np.ndarray, workdir: Path) -> str:
    edges = np.asarray(edges_keV, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("energy edges must be a strictly increasing 1-D array")
    lo, hi, n = float(edges[0]), float(edges[-1]), edges.size - 1
    if np.allclose(edges, np.geomspace(lo, hi, n + 1), rtol=1e-12, atol=0.0):
        return f"energies {lo} {hi} {n} log"
    np.savetxt(workdir / "energies.txt", edges, fmt="%.17g")
    return "energies energies.txt"


def _script(
    evaluations: Sequence[ModelEvaluation],
    energies: str,
    *,
    abund: str | None,
    model_strings: Mapping[str, str],
) -> str:
    lines = ["chatter 0", "query yes"]
    if abund is not None:
        lines.append(f"abund {abund}")
    lines += [f"xset {key} {value}" for key, value in model_strings.items()]
    lines += [
        energies,
        "set fh [open modval.txt w]",
        "set ph [open params.txt w]",
        "set nh [open names.txt w]",
    ]
    for evaluation in evaluations:
        lines += [f"xset {key} {value}" for key, value in evaluation.model_strings.items()]
        lines.append(f"model {evaluation.expression} & /*")
        for index, value in sorted(evaluation.parameters.items()):
            if isinstance(value, str):
                if not _LINK.match(value):
                    raise ValueError(f"parameter link must look like '=p1', got {value!r}")
                lines.append(f"newpar {int(index)} {value}")
            else:
                lines.append(f"newpar {int(index)} {float(value)!r}")
        lines += [
            "tclout modval",
            "puts $fh $xspec_tclout",
            "tclout modpar",
            "set npar $xspec_tclout",
            "set row {}",
            "set names {}",
            "for {set i 1} {$i <= $npar} {incr i} { tclout param $i; "
            "lappend row [lindex $xspec_tclout 0]; tclout pinfo $i; "
            "lappend names [lindex $xspec_tclout 0] }",
            "puts $ph $row",
            "puts $nh $names",
        ]
    lines += [
        "close $fh",
        "close $ph",
        "close $nh",
        "tclout version",
        "set vh [open version.txt w]; puts $vh $xspec_tclout; close $vh",
        "exit",
    ]
    return "\n".join(lines) + "\n"


def _check_readback(evaluation: ModelEvaluation, got: np.ndarray) -> None:
    for index, value in evaluation.parameters.items():
        if not 1 <= index <= got.size:
            raise RuntimeError(f"{evaluation.expression} has no parameter {index}")
        if isinstance(value, str):
            source = int(_LINK.match(value).group(1))
            want = got[source - 1]
        else:
            want = float(value)
        if not np.isclose(got[index - 1], want, rtol=_READBACK_RTOL, atol=0.0):
            raise RuntimeError(
                f"parameter {index} of {evaluation.expression} is {got[index - 1]}, "
                f"requested {value}"
            )


def run_xspec(
    evaluations: Sequence[ModelEvaluation],
    edges_keV: np.ndarray,
    *,
    headas: str | os.PathLike | None,
    abund: str | None = None,
    model_strings: Mapping[str, str] | None = None,
    timeout_s: float = 3600.0,
) -> XspecRun:
    """Evaluate every model on the given energy edges (keV) in one XSPEC session."""
    root = resolve_headas(headas)
    workdir = Path(tempfile.mkdtemp(prefix="iontenp-xspec-"))
    try:
        n_bins = np.asarray(edges_keV).size - 1
        script = _script(
            evaluations,
            _energies_command(edges_keV, workdir),
            abund=abund,
            model_strings=model_strings or {},
        )
        env = {**os.environ, "HEADAS": str(root), "IONTENP_XSPEC_WORKDIR": str(workdir)}
        command = (
            'source "$HEADAS/headas-init.sh" && '
            'export PFILES="$IONTENP_XSPEC_WORKDIR;$HEADAS/syspfiles" && exec xspec'
        )
        run = subprocess.run(
            ["bash", "-c", command],
            input=script,
            text=True,
            capture_output=True,
            cwd=workdir,
            env=env,
            timeout=timeout_s,
            check=False,
        )
        log = (run.stdout + run.stderr)[-4000:]
        if run.returncode != 0:
            raise RuntimeError(f"xspec exited with status {run.returncode}:\n{log}")
        try:
            rows = (workdir / "modval.txt").read_text().splitlines()
            params = (workdir / "params.txt").read_text().splitlines()
            names = (workdir / "names.txt").read_text().splitlines()
            version = (workdir / "version.txt").read_text().strip()
        except FileNotFoundError as exc:
            raise RuntimeError(f"xspec did not write {exc.filename}:\n{log}") from exc
        if not len(rows) == len(params) == len(names) == len(evaluations):
            raise RuntimeError(
                f"expected {len(evaluations)} evaluations, xspec wrote {len(rows)}:\n{log}"
            )
        results = []
        for evaluation, row, par, name in zip(evaluations, rows, params, names, strict=True):
            values = np.array(row.split(), dtype=np.float64)
            if values.shape != (n_bins,):
                raise RuntimeError(
                    f"{evaluation.expression} returned {values.size} values for {n_bins} bins:\n"
                    f"{log}"
                )
            got = np.array(par.split(), dtype=np.float64)
            _check_readback(evaluation, got)
            results.append(Evaluation(names=tuple(name.split()), parameters=got, values=values))
        return XspecRun(evaluations=tuple(results), xspec_version=version, headas=str(root))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@dataclass(frozen=True)
class VneiRequest:
    """One ``vnei`` evaluation: temperature, ionization age, and abundances."""

    kT_keV: float
    tau_cm3_s: float
    abundances: Mapping[str, float] = field(default_factory=dict)
    apeclogtinterp: str = "no"
    redshift: float = 0.0
    norm: float = 1.0

    def parameter_values(self) -> tuple[float, ...]:
        unknown = set(self.abundances) - set(VNEI_ELEMENTS)
        if unknown:
            raise ValueError(f"vnei has no abundance parameter for {sorted(unknown)}")
        if self.apeclogtinterp not in ("no", "yes"):
            raise ValueError("apeclogtinterp must be 'no' or 'yes'")
        elements = tuple(float(self.abundances.get(name, 1.0)) for name in VNEI_ELEMENTS)
        return (
            float(self.kT_keV),
            *elements,
            float(self.tau_cm3_s),
            float(self.redshift),
            float(self.norm),
        )


@dataclass(frozen=True)
class VneiResult:
    values: np.ndarray  # shape (n_requests, n_bins), photons cm^-2 s^-1 per bin
    xspec_version: str
    headas: str


def evaluate_vnei(
    requests: Sequence[VneiRequest],
    edges_keV: np.ndarray,
    *,
    headas: str | os.PathLike | None,
    neivers: str = "3.1.3",
    abund: str = "angr",
    timeout_s: float = 3600.0,
) -> VneiResult:
    """Evaluate ``vnei`` for every request, with every parameter set explicitly."""
    evaluations = [
        ModelEvaluation(
            "vnei",
            dict(enumerate(request.parameter_values(), start=1)),
            {"APECLOGTINTERP": request.apeclogtinterp},
        )
        for request in requests
    ]
    run = run_xspec(
        evaluations,
        edges_keV,
        headas=headas,
        abund=abund,
        model_strings={"NEIVERS": neivers},
        timeout_s=timeout_s,
    )
    for evaluation in run.evaluations:
        if evaluation.names != VNEI_PARAMETERS:
            raise RuntimeError(f"unexpected vnei parameters {evaluation.names}")
    return VneiResult(
        values=np.stack([e.values for e in run.evaluations]),
        xspec_version=run.xspec_version,
        headas=run.headas,
    )
