"""Generate the stop-condition figure of the evolution guide.

The docs build does not run calculations, so the image is committed together
with this script. Run it from any directory with AtomDB 3.1.3 prepared:

    python docs/user-guide/figures/make_stop_condition_figure.py

It writes ``stop_condition.png`` and ``stop_condition.json`` (the generation
conditions) next to this file. The run is the one of the minimal evolution
quickstart, once without and once with a temperature floor.
"""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import iontenp

OUTPUT_DIR = Path(__file__).resolve().parent
ATOMIC_DATA = "atomdb:3.1.3"
DPI = 150
T_SPAN_S = (0.0, 5.0e14)
STOP_KEV = 1.17
STYLE = {
    "font.family": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 11.0,
    "axes.labelsize": 12.0,
    "legend.fontsize": 11.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
}


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=OUTPUT_DIR,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def main() -> None:
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"),
        n_ion_cm3=1.0,
        v_shock_km_s=1000.0,
        atomic_data=ATOMIC_DATA,
    )
    full = iontenp.evolve(problem, t_span_s=T_SPAN_S)
    stopped = iontenp.evolve(
        problem,
        t_span_s=T_SPAN_S,
        solver_options={"stop_below_electron_temperature_keV": STOP_KEV},
    )

    with plt.style.context(["default", STYLE]):
        fig, axes = plt.subplots(
            2, 1, figsize=(7.10, 4.6), sharex=True, constrained_layout=True,
            gridspec_kw={"height_ratios": (2, 1)},
        )
        for ax in axes:
            for result, kwargs in (
                (full, {"color": "0.6", "lw": 1.0, "label": "without a stop setting"}),
                (stopped, {"color": "black", "lw": 1.6, "label": "stop below 1.17 keV"}),
            ):
                mask = result.tau_cm3_s > 0.0
                ax.plot(result.tau_cm3_s[mask], result.kt_keV["e"][mask], **kwargs)
            ax.axhline(STOP_KEV, color="C3", ls="--", lw=1.0, label="threshold")
            ax.plot(
                stopped.tau_cm3_s[-1], stopped.kt_keV["e"][-1], "o", color="C3", ms=5
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylabel(r"$kT_\mathrm{e}$ (keV)")
        axes[1].set_ylim(1.12, 1.21)
        axes[1].set_yticks([1.13, 1.15, 1.17, 1.19])
        axes[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[1].set_xlabel(r"$\tau$ (cm$^{-3}$ s)")
        axes[0].legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.savefig(OUTPUT_DIR / "stop_condition.png", dpi=DPI)

    conditions = {
        "script": Path(__file__).name,
        "iontenp_version": version("iontenp"),
        "git_commit": _git_commit(),
        "atomic_data": ATOMIC_DATA,
        "elements": ["H", "He", "O"],
        "v_shock_km_s": 1000.0,
        "t_span_s": list(T_SPAN_S),
        "stop_below_electron_temperature_keV": STOP_KEV,
        "terminated_early": stopped.meta.get("terminated_early"),
        "termination_reason": stopped.meta.get("termination_reason"),
        "stop_tau_cm3_s": float(stopped.tau_cm3_s[-1]),
        "dpi": DPI,
    }
    (OUTPUT_DIR / "stop_condition.json").write_text(json.dumps(conditions, indent=2) + "\n")
    print(json.dumps(conditions, indent=2))


if __name__ == "__main__":
    main()
