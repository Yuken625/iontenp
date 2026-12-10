"""Generate the figures shown in the minimal evolution quickstart.

The docs build does not run calculations, so the images are committed together
with this script. Run it from any directory with AtomDB 3.1.3 prepared:

    python docs/getting-started/figures/make_minimal_evolution_figures.py

It writes ``minimal_evolution_temperature.png``,
``minimal_evolution_o_ion_fractions.png`` and ``minimal_evolution_figures.json``
(the generation conditions) next to this file. The calculation is the one in
``docs/getting-started/minimal-evolution.md``; keep the two identical.
"""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import iontenp

OUTPUT_DIR = Path(__file__).resolve().parent
ATOMIC_DATA = "atomdb:3.1.3"
DPI = 150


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
    # Same calculation as the quickstart.
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"),
        n_ion_cm3=1.0,
        v_shock_km_s=1000.0,
        atomic_data=ATOMIC_DATA,
    )
    result = iontenp.evolve(problem, t_span_s=(0.0, 5.0e14))

    figures = {
        "minimal_evolution_temperature.png": iontenp.plot_evolution(
            result, quantity="temperature"
        ),
        "minimal_evolution_o_ion_fractions.png": iontenp.plot_evolution(
            result, quantity="ion_fraction", elements=("O",)
        ),
    }
    for name, fig in figures.items():
        fig.savefig(OUTPUT_DIR / name, dpi=DPI, bbox_inches="tight")

    conditions = {
        "script": Path(__file__).name,
        "iontenp_version": version("iontenp"),
        "git_commit": _git_commit(),
        "atomic_data": ATOMIC_DATA,
        "dpi": DPI,
        "figures": sorted(figures),
        "final_electron_kT_keV": float(result.kt_keV["e"][-1]),
        "max_electron_kT_keV": float(result.kt_keV["e"].max()),
    }
    (OUTPUT_DIR / "minimal_evolution_figures.json").write_text(
        json.dumps(conditions, indent=2) + "\n"
    )
    print(json.dumps(conditions, indent=2))


if __name__ == "__main__":
    main()
