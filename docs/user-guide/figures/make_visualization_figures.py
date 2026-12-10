"""Generate the figures shown in the visualization guide.

The docs build does not run calculations, so the images are committed together
with this script. Run it from any directory with AtomDB 3.1.3 prepared
(including the AtomDB emissivity files for the spectra):

    python docs/user-guide/figures/make_visualization_figures.py

It writes one PNG per figure and ``visualization_figures.json`` (the generation
conditions) next to this file. The calls match those shown in
``docs/user-guide/visualization-results.md``; keep the two consistent.
"""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

import iontenp

OUTPUT_DIR = Path(__file__).resolve().parent
ATOMIC_DATA = "atomdb:3.1.3"
DPI = 150
ELEMENTS = ("H", "He", "O", "Fe")
V_SHOCK_KM_S = 1000.0
T_SPAN_S = (0.0, 5.0e14)
SPECTRUM_TAU_CM3_S = 1.0e11
SPECTRA_TAU_CM3_S = (1.0e10, 1.0e11)
ENERGY_EDGES_KEV = np.geomspace(0.1, 20.0, 2001)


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
        elements=ELEMENTS,
        n_ion_cm3=1.0,
        v_shock_km_s=V_SHOCK_KM_S,
        atomic_data=ATOMIC_DATA,
    )
    result = iontenp.evolve(problem, t_span_s=T_SPAN_S)
    spectrum = iontenp.synthesize_snapshot_spectrum(
        result,
        tau_cm3_s=SPECTRUM_TAU_CM3_S,
        energy_edges_keV=ENERGY_EDGES_KEV,
    )
    spectra = iontenp.synthesize_snapshot_spectra(
        result, list(SPECTRA_TAU_CM3_S), ENERGY_EDGES_KEV
    )

    figures = {
        "evolution_temperature.png": iontenp.plot_evolution(
            result, quantity="temperature"
        ),
        "evolution_ion_fraction.png": iontenp.plot_evolution(
            result, quantity="ion_fraction", elements=("O", "Fe")
        ),
        "evolution_density.png": iontenp.plot_evolution(result, quantity="density"),
        "evolution_energy.png": iontenp.plot_evolution(result, quantity="energy"),
        "spectrum_components.png": iontenp.plot_spectrum(spectrum),
        "spectrum_elements.png": iontenp.plot_element_spectra(
            spectrum, elements=("O", "Fe")
        ),
        "spectra_by_tau.png": iontenp.plot_spectra(
            spectra, energy_range_keV=(0.4, 1.2)
        ),
    }
    for name, fig in figures.items():
        fig.savefig(OUTPUT_DIR / name, dpi=DPI, bbox_inches="tight")

    conditions = {
        "script": Path(__file__).name,
        "iontenp_version": version("iontenp"),
        "git_commit": _git_commit(),
        "atomic_data": ATOMIC_DATA,
        "elements": list(ELEMENTS),
        "v_shock_km_s": V_SHOCK_KM_S,
        "t_span_s": list(T_SPAN_S),
        "spectrum_tau_cm3_s": SPECTRUM_TAU_CM3_S,
        "spectra_tau_cm3_s": list(SPECTRA_TAU_CM3_S),
        "energy_edges_keV": "geomspace(0.1, 20.0, 2001)",
        "dpi": DPI,
        "figures": sorted(figures),
    }
    (OUTPUT_DIR / "visualization_figures.json").write_text(
        json.dumps(conditions, indent=2) + "\n"
    )
    print(json.dumps(conditions, indent=2))


if __name__ == "__main__":
    main()
