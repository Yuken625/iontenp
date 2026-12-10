"""Generate the figures shown in the spectral synthesis guide.

The docs build does not run calculations, so the images are committed together
with this script. Run it from any directory with AtomDB 3.1.3 prepared and the
AtomDB emissivity files available:

    python docs/user-guide/figures/make_spectral_synthesis_figures.py

It writes one PNG per figure and ``spectral_synthesis_figures.json`` (the
generation conditions) next to this file. The calculation is the example of
``docs/user-guide/spectral-synthesis.md``, continued from the minimal evolution
quickstart; keep them identical.
"""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import iontenp

OUTPUT_DIR = Path(__file__).resolve().parent
ATOMIC_DATA = "atomdb:3.1.3"
DPI = 150
ENERGY_EDGES_KEV = np.geomspace(0.1, 20.0, 2001)
SPECTRUM_TAU_CM3_S = 1.0e11
SPECTRA_TAU_CM3_S = (1.0e10, 1.0e11, 1.0e12)
# Thermal broadening: O VIII Ly-alpha at an early age, when the O ions are hot.
BROADENING_TAU_CM3_S = 1.0e10
BROADENING_EDGES_KEV = np.linspace(0.645, 0.660, 151)  # 0.1 eV bins
BROADENING_MAPPING = {"O": 5.0}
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


def _broadening_figure(result) -> dict:
    cases = {
        "thermal_broadening=False": False,
        "thermal_broadening=True": True,
        'thermal_broadening={"O": 5.0}': BROADENING_MAPPING,
    }
    styles = {
        "thermal_broadening=False": {"color": "0.6", "lw": 1.0},
        "thermal_broadening=True": {"color": "black", "lw": 1.4},
        'thermal_broadening={"O": 5.0}': {"color": "C0", "lw": 1.2, "ls": "--"},
    }
    widths = np.diff(BROADENING_EDGES_KEV)
    with plt.style.context(["default", STYLE]):
        fig, ax = plt.subplots(figsize=(7.10, 3.0), constrained_layout=True)
        for label, setting in cases.items():
            spectrum = iontenp.synthesize_snapshot_spectrum(
                result,
                tau_cm3_s=BROADENING_TAU_CM3_S,
                energy_edges_keV=BROADENING_EDGES_KEV,
                thermal_broadening=setting,
            )
            ax.stairs(
                spectrum.total / widths / 1.0e-12,
                BROADENING_EDGES_KEV,
                label=label,
                **styles[label],
            )
        ax.set_xlim(0.650, 0.657)
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel(r"$10^{-12}$ photons cm$^{-3}$ s$^{-1}$ keV$^{-1}$")
        ax.legend(loc="upper right", frameon=False)
        fig.savefig(OUTPUT_DIR / "spectral_synthesis_thermal_broadening.png", dpi=DPI)
    kt_o = float(np.interp(BROADENING_TAU_CM3_S, result.tau_cm3_s, result.kt_keV["O"]))
    return {
        "tau_cm3_s": BROADENING_TAU_CM3_S,
        "energy_edges_keV": "linspace(0.645, 0.660, 151)",
        "mapping": BROADENING_MAPPING,
        "sampled_O_kT_keV": kt_o,
    }


def main() -> None:
    # Same calculation as the minimal evolution quickstart.
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"),
        n_ion_cm3=1.0,
        v_shock_km_s=1000.0,
        atomic_data=ATOMIC_DATA,
    )
    result = iontenp.evolve(problem, t_span_s=(0.0, 5.0e14))

    # Same calls as the spectral synthesis guide.
    spectrum = iontenp.synthesize_snapshot_spectrum(
        result,
        tau_cm3_s=SPECTRUM_TAU_CM3_S,
        energy_edges_keV=ENERGY_EDGES_KEV,
        include_eebrems=False,
        thermal_broadening=False,
    )
    spectra = iontenp.synthesize_snapshot_spectra(
        result, list(SPECTRA_TAU_CM3_S), ENERGY_EDGES_KEV
    )
    figures = {
        "spectral_synthesis_components.png": iontenp.plot_spectrum(spectrum),
        "spectral_synthesis_elements.png": iontenp.plot_element_spectra(
            spectrum, elements=("He", "O")
        ),
        "spectral_synthesis_ages.png": iontenp.plot_spectra(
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
        "elements": ["H", "He", "O"],
        "v_shock_km_s": 1000.0,
        "t_span_s": [0.0, 5.0e14],
        "spectrum_tau_cm3_s": SPECTRUM_TAU_CM3_S,
        "spectra_tau_cm3_s": list(SPECTRA_TAU_CM3_S),
        "energy_edges_keV": "geomspace(0.1, 20.0, 2001)",
        "thermal_broadening": _broadening_figure(result),
        "dpi": DPI,
        "figures": sorted([*figures, "spectral_synthesis_thermal_broadening.png"]),
    }
    (OUTPUT_DIR / "spectral_synthesis_figures.json").write_text(
        json.dumps(conditions, indent=2) + "\n"
    )
    print(json.dumps(conditions, indent=2))


if __name__ == "__main__":
    main()
