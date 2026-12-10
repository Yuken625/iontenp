"""Generate the figures shown in the physics-and-numerics pages.

The docs build does not run calculations, so the images are committed together
with this script. Run it from any directory with AtomDB 3.1.3 prepared with
radiative cooling (``iontenp atomic-data prepare atomdb:3.1.3 --cooling``) and
with the AtomDB emissivity files available:

    python docs/physics-numerics/figures/make_physics_figures.py

It writes

- ``beta_initial_temperatures.png`` (shock-compression-beta.md),
- ``electron_energy_losses.png`` (coulomb-nei-cooling.md),
- ``fe_k_interpolation.png`` (broadening-normalization.md),

and ``physics_figures.json`` (the generation conditions) next to this file.
The Fe K figure reads the AtomDB emissivities through PyAtomDB directly,
because it shows the tabulated values that iontenp interpolates.
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import warnings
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
KEV_ERG = 1.602176634e-9
WIDTH_IN = 7.10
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
COLORS = {"e": "black", "H": "C0", "He": "C1", "O": "C2"}

# Figure 1: initial temperatures against beta.
BETA_ELEMENTS = ("H", "He", "O")
BETA_V_SHOCK_KM_S = 1000.0
BETA_SAMPLES = 80

# Figure 2: electron energy losses.
LOSS_ELEMENTS = ("H", "He", "C", "N", "O", "Ne", "Mg", "Si", "S", "Fe")
LOSS_V_SHOCK_KM_S = 1000.0
LOSS_T_SPAN_S = (0.0, 1.0e15)
# With radiative cooling the electrons cool catastrophically after a few
# 1e14 cm^-3 s; the run is stopped before the solver follows the collapse.
LOSS_RADIATIVE_STOP_KEV = 0.1
LOSS_CHOICES = ("none", "ionization", "ionization_and_radiation")

# Figure 3: Fe K emissivity between grid temperatures.
FE_Z = 26
FE_POPULATION_KT_KEV = 1.0
FE_POPULATION_TAU_CM3_S = 1.0e10
FE_K_BAND_KEV = (6.3, 7.0)
FE_EDGES_KEV = np.linspace(6.0, 7.5, 1501)
FE_KT_RANGE_KEV = (0.4, 1.4)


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


def beta_initial_temperatures() -> dict:
    beta_min = iontenp.beta_min(elements=BETA_ELEMENTS)
    betas = np.geomspace(beta_min, 1.0, BETA_SAMPLES)
    kt = {symbol: [] for symbol in ("e", *BETA_ELEMENTS)}
    for beta in betas:
        problem = iontenp.prepare_evolution_from_shock(
            elements=BETA_ELEMENTS,
            n_ion_cm3=1.0,
            v_shock_km_s=BETA_V_SHOCK_KM_S,
            atomic_data=ATOMIC_DATA,
            beta=float(min(beta, 1.0)) if beta > beta_min else "min",
        )
        state = problem.initial
        for symbol, value in zip(state.species_symbols, state.kt_erg):
            kt[symbol].append(value / KEV_ERG)

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0), constrained_layout=True)
    for symbol, values in kt.items():
        ax.plot(betas, values, color=COLORS[symbol], label=symbol)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\beta = T_\mathrm{e}/\langle T_\mathrm{i}\rangle_n$")
    ax.set_ylabel(r"Initial $kT$ (keV)")
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.savefig(OUTPUT_DIR / "beta_initial_temperatures.png", dpi=DPI)
    return {
        "elements": list(BETA_ELEMENTS),
        "v_shock_km_s": BETA_V_SHOCK_KM_S,
        "beta_min": beta_min,
        "common_kT_keV_at_beta_1": kt["e"][-1],
    }


def electron_energy_losses() -> dict:
    labels = {
        "none": '"none"',
        "ionization": '"ionization" (default)',
        "ionization_and_radiation": '"ionization_and_radiation"',
    }
    styles = {"none": ":", "ionization": "-", "ionization_and_radiation": "--"}
    final_kt = {}
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0), constrained_layout=True)
    for choice in LOSS_CHOICES:
        problem = iontenp.prepare_evolution_from_shock(
            elements=LOSS_ELEMENTS,
            n_ion_cm3=1.0,
            v_shock_km_s=LOSS_V_SHOCK_KM_S,
            atomic_data=ATOMIC_DATA,
            electron_energy_losses=choice,
        )
        solver_options = (
            {"stop_below_electron_temperature_keV": LOSS_RADIATIVE_STOP_KEV}
            if choice == "ionization_and_radiation"
            else None
        )
        result = iontenp.evolve(
            problem, t_span_s=LOSS_T_SPAN_S, solver_options=solver_options
        )
        tau = result.tau_cm3_s
        kte = result.kt_keV["e"]
        mask = tau > 0.0
        ax.plot(tau[mask], kte[mask], "k", linestyle=styles[choice], label=labels[choice])
        final_kt[choice] = float(kte[-1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e9, None)
    ax.set_ylim(0.1, 2.0)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$\tau$ (cm$^{-3}$ s)")
    ax.set_ylabel(r"$kT_\mathrm{e}$ (keV)")
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.savefig(OUTPUT_DIR / "electron_energy_losses.png", dpi=DPI)
    return {
        "elements": list(LOSS_ELEMENTS),
        "v_shock_km_s": LOSS_V_SHOCK_KM_S,
        "t_span_s": list(LOSS_T_SPAN_S),
        "radiative_run_stop_below_electron_temperature_keV": LOSS_RADIATIVE_STOP_KEV,
        "final_electron_kT_keV": final_kt,
    }


def _interpolate(rule: str, t, t1, t2, e1, e2):
    if rule == "linear":
        w = (t - t1) / (t2 - t1)
        return (1.0 - w) * e1 + w * e2
    if rule == "log-T weight":
        w = np.log(t / t1) / np.log(t2 / t1)
        return (1.0 - w) * e1 + w * e2
    if rule == "log-log":
        w = np.log(t / t1) / np.log(t2 / t1)
    else:  # log-inverse-T
        w = (1.0 / t - 1.0 / t1) / (1.0 / t2 - 1.0 / t1)
    return e1 ** (1.0 - w) * e2**w


def fe_k_interpolation() -> dict:
    import pyatomdb
    from pyatomdb.spectrum import NEISession

    centers = 0.5 * (FE_EDGES_KEV[:-1] + FE_EDGES_KEV[1:])
    in_band = (centers >= FE_K_BAND_KEV[0]) & (centers < FE_K_BAND_KEV[1])
    warnings.filterwarnings("ignore", message=".*no hydrogen.*")
    with contextlib.redirect_stdout(io.StringIO()):
        population = pyatomdb.apec.return_ionbal(
            FE_Z,
            FE_POPULATION_KT_KEV,
            tau=FE_POPULATION_TAU_CM3_S,
            init_pop="ionizing",
            teunit="keV",
        )
        session = NEISession(elements=[FE_Z])
        session.set_response(FE_EDGES_KEV, raw=True)
        grid = np.asarray(session.spectra.kTlist, dtype=float)
        lo = int(np.searchsorted(grid, FE_KT_RANGE_KEV[0])) - 1
        hi = int(np.searchsorted(grid, FE_KT_RANGE_KEV[1])) + 1
        nodes = grid[lo : hi + 1]
        emissivity = np.array(
            [
                np.sum(
                    np.asarray(
                        session.return_spectrum(
                            float(kt),
                            FE_POPULATION_TAU_CM3_S,
                            init_pop={FE_Z: population},
                            teunit="keV",
                            freeze_ion_pop=True,
                        ),
                        dtype=float,
                    )[in_band]
                )
                for kt in nodes
            ]
        )
    reference = emissivity[int(np.argmin(np.abs(nodes - 1.0)))]
    emissivity = emissivity / reference

    rules = {
        "linear": ("C3", "-"),
        "log-T weight": ("C1", "--"),
        "log-log": ("black", "-"),
        "log-inverse-T": ("C0", ":"),
    }
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.2), constrained_layout=True)
    for rule, (color, linestyle) in rules.items():
        for i in range(len(nodes) - 1):
            t = np.geomspace(nodes[i], nodes[i + 1], 40)
            ax.plot(
                t,
                _interpolate(rule, t, nodes[i], nodes[i + 1], emissivity[i], emissivity[i + 1]),
                color=color,
                linestyle=linestyle,
                label=rule if i == 0 else None,
            )
    ax.plot(nodes, emissivity, "o", color="black", markersize=4, label="AtomDB grid")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(nodes[0], nodes[-1])
    ax.set_xticks([0.4, 0.5, 0.7, 1.0, 1.4, 2.0])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$kT_\mathrm{e}$ (keV)")
    ax.set_ylabel("Fe K emissivity (relative)")
    ax.legend(ncols=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.savefig(OUTPUT_DIR / "fe_k_interpolation.png", dpi=DPI)
    return {
        "element_Z": FE_Z,
        "band_keV": list(FE_K_BAND_KEV),
        "ion_population": {
            "kT_keV": FE_POPULATION_KT_KEV,
            "tau_cm3_s": FE_POPULATION_TAU_CM3_S,
            "init_pop": "ionizing",
            "frozen": True,
        },
        "grid_kT_keV": nodes.tolist(),
        "normalized_at_kT_keV": float(nodes[int(np.argmin(np.abs(nodes - 1.0)))]),
        "pyatomdb_version": version("pyatomdb"),
    }


def main() -> None:
    with plt.style.context(["default", STYLE]):
        conditions = {
            "script": Path(__file__).name,
            "iontenp_version": version("iontenp"),
            "git_commit": _git_commit(),
            "atomic_data": ATOMIC_DATA,
            "dpi": DPI,
            "beta_initial_temperatures.png": beta_initial_temperatures(),
            "electron_energy_losses.png": electron_energy_losses(),
            "fe_k_interpolation.png": fe_k_interpolation(),
        }
    (OUTPUT_DIR / "physics_figures.json").write_text(
        json.dumps(conditions, indent=2) + "\n"
    )
    print(json.dumps(conditions, indent=2))


if __name__ == "__main__":
    main()
