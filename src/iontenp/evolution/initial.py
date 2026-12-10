"""Initial-condition helpers for plasma evolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.core.plasma import PlasmaComposition, PlasmaState, mean_ion_mass_mu
from iontenp.evolution.state import electron_density_cm3_from_ion_fractions

SHOCK_JUMP_CONDITION = "strong_shock_mass_proportional"
"""Name of the jump condition used for post-shock temperatures, ``kT_s = (3/16) m_s v^2``."""

ShockBetaInput = float | Literal["min"]


@dataclass(frozen=True)
class _PostShockStateInitialization:
    state: PlasmaState
    beta_min: float
    beta_used: float
    mu_ion: float


def _make_plasma_state_from_shock_with_diagnostics(
    *,
    composition: PlasmaComposition,
    ion_fractions: Mapping[str, npt.ArrayLike],
    v_shock_km_s: float,
    beta: ShockBetaInput = "min",
) -> _PostShockStateInitialization:
    """Build a post-shock state and diagnostics used by orchestration layers."""
    if not np.isfinite(float(v_shock_km_s)) or float(v_shock_km_s) <= 0.0:
        raise ValueError("v_shock_km_s must be positive and finite.")
    if beta != "min" and (not np.isfinite(float(beta)) or float(beta) <= 0.0):
        raise ValueError("beta must be positive and finite, or 'min'.")

    v_cms = v_shock_km_s * 1.0e5
    kt_no_heating = 0.1875 * composition.masses_g * v_cms**2
    electron_density_cm3 = electron_density_cm3_from_ion_fractions(composition, ion_fractions)
    densities_cm3 = np.concatenate(([electron_density_cm3], composition.ion_densities_cm3)).astype(
        np.float64
    )
    ion = composition.ion_indices
    kbar = np.sum(densities_cm3 * kt_no_heating) / np.sum(densities_cm3)

    def ratio_for_mix(s: float) -> float:
        """Return electron-to-mean-ion ``kT`` after conservative mixing."""
        kt = kt_no_heating + s * (kbar - kt_no_heating)
        kt_ion = np.sum(densities_cm3[ion] * kt[ion]) / np.sum(densities_cm3[ion])
        kt_e = kt[composition.electron_index]
        return float(kt_e / kt_ion)

    beta_min = ratio_for_mix(0.0)
    beta_used = beta_min if beta == "min" else float(beta)
    if beta_used < beta_min * (1.0 - 1e-10) or beta_used > 1.0 + 1e-10:
        raise ValueError(f"beta must be in [{beta_min:.6e}, 1.0] for this composition.")

    if beta_used <= beta_min:
        s = 0.0
    elif beta_used >= 1.0:
        s = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if ratio_for_mix(mid) < beta_used:
                lo = mid
            else:
                hi = mid
        s = 0.5 * (lo + hi)

    # Linear mixing toward kbar conserves the density-weighted total thermal
    # energy while spanning beta_min (mass-proportional heating) through
    # beta=1 (instantaneous equipartition).
    kt_erg = (kt_no_heating + s * (kbar - kt_no_heating)).astype(np.float64)
    eps_erg_cm3 = (1.5 * densities_cm3 * kt_erg).astype(np.float64)
    state = PlasmaState(
        composition=composition,
        eps_erg_cm3=eps_erg_cm3,
        ion_fractions=ion_fractions,
    )
    mu_ion = float(mean_ion_mass_mu(composition))
    return _PostShockStateInitialization(
        state=state,
        beta_min=float(beta_min),
        beta_used=float(beta_used),
        mu_ion=mu_ion,
    )
