"""Coulomb screening and charge-stage helpers for thermal exchange."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import E_CHARGE_ESU, HBAR_ERG_S
from iontenp.core.plasma import PlasmaState
from iontenp.evolution.state import RuntimePlasmaState

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]
CoulombExchangeModel = Literal[
    "ohshiro2024",
    "prescribed_ln_lambda",
    "stage_resolved",
]
# v2: reduced-mass pair energy and the quantum closest-approach limit.
COULOMB_EXCHANGE_SCHEME = "charge_stage_kernel_v2"


def _stabilized_log_argument(value: float) -> float:
    return float(max(np.log(max(float(value), 1.0000001)), 2.0))


def coulomb_logarithm_ohshiro2024(kte_erg: float, ne_cm3: float, z_mean: float) -> float:
    """Return the scalar Coulomb logarithm used by Ohshiro et al. (2024)."""
    kte_erg = max(float(kte_erg), 1e-30)
    ne_cm3 = max(float(ne_cm3), 1e-30)
    z_mean = max(float(z_mean), 1e-12)
    argument = 3.0 / (2.0 * z_mean * E_CHARGE_ESU**3) * np.sqrt((kte_erg**3) / (np.pi * ne_cm3))
    return _stabilized_log_argument(argument)


def debye_length_cm(plasma: PlasmaState | RuntimePlasmaState, kt_erg: Array1D) -> float:
    """Return the multicomponent Debye length for the current plasma state."""
    densities = np.asarray(plasma.densities_cm3, dtype=np.float64)
    charge_second_moments = np.asarray(plasma.charge_second_moments, dtype=np.float64)
    temperatures = np.asarray(kt_erg, dtype=np.float64)
    if temperatures.shape != densities.shape:
        raise ValueError("kt_erg must match plasma species shape.")

    inv_lambda2 = (
        4.0
        * np.pi
        * E_CHARGE_ESU**2
        * np.sum(densities * charge_second_moments / np.maximum(temperatures, 1e-30))
    )
    if not np.isfinite(inv_lambda2) or inv_lambda2 <= 0.0:
        raise ValueError("Debye-length calculation produced a non-positive value.")
    return float(1.0 / np.sqrt(inv_lambda2))


def pair_logarithm_bases(
    *,
    kt_erg: Array1D,
    inv_masses_g: Array1D,
    debye_length_cm: float,
) -> tuple[Array2D, Array2D, Array2D]:
    """Return classical and quantum ``ln(lambda_D / b)`` bases for species pairs.

    For species ``i, j`` with ``u^2 = kT_i/m_i + kT_j/m_j`` and reduced mass
    ``mu = (1/m_i + 1/m_j)^-1``, the mean squared relative speed is ``3 u^2``.
    The classical distance of closest approach for unit charges is
    ``e^2 / (3 mu u^2)`` and the quantum (de Broglie) limit is
    ``hbar / (2 mu sqrt(3 u^2))``. Charges ``q, r`` multiply only the classical
    distance, so ``ln Lambda_qr = min(classical - ln q - ln r, quantum)``.
    For ``T_i = T_e`` and ``m_e << m_i`` the classical base reduces to
    Spitzer's ``b_0 = Z e^2 / (3 kT)``. Returns ``(classical, quantum, u^2)``.
    """
    debye_cm = float(debye_length_cm)
    if not np.isfinite(debye_cm) or debye_cm <= 0.0:
        raise ValueError("debye_length_cm must be positive and finite.")
    kt = np.asarray(kt_erg, dtype=np.float64)
    inv = np.asarray(inv_masses_g, dtype=np.float64)
    theta = np.maximum(kt[:, None] * inv[:, None] + kt[None, :] * inv[None, :], 1e-40)
    inv_sum = inv[:, None] + inv[None, :]
    classical = np.log(3.0 * debye_cm * theta / (inv_sum * E_CHARGE_ESU**2))
    quantum = np.log(2.0 * debye_cm * np.sqrt(3.0 * theta) / (HBAR_ERG_S * inv_sum))
    return classical, quantum, theta


def coulomb_logarithm_stage_pair_ls_matrix(
    *,
    log_charge_i: Array1D,
    log_charge_j: Array1D,
    classical_base: float,
    quantum_base: float,
) -> Array2D:
    """Return Coulomb logarithms for all positive charge stages of one pair.

    ``ln Lambda_qr = max(min(classical - ln q - ln r, quantum), 2)``; see
    :func:`pair_logarithm_bases`. Neutral stages are intentionally not
    accepted by callers: they carry zero charge weight.
    """
    classical = float(classical_base)
    quantum = float(quantum_base)
    if not (np.isfinite(classical) and np.isfinite(quantum)):
        raise ValueError("Coulomb logarithm bases must be finite.")
    log_i = np.asarray(log_charge_i, dtype=np.float64)
    log_j = np.asarray(log_charge_j, dtype=np.float64)
    return np.maximum(np.minimum(classical - log_i[:, None] - log_j[None, :], quantum), 2.0)


def coulomb_logarithm_stage_pairs_ls_tensor(
    *,
    log_charge_i: Array2D,
    log_charge_j: Array2D,
    classical_base: Array1D,
    quantum_base: Array1D,
) -> npt.NDArray[np.float64]:
    """Return :func:`coulomb_logarithm_stage_pair_ls_matrix` for many pairs at once.

    Inputs hold one species pair per row: ``ln q`` of the positive stages of
    each side (padded rows are allowed; callers give padding zero weight) and
    the scalar bases of the pair. The result has shape ``(n_pair, n_q, n_r)``.
    """
    classical = np.asarray(classical_base, dtype=np.float64)
    quantum = np.asarray(quantum_base, dtype=np.float64)
    if not (np.all(np.isfinite(classical)) and np.all(np.isfinite(quantum))):
        raise ValueError("Coulomb logarithm bases must be finite.")
    log_i = np.asarray(log_charge_i, dtype=np.float64)
    log_j = np.asarray(log_charge_j, dtype=np.float64)
    return np.maximum(
        np.minimum(
            classical[:, None, None] - log_i[:, :, None] - log_j[:, None, :],
            quantum[:, None, None],
        ),
        2.0,
    )


__all__ = [
    "Array1D",
    "COULOMB_EXCHANGE_SCHEME",
    "CoulombExchangeModel",
    "coulomb_logarithm_ohshiro2024",
    "coulomb_logarithm_stage_pair_ls_matrix",
    "coulomb_logarithm_stage_pairs_ls_tensor",
    "debye_length_cm",
    "pair_logarithm_bases",
]
