"""Thermal Coulomb energy-exchange terms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from iontenp.core.constants import E_CHARGE_ESU
from iontenp.core.plasma import PlasmaComposition, PlasmaState
from iontenp.evolution.collisions import (
    CoulombExchangeModel,
    coulomb_logarithm_ohshiro2024,
    coulomb_logarithm_stage_pairs_ls_tensor,
    debye_length_cm,
    pair_logarithm_bases,
)
from iontenp.evolution.state import RuntimePlasmaState

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PreparedThermalExchange:
    """Static coefficients for Coulomb thermal exchange."""

    electron_index: int
    ion_indices: npt.NDArray[np.int64]
    inv_masses_g: Array1D
    pair_mass_prefactor: Array2D
    offdiag_mask: npt.NDArray[np.bool_]
    positive_charge_axes: tuple[Array1D, ...]
    positive_charge_squared: tuple[Array1D, ...]
    positive_charge_squared_log: tuple[Array1D, ...]
    positive_log_charge: tuple[Array1D, ...]
    stage_pair_indices: npt.NDArray[np.int64]
    stage_charge_products: tuple[Array2D, ...]
    stage_max_log_charge_products: Array1D
    stage_max_log_charge_product_matrix: Array2D
    stage_gather_index: npt.NDArray[np.int64]
    padded_charge_squared: Array2D
    padded_log_charge: Array2D
    padded_charge_squared_log: Array2D


def prepare_thermal_exchange(composition: PlasmaComposition) -> PreparedThermalExchange:
    """Prepare static thermal-exchange coefficients for one plasma composition."""
    masses_g = np.asarray(composition.masses_g, dtype=np.float64)
    inv_masses_g = 1.0 / masses_g
    pair_mass_prefactor = (
        4.0
        * np.sqrt(2.0 * np.pi)
        * E_CHARGE_ESU**4
        * (inv_masses_g[:, None] * inv_masses_g[None, :])
    ).astype(np.float64)
    offdiag_mask = np.ones(pair_mass_prefactor.shape, dtype=bool)
    np.fill_diagonal(offdiag_mask, False)
    pair_mass_prefactor = np.where(offdiag_mask, pair_mass_prefactor, 0.0)

    positive_charge_axes = (
        np.ones(1, dtype=np.float64),
        *(
            np.arange(1, atomic_number + 1, dtype=np.float64)
            for atomic_number in composition.atomic_numbers
        ),
    )
    pair_indices: list[tuple[int, int]] = []
    charge_products: list[Array2D] = []
    max_log_charge_products: list[float] = []
    charge_squared: list[Array1D] = []
    charge_squared_log: list[Array1D] = []
    log_charge: list[Array1D] = []
    for i, charge_i in enumerate(positive_charge_axes):
        charge_i.setflags(write=False)
        squared = charge_i**2
        squared_log = squared * np.log(charge_i)
        squared.setflags(write=False)
        squared_log.setflags(write=False)
        charge_squared.append(squared)
        charge_squared_log.append(squared_log)
        log_q = np.log(charge_i)
        log_q.setflags(write=False)
        log_charge.append(log_q)
        for j in range(i, len(positive_charge_axes)):
            product = np.multiply.outer(charge_i, positive_charge_axes[j]).astype(
                np.float64,
                copy=False,
            )
            log_product = np.log(product)
            product.setflags(write=False)
            log_product.setflags(write=False)
            pair_indices.append((i, j))
            charge_products.append(product)
            max_log_charge_products.append(float(np.max(log_product)))
    stage_pair_indices = np.asarray(pair_indices, dtype=np.int64)
    stage_pair_indices.setflags(write=False)
    stage_max_log_charge_products = np.asarray(max_log_charge_products, dtype=np.float64)
    stage_max_log_charge_products.setflags(write=False)
    n_species = len(positive_charge_axes)
    stage_max_log_charge_product_matrix = np.zeros((n_species, n_species), dtype=np.float64)
    stage_max_log_charge_product_matrix[stage_pair_indices[:, 0], stage_pair_indices[:, 1]] = (
        stage_max_log_charge_products
    )
    stage_max_log_charge_product_matrix[stage_pair_indices[:, 1], stage_pair_indices[:, 0]] = (
        stage_max_log_charge_products
    )
    stage_max_log_charge_product_matrix.setflags(write=False)

    # Positive charge stages of every species padded to a common width, for
    # batched pair sums. Gather index entries point into the ion-fraction block
    # (composition order) extended by a zero slot (padding) and a one slot
    # (the electron's single unit-charge stage). Padded stages have zero
    # weight, so they add exact zeros to every stage sum.
    n_stage_total = int(np.sum(np.asarray(composition.atomic_numbers) + 1))
    width = max(len(charge) for charge in positive_charge_axes)
    stage_gather_index = np.full((n_species, width), n_stage_total, dtype=np.int64)
    stage_gather_index[0, 0] = n_stage_total + 1
    padded_charge_squared = np.zeros((n_species, width), dtype=np.float64)
    padded_log_charge = np.zeros((n_species, width), dtype=np.float64)
    padded_charge_squared_log = np.zeros((n_species, width), dtype=np.float64)
    offset = 0
    for k, charge in enumerate(positive_charge_axes):
        n_positive = charge.size
        if k > 0:
            stage_gather_index[k, :n_positive] = offset + 1 + np.arange(n_positive)
            offset += n_positive + 1
        padded_charge_squared[k, :n_positive] = charge_squared[k]
        padded_log_charge[k, :n_positive] = log_charge[k]
        padded_charge_squared_log[k, :n_positive] = charge_squared_log[k]
    for array in (
        stage_gather_index,
        padded_charge_squared,
        padded_log_charge,
        padded_charge_squared_log,
    ):
        array.setflags(write=False)

    pair_mass_prefactor.setflags(write=False)
    offdiag_mask.setflags(write=False)
    inv_masses_g.setflags(write=False)
    return PreparedThermalExchange(
        electron_index=composition.electron_index,
        ion_indices=np.asarray(composition.ion_indices, dtype=np.int64),
        inv_masses_g=inv_masses_g,
        pair_mass_prefactor=pair_mass_prefactor,
        offdiag_mask=offdiag_mask,
        positive_charge_axes=positive_charge_axes,
        positive_charge_squared=tuple(charge_squared),
        positive_charge_squared_log=tuple(charge_squared_log),
        positive_log_charge=tuple(log_charge),
        stage_pair_indices=stage_pair_indices,
        stage_charge_products=tuple(charge_products),
        stage_max_log_charge_products=stage_max_log_charge_products,
        stage_max_log_charge_product_matrix=stage_max_log_charge_product_matrix,
        stage_gather_index=stage_gather_index,
        padded_charge_squared=padded_charge_squared,
        padded_log_charge=padded_log_charge,
        padded_charge_squared_log=padded_charge_squared_log,
    )


def _ion_fraction_block(plasma: PlasmaState | RuntimePlasmaState) -> Array1D:
    """Return ion fractions concatenated in composition order."""
    block = getattr(plasma, "ion_fraction_block", None)
    if block is not None:
        return np.asarray(block, dtype=np.float64)
    return np.concatenate(
        [
            np.asarray(plasma.ion_fractions[symbol], dtype=np.float64)
            for symbol in plasma.composition.element_symbols
        ]
    )


def _padded_positive_stage_fractions(
    plasma: PlasmaState | RuntimePlasmaState,
    prepared: PreparedThermalExchange,
) -> Array2D:
    """Return ``f_q`` of positive stages, shape ``(n_species, width)``.

    Row 0 is the electron (one stage of weight 1); padding is zero.
    """
    block = _ion_fraction_block(plasma)
    extended = np.zeros(block.size + 2, dtype=np.float64)
    extended[: block.size] = block
    extended[-1] = 1.0
    return extended[prepared.stage_gather_index]


def _exchange_rate_matrix(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    kt_erg: Array1D,
    coulomb_kernel: Array2D,
    prepared: PreparedThermalExchange,
) -> Array2D:
    densities = np.asarray(plasma.densities_cm3, dtype=np.float64)
    density_outer = densities[:, None] * densities[None, :]
    # Keep the pair thermal denominator positive and bounded away from zero on
    # implicit-solver trial states. This is a numerical guard, not a physical
    # temperature floor.
    thermal = np.maximum(
        kt_erg[:, None] * prepared.inv_masses_g[:, None]
        + kt_erg[None, :] * prepared.inv_masses_g[None, :],
        1e-40,
    )
    exchange = (
        prepared.pair_mass_prefactor
        * density_outer
        * np.asarray(coulomb_kernel, dtype=np.float64)
        / (thermal**1.5)
    )
    return np.where(prepared.offdiag_mask, exchange, 0.0)


def _internal_energy_rhs_with_kernel(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    kt_erg: Array1D,
    coulomb_kernel: Array2D,
    prepared: PreparedThermalExchange,
) -> Array1D:
    """Return antisymmetric pair exchange summed onto each species.

    A symmetric exchange matrix multiplied by ``kT_j - kT_i`` gives equal and
    opposite pair contributions, so the species energy derivatives sum to
    zero up to floating-point roundoff.
    """
    exchange = _exchange_rate_matrix(
        plasma=plasma,
        kt_erg=kt_erg,
        coulomb_kernel=coulomb_kernel,
        prepared=prepared,
    )
    delta_kt = kt_erg[None, :] - kt_erg[:, None]
    return np.sum(exchange * delta_kt, axis=1, dtype=np.float64)


def _stage_resolved_coulomb_kernel(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    kt_erg: Array1D,
    prepared: PreparedThermalExchange,
) -> Array2D:
    """Return the charge-stage-resolved dimensionless exchange kernel.

    Ion stage zero is excluded because neutral particles have no Coulomb
    charge factor. The electron uses a single unit-charge stage.
    """
    debye_cm = debye_length_cm(plasma, kt_erg)
    # Weighted stage charges f_q q^2 of all species, padded with exact zeros.
    stage_fractions = _padded_positive_stage_fractions(plasma, prepared)
    weighted_charge_squared = stage_fractions * prepared.padded_charge_squared
    second_moments = np.sum(weighted_charge_squared, axis=1, dtype=np.float64)
    charge_log_moments = np.sum(
        stage_fractions * prepared.padded_charge_squared_log, axis=1, dtype=np.float64
    )
    # All species pairs at once. ln Lambda_qr = min(C - ln q - ln r, Q) with
    # pair bases C (classical) and Q (quantum). When one branch holds for all
    # stage pairs and the floor of 2 is inactive, the double sum separates
    # into precomputed charge moments (one matrix expression).
    classical, quantum, _ = pair_logarithm_bases(
        kt_erg=kt_erg, inv_masses_g=prepared.inv_masses_g, debye_length_cm=debye_cm
    )
    max_log = prepared.stage_max_log_charge_product_matrix
    classical_all = classical <= quantum
    quantum_all = classical - max_log >= quantum
    moment_product = second_moments[:, None] * second_moments[None, :]
    kernel = np.where(
        classical_all,
        classical * moment_product
        - charge_log_moments[:, None] * second_moments[None, :]
        - second_moments[:, None] * charge_log_moments[None, :],
        quantum * moment_product,
    )
    # Mirror the i <= j values (the original evaluation order) so the kernel is
    # exactly symmetric; antisymmetric exchange then conserves energy to roundoff.
    kernel = np.triu(kernel) + np.triu(kernel, 1).T

    minimum_log = np.where(classical_all, classical - max_log, quantum)
    # Exact negation of the fast-path test, so non-finite logarithms also take
    # the validated per-pair path (which rejects non-finite bases).
    explicit = ~((classical_all | quantum_all) & (minimum_log >= 2.0))
    if np.any(explicit):
        # Pairs whose stages straddle the classical/quantum boundary, or that
        # reach the ln Lambda >= 2 floor, are summed stage by stage, all such
        # pairs in one batched double sum (i <= j, as in the pair loop order).
        pair_i, pair_j = np.nonzero(np.triu(explicit))
        ln_lambda = coulomb_logarithm_stage_pairs_ls_tensor(
            log_charge_i=prepared.padded_log_charge[pair_i],
            log_charge_j=prepared.padded_log_charge[pair_j],
            classical_base=classical[pair_i, pair_j],
            quantum_base=quantum[pair_i, pair_j],
        )
        values = np.einsum(
            "pq,pqr,pr->p",
            weighted_charge_squared[pair_i],
            ln_lambda,
            weighted_charge_squared[pair_j],
        )
        kernel[pair_i, pair_j] = values
        kernel[pair_j, pair_i] = values
    return kernel


def _coulomb_exchange_kernel(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    kt_erg: Array1D,
    coulomb_exchange_model: CoulombExchangeModel,
    prescribed_ln_lambda: float | None,
    prepared: PreparedThermalExchange,
) -> Array2D:
    """Build the complete dimensionless ``charge^4 * ln Lambda`` kernel."""
    if coulomb_exchange_model == "ohshiro2024":
        densities = np.asarray(plasma.densities_cm3, dtype=np.float64)
        ion_n = densities[prepared.ion_indices]
        ion_z = np.asarray(plasma.charge_states, dtype=np.float64)[prepared.ion_indices]
        z_mean = float(np.sum(ion_n * ion_z) / np.sum(ion_n))
        ln_lambda = coulomb_logarithm_ohshiro2024(
            kt_erg[prepared.electron_index],
            densities[prepared.electron_index],
            z_mean,
        )
        mean_charge_sq = np.asarray(plasma.charge_states, dtype=np.float64) ** 2
        return np.multiply.outer(mean_charge_sq, mean_charge_sq) * ln_lambda

    if coulomb_exchange_model == "prescribed_ln_lambda":
        if prescribed_ln_lambda is None:
            raise ValueError(
                "coulomb_exchange_model='prescribed_ln_lambda' requires prescribed_ln_lambda."
            )
        if not np.isfinite(prescribed_ln_lambda) or prescribed_ln_lambda <= 0.0:
            raise ValueError("prescribed_ln_lambda must be positive and finite.")
        charge_second_moments = np.asarray(
            plasma.charge_second_moments,
            dtype=np.float64,
        )
        return np.multiply.outer(charge_second_moments, charge_second_moments) * float(
            prescribed_ln_lambda
        )

    if coulomb_exchange_model == "stage_resolved":
        return _stage_resolved_coulomb_kernel(
            plasma=plasma,
            kt_erg=kt_erg,
            prepared=prepared,
        )

    raise ValueError(f"Unsupported Coulomb exchange model: {coulomb_exchange_model!r}.")


def internal_energy_rhs(
    _t: float,
    plasma: PlasmaState | RuntimePlasmaState,
    coulomb_exchange_model: CoulombExchangeModel = "stage_resolved",
    prescribed_ln_lambda: float | None = None,
    *,
    prepared: PreparedThermalExchange | None = None,
) -> Array1D:
    """Return conservative Coulomb exchange in ``erg cm^-3 s^-1``.

    This term only redistributes thermal energy between species; it contains
    no radiative or ionization-potential sink.
    """
    del _t
    prepared_exchange = (
        prepare_thermal_exchange(plasma.composition) if prepared is None else prepared
    )
    kt_erg = np.asarray(plasma.kt_erg, dtype=np.float64)

    coulomb_kernel = _coulomb_exchange_kernel(
        plasma=plasma,
        kt_erg=kt_erg,
        coulomb_exchange_model=coulomb_exchange_model,
        prescribed_ln_lambda=prescribed_ln_lambda,
        prepared=prepared_exchange,
    )
    return _internal_energy_rhs_with_kernel(
        plasma=plasma,
        kt_erg=kt_erg,
        coulomb_kernel=coulomb_kernel,
        prepared=prepared_exchange,
    )


@dataclass(frozen=True, slots=True)
class CoulombExchangePartials:
    """Partial derivatives of the Coulomb exchange vector ``Q`` (erg cm^-3 s^-1).

    ``Q_i = sum_j A_ij K_ij (kT_j - kT_i)`` depends on the state through the
    species temperatures ``kT`` (erg), the electron density ``n_e`` and the
    ion fractions. Pairs whose logarithm follows one branch for every charge
    stage depend on the fractions only through ``M_k = sum_q q^2 f_q`` and
    ``L_k = sum_q q^2 ln(q) f_q``; entry ``[i, k]`` of ``d_second_moment`` and
    ``d_log_moment`` is ``dQ_i / dM_k`` and ``dQ_i / dL_k``. Pairs that
    straddle the classical/quantum boundary contribute directly per stage in
    ``d_stage`` (columns in state-vector fraction order). ``d_ne`` holds
    ``dQ_i / dn_e`` at fixed ``kT``. Electron moments are constant.
    """

    d_kt: Array2D
    d_ne: Array1D
    d_second_moment: Array2D
    d_log_moment: Array2D
    d_stage: Array2D


def coulomb_exchange_partials(
    *,
    plasma: PlasmaState | RuntimePlasmaState,
    kt_erg: Array1D,
    coulomb_exchange_model: CoulombExchangeModel,
    prescribed_ln_lambda: float | None,
    prepared: PreparedThermalExchange,
) -> CoulombExchangePartials | None:
    """Return exact partials of :func:`internal_energy_rhs`, or ``None``.

    ``None`` means the analytic form does not hold at this state and the
    caller must differentiate numerically: the ``ohshiro2024`` model, an
    active ``ln Lambda >= 2`` floor or non-finite logarithm in the
    stage-resolved kernel, or any of the numerical guards on ``kT`` and the
    pair thermal denominator. For the stage-resolved model
    ``ln Lambda_qr = min(C_ij - ln q - ln r, Q_ij)`` with
    ``C_ij = ln(3 lambda_D mu_ij u_ij^2 / e^2)``,
    ``Q_ij = ln(2 lambda_D mu_ij sqrt(3) u_ij / hbar)``,
    ``u_ij^2 = kT_i/m_i + kT_j/m_j`` and
    ``lambda_D^-2 = 4 pi e^2 sum_s n_s M_s / kT_s``.
    """
    kt = np.asarray(kt_erg, dtype=np.float64)
    n = np.asarray(plasma.densities_cm3, dtype=np.float64)
    ie = prepared.electron_index
    if coulomb_exchange_model == "ohshiro2024" or np.any(kt <= 1e-30):
        return None
    inv_mass = prepared.inv_masses_g
    theta = kt[:, None] * inv_mass[:, None] + kt[None, :] * inv_mass[None, :]
    if np.any(theta <= 1e-40):
        return None

    second = np.asarray(plasma.charge_second_moments, dtype=np.float64)
    n_species = kt.size
    n_stage_total = int(np.sum(np.asarray(plasma.composition.atomic_numbers) + 1))
    d_stage = np.zeros((n_species, n_stage_total), dtype=np.float64)
    # Mixed pairs (i < j) and their per-stage rows dK_ij/df_q for species i and j.
    mixed_i = mixed_j = np.zeros(0, dtype=np.int64)
    rows_i = rows_j = np.zeros((0, prepared.padded_charge_squared.shape[1]), dtype=np.float64)
    if coulomb_exchange_model == "stage_resolved":
        stage_fractions = _padded_positive_stage_fractions(plasma, prepared)
        stage_weights = stage_fractions * prepared.padded_charge_squared
        log_moment = np.sum(
            stage_fractions * prepared.padded_charge_squared_log, axis=1, dtype=np.float64
        )
        log_moment[ie] = 0.0
        weight_sum = float(np.sum(n * second / kt))
        inv_lambda2 = 4.0 * np.pi * E_CHARGE_ESU**2 * weight_sum
        if not np.isfinite(inv_lambda2) or inv_lambda2 <= 0.0:
            return None
        classical, quantum, _ = pair_logarithm_bases(
            kt_erg=kt, inv_masses_g=inv_mass, debye_length_cm=float(1.0 / np.sqrt(inv_lambda2))
        )
        if not (np.all(np.isfinite(classical)) and np.all(np.isfinite(quantum))):
            return None
        max_log = prepared.stage_max_log_charge_product_matrix
        classical_all = classical <= quantum
        quantum_all = classical - max_log >= quantum
        mixed = ~(classical_all | quantum_all)
        minimum_log = np.minimum(classical - max_log, quantum)
        if np.any(minimum_log[prepared.offdiag_mask] < 2.0):
            return None
        base = np.where(classical_all, classical, np.where(quantum_all, quantum, 0.0))
        gamma = np.where(classical_all, 1.0, 0.0)
        moment_product = second[:, None] * second[None, :]
        # Weight of the classical branch; ln(lambda_D) always carries M_i M_j.
        classical_weight = np.where(classical_all, moment_product, 0.0)
        kernel = base * moment_product - gamma * (
            log_moment[:, None] * second[None, :] + second[:, None] * log_moment[None, :]
        )
        mixed_i, mixed_j = np.nonzero(np.triu(mixed, 1))
        if mixed_i.size:
            # No floor is active here (checked above), so ln Lambda_qr is the
            # branch minimum; padded stages carry zero weight.
            shifted = (
                classical[mixed_i, mixed_j][:, None, None]
                - prepared.padded_log_charge[mixed_i][:, :, None]
                - prepared.padded_log_charge[mixed_j][:, None, :]
            )
            pair_quantum = quantum[mixed_i, mixed_j][:, None, None]
            on_classical = shifted <= pair_quantum
            ln_lambda = np.where(on_classical, shifted, pair_quantum)
            w_i, w_j = stage_weights[mixed_i], stage_weights[mixed_j]
            values = np.einsum("pq,pqr,pr->p", w_i, ln_lambda, w_j)
            kernel[mixed_i, mixed_j] = kernel[mixed_j, mixed_i] = values
            classical_values = np.einsum("pq,pqr,pr->p", w_i, on_classical.astype(np.float64), w_j)
            classical_weight[mixed_i, mixed_j] = classical_weight[mixed_j, mixed_i] = (
                classical_values
            )
            # dK_ij / df at stages q >= 1 of species i and of species j.
            rows_i = prepared.padded_charge_squared[mixed_i] * np.einsum(
                "pqr,pr->pq", ln_lambda, w_j
            )
            rows_j = prepared.padded_charge_squared[mixed_j] * np.einsum(
                "pq,pqr->pr", w_i, ln_lambda
            )
        # d ln(lambda_D) / d(kT_k, n_e, M_k).
        g_kt = 0.5 * n * second / (kt**2 * weight_sum)
        h_ne = -0.5 * second[ie] / (kt[ie] * weight_sum)
        p_second = -0.5 * n / (kt * weight_sum)
        # d K_ij / d ln(u_ij^2): 1 on the classical branch, 1/2 on the quantum one.
        energy_weight = classical_weight + 0.5 * (moment_product - classical_weight)
    elif coulomb_exchange_model == "prescribed_ln_lambda":
        if prescribed_ln_lambda is None or not np.isfinite(prescribed_ln_lambda):
            return None
        log_moment = np.zeros(n_species, dtype=np.float64)
        base = np.full((n_species, n_species), float(prescribed_ln_lambda))
        gamma = np.zeros((n_species, n_species), dtype=np.float64)
        kernel = base * second[:, None] * second[None, :]
        g_kt = np.zeros(n_species)
        h_ne = 0.0
        p_second = np.zeros(n_species)
        energy_weight = np.zeros((n_species, n_species), dtype=np.float64)
    else:
        return None

    amplitude = prepared.pair_mass_prefactor * n[:, None] * n[None, :] / theta**1.5
    exchange = amplitude * kernel
    delta = kt[None, :] - kt[:, None]
    q = np.sum(exchange * delta, axis=1)
    moment_weight = amplitude * second[:, None] * second[None, :] * delta
    w = np.sum(moment_weight, axis=1)

    # dQ/dkT: logarithm (through lambda_D and u_ij^2), amplitude, and delta.
    d_kt = w[:, None] * g_kt[None, :]
    pair_log = amplitude * energy_weight * delta / theta
    d_kt += np.diag(np.sum(pair_log, axis=1) * inv_mass) + pair_log * inv_mass[None, :]
    amp_term = -1.5 * exchange * delta / theta
    d_kt += np.diag(np.sum(amp_term, axis=1) * inv_mass) + amp_term * inv_mass[None, :]
    d_kt += exchange - np.diag(np.sum(exchange, axis=1))

    d_ne = h_ne * w + exchange[:, ie] * delta[:, ie] / n[ie]
    d_ne[ie] += q[ie] / n[ie]

    row_term = amplitude * (base * second[None, :] - gamma * log_moment[None, :]) * delta
    col_term = amplitude * (base * second[:, None] - gamma * log_moment[:, None]) * delta
    d_second = w[:, None] * p_second[None, :] + np.diag(np.sum(row_term, axis=1)) + col_term
    gamma_weight = amplitude * gamma * delta
    d_log = -np.diag(np.sum(gamma_weight * second[None, :], axis=1)) - (
        gamma_weight * second[:, None]
    )

    if mixed_i.size:
        # Each mixed pair adds dQ_i and dQ_j through dK_ij/df of both species;
        # the electron's single stage is not a state column.
        coefficient_i = amplitude[mixed_i, mixed_j] * delta[mixed_i, mixed_j]
        coefficient_j = amplitude[mixed_j, mixed_i] * delta[mixed_j, mixed_i]
        width = prepared.padded_charge_squared.shape[1]
        for species, rows in ((mixed_i, rows_i), (mixed_j, rows_j)):
            columns = prepared.stage_gather_index[species]
            valid = (columns < n_stage_total) & (species != ie)[:, None]
            for target, coefficient in ((mixed_i, coefficient_i), (mixed_j, coefficient_j)):
                np.add.at(
                    d_stage,
                    (np.broadcast_to(target[:, None], (target.size, width))[valid], columns[valid]),
                    (coefficient[:, None] * rows)[valid],
                )
    return CoulombExchangePartials(
        d_kt=d_kt, d_ne=d_ne, d_second_moment=d_second, d_log_moment=d_log, d_stage=d_stage
    )


__all__ = [
    "Array1D",
    "CoulombExchangePartials",
    "coulomb_exchange_partials",
    "PreparedThermalExchange",
    "internal_energy_rhs",
    "prepare_thermal_exchange",
]
