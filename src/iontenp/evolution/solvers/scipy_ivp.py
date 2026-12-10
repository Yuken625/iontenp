"""SciPy solve_ivp wrapper used by evolution solvers."""

from __future__ import annotations

from typing import Callable

import numpy as np
import numpy.typing as npt

from iontenp.evolution.config import SolverOptions

Array1D = npt.NDArray[np.float64]


def supports_jac_sparsity(method: str) -> bool:
    """Return True if solve_ivp method supports jac_sparsity."""
    return method.lower() in {"radau", "bdf"}


def should_use_jac_sparsity(method: str, use_jac_sparsity: bool | None) -> bool:
    """Resolve jac_sparsity usage from solver method and user override."""
    if use_jac_sparsity is None:
        return supports_jac_sparsity(method)
    if use_jac_sparsity and not supports_jac_sparsity(method):
        return False
    return bool(use_jac_sparsity)


def solve_ivp_checked(
    *,
    solver: SolverOptions,
    fun: Callable[[float, Array1D], Array1D],
    t_span_s: tuple[float, float],
    y0: Array1D,
    t_eval_s: Array1D | None,
    events: object | None = None,
    jac: object | None = None,
    jac_sparsity: object | None = None,
    dense_output: bool = False,
    error_prefix: str = "ODE solve",
):
    """Run scipy.integrate.solve_ivp and convert solver failures to RuntimeError."""
    try:
        from scipy.integrate import solve_ivp
    except Exception as exc:
        raise ModuleNotFoundError(
            "Plasma evolution requires scipy.integrate.solve_ivp. "
            "Install scipy to run evolution solvers."
        ) from exc

    kwargs: dict[str, object] = {
        "method": solver.method,
        "rtol": float(solver.rtol),
        "atol": float(solver.atol),
    }
    if solver.max_step is not None:
        kwargs["max_step"] = float(solver.max_step)
    if jac is not None:
        kwargs["jac"] = jac
    if jac_sparsity is not None and should_use_jac_sparsity(solver.method, solver.use_jac_sparsity):
        kwargs["jac_sparsity"] = jac_sparsity
    if events is not None:
        kwargs["events"] = events
    if dense_output:
        kwargs["dense_output"] = True

    sol = solve_ivp(
        fun,
        t_span_s,
        np.asarray(y0, dtype=np.float64),
        t_eval=None if t_eval_s is None else np.asarray(t_eval_s, dtype=np.float64),
        **kwargs,
    )
    if not sol.success:
        raise RuntimeError(f"{error_prefix} failed: {sol.message}")
    return sol


__all__ = ["solve_ivp_checked", "should_use_jac_sparsity", "supports_jac_sparsity"]
