"""Numerical-scheme identifiers shared by solver output and run identity."""

from __future__ import annotations

TAU_INTEGRATION_SCHEME = "normalized_auxiliary_ode_v1"
COOLING_DIAGNOSTIC_INTEGRATION_SCHEME = (
    "solver_internal_breakpoint_trapezoid_dense_interpolation_v1"
)

# Requested-tau samples: root of the dense-output tau component, then the
# dense-output state at that time. No extra ODE solve and no state interpolation
# between stored result samples.
TAU_EVAL_SAMPLING_SCHEME = "dense_output_tau_root_brentq_v1"

__all__ = [
    "COOLING_DIAGNOSTIC_INTEGRATION_SCHEME",
    "TAU_EVAL_SAMPLING_SCHEME",
    "TAU_INTEGRATION_SCHEME",
]
