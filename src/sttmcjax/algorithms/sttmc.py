"""Stabilised tempering weight utilities."""

from __future__ import annotations

import jax.numpy as jnp


def evidence_secant_log_inverse_weight(
    log_z_new: jnp.ndarray,
    log_z_previous: jnp.ndarray,
    gamma_new: float,
    gamma_previous: float,
) -> jnp.ndarray:
    """Evidence-based lower-bound log inverse stabilising weight.

    This is the log-scale form of the secant approximation used by the
    evidence-stabilised sampler for the non-adaptive case with lookahead
    `gamma_p = gamma_new`.
    """

    slope_to_one = (log_z_new - log_z_previous) * (1.0 - gamma_previous) / (gamma_new - gamma_previous)
    return -(log_z_new - gamma_new * (log_z_previous + slope_to_one))


def stabilized_log_unnormalized_model_path(
    temperatures: jnp.ndarray,
    final_log_evidence: jnp.ndarray,
    log_model_prior: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate the ideal unnormalised marginally stabilised model path.

    The path geometrically interpolates model-specific endpoint masses and is used by analytic examples."""

    return temperatures[:, None] * final_log_evidence[None, :] + log_model_prior[None, :]
