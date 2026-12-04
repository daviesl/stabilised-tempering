"""Weight and model-probability diagnostics."""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.special import logsumexp


def normalize_log_weights(log_weights: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Normalise a vector of log weights with a log-sum-exp reduction.

    Return both normalised log weights and the removed log normalising constant."""

    log_norm = logsumexp(log_weights)
    return log_weights - log_norm, log_norm


def ess_from_log_weights(log_weights: jnp.ndarray) -> jnp.ndarray:
    """Compute effective sample size from normalised or unnormalised log weights.

    The calculation is performed in log space and is invariant to additive constants."""

    log_w_norm, _ = normalize_log_weights(log_weights)
    return jnp.exp(-logsumexp(2.0 * log_w_norm))


def model_probabilities(model_id: jnp.ndarray, log_weights: jnp.ndarray, model_ids: jnp.ndarray) -> jnp.ndarray:
    """Aggregate weighted particle mass for an ordered list of model identifiers.

    The returned vector follows ``model_ids`` and assigns zero to unrepresented models."""

    log_w_norm, _ = normalize_log_weights(log_weights)
    masks = model_id[None, :] == model_ids[:, None]
    masked = jnp.where(masks, log_w_norm[None, :], -jnp.inf)
    return jnp.exp(logsumexp(masked, axis=1))


def model_counts(model_id: jnp.ndarray, model_ids: jnp.ndarray) -> jnp.ndarray:
    """Count particles belonging to each ordered model identifier.

    The result follows ``model_ids`` and uses an integer dtype."""

    return jnp.sum(model_id[None, :] == model_ids[:, None], axis=1)
