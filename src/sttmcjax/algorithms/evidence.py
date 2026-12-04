"""Model-conditional evidence and uncertainty estimators."""

import jax.numpy as jnp
from jax.scipy.special import logsumexp

from sttmcjax.diagnostics import model_counts


def _estimate_model_log_ratio(model_id, values, model_ids):
    """Estimate each model-conditional log mean of exponentiated particle values using equal weights."""
    masks = model_id[None, :] == model_ids[:, None]
    counts = jnp.sum(masks, axis=1)
    masked = jnp.where(masks, values[None, :], -jnp.inf)
    log_sum = logsumexp(masked, axis=1)
    return jnp.where(counts > 0, log_sum - jnp.log(jnp.maximum(counts, 1)), -jnp.inf)


def _estimate_model_weighted_log_ratio(model_id, values, log_weights, model_ids):
    """Estimate each model-conditional log mean using the current normalised particle weights."""
    masks = model_id[None, :] == model_ids[:, None]
    masked_log_weights = jnp.where(masks, log_weights[None, :], -jnp.inf)
    log_model_weight = logsumexp(masked_log_weights, axis=1)
    log_weighted_sum = logsumexp(jnp.where(masks, log_weights[None, :] + values[None, :], -jnp.inf), axis=1)
    return jnp.where(jnp.isfinite(log_model_weight), log_weighted_sum - log_model_weight, -jnp.inf)


def _model_conditional_ess_fraction(model_id, values, model_ids):
    """Compute conditional ESS divided by the represented particle count for every model."""
    masks = model_id[None, :] == model_ids[:, None]
    counts = jnp.sum(masks, axis=1)
    masked = jnp.where(masks, values[None, :], -jnp.inf)
    log_sum = logsumexp(masked, axis=1)
    log_sum_sq = logsumexp(2.0 * masked, axis=1)
    ess = jnp.exp(2.0 * log_sum - log_sum_sq)
    return jnp.where(counts > 0, ess / jnp.maximum(counts, 1), 0.0)


def _model_conditional_ess_total_fraction(model_id, values, model_ids, n_particles: int):
    """Compute each model conditional ESS as a fraction of the full particle population."""
    return _model_conditional_ess_fraction(model_id, values, model_ids) * (
        model_counts(model_id, model_ids).astype(jnp.result_type(values)) / float(n_particles)
    )


def _model_log_increment_proxy_se(model_id, values, model_ids):
    """Estimate model-wise log-increment uncertainty with a delta-method variance proxy."""
    masks = model_id[None, :] == model_ids[:, None]
    counts = jnp.sum(masks, axis=1)
    masked_values = jnp.where(masks, values[None, :], -jnp.inf)
    max_value = jnp.max(masked_values, axis=1)
    finite_max = jnp.isfinite(max_value)
    centred = jnp.where(masks & finite_max[:, None], jnp.exp(values[None, :] - max_value[:, None]), 0.0)
    mean = jnp.sum(centred, axis=1) / jnp.maximum(counts, 1)
    second = jnp.sum(centred**2, axis=1) / jnp.maximum(counts, 1)
    variance = jnp.maximum(second - mean**2, 0.0)
    se = jnp.sqrt(variance / jnp.maximum(counts, 1)) / jnp.maximum(mean, 1.0e-30)
    return jnp.where(counts > 1, se, jnp.inf)


def _model_log_increment_jackknife_se(model_id, values, model_ids):
    """Estimate model-wise log-increment uncertainty with a delete-one jackknife."""
    masks = model_id[None, :] == model_ids[:, None]
    counts = jnp.sum(masks, axis=1)
    masked_values = jnp.where(masks, values[None, :], -jnp.inf)
    max_value = jnp.max(masked_values, axis=1)
    finite_max = jnp.isfinite(max_value)
    scaled = jnp.where(masks & finite_max[:, None], jnp.exp(values[None, :] - max_value[:, None]), 0.0)
    sums = jnp.sum(scaled, axis=1)
    loo_mean = (sums[:, None] - scaled) / jnp.maximum(counts[:, None] - 1, 1)
    loo_log_mean = max_value[:, None] + jnp.log(jnp.maximum(loo_mean, 1.0e-30))
    loo_log_mean = jnp.where(masks, loo_log_mean, 0.0)
    mean_loo = jnp.sum(loo_log_mean, axis=1) / jnp.maximum(counts, 1)
    squared_error = jnp.where(masks, (loo_log_mean - mean_loo[:, None]) ** 2, 0.0)
    variance = (counts - 1) / jnp.maximum(counts, 1) * jnp.sum(squared_error, axis=1)
    return jnp.where(counts > 2, jnp.sqrt(jnp.maximum(variance, 0.0)), jnp.inf)
