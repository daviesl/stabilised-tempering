"""Gaussian mixture model domain with saturated JAX arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


LOG_2PI = math.log(2.0 * math.pi)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GMMData:
    """Observed mixture data and bounds defining the saturated GMM parameterisation."""

    y: jnp.ndarray
    max_components: int

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (self.y,), self.max_components

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        (y,) = children
        return cls(y=y, max_components=aux_data)


def simplex_backward(unconstrained: jnp.ndarray) -> jnp.ndarray:
    """Inverse centred log-ratio transform used by the mixture target."""

    full = jnp.concatenate([unconstrained, -jnp.sum(unconstrained, keepdims=True)])
    shifted = jnp.exp(full - jnp.max(full))
    return shifted / jnp.sum(shifted)


def simplex_forward(simplex: jnp.ndarray) -> jnp.ndarray:
    """Map simplex weights to unconstrained centred log-ratio coordinates.

    This is the inverse of :func:`simplex_backward` on the simplex interior."""
    log_value = jnp.log(simplex)
    shift = jnp.mean(log_value)
    return log_value[:-1] - shift


def simplex_log_jac_det(unconstrained: jnp.ndarray) -> jnp.ndarray:
    """Return the log absolute Jacobian determinant of the inverse simplex transform.

    The value is evaluated from unconstrained centred log-ratio coordinates."""
    n_dim = unconstrained.shape[-1] + 1
    total = jnp.sum(unconstrained, keepdims=True)
    expanded = jnp.concatenate([unconstrained + total, jnp.zeros_like(total)])
    lse = logsumexp(expanded)
    return jnp.log(n_dim) + n_dim * total[0] - n_dim * lse


def gmm_param_dim(max_components: int) -> int:
    """Return the saturated parameter width for a maximum component count.

    The layout stores weights, ordered-mean spacings, and component log scales."""
    return (max_components - 1) + max_components + max_components


def _active_simplex_log_jac_det(raw: jnp.ndarray, active_dim: jnp.ndarray, max_dim: int) -> jnp.ndarray:
    """Evaluate an inverse-simplex log Jacobian on an active padded prefix."""
    idx = jnp.arange(max_dim)
    raw_padded = jnp.zeros((max_dim,)).at[: raw.shape[0]].set(raw)
    unconstrained_mask = idx < (active_dim - 1)
    raw_sum = jnp.sum(jnp.where(unconstrained_mask, raw_padded, 0.0))
    expanded = jnp.where(unconstrained_mask, raw_padded + raw_sum, -jnp.inf)
    expanded = expanded.at[active_dim - 1].set(0.0)
    active_dim_float = active_dim.astype(raw.dtype)
    return jnp.log(active_dim_float) + active_dim_float * raw_sum - active_dim_float * logsumexp(expanded)


def _active_simplex(raw: jnp.ndarray, active_dim: jnp.ndarray, max_dim: int) -> jnp.ndarray:
    """Decode an unconstrained active prefix into padded simplex weights."""
    idx = jnp.arange(max_dim)
    last_idx = active_dim - 1
    raw_padded = jnp.zeros((max_dim,)).at[: raw.shape[0]].set(raw)
    full_raw = jnp.where(idx < last_idx, raw_padded, 0.0)
    full_raw = full_raw.at[last_idx].set(-jnp.sum(jnp.where(idx < last_idx, full_raw, 0.0)))
    full_raw = jnp.where(idx < active_dim, full_raw, -jnp.inf)
    return jax.nn.softmax(full_raw)


def _active_simplex_forward_from_positive(positive: jnp.ndarray, active_dim: jnp.ndarray) -> jnp.ndarray:
    """Encode positive active weights into unconstrained centred log-ratio coordinates."""
    max_dim = positive.shape[0]
    idx = jnp.arange(max_dim)
    active = idx < active_dim
    simplex = jnp.where(active, positive, 0.0)
    simplex = simplex / jnp.sum(simplex)
    log_simplex = jnp.where(active, jnp.log(simplex), 0.0)
    shift = jnp.sum(log_simplex) / active_dim
    raw = log_simplex[:-1] - shift
    return jnp.where(idx[:-1] < active_dim - 1, raw, 0.0)


def gmm_active_simplex(raw: jnp.ndarray, active_dim: jnp.ndarray, max_dim: int) -> jnp.ndarray:
    """Decode an active simplex while ignoring padded saturated coordinates.

    The result retains fixed width with zeros beyond ``active_dim``."""
    return _active_simplex(raw, active_dim, max_dim)


def gmm_active_simplex_forward(simplex: jnp.ndarray, active_dim: jnp.ndarray) -> jnp.ndarray:
    """Encode an active simplex into padded unconstrained coordinates.

    Only the first ``active_dim`` entries participate in the transform."""
    max_dim = simplex.shape[0]
    idx = jnp.arange(max_dim)
    active = idx < active_dim
    clipped = jnp.clip(jnp.where(active, simplex, 1.0), 1e-30, 1.0)
    log_simplex = jnp.where(active, jnp.log(clipped), 0.0)
    shift = jnp.sum(log_simplex) / active_dim
    raw = log_simplex[:-1] - shift
    return jnp.where(idx[:-1] < active_dim - 1, raw, 0.0)


def gmm_active_simplex_log_jac_det(raw: jnp.ndarray, active_dim: jnp.ndarray, max_dim: int) -> jnp.ndarray:
    """Evaluate the active-simplex inverse-transform log Jacobian.

    Padded coordinates make no contribution."""
    return _active_simplex_log_jac_det(raw, active_dim, max_dim)


def gmm_log_halfnormal_logsigma(log_sigma: jnp.ndarray, sigma: float = 10.0) -> jnp.ndarray:
    """Evaluate a half-normal scale prior after a logarithmic transformation.

    The returned density includes the log-scale Jacobian."""
    scale = jnp.asarray(sigma, dtype=log_sigma.dtype)
    value = jnp.exp(log_sigma)
    return jnp.log(2.0) - 0.5 * LOG_2PI - jnp.log(scale) - 0.5 * (value / scale) ** 2 + log_sigma


def gmm_log_likelihood(model_id: jnp.ndarray, theta: jnp.ndarray, data: GMMData) -> jnp.ndarray:
    """Batched 1D GMM log likelihood.

    `model_id` is the number of components. `theta` is saturated with layout:
    weights logits `[max_components - 1]`, spacing logits `[max_components]`,
    log sigmas `[max_components]`.
    """

    max_k = data.max_components
    w_slice = theta[:, : max_k - 1]
    imd_slice = theta[:, max_k - 1 : 2 * max_k - 1]
    log_sigma = theta[:, 2 * max_k - 1 : 3 * max_k - 1]
    component_idx = jnp.arange(max_k)

    def one_particle(k, w_raw, imd_raw, log_s):
        """Evaluate the enclosing density calculation for one particle."""
        weights = _active_simplex(w_raw, k, max_k)
        imd = _active_simplex(imd_raw, k + 1, max_k + 1)
        cumulative = jnp.cumsum(imd)[:max_k]
        clipped = cumulative * (1.0 - 2e-15) + 1e-15
        means = 10.0 * jnp.sqrt(jnp.pi / 8.0) * (jnp.log(clipped) - jnp.log1p(-clipped))
        sigma = jnp.exp(log_s)
        z = (data.y[:, None] - means[None, :]) / sigma[None, :]
        log_component = -0.5 * LOG_2PI - log_s[None, :] - 0.5 * z**2 + jnp.log(weights)[None, :]
        log_component = jnp.where(component_idx[None, :] < k, log_component, -jnp.inf)
        return jnp.sum(logsumexp(log_component, axis=1))

    return jax.vmap(one_particle)(model_id, w_slice, imd_slice, log_sigma)


def gmm_log_prior(model_id: jnp.ndarray, theta: jnp.ndarray, data: GMMData) -> jnp.ndarray:
    """Evaluate the GMM model and parameter prior in saturated coordinates.

    Inactive padded coordinates are excluded and all transform Jacobians are included."""
    max_k = data.max_components
    w_slice = theta[:, : max_k - 1]
    imd_slice = theta[:, max_k - 1 : 2 * max_k - 1]
    log_sigma = theta[:, 2 * max_k - 1 : 3 * max_k - 1]
    component_idx = jnp.arange(max_k)
    log_model_prior = -jnp.log(max_k - 1.0)

    def one_particle(k, w_raw, imd_raw, log_s):
        """Evaluate the enclosing density calculation for one particle."""
        k_float = k.astype(w_raw.dtype)
        log_weight_prior = jax.scipy.special.gammaln(k_float) + _active_simplex_log_jac_det(w_raw, k, max_k)
        log_imd_prior = jax.scipy.special.gammaln(k_float + 1.0) + _active_simplex_log_jac_det(
            imd_raw,
            k + 1,
            max_k + 1,
        )
        sigma = jnp.exp(log_s)
        log_halfnormal = jnp.log(2.0) - 0.5 * LOG_2PI - jnp.log(10.0) - 0.5 * (sigma / 10.0) ** 2 + log_s
        log_sigma_prior = jnp.sum(jnp.where(component_idx < k, log_halfnormal, 0.0))
        return log_model_prior + log_weight_prior + log_imd_prior + log_sigma_prior

    return jax.vmap(one_particle)(model_id, w_slice, imd_slice, log_sigma)


def gmm_sample_prior(key: jax.Array, n_particles: int, data: GMMData) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw component counts and padded GMM parameters from the prior.

    Returned unconstrained coordinates match the layout expected by the likelihood and mutation kernel."""
    key_model, key_weight, key_imd, key_sigma = jax.random.split(key, 4)
    model_id = jax.random.randint(key_model, (n_particles,), 2, data.max_components + 1)
    weights_positive = jax.random.exponential(key_weight, (n_particles, data.max_components))
    imd_positive = jax.random.exponential(key_imd, (n_particles, data.max_components + 1))

    weight_raw = jax.vmap(_active_simplex_forward_from_positive)(weights_positive, model_id)
    imd_raw = jax.vmap(_active_simplex_forward_from_positive)(imd_positive, model_id + 1)
    theta = jnp.zeros((n_particles, gmm_param_dim(data.max_components)))
    theta = theta.at[:, : data.max_components - 1].set(weight_raw)
    theta = theta.at[:, data.max_components - 1 : 2 * data.max_components - 1].set(imd_raw)
    log_sigma_start = 2 * data.max_components - 1
    sigma = jnp.maximum(jnp.abs(10.0 * jax.random.normal(key_sigma, (n_particles, data.max_components))), 1e-30)
    theta = theta.at[:, log_sigma_start : log_sigma_start + data.max_components].set(jnp.log(sigma))
    return model_id, theta
