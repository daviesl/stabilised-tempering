"""Robust block variable-selection domain."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp


LOG_10 = math.log(10.0)
LOG_2PI = math.log(2.0 * math.pi)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class RobustVSData:
    """Robust-regression design data and optional-block model masks."""

    x: jnp.ndarray
    y: jnp.ndarray
    blocksizes: jnp.ndarray
    active_masks: jnp.ndarray
    optional_block_masks: jnp.ndarray

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (self.x, self.y, self.blocksizes, self.active_masks, self.optional_block_masks), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


def robust_vs_active_masks(blocksizes: jnp.ndarray = jnp.array([1, 1, 2, 2])) -> jnp.ndarray:
    """Return beta masks for model identifiers 0..7."""

    masks = []
    for model_id in range(8):
        block_on = [True, bool(model_id & 1), bool(model_id & 2), bool(model_id & 4)]
        masks.append(jnp.repeat(jnp.asarray(block_on), blocksizes))
    return jnp.stack(masks)


def robust_vs_optional_block_masks(blocksizes: jnp.ndarray = jnp.array([1, 1, 2, 2])) -> jnp.ndarray:
    """Enumerate masks for every inclusion pattern of optional predictor blocks.

    Each row corresponds to one model identifier."""
    starts = jnp.cumsum(jnp.concatenate([jnp.array([0]), blocksizes[:-1]]))
    coord = jnp.arange(jnp.sum(blocksizes))
    masks = []
    for block_idx in range(1, 4):
        masks.append((coord >= starts[block_idx]) & (coord < starts[block_idx] + blocksizes[block_idx]))
    return jnp.stack(masks)


def make_robust_vs_data(x: jnp.ndarray, y: jnp.ndarray) -> RobustVSData:
    """Validate regression arrays and construct robust-VS model masks.

    The response is flattened and predictor blocks use the paper experiment layout."""
    blocksizes = jnp.array([1, 1, 2, 2])
    return RobustVSData(
        x=x,
        y=y,
        blocksizes=blocksizes,
        active_masks=robust_vs_active_masks(blocksizes),
        optional_block_masks=robust_vs_optional_block_masks(blocksizes),
    )


def robust_vs_log_likelihood(model_id: jnp.ndarray, theta: jnp.ndarray, data: RobustVSData) -> jnp.ndarray:
    """Evaluate the paper robust-regression mixture likelihood.

    Residuals use a 0.9/0.1 Gaussian scale mixture and inactive coefficients are masked by model."""

    masks = data.active_masks[model_id]
    beta = theta * masks
    mean = beta @ data.x.T
    residual = data.y[None, :] - mean
    log_terms = jnp.logaddexp(-0.5 * residual**2, -0.005 * residual**2 - LOG_10)
    return jnp.sum(log_terms, axis=1)


def robust_vs_log_prior(model_id: jnp.ndarray, theta: jnp.ndarray, data: RobustVSData) -> jnp.ndarray:
    """Evaluate the uniform model prior and active-coefficient Gaussian prior.

    Inactive padded coefficients contribute zero density."""
    masks = data.active_masks[model_id]
    beta_log_prior = -0.5 * (LOG_2PI + jnp.log(100.0) + theta**2 / 100.0)
    return jnp.sum(jnp.where(masks, beta_log_prior, 0.0), axis=1) - 3.0 * jnp.log(2.0)


def robust_vs_sample_prior(key: jax.Array, n_particles: int, data: RobustVSData) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw robust-VS model indicators and padded regression coefficients from the prior.

    The result is suitable for direct use as an SMC initial population."""
    key_model, key_theta = jax.random.split(key)
    model_id = jax.random.randint(key_model, (n_particles,), 0, 8)
    theta = 10.0 * jax.random.normal(key_theta, (n_particles, data.x.shape[1]))
    theta = theta * data.active_masks[model_id]
    return model_id, theta
