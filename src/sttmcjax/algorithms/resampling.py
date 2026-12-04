"""JAX resampling schemes."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def systematic_resample(key: jax.Array, weights: jnp.ndarray) -> jnp.ndarray:
    """Systematic resampling indices.

    `weights` may be normalized up to floating-point error.
    """

    n_particles = weights.shape[0]
    weights = weights / jnp.sum(weights)
    positions = (jax.random.uniform(key, ()) + jnp.arange(n_particles)) / n_particles
    cumulative = jnp.cumsum(weights)
    return jnp.searchsorted(cumulative, positions, side="left")
