"""Tempering schedule helpers."""

from __future__ import annotations

import jax.numpy as jnp


def sigmoid_temperature_schedule(length: int, lower: float = -6.9, upper: float = 4.6) -> jnp.ndarray:
    """Construct the non-symmetric sigmoid schedule used by paper experiments.

    The schedule contains exact zero and one endpoints and concentrates points around the configured centre."""

    if length < 2:
        raise ValueError("temperature schedule length must be at least two")
    if length == 2:
        return jnp.array([0.0, 1.0], dtype=jnp.float64)
    interior = 1.0 / (1.0 + jnp.exp(-jnp.linspace(lower, upper, length - 2, dtype=jnp.float64)))
    return jnp.concatenate([jnp.array([0.0], dtype=jnp.float64), interior, jnp.array([1.0], dtype=jnp.float64)])
