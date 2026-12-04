"""Eager validation at the boundary of JAX SMC computations."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def validate_model_ids(model_ids: jnp.ndarray) -> jnp.ndarray:
    """Validate a non-empty, strictly increasing model-identifier array."""

    values = jnp.asarray(model_ids)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("model_ids must be a non-empty one-dimensional array")
    if isinstance(values, jax.core.Tracer):
        return values
    if not bool(jnp.all(values[1:] > values[:-1])):
        raise ValueError("model_ids must be strictly increasing and unique")
    return values


def validate_run_counts(n_particles: int, n_mutations: int, final_mutations: int) -> None:
    """Validate population and mutation counts before allocating arrays."""

    if n_particles <= 0:
        raise ValueError("n_particles must be positive")
    if n_mutations < 0 or final_mutations < 0:
        raise ValueError("mutation counts must be non-negative")


def validate_initial_population(
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    n_particles: int,
    model_ids: jnp.ndarray,
) -> None:
    """Validate the shape and support of a sampled initial population."""

    if model_id.shape != (n_particles,):
        raise ValueError(f"initial model_id must have shape ({n_particles},)")
    if theta.ndim != 2 or theta.shape[0] != n_particles:
        raise ValueError("initial theta must have shape (n_particles, parameter_dimension)")
    if isinstance(model_id, jax.core.Tracer):
        return
    supported = jnp.any(model_id[:, None] == model_ids[None, :], axis=1)
    if not bool(jnp.all(supported)):
        raise ValueError("initial sampler returned a model identifier outside model_ids")
