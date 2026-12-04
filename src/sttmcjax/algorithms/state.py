"""JAX-compatible runtime state records used by the SMC transition engine."""

from __future__ import annotations

from dataclasses import dataclass, fields

import jax
import jax.numpy as jnp


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class WeightedParticleState:
    """Particle values, cached densities, and normalised log weights."""

    model_id: jnp.ndarray
    theta: jnp.ndarray
    log_likelihood: jnp.ndarray
    log_prior: jnp.ndarray
    log_initial: jnp.ndarray
    log_weights: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        """Return runtime arrays as JAX pytree children."""

        return tuple(getattr(self, item.name) for item in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jnp.ndarray, ...]) -> WeightedParticleState:
        """Reconstruct runtime state from JAX pytree children."""

        del aux_data
        return cls(*children)
