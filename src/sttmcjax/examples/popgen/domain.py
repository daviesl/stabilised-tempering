"""Surrogate population-genetics mixture domain."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PopgenData:
    """Population-genetics observations and saturated latent-mixture dimensions."""

    y: jnp.ndarray
    max_components: int = 7

    @property
    def n_loci(self) -> int:
        """Return the number of loci represented by each individual."""
        return int(self.y.shape[1])

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (self.y,), self.max_components

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        (y,) = children
        return cls(y=y, max_components=aux_data)


def load_popgen_data(path: str | Path, max_components: int = 7) -> PopgenData:
    """Load a Popgen genotype matrix and construct saturated model metadata.

    The NumPy file must contain the locus-by-individual observations used by the likelihood."""
    array = np.load(path)
    return PopgenData(y=jnp.asarray(array["y"], dtype=jnp.int32), max_components=max_components)


def popgen_param_dim(max_components: int, n_loci: int) -> int:
    """Return the saturated Popgen logit-parameter width.

    The width is the product of maximum population count and number of loci."""
    return max_components * n_loci


def popgen_parts(theta: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Reshape padded Popgen parameters into population-by-locus logits.

    The particle leading dimension is preserved."""
    return theta.reshape((theta.shape[0], data.max_components, data.n_loci))


def _log_beta11_logit_prior(logit_p):
    # Uniform Beta(1,1) prior on p, including the logit-transform Jacobian.
    """Evaluate the transformed Beta(1, 1) density on a logit coordinate."""
    return jax.nn.log_sigmoid(logit_p) + jax.nn.log_sigmoid(-logit_p)


def popgen_log_prior(model_id: jnp.ndarray, theta: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Evaluate the uniform model prior and independent transformed Beta parameter priors.

    The function is vectorised over particles and ignores inactive population logits."""
    logits = popgen_parts(theta, data)
    component_idx = jnp.arange(data.max_components)
    log_model_prior = -jnp.log(jnp.asarray(data.max_components, dtype=theta.dtype))

    def one_particle(k, particle_logits):
        """Evaluate the enclosing density calculation for one particle."""
        active = component_idx[:, None] < k
        return log_model_prior + jnp.sum(jnp.where(active, _log_beta11_logit_prior(particle_logits), 0.0))

    return jax.vmap(one_particle)(model_id, logits)


def popgen_log_parameter_prior(model_id: jnp.ndarray, theta: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Conditional parameter-prior density excluding the model prior mass."""

    return popgen_log_prior(model_id, theta, data) + jnp.log(jnp.asarray(data.max_components, dtype=theta.dtype))


def popgen_sample_prior_for_model_ids(key: jax.Array, model_id: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Draw Popgen logits conditional on supplied population-count identifiers.

    Return fixed-width padded parameter vectors aligned with the model array."""

    n_particles = model_id.shape[0]
    uniform = jax.random.uniform(
        key,
        (n_particles, data.max_components, data.n_loci),
        minval=1.0e-4,
        maxval=1.0 - 1.0e-4,
    )
    logits = jnp.log(uniform) - jnp.log1p(-uniform)
    return logits.reshape((n_particles, popgen_param_dim(data.max_components, data.n_loci)))
