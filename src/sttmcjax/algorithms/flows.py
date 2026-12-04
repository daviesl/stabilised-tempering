"""JAX-native flow interface.

Torch flows from the earlier implementation are not used in the JAX hot path. Concrete flow
implementations should expose pure JAX forward and inverse functions returning the
transformed value and log absolute determinant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


Array = jnp.ndarray
PyTree = Any


@dataclass(frozen=True)
class FlowParams:
    """Container for flow parameters."""

    params: PyTree


class Flow(Protocol):
    """Pure JAX bijector protocol."""

    def forward(self, theta: Array, params: FlowParams) -> tuple[Array, Array]:
        """Map parameter-space values to base-space values."""

    def inverse(self, z: Array, params: FlowParams) -> tuple[Array, Array]:
        """Map base-space values to parameter-space values."""


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class AffineFlowState:
    """Model-wise affine maps fitted from weighted particles."""

    model_ids: Array
    loc: Array
    chol: Array
    inv_chol: Array
    log_det: Array
    active_masks: Array

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (self.model_ids, self.loc, self.chol, self.inv_chol, self.log_det, self.active_masks), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


def identity_affine_flow_state(model_ids: Array, active_masks: Array) -> AffineFlowState:
    """Construct identity affine maps for every model.

    The returned state uses the supplied active-coordinate masks and is a safe initial value before any weighted
    fit."""
    n_models, max_dim = active_masks.shape
    eye = jnp.broadcast_to(jnp.eye(max_dim), (n_models, max_dim, max_dim))
    return AffineFlowState(
        model_ids=model_ids,
        loc=jnp.zeros((n_models, max_dim)),
        chol=eye,
        inv_chol=eye,
        log_det=jnp.zeros((n_models,)),
        active_masks=active_masks,
    )


def fit_weighted_affine_flows(
    model_id: Array,
    theta: Array,
    log_weights: Array,
    model_ids: Array,
    active_masks: Array,
    ridge: float = 1e-4,
) -> AffineFlowState:
    """Fit model-conditional weighted affine whitening maps.

    Means and Cholesky factors are estimated only on active coordinates; inactive saturated coordinates retain
    identity behaviour."""

    weights = jnp.exp(log_weights)
    max_dim = theta.shape[1]
    eye = jnp.eye(max_dim)

    def fit_one(target_model, active):
        """Fit one."""
        particle_mask = model_id == target_model
        masked_log_weights = jnp.where(particle_mask, log_weights, -jnp.inf)
        log_mass = logsumexp(masked_log_weights)
        has_mass = jnp.isfinite(log_mass)
        local_w = jnp.where(has_mass, jnp.exp(masked_log_weights - log_mass), weights * 0.0)
        loc = jnp.sum(local_w[:, None] * theta, axis=0) * active
        centred = (theta - loc) * active
        cov = centred.T @ (centred * local_w[:, None])
        cov = cov + ridge * eye
        cov = jnp.where(active[:, None] & active[None, :], cov, 0.0)
        cov = cov + jnp.where(active, 0.0, 1.0)[:, None] * eye
        chol = jnp.linalg.cholesky(cov)
        inv_chol = jnp.linalg.solve(chol, eye)
        log_det = jnp.sum(jnp.log(jnp.diag(chol)))
        return (
            jnp.where(has_mass, loc, jnp.zeros_like(loc)),
            jnp.where(has_mass, chol, eye),
            jnp.where(has_mass, inv_chol, eye),
            jnp.where(has_mass, log_det, 0.0),
        )

    loc, chol, inv_chol, log_det = jax.vmap(fit_one)(model_ids, active_masks)
    return AffineFlowState(
        model_ids=model_ids,
        loc=loc,
        chol=chol,
        inv_chol=inv_chol,
        log_det=log_det,
        active_masks=active_masks,
    )


def affine_whiten(theta: Array, flow: AffineFlowState, model_index: Array) -> Array:
    """Map saturated parameters into one model-specific whitened coordinate system.

    Only coordinates active for the selected model are transformed."""
    centred = theta - flow.loc[model_index]
    return jnp.einsum("nij,nj->ni", flow.inv_chol[model_index], centred)


def affine_unwhiten(z: Array, flow: AffineFlowState, model_index: Array) -> Array:
    """Map model-specific whitened coordinates back to saturated parameter space.

    This is the inverse of :func:`affine_whiten` for active coordinates."""
    theta = flow.loc[model_index] + jnp.einsum("nij,nj->ni", flow.chol[model_index], z)
    return theta * flow.active_masks[model_index]
