"""Robust variable-selection mutation kernels."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from sttmcjax.algorithms.flows import (
    AffineFlowState,
    affine_unwhiten,
    affine_whiten,
    fit_weighted_affine_flows,
    identity_affine_flow_state,
)
from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import (
    affine_rj_propose_to_model,
    no_kernel_state_adapt,
    no_kernel_state_init,
    normal_logpdf,
)
from sttmcjax.examples.robust_vs.domain import RobustVSData


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class RobustVSAdaptiveTransportState:
    """Adaptive affine transports and model proposal masses used by robust variable-selection mutation."""

    flow: AffineFlowState
    log_model_probs: jnp.ndarray

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (self.flow, self.log_model_probs), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


def _model_index(model_id: jnp.ndarray, state: AffineFlowState) -> jnp.ndarray:
    """Return the adaptive-transport row corresponding to a model identifier."""
    return jnp.sum(
        jnp.where(
            state.model_ids[None, :] == model_id[:, None],
            jnp.arange(state.model_ids.shape[0], dtype=jnp.int32)[None, :],
            0,
        ),
        axis=1,
    )


def _model_log_probs_from_particles(
    model_id: jnp.ndarray, log_weights: jnp.ndarray, model_ids: jnp.ndarray
) -> jnp.ndarray:
    """Evaluate model log probs from particles."""
    masks = model_id[None, :] == model_ids[:, None]
    log_mass = logsumexp(jnp.where(masks, log_weights[None, :], -jnp.inf), axis=1)
    empty = ~jnp.isfinite(log_mass)
    log_mass = jnp.where(empty, jnp.log(1e-6), log_mass)
    return log_mass - logsumexp(log_mass)


def _within_model_affine_component_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state: AffineFlowState,
    scale: float,
) -> jnp.ndarray:
    """Generate a within model affine component proposal and its log proposal ratio."""
    key_coord, key_noise = jax.random.split(key)
    model_index = _model_index(model_id, state)
    active = state.active_masks[model_index]
    z = affine_whiten(theta, state, model_index)
    active_count = jnp.sum(active, axis=1)
    rank = jnp.floor(jax.random.uniform(key_coord, model_id.shape) * active_count).astype(jnp.int32)
    active_cumsum = jnp.cumsum(active.astype(jnp.int32), axis=1) - 1
    coord = jnp.argmax(active & (active_cumsum == rank[:, None]), axis=1)
    update = (
        jnp.zeros_like(theta)
        .at[jnp.arange(theta.shape[0]), coord]
        .set(scale * jax.random.normal(key_noise, model_id.shape))
    )
    return affine_unwhiten(z + update, state, model_index)


def robust_vs_adaptive_transport_state_init(key: jax.Array, model_ids: jnp.ndarray, data: RobustVSData, params):
    """Initialise robust-variable-selection affine transports and model proposal masses.

    Identity maps and a uniform model distribution provide a valid fallback before adaptation."""
    del key, params
    flow = identity_affine_flow_state(model_ids, data.active_masks[model_ids])
    log_model_probs = jnp.full((model_ids.shape[0],), -jnp.log(model_ids.shape[0]))
    return RobustVSAdaptiveTransportState(flow=flow, log_model_probs=log_model_probs)


def robust_vs_adaptive_transport_state_adapt(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood: jnp.ndarray,
    log_prior: jnp.ndarray,
    log_weights: jnp.ndarray,
    beta: float,
    data: RobustVSData,
    state: RobustVSAdaptiveTransportState,
    params: dict,
):
    """Adapt robust-variable-selection transports to the weighted SMC population.

    The update fits model-conditional affine maps and estimates floored model proposal probabilities."""
    del key, log_likelihood, log_prior, beta
    model_ids = state.flow.model_ids
    flow = fit_weighted_affine_flows(
        model_id,
        theta,
        log_weights,
        model_ids,
        data.active_masks,
        params.get("ridge", 1e-4),
    )
    return RobustVSAdaptiveTransportState(
        flow=flow,
        log_model_probs=_model_log_probs_from_particles(model_id, log_weights, model_ids),
    )


def robust_vs_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state,
    params: dict,
    data: RobustVSData,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate the random-walk proposal used by fixed-model robust-VS references.

    Only coefficients active in the current model are perturbed."""
    del state
    rw_scale = params.get("rw_scale", 0.4)
    toggle_prob = params.get("toggle_prob", 0.25)
    key_choice, key_rw, key_block, key_birth = jax.random.split(key, 4)
    n_particles = model_id.shape[0]
    do_toggle = jax.random.uniform(key_choice, (n_particles,)) < toggle_prob
    active = data.active_masks[model_id]
    rw_theta = theta + rw_scale * jax.random.normal(key_rw, theta.shape) * active

    block_idx = jax.random.randint(key_block, (n_particles,), 0, 3)
    bit = jnp.left_shift(jnp.ones_like(block_idx, dtype=jnp.int32), block_idx)
    new_model = model_id ^ bit
    block_mask = data.optional_block_masks[block_idx]
    birth = (new_model & bit) != 0
    birth_values = 10.0 * jax.random.normal(key_birth, theta.shape)
    toggled_theta = jnp.where(block_mask & birth[:, None], birth_values, theta)
    toggled_theta = jnp.where(block_mask & (~birth)[:, None], 0.0, toggled_theta)
    block_log_prior = jnp.sum(jnp.where(block_mask, normal_logpdf(toggled_theta, 10.0), 0.0), axis=1)
    log_q_toggle = jnp.where(birth, -block_log_prior, block_log_prior)
    return (
        jnp.where(do_toggle, new_model, model_id),
        jnp.where(do_toggle[:, None], toggled_theta, rw_theta),
        jnp.where(do_toggle, log_q_toggle, 0.0),
    )


def robust_vs_adaptive_transport_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state: RobustVSAdaptiveTransportState,
    params: dict,
    data: RobustVSData,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate a robust-VS within-model or affine reversible-jump proposal.

    The returned log proposal ratio accounts for adaptive model-selection masses and transport auxiliary densities."""
    del data
    within_scale = params.get("within_scale", params.get("rw_scale", 0.4))
    key_choice, key_model, key_aux, key_within = jax.random.split(key, 4)
    n_particles = model_id.shape[0]
    use_global = jax.random.bernoulli(key_choice, 0.5, (n_particles,))
    proposed_model = jax.random.categorical(key_model, state.log_model_probs, shape=(n_particles,)).astype(jnp.int32)
    cur_idx = _model_index(model_id, state.flow)
    prop_idx = _model_index(proposed_model, state.flow)
    global_theta, global_log_q = affine_rj_propose_to_model(
        key_aux,
        model_id,
        theta,
        proposed_model,
        state.log_model_probs[prop_idx],
        state.log_model_probs[cur_idx],
        state.flow,
    )
    within_theta = _within_model_affine_component_propose(key_within, model_id, theta, state.flow, within_scale)
    same_model = proposed_model == model_id
    global_theta = jnp.where(same_model[:, None], within_theta, global_theta)
    global_log_q = jnp.where(same_model, 0.0, global_log_q)
    return (
        jnp.where(use_global, proposed_model, model_id),
        jnp.where(use_global[:, None], global_theta, within_theta),
        jnp.where(use_global, global_log_q, 0.0),
    )


def robust_vs_random_walk_kernel() -> MutationKernel:
    """Construct the stateless fixed-model robust-VS random-walk kernel.

    It is used by conditional evidence calculations rather than paper-facing transdimensional variants."""
    return MutationKernel(
        name="robust_vs_random_walk",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=robust_vs_propose,
    )


def robust_vs_adaptive_transport_kernel() -> MutationKernel:
    """Construct the adaptive transport kernel used by transdimensional robust-VS SMC.

    The specification supplies initialisation, population adaptation, proposal, and diagnostic metadata callbacks."""
    return MutationKernel(
        name="robust_vs_adaptive_transport",
        init_fn=robust_vs_adaptive_transport_state_init,
        adapt_fn=robust_vs_adaptive_transport_state_adapt,
        propose_fn=robust_vs_adaptive_transport_propose,
    )
