"""JAX-native mutation kernels and MH acceptance."""

from __future__ import annotations

import math
from typing import Callable

import jax
import jax.numpy as jnp

from sttmcjax.algorithms.kernels import MutationKernel, ProposalResult
from sttmcjax.algorithms.flows import (
    AffineFlowState,
    affine_unwhiten,
    affine_whiten,
)


LOG_2PI = math.log(2.0 * math.pi)


def normal_logpdf(x: jnp.ndarray, sd: float) -> jnp.ndarray:
    """Evaluate an elementwise centred Gaussian log density.

    The normalising constant is retained so the result can be used in reversible-jump proposal ratios."""
    return -0.5 * (LOG_2PI + 2.0 * jnp.log(sd) + (x / sd) ** 2)


def mh_mutation_step(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood: jnp.ndarray,
    log_prior: jnp.ndarray,
    log_initial: jnp.ndarray,
    beta: float,
    model_ids: jnp.ndarray,
    model_correction: jnp.ndarray,
    data,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    log_initial_fn: Callable,
    mutation_kernel: MutationKernel,
    kernel_state,
    kernel_params,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Apply one Metropolis--Hastings mutation to every particle.

    The target is the corrected geometric bridge at ``beta``; the returned tuple contains updated particle state and
    the mean acceptance rate."""
    next_model_id, next_theta, next_llh, next_prior, next_initial, accept, _ = mh_mutation_step_with_info(
        key,
        model_id,
        theta,
        log_likelihood,
        log_prior,
        log_initial,
        beta,
        model_ids,
        model_correction,
        data,
        log_likelihood_fn,
        log_prior_fn,
        log_initial_fn,
        mutation_kernel,
        kernel_state,
        kernel_params,
    )
    return next_model_id, next_theta, next_llh, next_prior, next_initial, accept


def _unpack_proposal_result(result, model_id: jnp.ndarray):
    """Normalise supported proposal return formats to the full mutation bookkeeping tuple."""
    if isinstance(result, ProposalResult):
        return result.proposed_model_id, result.proposed_theta, result.log_q_ratio, result.proposal_id
    prop_model_id, prop_theta, log_q_ratio = result
    proposal_id = jnp.where(prop_model_id == model_id, 0, 1).astype(jnp.int32)
    return prop_model_id, prop_theta, log_q_ratio, proposal_id


def mh_mutation_step_with_info(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood: jnp.ndarray,
    log_prior: jnp.ndarray,
    log_initial: jnp.ndarray,
    beta: float,
    model_ids: jnp.ndarray,
    model_correction: jnp.ndarray,
    data,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    log_initial_fn: Callable,
    mutation_kernel: MutationKernel,
    kernel_state,
    kernel_params,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Apply one Metropolis--Hastings mutation and retain proposal diagnostics.

    In addition to updated particles, return particle-level acceptance indicators and proposal-family identifiers."""
    key_prop, key_accept = jax.random.split(key)
    prop_model_id, prop_theta, log_q_ratio, proposal_id = _unpack_proposal_result(
        mutation_kernel.propose_fn(key_prop, model_id, theta, kernel_state, kernel_params, data),
        model_id,
    )
    prop_model_id = prop_model_id.astype(model_id.dtype)
    prop_theta = prop_theta.astype(theta.dtype)
    log_q_ratio = log_q_ratio.astype(log_likelihood.dtype)
    prop_llh = log_likelihood_fn(prop_model_id, prop_theta, data)
    prop_prior = log_prior_fn(prop_model_id, prop_theta, data)
    prop_initial = log_initial_fn(prop_model_id, prop_theta, data)
    cur_correction = jnp.sum(jnp.where(model_ids[None, :] == model_id[:, None], model_correction[None, :], 0.0), axis=1)
    prop_correction = jnp.sum(
        jnp.where(model_ids[None, :] == prop_model_id[:, None], model_correction[None, :], 0.0), axis=1
    )
    cur_target = (1.0 - beta) * log_initial + beta * (log_prior + log_likelihood) + cur_correction
    prop_target = (1.0 - beta) * prop_initial + beta * (prop_prior + prop_llh) + prop_correction
    log_accept = jnp.minimum(0.0, prop_target - cur_target + log_q_ratio)
    accept = jnp.log(jax.random.uniform(key_accept, model_id.shape)) < log_accept
    return (
        jnp.where(accept, prop_model_id, model_id),
        jnp.where(accept[:, None], prop_theta, theta),
        jnp.where(accept, prop_llh, log_likelihood),
        jnp.where(accept, prop_prior, log_prior),
        jnp.where(accept, prop_initial, log_initial),
        accept,
        proposal_id,
    )


def no_kernel_state_init(key: jax.Array, model_ids: jnp.ndarray, data, params):
    """Initialise a mutation kernel that has no adaptive state.

    The callback satisfies the :class:`MutationKernel` protocol and returns an empty scalar state."""
    del key, model_ids, data, params
    return jnp.array(0.0)


def no_kernel_state_adapt(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood: jnp.ndarray,
    log_prior: jnp.ndarray,
    log_weights: jnp.ndarray,
    beta: float,
    data,
    state,
    params,
):
    """Leave a stateless mutation kernel unchanged during adaptation.

    All SMC population arguments are accepted for protocol compatibility and ignored."""
    del key, model_id, theta, log_likelihood, log_prior, log_weights, beta, data, params
    return state


def _model_index(model_id: jnp.ndarray, state: AffineFlowState) -> jnp.ndarray:
    """Return the affine-flow row corresponding to a model identifier."""
    return jnp.sum(
        jnp.where(state.model_ids[None, :] == model_id[:, None], jnp.arange(state.model_ids.shape[0])[None, :], 0),
        axis=1,
    )


def affine_continuous_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state: AffineFlowState,
    rw_scale: float,
) -> jnp.ndarray:
    """Generate a within-model random walk in affine-whitened coordinates.

    The model identifier is supplied only to select its affine map; this helper
    returns proposed saturated parameters.  The enclosing kernel supplies the
    unchanged model identifier and zero proposal ratio for the symmetric move."""
    model_index = _model_index(model_id, state)
    z = affine_whiten(theta, state, model_index)
    active = state.active_masks[model_index]
    prop_z = z + rw_scale * jax.random.normal(key, theta.shape) * active
    return affine_unwhiten(prop_z, state, model_index)


def affine_rj_propose_to_model(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    proposed_model_id: jnp.ndarray,
    forward_log_model_prob: jnp.ndarray,
    reverse_log_model_prob: jnp.ndarray,
    state: AffineFlowState,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Transport a particle between models through their fitted affine maps.

    The returned log proposal ratio includes forward and reverse model-selection probabilities and Gaussian
    auxiliary densities."""
    source_index = _model_index(model_id, state)
    dest_index = _model_index(proposed_model_id, state)
    source_active = state.active_masks[source_index]
    dest_active = state.active_masks[dest_index]
    source_z = affine_whiten(theta, state, source_index)
    auxiliary_z = jax.random.normal(key, theta.shape)

    birth_mask = dest_active & ~source_active
    death_mask = source_active & ~dest_active
    common_mask = source_active & dest_active
    dest_z = jnp.where(common_mask, source_z, 0.0)
    dest_z = jnp.where(birth_mask, auxiliary_z, dest_z)
    proposed_theta = affine_unwhiten(dest_z, state, dest_index)

    forward_aux_log_density = jnp.sum(jnp.where(birth_mask, normal_logpdf(auxiliary_z, 1.0), 0.0), axis=1)
    reverse_aux_log_density = jnp.sum(jnp.where(death_mask, normal_logpdf(source_z, 1.0), 0.0), axis=1)
    log_jacobian = state.log_det[dest_index] - state.log_det[source_index]
    log_q_ratio = (
        reverse_log_model_prob
        - forward_log_model_prob
        + reverse_aux_log_density
        - forward_aux_log_density
        + log_jacobian
    )
    return proposed_theta, log_q_ratio
