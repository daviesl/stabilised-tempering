"""Mutation kernels for the factor-analysis experiment."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import digamma, polygamma

from sttmcjax.algorithms.flows import AffineFlowState, fit_weighted_affine_flows
from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import affine_continuous_propose, affine_rj_propose_to_model
from sttmcjax.examples.factor_analysis.domain import (
    DIAGONAL_LOADING_COORDS,
    N_LOADING_PARAMS,
    PARAM_DIM,
    UNIQUENESS_SCALE,
    UNIQUENESS_SHAPE,
    FactorAnalysisData,
)


def _prior_calibrated_affine_state(model_ids: jnp.ndarray, data: FactorAnalysisData) -> AffineFlowState:
    """Construct diagonal Gaussian approximations in unconstrained coordinates."""

    active_masks = data.active_masks[model_ids]
    loc = jnp.zeros((model_ids.shape[0], PARAM_DIM))
    scale = jnp.ones((model_ids.shape[0], PARAM_DIM))

    log_half_normal_mean = -0.5 * (jnp.euler_gamma + jnp.log(2.0))
    log_half_normal_scale = jnp.sqrt(jnp.pi**2 / 8.0)
    log_uniqueness_mean = jnp.log(UNIQUENESS_SCALE) - digamma(UNIQUENESS_SHAPE)
    log_uniqueness_scale = jnp.sqrt(polygamma(1, UNIQUENESS_SHAPE))

    diagonal_active = active_masks[:, DIAGONAL_LOADING_COORDS]
    loc = loc.at[:, DIAGONAL_LOADING_COORDS].set(jnp.where(diagonal_active, log_half_normal_mean, 0.0))
    scale = scale.at[:, DIAGONAL_LOADING_COORDS].set(jnp.where(diagonal_active, log_half_normal_scale, 1.0))
    loc = loc.at[:, N_LOADING_PARAMS:].set(log_uniqueness_mean)
    scale = scale.at[:, N_LOADING_PARAMS:].set(log_uniqueness_scale)
    loc = loc * active_masks
    scale = jnp.where(active_masks, scale, 1.0)
    chol = jnp.eye(PARAM_DIM)[None, :, :] * scale[:, :, None]
    inv_chol = jnp.eye(PARAM_DIM)[None, :, :] / scale[:, :, None]
    return AffineFlowState(
        model_ids=model_ids,
        loc=loc,
        chol=chol,
        inv_chol=inv_chol,
        log_det=jnp.sum(jnp.where(active_masks, jnp.log(scale), 0.0), axis=1),
        active_masks=active_masks,
    )


def factor_analysis_affine_state_init(key, model_ids, data: FactorAnalysisData, params):
    """Initialise prior-calibrated affine maps for all factor-count models.

    The callback returns a usable transport state even before every model is represented by particles."""
    del key, params
    return _prior_calibrated_affine_state(model_ids, data)


def factor_analysis_affine_state_adapt(
    key,
    model_id,
    theta,
    log_likelihood,
    log_prior,
    log_weights,
    beta,
    data: FactorAnalysisData,
    state,
    params,
):
    """Fit factor-analysis affine maps to the current weighted particles.

    A model-specific fit is retained only when its conditional ESS and particle count meet configured safeguards."""
    del key, log_likelihood, log_prior, beta
    candidate = fit_weighted_affine_flows(
        model_id,
        theta,
        log_weights,
        state.model_ids,
        data.active_masks[state.model_ids],
        params.get("ridge", 1.0e-4),
    )
    weights = jnp.exp(log_weights)
    local_weights = jnp.where(model_id[None, :] == state.model_ids[:, None], weights[None, :], 0.0)
    local_mass = jnp.sum(local_weights, axis=1)
    local_squared_mass = jnp.sum(local_weights**2, axis=1)
    conditional_ess = jnp.where(
        local_squared_mass > 0.0,
        local_mass**2 / local_squared_mass,
        0.0,
    )
    active_dimension = jnp.sum(state.active_masks, axis=1)
    sufficient = conditional_ess >= params.get("flow_min_conditional_ess_factor", 2.0) * active_dimension

    def retain_or_replace(candidate_value, previous_value):
        """Retain a previous fitted value when the candidate fit is non-finite."""
        expand = (slice(None),) + (None,) * (candidate_value.ndim - 1)
        return jnp.where(sufficient[expand], candidate_value, previous_value)

    return AffineFlowState(
        model_ids=state.model_ids,
        loc=retain_or_replace(candidate.loc, state.loc),
        chol=retain_or_replace(candidate.chol, state.chol),
        inv_chol=retain_or_replace(candidate.inv_chol, state.inv_chol),
        log_det=retain_or_replace(candidate.log_det, state.log_det),
        active_masks=state.active_masks,
    )


def factor_analysis_affine_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state: AffineFlowState,
    params: dict,
    data: FactorAnalysisData,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate the factor-analysis mixture of within-model and reversible-jump moves.

    The proposal obeys the generic mutation protocol and records which mixture component was attempted."""
    del data
    key_choice, key_within, key_jump_model, key_jump = jax.random.split(key, 4)
    do_jump = jax.random.bernoulli(key_choice, params.get("toggle_prob", 0.5), model_id.shape)
    within_theta = affine_continuous_propose(
        key_within,
        model_id,
        theta,
        state,
        params.get("rw_scale", 0.4),
    )
    current_model_index = jnp.argmax(model_id[:, None] == state.model_ids[None, :], axis=1)
    jump_offset = jax.random.randint(key_jump_model, model_id.shape, 1, state.model_ids.shape[0])
    jump_model_index = jnp.mod(current_model_index + jump_offset, state.model_ids.shape[0])
    jump_model = state.model_ids[jump_model_index]
    jump_theta, jump_log_q = affine_rj_propose_to_model(
        key_jump,
        model_id,
        theta,
        jump_model,
        jnp.zeros(model_id.shape),
        jnp.zeros(model_id.shape),
        state,
    )
    return (
        jnp.where(do_jump, jump_model, model_id),
        jnp.where(do_jump[:, None], jump_theta, within_theta),
        jnp.where(do_jump, jump_log_q, 0.0),
    )


def factor_analysis_affine_kernel() -> MutationKernel:
    """Construct the adaptive factor-analysis mutation kernel.

    The kernel combines fitted affine within-model moves with adjacent factor-count transport proposals."""
    return MutationKernel(
        name="factor_analysis_affine",
        init_fn=factor_analysis_affine_state_init,
        adapt_fn=factor_analysis_affine_state_adapt,
        propose_fn=factor_analysis_affine_propose,
    )


def factor_analysis_affine_within_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state: AffineFlowState,
    params: dict,
    data: FactorAnalysisData,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate only the within-model affine move used by fixed-model reference SMC.

    The model identifier is unchanged and the symmetric proposal has zero log proposal ratio."""
    del data
    proposed_theta = affine_continuous_propose(
        key,
        model_id,
        theta,
        state,
        params.get("rw_scale", 0.4),
    )
    return model_id, proposed_theta, jnp.zeros(model_id.shape)


def factor_analysis_affine_within_kernel() -> MutationKernel:
    """Construct the fixed-model affine mutation kernel for factor analysis.

    This excludes reversible-jump moves and is intended for conditional evidence runs."""
    return MutationKernel(
        name="factor_analysis_affine_within",
        init_fn=factor_analysis_affine_state_init,
        adapt_fn=factor_analysis_affine_state_adapt,
        propose_fn=factor_analysis_affine_within_propose,
    )
