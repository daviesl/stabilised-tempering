"""Jasra-style mutation kernels for latent-allocation popgen targets."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sttmcjax.algorithms.flows import fit_weighted_affine_flows, identity_affine_flow_state
from sttmcjax.algorithms.kernels import MutationKernel, ProposalResult
from sttmcjax.algorithms.mutation import (
    affine_continuous_propose,
    affine_rj_propose_to_model,
    no_kernel_state_adapt,
    no_kernel_state_init,
)
from sttmcjax.examples.popgen.domain import PopgenData
from sttmcjax.examples.popgen.latent import (
    popgen_latent_log_likelihood,
    popgen_latent_log_prior,
    popgen_latent_log_z_conditional_density,
    popgen_latent_pack,
    popgen_latent_parts,
    popgen_latent_sample_logits_conditional,
    popgen_latent_sample_z_conditional,
)


def _tempered_log_target(model_id, theta, beta, data: PopgenData):
    """Evaluate the latent Popgen geometric target at one temperature."""
    return (1.0 - beta) * popgen_latent_log_prior(model_id, theta, data) + beta * (
        popgen_latent_log_prior(model_id, theta, data) + popgen_latent_log_likelihood(model_id, theta, data)
    )


def _log_beta11_logit_prior(logit_p):
    """Evaluate the transformed Beta(1, 1) density on a logit coordinate."""
    return jax.nn.log_sigmoid(logit_p) + jax.nn.log_sigmoid(-logit_p)


def popgen_latent_logit_active_mask(model_ids: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Return active saturated logit coordinates for each population-count model.

    Allocation coordinates are excluded because they are discrete latent variables."""
    idx = jnp.arange(data.max_components * data.n_loci)
    return idx[None, :] < (model_ids[:, None] * data.n_loci)


def _model_index(model_id: jnp.ndarray, model_ids: jnp.ndarray) -> jnp.ndarray:
    """Return the affine-flow row corresponding to a population-count model."""
    return jnp.sum(
        jnp.where(model_ids[None, :] == model_id[:, None], jnp.arange(model_ids.shape[0])[None, :], 0),
        axis=1,
    )


def _temperature_for_model(model_id: jnp.ndarray, params: dict, dtype) -> jnp.ndarray:
    """Read a scalar or model-specific mutation temperature from kernel parameters."""
    scalar_beta = jnp.asarray(params.get("beta", 1.0), dtype=dtype)
    model_temperatures = params.get("model_temperatures")
    if model_temperatures is None:
        return jnp.broadcast_to(scalar_beta, model_id.shape)
    model_temperatures = jnp.asarray(model_temperatures, dtype=dtype)
    model_temperature_ids = params.get("model_temperature_ids")
    if model_temperature_ids is None:
        model_temperature_ids = jnp.arange(1, model_temperatures.shape[0] + 1, dtype=model_id.dtype)
    else:
        model_temperature_ids = jnp.asarray(model_temperature_ids, dtype=model_id.dtype)
    return model_temperatures[_model_index(model_id, model_temperature_ids)]


def _flatten_logits(logits: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Flatten population-by-locus logits while preserving the particle dimension."""
    return logits.reshape((logits.shape[0], data.max_components * data.n_loci))


def _unflatten_logits(logits_flat: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Restore flattened allele-frequency logits to population-by-locus layout."""
    return logits_flat.reshape((logits_flat.shape[0], data.max_components, data.n_loci))


def _insert_component(logits, insert_index, new_logits, k):
    """Insert one population-logit row into a fixed-width active prefix."""
    component_idx = jnp.arange(logits.shape[1])
    source_idx = jnp.where(component_idx < insert_index[:, None], component_idx, component_idx - 1)
    source_idx = jnp.clip(source_idx, 0, logits.shape[1] - 1)
    gathered = jnp.take_along_axis(logits, source_idx[:, :, None], axis=1)
    proposed = jnp.where(component_idx[None, :, None] == insert_index[:, None, None], new_logits[:, None, :], gathered)
    active = component_idx[None, :, None] < (k[:, None, None] + 1)
    return jnp.where(active, proposed, 0.0)


def _remove_component(logits, remove_index, k):
    """Remove one active population-logit row and shift later rows left."""
    component_idx = jnp.arange(logits.shape[1])
    source_idx = jnp.where(component_idx < remove_index[:, None], component_idx, component_idx + 1)
    source_idx = jnp.clip(source_idx, 0, logits.shape[1] - 1)
    proposed = jnp.take_along_axis(logits, source_idx[:, :, None], axis=1)
    removed = jnp.take_along_axis(logits, remove_index[:, None, None], axis=1)[:, 0, :]
    active = component_idx[None, :, None] < (k[:, None, None] - 1)
    return jnp.where(active, proposed, 0.0), removed


def _sample_prior_logits(key, shape):
    """Sample prior logits."""
    uniform = jax.random.uniform(key, shape, minval=1.0e-4, maxval=1.0 - 1.0e-4)
    return jnp.log(uniform) - jnp.log1p(-uniform)


def _gibbs_z(key, model_id, theta, beta, data):
    """Sample latent population allocations from their tempered full conditional."""
    logits, _ = popgen_latent_parts(theta, data)
    next_z = popgen_latent_sample_z_conditional(key, logits, model_id, beta, data)
    next_theta = popgen_latent_pack(logits, next_z, data)
    log_q_ratio = _tempered_log_target(model_id, theta, beta, data) - _tempered_log_target(
        model_id, next_theta, beta, data
    )
    return ProposalResult(model_id, next_theta, log_q_ratio, jnp.zeros_like(model_id))


def _gibbs_logits(key, model_id, theta, beta, data):
    """Sample allele-frequency logits from their tempered conjugate full conditional."""
    _, allocations = popgen_latent_parts(theta, data)
    next_logits = popgen_latent_sample_logits_conditional(key, allocations, model_id, beta, data)
    next_theta = popgen_latent_pack(next_logits, allocations, data)
    log_q_ratio = _tempered_log_target(model_id, theta, beta, data) - _tempered_log_target(
        model_id, next_theta, beta, data
    )
    return ProposalResult(model_id, next_theta, log_q_ratio, jnp.zeros_like(model_id))


def _birth_death_move_a(
    key, model_id, theta, beta_current, params: dict, data: PopgenData, min_model: int, max_model: int
):
    """Generate the Jasra move-A population birth or death proposal."""
    key_dir, key_index, key_logits, key_z = jax.random.split(key, 4)
    n_particles = model_id.shape[0]
    logits, allocations = popgen_latent_parts(theta, data)
    can_birth = model_id < max_model
    can_death = model_id > min_model
    random_birth = jax.random.bernoulli(key_dir, 0.5, model_id.shape)
    birth = jnp.where(can_birth & can_death, random_birth, can_birth)
    proposed_model = jnp.clip(jnp.where(birth, model_id + 1, model_id - 1), min_model, max_model)
    beta_proposed = _temperature_for_model(proposed_model, params, theta.dtype)
    forward_model_prob = jnp.where(can_birth & can_death, 0.5, 1.0)
    reverse_can_birth = proposed_model < max_model
    reverse_can_death = proposed_model > min_model
    reverse_model_prob = jnp.where(reverse_can_birth & reverse_can_death, 0.5, 1.0)

    new_logits = _sample_prior_logits(key_logits, (n_particles, data.n_loci))
    birth_insert = jnp.floor(jax.random.uniform(key_index, model_id.shape) * (model_id + 1)).astype(jnp.int32)
    death_remove = jnp.floor(jax.random.uniform(key_index, model_id.shape) * model_id).astype(jnp.int32)
    birth_logits = _insert_component(logits, birth_insert, new_logits, model_id)
    death_logits, removed_logits = _remove_component(logits, death_remove, model_id)
    proposed_logits = jnp.where(birth[:, None, None], birth_logits, death_logits)
    proposed_z = popgen_latent_sample_z_conditional(key_z, proposed_logits, proposed_model, beta_proposed, data)
    proposed_theta = popgen_latent_pack(proposed_logits, proposed_z, data)

    current_z_log_q = popgen_latent_log_z_conditional_density(allocations, logits, model_id, beta_current, data)
    proposed_z_log_q = popgen_latent_log_z_conditional_density(
        proposed_z,
        proposed_logits,
        proposed_model,
        beta_proposed,
        data,
    )
    new_logits_prior = jnp.sum(_log_beta11_logit_prior(new_logits), axis=1)
    removed_logits_prior = jnp.sum(_log_beta11_logit_prior(removed_logits), axis=1)
    birth_forward_log_q = (
        jnp.log(forward_model_prob) - jnp.log((model_id + 1).astype(theta.dtype)) + new_logits_prior + proposed_z_log_q
    )
    birth_reverse_log_q = jnp.log(reverse_model_prob) - jnp.log((model_id + 1).astype(theta.dtype)) + current_z_log_q
    death_forward_log_q = jnp.log(forward_model_prob) - jnp.log(model_id.astype(theta.dtype)) + proposed_z_log_q
    death_reverse_log_q = (
        jnp.log(reverse_model_prob) - jnp.log(model_id.astype(theta.dtype)) + removed_logits_prior + current_z_log_q
    )
    log_q_ratio = jnp.where(birth, birth_reverse_log_q - birth_forward_log_q, death_reverse_log_q - death_forward_log_q)
    valid = can_birth | can_death
    return ProposalResult(
        jnp.where(valid, proposed_model, model_id),
        jnp.where(valid[:, None], proposed_theta, theta),
        jnp.where(valid, log_q_ratio, -jnp.inf),
        jnp.ones_like(model_id),
    )


def popgen_latent_jasra_move_a_propose(key, model_id, theta, state, params: dict, data: PopgenData):
    """Generate the Gibbs and birth--death mutation used by fixed-model and reference Popgen runs.

    The proposal returns the full Metropolis--Hastings bookkeeping tuple expected by the mutation driver."""
    del state
    beta = _temperature_for_model(model_id, params, theta.dtype)
    min_model = jnp.asarray(params.get("min_model", 1), dtype=model_id.dtype)
    max_model = jnp.asarray(params.get("max_model", data.max_components), dtype=model_id.dtype)
    move = jnp.asarray(params.get("mutation_index", 0), dtype=jnp.int32) % 3
    z_result = _gibbs_z(key, model_id, theta, beta, data)
    theta_result = _gibbs_logits(key, model_id, theta, beta, data)
    rj_result = _birth_death_move_a(key, model_id, theta, beta, params, data, min_model, max_model)
    return jax.tree_util.tree_map(
        lambda z_value, theta_value, rj_value: jnp.where(
            move == 0, z_value, jnp.where(move == 1, theta_value, rj_value)
        ),
        z_result,
        theta_result,
        rj_result,
    )


def popgen_latent_jasra_move_a_kernel() -> MutationKernel:
    """Construct the stateless Popgen Gibbs/birth--death mutation kernel.

    Proposal-family names distinguish Gibbs updates from transdimensional attempts in diagnostics."""
    return MutationKernel(
        name="popgen_latent_jasra_move_a",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=popgen_latent_jasra_move_a_propose,
    )


def popgen_latent_transport_state_init(key: jax.Array, model_ids: jnp.ndarray, data: PopgenData, params):
    """Initialise affine transports for Popgen allele-frequency logits.

    Identity maps provide valid proposals before population-based fitting."""
    del key, params
    return identity_affine_flow_state(model_ids, popgen_latent_logit_active_mask(model_ids, data))


def popgen_latent_transport_state_adapt(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood: jnp.ndarray,
    log_prior: jnp.ndarray,
    log_weights: jnp.ndarray,
    beta: float,
    data: PopgenData,
    state,
    params: dict,
):
    """Fit model-conditional affine maps to weighted Popgen logits.

    Discrete allocations are not included in the fit and are refreshed conditionally after transport."""
    del key, log_likelihood, log_prior, beta, state
    model_ids = jnp.arange(1, data.max_components + 1, dtype=jnp.int32)
    logits, _ = popgen_latent_parts(theta, data)
    return fit_weighted_affine_flows(
        model_id,
        _flatten_logits(logits, data),
        log_weights,
        model_ids,
        popgen_latent_logit_active_mask(model_ids, data),
        params.get("ridge", 1e-4),
    )


def _affine_transport_propose(key, model_id, theta, state, params: dict, data: PopgenData):
    """Affine within-model/RJ proposal used by the paper's latent target."""

    rw_scale = jnp.asarray(params.get("rw_scale", params.get("logit_rw_scale", 0.25)), dtype=theta.dtype)
    jump_probability = jnp.asarray(params.get("jump_prob", 0.25), dtype=theta.dtype)
    min_model = params.get("min_model", 1)
    max_model = params.get("max_model", data.max_components)
    key_choice, key_within, key_dir, key_aux = jax.random.split(key, 4)
    n_particles = model_id.shape[0]
    can_birth = model_id < max_model
    can_death = model_id > min_model
    can_jump = can_birth | can_death
    do_jump = (jax.random.uniform(key_choice, (n_particles,)) < jump_probability) & can_jump
    random_birth = jax.random.bernoulli(key_dir, 0.5, (n_particles,))
    birth = jnp.where(can_birth & can_death, random_birth, can_birth)
    jump_model = jnp.clip(jnp.where(birth, model_id + 1, model_id - 1), min_model, max_model)
    forward_prob = jnp.where(can_birth & can_death, 0.5, 1.0)
    reverse_can_birth = jump_model < max_model
    reverse_can_death = jump_model > min_model
    reverse_prob = jnp.where(reverse_can_birth & reverse_can_death, 0.5, 1.0)
    jump_theta, jump_log_q = affine_rj_propose_to_model(
        key_aux,
        model_id,
        theta,
        jump_model,
        jnp.log(forward_prob),
        jnp.log(reverse_prob),
        state,
    )
    within_theta = affine_continuous_propose(key_within, model_id, theta, state, rw_scale)
    proposal_id = jnp.where(do_jump, 1, 0).astype(jnp.int32)
    return ProposalResult(
        proposed_model_id=jnp.where(do_jump, jump_model, model_id),
        proposed_theta=jnp.where(do_jump[:, None], jump_theta, within_theta),
        log_q_ratio=jnp.where(do_jump, jump_log_q, 0.0),
        proposal_id=proposal_id,
    )


def _refresh_allocations_after_logit_transport(
    key,
    model_id,
    theta,
    proposed_model_id,
    proposed_logits_flat,
    log_q_ratio,
    beta_current,
    beta_proposed,
    data,
):
    """Sample allocations compatible with transported logits and update the proposal ratio."""
    current_logits, current_z = popgen_latent_parts(theta, data)
    proposed_logits = _unflatten_logits(proposed_logits_flat, data)
    proposed_z = popgen_latent_sample_z_conditional(key, proposed_logits, proposed_model_id, beta_proposed, data)
    current_z_log_q = popgen_latent_log_z_conditional_density(current_z, current_logits, model_id, beta_current, data)
    proposed_z_log_q = popgen_latent_log_z_conditional_density(
        proposed_z,
        proposed_logits,
        proposed_model_id,
        beta_proposed,
        data,
    )
    proposed_theta = popgen_latent_pack(proposed_logits, proposed_z, data)
    return ProposalResult(
        proposed_model_id=proposed_model_id,
        proposed_theta=proposed_theta,
        log_q_ratio=log_q_ratio + current_z_log_q - proposed_z_log_q,
        proposal_id=jnp.where(proposed_model_id == model_id, 0, 1).astype(jnp.int32),
    )


def popgen_latent_transport_propose(key, model_id, theta, state, params: dict, data: PopgenData):
    """Generate a Popgen Gibbs, within-model, or affine reversible-jump proposal.

    Dimension-changing moves transport logits and then sample compatible latent allocations."""
    beta = _temperature_for_model(model_id, params, theta.dtype)
    move = jnp.asarray(params.get("mutation_index", 0), dtype=jnp.int32) % 3
    z_result = _gibbs_z(key, model_id, theta, beta, data)
    theta_result = _gibbs_logits(key, model_id, theta, beta, data)
    logits, _ = popgen_latent_parts(theta, data)
    raw = _affine_transport_propose(key, model_id, _flatten_logits(logits, data), state, params, data)
    beta_proposed = _temperature_for_model(raw.proposed_model_id, params, theta.dtype)
    transport_result = _refresh_allocations_after_logit_transport(
        key,
        model_id,
        theta,
        raw.proposed_model_id,
        raw.proposed_theta,
        raw.log_q_ratio,
        beta,
        beta_proposed,
        data,
    )
    return jax.tree_util.tree_map(
        lambda z_value, theta_value, transport_value: jnp.where(
            move == 0,
            z_value,
            jnp.where(move == 1, theta_value, transport_value),
        ),
        z_result,
        theta_result,
        transport_result,
    )


def popgen_latent_transport_kernel() -> MutationKernel:
    """Construct the adaptive Popgen transport mutation kernel.

    The returned kernel is compatible with both ordinary and interacting continuous-state SMC drivers."""
    return MutationKernel(
        name="popgen_latent_transport",
        init_fn=popgen_latent_transport_state_init,
        adapt_fn=popgen_latent_transport_state_adapt,
        propose_fn=popgen_latent_transport_propose,
    )
