"""Shared mutation, resampling, and population-transition operations."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp

from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import mh_mutation_step_with_info
from sttmcjax.algorithms.resampling import systematic_resample
from sttmcjax.algorithms.state import WeightedParticleState


def proposal_acceptance_summary(
    accepted: jnp.ndarray,
    proposal_id: jnp.ndarray,
    n_proposal_types: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Aggregate particle-level acceptance and attempt indicators by proposal family."""

    proposal_ids = jnp.arange(n_proposal_types, dtype=proposal_id.dtype)
    attempted = proposal_id[:, None] == proposal_ids[None, :]
    attempt_count = jnp.sum(attempted, axis=0)
    accept_count = jnp.sum(attempted * accepted[:, None], axis=0)
    accept_rate = jnp.where(attempt_count > 0, accept_count / jnp.maximum(attempt_count, 1), 0.0)
    attempt_rate = attempt_count / jnp.maximum(proposal_id.shape[0], 1)
    return accept_rate, attempt_rate


def aggregate_proposal_acceptance(
    accept_rate: jnp.ndarray,
    attempt_rate: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Aggregate proposal diagnostics over multiple mutation sweeps."""

    total_attempts = jnp.sum(attempt_rate, axis=0)
    total_accepts = jnp.sum(accept_rate * attempt_rate, axis=0)
    aggregate_accept = jnp.where(total_attempts > 0, total_accepts / total_attempts, 0.0)
    return aggregate_accept, jnp.mean(attempt_rate, axis=0)


def mutate_population(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood: jnp.ndarray,
    log_prior: jnp.ndarray,
    log_initial: jnp.ndarray,
    beta: jnp.ndarray,
    model_ids: jnp.ndarray,
    corrections: jnp.ndarray,
    data,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    log_initial_fn: Callable,
    mutation_kernel: MutationKernel,
    kernel_state,
    kernel_params: dict,
    n_mutations: int,
) -> tuple[tuple[jnp.ndarray, ...], tuple[jnp.ndarray, ...]]:
    """Apply mutation sweeps and return particle and proposal-level diagnostics."""

    n_proposal_types = len(mutation_kernel.proposal_names)

    def mutate_one(carry, mutation_input):
        """Apply one mutation sweep and collect proposal-family diagnostics."""

        mutation_key, mutation_index = mutation_input
        current_model, current_theta, current_llh, current_prior, current_initial = carry
        mutation_params = {**kernel_params, "mutation_index": mutation_index, "beta": beta}
        result = mh_mutation_step_with_info(
            mutation_key,
            current_model,
            current_theta,
            current_llh,
            current_prior,
            current_initial,
            beta,
            model_ids,
            corrections,
            data,
            log_likelihood_fn,
            log_prior_fn,
            log_initial_fn,
            mutation_kernel,
            kernel_state,
            mutation_params,
        )
        next_model, next_theta, next_llh, next_prior, next_initial, accepted, proposal_id = result
        proposal_accept, proposal_attempt = proposal_acceptance_summary(
            accepted,
            proposal_id,
            n_proposal_types,
        )
        next_state = (next_model, next_theta, next_llh, next_prior, next_initial)
        diagnostics = (jnp.mean(accepted), proposal_accept, proposal_attempt)
        return next_state, diagnostics

    mutation_keys = jax.random.split(key, n_mutations)
    mutation_indices = jnp.arange(n_mutations)
    return jax.lax.scan(
        mutate_one,
        (model_id, theta, log_likelihood, log_prior, log_initial),
        (mutation_keys, mutation_indices),
    )


def advance_particle_population(
    key: jax.Array,
    state: WeightedParticleState,
    ess: jnp.ndarray,
    beta: jnp.ndarray,
    model_ids: jnp.ndarray,
    corrections: jnp.ndarray,
    data,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    log_initial_fn: Callable,
    mutation_kernel: MutationKernel,
    kernel_state,
    kernel_params: dict,
    n_mutations: int,
    resample_threshold: float,
    force_resample: bool = False,
) -> tuple[tuple[WeightedParticleState, object], tuple[jnp.ndarray, ...]]:
    """Adapt, conditionally resample, mutate, and sort one SMC population.

    This is the schedule-independent interval transition used by both fixed and
    adaptive controllers after they have selected the next temperature and
    computed its incremental weights.
    """

    key_adapt, key_resample, key_mutate = jax.random.split(key, 3)
    model_id = state.model_id
    theta = state.theta
    log_likelihood = state.log_likelihood
    log_prior = state.log_prior
    log_initial = state.log_initial
    normalized_log_weights = state.log_weights
    kernel_state = mutation_kernel.adapt_fn(
        key_adapt,
        model_id,
        theta,
        log_likelihood,
        log_prior,
        normalized_log_weights,
        beta,
        data,
        kernel_state,
        kernel_params,
    )
    do_resample = jnp.asarray(force_resample) | (ess <= resample_threshold)
    indices = systematic_resample(key_resample, jnp.exp(normalized_log_weights))
    model_id = jnp.where(do_resample, model_id[indices], model_id)
    theta = jnp.where(do_resample, theta[indices], theta)
    log_likelihood = jnp.where(do_resample, log_likelihood[indices], log_likelihood)
    log_prior = jnp.where(do_resample, log_prior[indices], log_prior)
    log_initial = jnp.where(do_resample, log_initial[indices], log_initial)
    log_weights = jnp.where(
        do_resample,
        jnp.full_like(normalized_log_weights, -jnp.log(model_id.shape[0])),
        normalized_log_weights,
    )
    particles, mutation_diagnostics = mutate_population(
        key_mutate,
        model_id,
        theta,
        log_likelihood,
        log_prior,
        log_initial,
        beta,
        model_ids,
        corrections,
        data,
        log_likelihood_fn,
        log_prior_fn,
        log_initial_fn,
        mutation_kernel,
        kernel_state,
        kernel_params,
        n_mutations,
    )
    model_id, theta, log_likelihood, log_prior, log_initial = particles
    order = jnp.argsort(model_id)
    next_state = WeightedParticleState(
        model_id=model_id[order],
        theta=theta[order],
        log_likelihood=log_likelihood[order],
        log_prior=log_prior[order],
        log_initial=log_initial[order],
        log_weights=log_weights[order],
    )
    accept, proposal_accept, proposal_attempt = mutation_diagnostics
    diagnostics = (
        jnp.mean(accept),
        *aggregate_proposal_acceptance(proposal_accept, proposal_attempt),
    )
    return (next_state, kernel_state), diagnostics
