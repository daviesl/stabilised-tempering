"""Jasra-style interacting SMC building blocks.

The existing ``interacting_smc`` module implements a concatenated restricted
population baseline.  This module keeps the product-state construction used by
Jasra et al. separate, so experiments can choose between the two explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import mh_mutation_step_with_info
from sttmcjax.diagnostics import ess_from_log_weights, model_counts, model_probabilities


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ContinuousExtensionProposalResult:
    """Batched support-extension proposal result."""

    proposed_model_id: jnp.ndarray
    proposed_theta: jnp.ndarray
    log_forward_density: jnp.ndarray
    log_backward_density: jnp.ndarray
    proposal_id: jnp.ndarray

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (
            (
                self.proposed_model_id,
                self.proposed_theta,
                self.log_forward_density,
                self.log_backward_density,
                self.proposal_id,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


@dataclass(frozen=True)
class ContinuousExtensionProposal:
    """Functional interface for restricted-support extension proposals."""

    name: str
    propose_fn: Callable


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class JasraContinuousInteractingSMCResult:
    """Result for product-state continuous Jasra-style interacting SMC."""

    product_model_id: jnp.ndarray
    product_theta: jnp.ndarray
    product_log_weights: jnp.ndarray
    log_z: jnp.ndarray
    ess: jnp.ndarray
    model_probs: jnp.ndarray
    model_counts: jnp.ndarray
    component_model_probs: jnp.ndarray
    accept_rate: jnp.ndarray
    proposal_accept_rate: jnp.ndarray
    proposal_attempt_rate: jnp.ndarray
    extension_attempt_rate: jnp.ndarray

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (
            (
                self.product_model_id,
                self.product_theta,
                self.product_log_weights,
                self.log_z,
                self.ess,
                self.model_probs,
                self.model_counts,
                self.component_model_probs,
                self.accept_rate,
                self.proposal_accept_rate,
                self.proposal_attempt_rate,
                self.extension_attempt_rate,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


def extension_transition_matrix(mask: jnp.ndarray, stay_probability: float) -> jnp.ndarray:
    """Construct a finite support-extension transition matrix.

    A model remains unchanged with probability ``stay_probability`` when it is
    available in the next restricted set.  The remaining mass is spread uniformly
    over the other models in the next restricted set.
    """

    mask = jnp.asarray(mask, dtype=bool)
    n_models = mask.shape[0]
    model_ids = jnp.arange(n_models)
    available = mask[None, :]
    same = model_ids[:, None] == model_ids[None, :]
    n_available = jnp.sum(mask).astype(jnp.float64)
    off_support_count = jnp.maximum(n_available - 1.0, 1.0)
    off_support_prob = (1.0 - stay_probability) / off_support_count
    transition = jnp.where(available & same, stay_probability, 0.0)
    transition = transition + jnp.where(available & ~same, off_support_prob, 0.0)
    previous_available = mask[:, None]
    fallback = jnp.where(available, 1.0 / jnp.maximum(n_available, 1.0), 0.0)
    transition = jnp.where(previous_available, transition, fallback)
    singleton = (n_available <= 1.0) & available
    return jnp.where(singleton, 1.0, transition)


def model_index_from_ids(model_id: jnp.ndarray, model_ids: jnp.ndarray) -> jnp.ndarray:
    """Map model identifiers to zero-based positions in an ordered model array.

    Identifiers absent from ``model_ids`` map to the insertion position and should be rejected by the caller."""

    return jnp.sum(
        jnp.where(model_ids[None, :] == model_id[:, None], jnp.arange(model_ids.shape[0])[None, :], 0),
        axis=1,
    )


def log_geometric_target(
    beta: float,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    log_initial_fn: Callable,
    data,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate the geometric bridge target and its density components.

    Return total log target, log likelihood, log prior, and log initial density for every particle."""

    llh = log_likelihood_fn(model_id, theta, data)
    prior = log_prior_fn(model_id, theta, data)
    initial = log_initial_fn(model_id, theta, data)
    return (1.0 - beta) * initial + beta * (prior + llh), llh, prior, initial


def prior_refresh_extension_proposal(
    sample_for_model_ids_fn: Callable,
    log_proposal_density_fn: Callable,
    within_model_proposal_fn: Callable | None = None,
):
    """Build Jasra's support-extension proposal.

    A model change refreshes parameters from their conditional prior.  When the
    model is retained, an optional domain-specific random-walk proposal supplies
    the new parameters and its forward/backward log densities.
    """

    def propose(
        key,
        model_id,
        theta,
        previous_mask,
        next_mask,
        model_ids,
        data,
        params,
    ):
        """Propose an extension-state update when a restricted sampler expands its model support."""
        del previous_mask
        key_model, key_refresh, key_within = jax.random.split(key, 3)
        stay_probability = float(params.get("extension_stay_probability", 0.95))
        current_index = model_index_from_ids(model_id, model_ids)
        forward_matrix = extension_transition_matrix(next_mask, stay_probability)
        forward_row = forward_matrix[current_index]
        proposed_index = jax.random.categorical(key_model, jnp.log(forward_row), axis=1)
        proposed_model_id = model_ids[proposed_index].astype(model_id.dtype)
        refreshed_theta = sample_for_model_ids_fn(key_refresh, proposed_model_id, data)
        changed = proposed_model_id != model_id
        if within_model_proposal_fn is None:
            within_theta = theta
            within_log_forward = jnp.zeros(model_id.shape, dtype=theta.dtype)
            within_log_backward = jnp.zeros(model_id.shape, dtype=theta.dtype)
        else:
            within_theta, within_log_forward, within_log_backward = within_model_proposal_fn(
                key_within,
                model_id,
                theta,
                data,
                params,
            )
        proposed_theta = jnp.where(changed[:, None], refreshed_theta, within_theta)
        proposed_log_proposal = log_proposal_density_fn(proposed_model_id, proposed_theta, data)
        current_log_proposal = log_proposal_density_fn(model_id, theta, data)
        # Jasra et al. choose the model-index part of the backward kernel so
        # that its transition probabilities cancel from the incremental
        # weight. Only the conditional parameter proposal ratio remains.
        log_forward = jnp.where(changed, proposed_log_proposal, within_log_forward)
        log_backward = jnp.where(changed, current_log_proposal, within_log_backward)
        return ContinuousExtensionProposalResult(
            proposed_model_id,
            proposed_theta,
            log_forward,
            log_backward,
            changed.astype(jnp.int32),
        )

    return ContinuousExtensionProposal("prior_refresh", propose)


def product_model_probabilities(
    product_model_id: jnp.ndarray,
    product_log_weights: jnp.ndarray,
    model_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Compute marginal model probabilities from weighted product particles.

    Each product particle contributes through its common-support model identifier."""

    product_log_weights = product_log_weights - logsumexp(product_log_weights)
    particle_weights = jnp.exp(product_log_weights)
    indicators = product_model_id[:, :, None] == model_ids[None, None, :]
    component_probs = jnp.sum(particle_weights[:, None, None] * indicators, axis=0)
    return jnp.mean(component_probs, axis=0)


def product_component_model_probabilities(
    product_model_id: jnp.ndarray,
    product_log_weights: jnp.ndarray,
    model_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Compute model probabilities separately for each product-particle coordinate.

    The result has shape ``(n_restricted_samplers, n_models)``."""

    product_log_weights = product_log_weights - logsumexp(product_log_weights)
    particle_weights = jnp.exp(product_log_weights)
    indicators = product_model_id[:, :, None] == model_ids[None, None, :]
    return jnp.sum(particle_weights[:, None, None] * indicators, axis=0)


def resolve_common_support_combine_index(
    restricted_masks: jnp.ndarray,
    combine_index: int | str | None,
) -> int:
    """Resolve and validate the product-state combination boundary.

    The product phase has no support-extension potential.  Every restricted
    sampler must therefore be on the full common support at combination and
    remain there for the rest of the schedule.
    """

    masks = np.asarray(restricted_masks, dtype=bool)
    if masks.ndim != 3:
        raise ValueError("restricted_masks must have shape [temperature, sampler, model]")
    if masks.shape[0] == 0 or masks.shape[1] == 0 or masks.shape[2] == 0:
        raise ValueError("restricted_masks dimensions must all be non-empty")

    full_support = np.all(masks, axis=(1, 2))
    full_support_suffix = np.logical_and.accumulate(full_support[::-1])[::-1]
    valid_indices = np.flatnonzero(full_support_suffix)
    if valid_indices.size == 0:
        raise ValueError("restricted samplers never reach and retain the full common support")
    first_valid = int(valid_indices[0])

    if combine_index is None or str(combine_index).lower() == "auto":
        return first_valid

    resolved = int(combine_index)
    if not 0 <= resolved < masks.shape[0]:
        raise ValueError(f"combine_index={resolved} is outside the temperature range [0, {masks.shape[0] - 1}]")
    if not full_support_suffix[resolved]:
        raise ValueError(f"combine_index={resolved} precedes the full common-support boundary at index {first_valid}")
    return resolved


def _proposal_acceptance_summary(accepted: jnp.ndarray, proposal_id: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Aggregate accepted and attempted restricted-sampler proposals by proposal family."""
    proposal_ids = jnp.asarray([0, 1], dtype=proposal_id.dtype)
    attempted = proposal_id[None, :] == proposal_ids[:, None]
    attempts = jnp.sum(attempted, axis=1)
    accepted_counts = jnp.sum(attempted & accepted[None, :], axis=1)
    attempt_rate = attempts.astype(jnp.float64) / proposal_id.shape[0]
    accept_rate = jnp.where(attempts > 0, accepted_counts.astype(jnp.float64) / attempts, 0.0)
    return accept_rate, attempt_rate


def _mask_bounds(mask: np.ndarray, model_ids: jnp.ndarray) -> tuple[int, int]:
    """Return the smallest and largest model identifiers enabled by a NumPy support mask."""
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValueError("restricted masks must contain at least one model")
    return int(model_ids[int(indices[0])]), int(model_ids[int(indices[-1])])


def _mask_bounds_jax(mask: jnp.ndarray, model_ids: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the smallest and largest model identifiers enabled by a JAX support mask."""
    min_model = jnp.min(jnp.where(mask, model_ids, jnp.iinfo(model_ids.dtype).max))
    max_model = jnp.max(jnp.where(mask, model_ids, jnp.iinfo(model_ids.dtype).min))
    return min_model, max_model


def run_faithful_continuous_interacting_smc(
    key: jax.Array,
    temperatures: jnp.ndarray,
    n_particles_per_sampler: int,
    model_ids: jnp.ndarray,
    restricted_masks: jnp.ndarray,
    combine_index: int | str | None,
    data,
    sample_prior_fn: Callable,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    mutation_kernel: MutationKernel,
    kernel_params: dict,
    n_mutations: int,
    extension_proposal: ContinuousExtensionProposal,
    extension_params: dict | None = None,
    sample_initial_fn: Callable | None = None,
    log_initial_fn: Callable | None = None,
    final_mutations: int = 0,
) -> JasraContinuousInteractingSMCResult:
    """Run the continuous-state interacting SMC construction used for Popgen.

    Restricted populations follow expanding supports, are combined on common support, and then target the full
    posterior through a product population."""

    if sample_initial_fn is None:
        sample_initial_fn = sample_prior_fn
    if log_initial_fn is None:
        log_initial_fn = log_prior_fn
    extension_params = dict(extension_params or {})
    combine_index = resolve_common_support_combine_index(restricted_masks, combine_index)
    n_samplers = int(restricted_masks.shape[1])
    n_temperatures = int(temperatures.shape[0])
    n_models = int(model_ids.shape[0])
    restricted_steps = min(int(combine_index), n_temperatures - 1)
    key_init, key_kernel, key_scan = jax.random.split(key, 3)
    init_keys = jax.random.split(key_init, n_samplers)
    initial_masks_np = np.asarray(restricted_masks[0])
    states = []
    for sampler_index in range(n_samplers):
        min_model, max_model = _mask_bounds(initial_masks_np[sampler_index], model_ids)
        model_id, theta = sample_initial_fn(
            init_keys[sampler_index], n_particles_per_sampler, data, min_model, max_model
        )
        model_id = model_id.astype(model_ids.dtype)
        theta = theta.astype(jnp.float64)
        target, llh, prior, initial = log_geometric_target(
            temperatures[0],
            model_id,
            theta,
            log_likelihood_fn,
            log_prior_fn,
            log_initial_fn,
            data,
        )
        del target
        order = jnp.argsort(model_id)
        states.append(
            (
                model_id[order],
                theta[order],
                llh[order],
                prior[order],
                initial[order],
                jnp.full((n_particles_per_sampler,), -jnp.log(n_particles_per_sampler), dtype=jnp.float64),
            )
        )

    sampler_state = tuple(jnp.stack([state[index] for state in states]) for index in range(len(states[0])))
    kernel_keys = jax.random.split(key_kernel, n_samplers)
    kernel_states = [
        mutation_kernel.init_fn(kernel_keys[sampler_index], model_ids, data, kernel_params)
        for sampler_index in range(n_samplers)
    ]
    sampler_kernel_state = jax.tree_util.tree_map(lambda *items: jnp.stack(items), *kernel_states)

    initial_flat_model = jnp.reshape(sampler_state[0], (-1,))
    initial_log_weights = jnp.full((initial_flat_model.shape[0],), -jnp.log(initial_flat_model.shape[0]))
    initial_probs = model_probabilities(initial_flat_model, initial_log_weights, model_ids)
    initial_counts = model_counts(initial_flat_model, model_ids)
    initial_component_probs = jax.vmap(model_probabilities, in_axes=(0, 0, None))(
        sampler_state[0],
        sampler_state[5],
        model_ids,
    )
    initial_accept = jnp.asarray(1.0, dtype=jnp.float64)
    initial_proposal = jnp.zeros((2,), dtype=jnp.float64)
    initial_extension_attempt = jnp.asarray(0.0, dtype=jnp.float64)

    def mutate_population(
        step_key,
        model_id,
        theta,
        llh,
        prior,
        initial,
        log_weights,
        beta,
        kernel_state,
        params,
    ):
        """Mutate one restricted particle population at the supplied temperature."""
        adapt_key, mutate_key = jax.random.split(step_key)
        kernel_state = mutation_kernel.adapt_fn(
            adapt_key,
            model_id,
            theta,
            llh,
            prior,
            log_weights,
            beta,
            data,
            kernel_state,
            params,
        )
        if n_mutations <= 0:
            return (
                model_id,
                theta,
                llh,
                prior,
                initial,
                kernel_state,
                initial_accept,
                initial_proposal,
                initial_proposal,
            )

        def mutation_body(carry, inputs):
            """Apply one mutation sweep to a restricted particle population."""
            current_model, current_theta, current_llh, current_prior, current_initial = carry
            mutation_key, mutation_index = inputs
            mutation_params = {**params, "mutation_index": mutation_index, "beta": beta}
            next_model, next_theta, next_llh, next_prior, next_initial, accepted, proposal_id = (
                mh_mutation_step_with_info(
                    mutation_key,
                    current_model,
                    current_theta,
                    current_llh,
                    current_prior,
                    current_initial,
                    beta,
                    model_ids,
                    jnp.zeros_like(model_ids, dtype=current_llh.dtype),
                    data,
                    log_likelihood_fn,
                    log_prior_fn,
                    log_initial_fn,
                    mutation_kernel,
                    kernel_state,
                    mutation_params,
                )
            )
            proposal_accept, proposal_attempt = _proposal_acceptance_summary(accepted, proposal_id)
            return (
                next_model,
                next_theta,
                next_llh,
                next_prior,
                next_initial,
            ), (jnp.mean(accepted), proposal_accept, proposal_attempt)

        mutation_keys = jax.random.split(mutate_key, n_mutations)
        mutation_indices = jnp.arange(n_mutations)
        (model_id, theta, llh, prior, initial), mutation_diag = jax.lax.scan(
            mutation_body,
            (model_id, theta, llh, prior, initial),
            (mutation_keys, mutation_indices),
        )
        accept_values, proposal_accept_values, proposal_attempt_values = mutation_diag
        return (
            model_id,
            theta,
            llh,
            prior,
            initial,
            kernel_state,
            jnp.mean(accept_values),
            jnp.mean(proposal_accept_values, axis=0),
            jnp.mean(proposal_attempt_values, axis=0),
        )

    def restricted_step(carry, inputs):
        """Advance all restricted samplers through one temperature interval."""
        state, kernel_state, log_z = carry
        gamma_prev, beta, step_key, previous_masks, next_masks = inputs
        sampler_keys = jax.random.split(step_key, n_samplers)

        def one_sampler(sampler_state, sampler_kernel_state, sampler_key, previous_mask, next_mask):
            """Advance one restricted sampler within the interacting SMC construction."""
            model_id, theta, llh, prior, initial, log_weights = sampler_state
            key_extension, key_resample, key_mutate = jax.random.split(sampler_key, 3)
            support_changed = jnp.any(previous_mask != next_mask)
            old_log_target = (1.0 - gamma_prev) * initial + gamma_prev * (prior + llh)
            raw_extension = extension_proposal.propose_fn(
                key_extension,
                model_id,
                theta,
                previous_mask,
                next_mask,
                model_ids,
                data,
                {**extension_params, "beta": beta},
            )
            extension = ContinuousExtensionProposalResult(
                jnp.where(support_changed, raw_extension.proposed_model_id, model_id),
                jnp.where(support_changed, raw_extension.proposed_theta, theta),
                jnp.where(support_changed, raw_extension.log_forward_density, 0.0),
                jnp.where(support_changed, raw_extension.log_backward_density, 0.0),
                jnp.where(support_changed, raw_extension.proposal_id, 0),
            )
            proposed_target, proposed_llh, proposed_prior, proposed_initial = log_geometric_target(
                beta,
                extension.proposed_model_id,
                extension.proposed_theta,
                log_likelihood_fn,
                log_prior_fn,
                log_initial_fn,
                data,
            )
            log_increment = (
                proposed_target + extension.log_backward_density - old_log_target - extension.log_forward_density
            )
            updated = log_weights + log_increment
            log_norm = logsumexp(updated)
            normalized = updated - log_norm
            ess = ess_from_log_weights(normalized)
            do_resample = ess <= float(kernel_params.get("resample_threshold_fraction", 1.0)) * n_particles_per_sampler
            resample_idx = jax.random.categorical(key_resample, normalized, shape=(n_particles_per_sampler,))
            next_model = jnp.where(do_resample, extension.proposed_model_id[resample_idx], extension.proposed_model_id)
            next_theta = jnp.where(do_resample, extension.proposed_theta[resample_idx], extension.proposed_theta)
            next_llh = jnp.where(do_resample, proposed_llh[resample_idx], proposed_llh)
            next_prior = jnp.where(do_resample, proposed_prior[resample_idx], proposed_prior)
            next_initial = jnp.where(do_resample, proposed_initial[resample_idx], proposed_initial)
            next_weights = jnp.where(
                do_resample,
                jnp.full_like(normalized, -jnp.log(n_particles_per_sampler)),
                normalized,
            )
            min_model, max_model = _mask_bounds_jax(next_mask, model_ids)
            params = {**kernel_params, "min_model": min_model, "max_model": max_model}
            (
                mutated_model,
                mutated_theta,
                mutated_llh,
                mutated_prior,
                mutated_initial,
                mutated_kernel_state,
                mutated_accept,
                mutated_proposal_accept,
                mutated_proposal_attempt,
            ) = mutate_population(
                key_mutate,
                next_model,
                next_theta,
                next_llh,
                next_prior,
                next_initial,
                next_weights,
                beta,
                sampler_kernel_state,
                params,
            )
            next_model = jnp.where(support_changed, next_model, mutated_model)
            next_theta = jnp.where(support_changed, next_theta, mutated_theta)
            next_llh = jnp.where(support_changed, next_llh, mutated_llh)
            next_prior = jnp.where(support_changed, next_prior, mutated_prior)
            next_initial = jnp.where(support_changed, next_initial, mutated_initial)
            next_kernel_state = jax.tree_util.tree_map(
                lambda old, new: jnp.where(support_changed, old, new),
                sampler_kernel_state,
                mutated_kernel_state,
            )
            accept = jnp.where(support_changed, 0.0, mutated_accept)
            proposal_accept = jnp.where(
                support_changed, jnp.zeros_like(mutated_proposal_accept), mutated_proposal_accept
            )
            proposal_attempt = jnp.where(
                support_changed, jnp.zeros_like(mutated_proposal_attempt), mutated_proposal_attempt
            )
            order = jnp.argsort(next_model)
            next_state = (
                next_model[order],
                next_theta[order],
                next_llh[order],
                next_prior[order],
                next_initial[order],
                next_weights[order],
            )
            return (
                next_state,
                next_kernel_state,
                log_norm,
                ess,
                model_probabilities(next_state[0], next_state[5], model_ids),
                model_counts(next_state[0], model_ids),
                accept,
                proposal_accept,
                proposal_attempt,
                jnp.mean(extension.proposal_id.astype(jnp.float64)),
            )

        (
            next_state,
            next_kernel_state,
            log_norm,
            ess,
            component_probs,
            counts,
            accept,
            proposal_accept,
            proposal_attempt,
            extension_attempt,
        ) = jax.vmap(one_sampler)(state, kernel_state, sampler_keys, previous_masks, next_masks)
        flat_model = jnp.reshape(next_state[0], (-1,))
        flat_weights = jnp.reshape(next_state[5], (-1,)) - jnp.log(n_samplers)
        pooled_probs = model_probabilities(flat_model, flat_weights, model_ids)
        diag = (
            jnp.mean(ess),
            pooled_probs,
            jnp.sum(counts, axis=0),
            component_probs,
            jnp.mean(accept),
            jnp.mean(proposal_accept, axis=0),
            jnp.mean(proposal_attempt, axis=0),
            jnp.mean(extension_attempt),
        )
        return (next_state, next_kernel_state, log_z + jnp.sum(log_norm)), diag

    if restricted_steps:
        restricted_keys = jax.random.split(key_scan, restricted_steps)
        (
            (
                sampler_state,
                sampler_kernel_state,
                restricted_log_z,
            ),
            restricted_diag,
        ) = jax.lax.scan(
            restricted_step,
            (sampler_state, sampler_kernel_state, jnp.asarray(0.0, dtype=jnp.float64)),
            (
                temperatures[:restricted_steps],
                temperatures[1 : restricted_steps + 1],
                restricted_keys,
                restricted_masks[:restricted_steps],
                restricted_masks[1 : restricted_steps + 1],
            ),
        )
    else:
        restricted_log_z = jnp.asarray(0.0, dtype=jnp.float64)
        restricted_diag = (
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0, n_models), dtype=jnp.float64),
            jnp.zeros((0, n_models), dtype=jnp.int32),
            jnp.zeros((0, n_samplers, n_models), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0, 2), dtype=jnp.float64),
            jnp.zeros((0, 2), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
        )

    # Restricted populations are sorted by model for their local operations.
    # Shuffle them independently before index-wise pairing so the resulting
    # particles approximate the required product measure, not a rank coupling.
    pairing_keys = jax.random.split(jax.random.fold_in(key_scan, 50_003), n_samplers)
    pairing_indices = jax.vmap(lambda pairing_key: jax.random.permutation(pairing_key, n_particles_per_sampler))(
        pairing_keys
    )
    sampler_indices = jnp.arange(n_samplers)[:, None]
    paired_sampler_state = jax.tree_util.tree_map(
        lambda value: value[sampler_indices, pairing_indices],
        sampler_state,
    )
    product_model_id = jnp.swapaxes(paired_sampler_state[0], 0, 1)
    product_theta = jnp.swapaxes(paired_sampler_state[1], 0, 1)
    product_llh = jnp.swapaxes(paired_sampler_state[2], 0, 1)
    product_prior = jnp.swapaxes(paired_sampler_state[3], 0, 1)
    product_initial = jnp.swapaxes(paired_sampler_state[4], 0, 1)
    product_log_weights = jnp.sum(jnp.swapaxes(paired_sampler_state[5], 0, 1), axis=1)
    product_log_weights = product_log_weights - logsumexp(product_log_weights)
    product_kernel_state = mutation_kernel.init_fn(
        jax.random.fold_in(key_kernel, 10_003), model_ids, data, kernel_params
    )

    def product_step(carry, inputs):
        """Reweight the product population at one common-target temperature."""
        product_model, product_params, llh, prior, initial, log_weights, kernel_state, log_z = carry
        gamma_prev, beta, step_key = inputs
        key_resample, key_mutate = jax.random.split(step_key)
        base = llh + prior - initial
        updated = log_weights + jnp.sum((beta - gamma_prev) * base, axis=1)
        log_norm = logsumexp(updated)
        normalized = updated - log_norm
        ess = ess_from_log_weights(normalized)
        do_resample = ess <= float(kernel_params.get("resample_threshold_fraction", 1.0)) * n_particles_per_sampler
        resample_idx = jax.random.categorical(key_resample, normalized, shape=(n_particles_per_sampler,))
        next_model = jnp.where(do_resample, product_model[resample_idx, :], product_model)
        next_theta = jnp.where(do_resample, product_params[resample_idx, :, :], product_params)
        next_llh = jnp.where(do_resample, llh[resample_idx, :], llh)
        next_prior = jnp.where(do_resample, prior[resample_idx, :], prior)
        next_initial = jnp.where(do_resample, initial[resample_idx, :], initial)
        next_weights = jnp.where(
            do_resample,
            jnp.full_like(normalized, -jnp.log(n_particles_per_sampler)),
            normalized,
        )
        flat_model = jnp.reshape(next_model, (-1,))
        flat_theta = jnp.reshape(next_theta, (n_particles_per_sampler * n_samplers, next_theta.shape[-1]))
        flat_llh = jnp.reshape(next_llh, (-1,))
        flat_prior = jnp.reshape(next_prior, (-1,))
        flat_initial = jnp.reshape(next_initial, (-1,))
        flat_weights = jnp.repeat(next_weights, n_samplers) - jnp.log(n_samplers)
        params = {**kernel_params, "min_model": model_ids[0], "max_model": model_ids[-1]}
        (
            flat_model,
            flat_theta,
            flat_llh,
            flat_prior,
            flat_initial,
            next_kernel_state,
            accept,
            proposal_accept,
            proposal_attempt,
        ) = mutate_population(
            key_mutate,
            flat_model,
            flat_theta,
            flat_llh,
            flat_prior,
            flat_initial,
            flat_weights,
            beta,
            kernel_state,
            params,
        )
        next_model = jnp.reshape(flat_model, (n_particles_per_sampler, n_samplers))
        next_theta = jnp.reshape(flat_theta, (n_particles_per_sampler, n_samplers, flat_theta.shape[-1]))
        next_llh = jnp.reshape(flat_llh, (n_particles_per_sampler, n_samplers))
        next_prior = jnp.reshape(flat_prior, (n_particles_per_sampler, n_samplers))
        next_initial = jnp.reshape(flat_initial, (n_particles_per_sampler, n_samplers))
        probs = product_model_probabilities(next_model, next_weights, model_ids)
        component_probs = product_component_model_probabilities(next_model, next_weights, model_ids)
        counts = model_counts(jnp.reshape(next_model, (-1,)), model_ids)
        return (
            next_model,
            next_theta,
            next_llh,
            next_prior,
            next_initial,
            next_weights,
            next_kernel_state,
            log_z + log_norm,
        ), (ess, probs, counts, component_probs, accept, proposal_accept, proposal_attempt, initial_extension_attempt)

    combined_steps = n_temperatures - 1 - restricted_steps
    if combined_steps:
        product_keys = jax.random.split(jax.random.fold_in(key_scan, 101_003), combined_steps)
        (
            (
                product_model_id,
                product_theta,
                product_llh,
                product_prior,
                product_initial,
                product_log_weights,
                product_kernel_state,
                product_log_z,
            ),
            product_diag,
        ) = jax.lax.scan(
            product_step,
            (
                product_model_id,
                product_theta,
                product_llh,
                product_prior,
                product_initial,
                product_log_weights,
                product_kernel_state,
                restricted_log_z,
            ),
            (
                temperatures[restricted_steps:-1],
                temperatures[restricted_steps + 1 :],
                product_keys,
            ),
        )
    else:
        product_log_z = restricted_log_z
        product_diag = (
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0, n_models), dtype=jnp.float64),
            jnp.zeros((0, n_models), dtype=jnp.float64),
            jnp.zeros((0, n_samplers, n_models), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0, 2), dtype=jnp.float64),
            jnp.zeros((0, 2), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
        )

    if final_mutations > 0 and n_mutations > 0:

        def terminal_product_phase(carry, phase_input):
            """Apply one terminal mutation phase to the product population."""
            (
                product_model,
                product_params,
                llh,
                prior,
                initial,
                log_weights,
                kernel_state,
            ) = carry
            phase_key, _phase_index = phase_input
            flat_model = jnp.reshape(product_model, (-1,))
            flat_theta = jnp.reshape(product_params, (n_particles_per_sampler * n_samplers, product_params.shape[-1]))
            flat_llh = jnp.reshape(llh, (-1,))
            flat_prior = jnp.reshape(prior, (-1,))
            flat_initial = jnp.reshape(initial, (-1,))
            flat_weights = jnp.repeat(log_weights, n_samplers) - jnp.log(n_samplers)
            params = {**kernel_params, "min_model": model_ids[0], "max_model": model_ids[-1]}
            (
                flat_model,
                flat_theta,
                flat_llh,
                flat_prior,
                flat_initial,
                next_kernel_state,
                _accept,
                _proposal_accept,
                _proposal_attempt,
            ) = mutate_population(
                phase_key,
                flat_model,
                flat_theta,
                flat_llh,
                flat_prior,
                flat_initial,
                flat_weights,
                jnp.asarray(1.0, dtype=jnp.float64),
                kernel_state,
                params,
            )
            return (
                jnp.reshape(flat_model, (n_particles_per_sampler, n_samplers)),
                jnp.reshape(flat_theta, (n_particles_per_sampler, n_samplers, flat_theta.shape[-1])),
                jnp.reshape(flat_llh, (n_particles_per_sampler, n_samplers)),
                jnp.reshape(flat_prior, (n_particles_per_sampler, n_samplers)),
                jnp.reshape(flat_initial, (n_particles_per_sampler, n_samplers)),
                log_weights,
                next_kernel_state,
            ), None

        terminal_keys = jax.random.split(jax.random.fold_in(key_scan, 202_003), int(final_mutations))
        terminal_indices = jnp.arange(int(final_mutations))
        (
            (
                product_model_id,
                product_theta,
                product_llh,
                product_prior,
                product_initial,
                product_log_weights,
                product_kernel_state,
            ),
            _terminal_diag,
        ) = jax.lax.scan(
            terminal_product_phase,
            (
                product_model_id,
                product_theta,
                product_llh,
                product_prior,
                product_initial,
                product_log_weights,
                product_kernel_state,
            ),
            (terminal_keys, terminal_indices),
        )

    ess = jnp.concatenate([initial_accept[None] * initial_flat_model.shape[0], restricted_diag[0], product_diag[0]])
    probs = jnp.concatenate([initial_probs[None, :], restricted_diag[1], product_diag[1]], axis=0)
    counts = jnp.concatenate([initial_counts[None, :], restricted_diag[2], product_diag[2]], axis=0)
    component_probs = jnp.concatenate([initial_component_probs[None, :], restricted_diag[3], product_diag[3]], axis=0)
    endpoint_probs = product_model_probabilities(product_model_id, product_log_weights, model_ids)
    endpoint_counts = model_counts(jnp.reshape(product_model_id, (-1,)), model_ids)
    endpoint_component_probs = product_component_model_probabilities(product_model_id, product_log_weights, model_ids)
    probs = probs.at[-1].set(endpoint_probs)
    counts = counts.at[-1].set(endpoint_counts)
    component_probs = component_probs.at[-1].set(endpoint_component_probs)
    accept = jnp.concatenate([initial_accept[None], restricted_diag[4], product_diag[4]])
    proposal_accept = jnp.concatenate([initial_proposal[None, :], restricted_diag[5], product_diag[5]], axis=0)
    proposal_attempt = jnp.concatenate([initial_proposal[None, :], restricted_diag[6], product_diag[6]], axis=0)
    extension_attempt = jnp.concatenate([initial_extension_attempt[None], restricted_diag[7], product_diag[7]])
    return JasraContinuousInteractingSMCResult(
        product_model_id=product_model_id,
        product_theta=product_theta,
        product_log_weights=product_log_weights,
        log_z=product_log_z,
        ess=ess,
        model_probs=probs,
        model_counts=counts,
        component_model_probs=component_probs,
        accept_rate=accept,
        proposal_accept_rate=proposal_accept,
        proposal_attempt_rate=proposal_attempt,
        extension_attempt_rate=extension_attempt,
    )
