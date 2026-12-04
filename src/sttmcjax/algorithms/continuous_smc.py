"""Continuous-state SMC with optional model-stabilising corrections."""

from __future__ import annotations

from typing import Any, Callable, Never
import warnings

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from sttmcjax.algorithms.corrections import (
    _anchor_sensitivity_diagnostic,
    _clamp_centered_corrections,
    _common_options,
    _correction_trust_weights,
    _entropy_drop_weight,
    _expected_count_hazard_weight,
    _expected_counts_for_corrections,
    _fallback_corrections,
    _global_correction_trust_weight,
    _model_entropy_from_counts,
    _next_corrections,
    _particle_corrections,
    _project_correction_update_for_ess,
    _stability_weight,
    _uses_recycling_archive,
)
from sttmcjax.algorithms.evidence import (
    _estimate_model_weighted_log_ratio,
    _model_conditional_ess_fraction,
    _model_log_increment_jackknife_se,
    _model_log_increment_proxy_se,
)
from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import mh_mutation_step_with_info
from sttmcjax.algorithms.recycling import (
    _initial_recycling_log_denominator,
    _recycled_model_log_ratio,
    _recycled_model_log_ratio_from_cache,
    _update_recycling_log_denominator,
)
from sttmcjax.algorithms.results import ContinuousSMCResult
from sttmcjax.algorithms.schedules import validate_temperature_schedule
from sttmcjax.algorithms.state import WeightedParticleState
from sttmcjax.algorithms.transition import advance_particle_population
from sttmcjax.algorithms.validation import validate_initial_population, validate_model_ids, validate_run_counts
from sttmcjax.diagnostics import ess_from_log_weights, model_counts, model_probabilities


def _run_terminal_mutation_phases(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    llh: jnp.ndarray,
    prior: jnp.ndarray,
    initial: jnp.ndarray,
    log_weights: jnp.ndarray,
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
    final_mutations: int,
):
    """Run extra invariant endpoint mutation phases and endpoint diagnostics."""

    if final_mutations <= 0 or n_mutations <= 0:
        return (
            model_id,
            theta,
            llh,
            prior,
            initial,
            log_weights,
            model_probabilities(model_id, log_weights, model_ids),
            model_counts(model_id, model_ids),
        )

    def mutate_phase(carry, phase_input):
        """Run one terminal mutation phase while accumulating proposal-level diagnostics."""
        model_id, theta, llh, prior, initial, log_weights, kernel_state = carry
        phase_key, phase_index = phase_input
        key_adapt, key_mutate = jax.random.split(phase_key)
        kernel_state = mutation_kernel.adapt_fn(
            key_adapt,
            model_id,
            theta,
            llh,
            prior,
            log_weights,
            beta,
            data,
            kernel_state,
            kernel_params,
        )

        def mutate_one(mutation_carry, mutation_input):
            """Apply one Metropolis--Hastings mutation and update acceptance accumulators."""
            mutation_key, mutation_index = mutation_input
            model_id_inner, theta_inner, llh_inner, prior_inner, initial_inner = mutation_carry
            mutation_params = {
                **kernel_params,
                "mutation_index": mutation_index,
                "final_mutation_phase": phase_index,
                "beta": beta,
            }
            next_model, next_theta, next_llh, next_prior, next_initial, _accepted, _proposal_id = (
                mh_mutation_step_with_info(
                    mutation_key,
                    model_id_inner,
                    theta_inner,
                    llh_inner,
                    prior_inner,
                    initial_inner,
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
            )
            return (next_model, next_theta, next_llh, next_prior, next_initial), None

        mutation_keys = jax.random.split(key_mutate, n_mutations)
        mutation_indices = jnp.arange(n_mutations)
        model_id, theta, llh, prior, initial = jax.lax.scan(
            mutate_one,
            (model_id, theta, llh, prior, initial),
            (mutation_keys, mutation_indices),
        )[0]
        order = jnp.argsort(model_id)
        return (
            model_id[order],
            theta[order],
            llh[order],
            prior[order],
            initial[order],
            log_weights[order],
            kernel_state,
        ), None

    phase_keys = jax.random.split(key, final_mutations)
    phase_indices = jnp.arange(final_mutations)
    model_id, theta, llh, prior, initial, log_weights, _kernel_state = jax.lax.scan(
        mutate_phase,
        (model_id, theta, llh, prior, initial, log_weights, kernel_state),
        (phase_keys, phase_indices),
    )[0]
    return (
        model_id,
        theta,
        llh,
        prior,
        initial,
        log_weights,
        model_probabilities(model_id, log_weights, model_ids),
        model_counts(model_id, model_ids),
    )


def _candidate_update(
    model_id,
    llh,
    prior,
    initial,
    log_weights,
    corrections,
    model_log_z,
    gamma_prev,
    beta,
    previous_evidence_slope,
    previous_implied_final_log_evidence,
    previous_anchor_sensitivity_weight,
    model_ids,
    n_particles: int,
    kernel_params: dict,
    method: int,
    missing_model_policy: int,
    untrusted_correction_policy: int,
    correction_trust_application: int,
    decay_power: float,
    correction_step_cap: float,
    target_ess: float | None = None,
    archive_model_id=None,
    archive_base_log_density_ratio=None,
    archive_log_weights=None,
    archive_temperatures=None,
    archive_model_log_z=None,
    archive_mask=None,
    archive_log_denominator=None,
):
    """Evaluate reweighting, tangent correction, OER, and trust diagnostics for one candidate interval."""
    bridged_increment = (beta - gamma_prev) * (llh + prior - initial)
    conditional_ess_fraction = _model_conditional_ess_fraction(model_id, bridged_increment, model_ids)
    proxy_se = _model_log_increment_proxy_se(model_id, bridged_increment, model_ids)
    jackknife_se = _model_log_increment_jackknife_se(model_id, bridged_increment, model_ids)
    log_ratio_current = _estimate_model_weighted_log_ratio(
        model_id,
        bridged_increment,
        log_weights,
        model_ids,
    )
    anchor_fraction_value = min(max(float(kernel_params.get("correction_anchor_fraction", 0.0)), 0.0), 0.999999)
    anchor_fraction = jnp.asarray(anchor_fraction_value, dtype=bridged_increment.dtype)
    delta = beta - gamma_prev
    positive_delta = delta > 0.0
    anchor_temperature = gamma_prev + anchor_fraction * delta
    anchor_increment = anchor_fraction * bridged_increment
    log_ratio_anchor_current = _estimate_model_weighted_log_ratio(
        model_id,
        anchor_increment,
        log_weights,
        model_ids,
    )
    recycled_log_ratio = jnp.full_like(log_ratio_current, -jnp.inf)
    recycled_anchor_log_ratio = jnp.full_like(log_ratio_current, -jnp.inf)
    recycled_ess = jnp.zeros_like(log_ratio_current)
    recycled_anchor_ess = jnp.zeros_like(log_ratio_current)
    recycled_ratio_used = jnp.zeros_like(log_ratio_current)
    use_recycling = _uses_recycling_archive(kernel_params)
    if use_recycling and archive_model_id is not None:
        recycling_ratio_estimator = str(
            kernel_params.get("tangent_recycling_ratio_estimator", "ratio_of_estimators")
        ).lower()
        if recycling_ratio_estimator not in {
            "ratio",
            "ratio_of_estimators",
            "direct",
            "direct_control_variate",
        }:
            raise ValueError(
                "tangent_recycling_ratio_estimator must be 'ratio_of_estimators', 'direct', or 'direct_control_variate'"
            )
        if archive_log_denominator is not None:
            recycled_log_ratio, recycled_ess = _recycled_model_log_ratio_from_cache(
                archive_model_id,
                archive_base_log_density_ratio,
                archive_log_weights,
                archive_mask,
                archive_log_denominator,
                gamma_prev,
                beta,
                model_ids,
                model_log_z,
                recycling_ratio_estimator,
            )
            if anchor_fraction_value == 0.0:
                recycled_anchor_log_ratio = jnp.zeros_like(recycled_log_ratio)
                recycled_anchor_ess = recycled_ess
            else:
                recycled_anchor_log_ratio, recycled_anchor_ess = _recycled_model_log_ratio_from_cache(
                    archive_model_id,
                    archive_base_log_density_ratio,
                    archive_log_weights,
                    archive_mask,
                    archive_log_denominator,
                    gamma_prev,
                    anchor_temperature,
                    model_ids,
                    model_log_z,
                    recycling_ratio_estimator,
                )
        else:
            recycled_log_ratio, recycled_ess = _recycled_model_log_ratio(
                archive_model_id,
                archive_base_log_density_ratio,
                archive_log_weights,
                archive_temperatures,
                archive_model_log_z,
                archive_mask,
                gamma_prev,
                beta,
                model_ids,
                model_log_z,
                recycling_ratio_estimator,
            )
            if anchor_fraction_value == 0.0:
                recycled_anchor_log_ratio = jnp.zeros_like(recycled_log_ratio)
                recycled_anchor_ess = recycled_ess
            else:
                recycled_anchor_log_ratio, recycled_anchor_ess = _recycled_model_log_ratio(
                    archive_model_id,
                    archive_base_log_density_ratio,
                    archive_log_weights,
                    archive_temperatures,
                    archive_model_log_z,
                    archive_mask,
                    gamma_prev,
                    anchor_temperature,
                    model_ids,
                    model_log_z,
                    recycling_ratio_estimator,
                )
        current_counts = model_counts(model_id, model_ids)
        min_current_count = int(kernel_params.get("tangent_recycling_min_current_count", 10))
        min_recycled_ess = float(kernel_params.get("tangent_recycling_min_recycled_ess", 2.0))
        recycling_policy = str(kernel_params.get("tangent_recycling_policy", "low_count")).lower()
        has_recycled_estimate = (
            jnp.isfinite(recycled_log_ratio)
            & jnp.isfinite(recycled_anchor_log_ratio)
            & (recycled_ess >= min_recycled_ess)
            & (recycled_anchor_ess >= min_recycled_ess)
        )
        if recycling_policy in {"all", "always"}:
            recycled_ratio_used = has_recycled_estimate.astype(bridged_increment.dtype)
        elif recycling_policy in {"missing", "absent"}:
            recycled_ratio_used = (has_recycled_estimate & ~jnp.isfinite(log_ratio_current)).astype(
                bridged_increment.dtype
            )
        else:
            recycled_ratio_used = (
                has_recycled_estimate & ((current_counts < min_current_count) | ~jnp.isfinite(log_ratio_current))
            ).astype(bridged_increment.dtype)
    log_ratio = jnp.where(recycled_ratio_used > 0.0, recycled_log_ratio, log_ratio_current)
    log_ratio_anchor = jnp.where(recycled_ratio_used > 0.0, recycled_anchor_log_ratio, log_ratio_anchor_current)
    log_ratio_anchor_to_beta = log_ratio - log_ratio_anchor
    anchor_interval = jnp.maximum(beta - anchor_temperature, jnp.asarray(1.0e-30, dtype=bridged_increment.dtype))
    evidence_slope = jnp.where(positive_delta, log_ratio_anchor_to_beta / anchor_interval, jnp.zeros_like(log_ratio))
    implied_final_log_evidence = model_log_z + log_ratio_anchor + (1.0 - anchor_temperature) * evidence_slope
    log_z_beta = model_log_z + jnp.where(positive_delta, log_ratio, 0.0)
    standard_log_weights = log_weights + bridged_increment
    standard_normalized_log_weights = standard_log_weights - logsumexp(standard_log_weights)
    has_current_model_evidence = jnp.isfinite(log_z_beta)
    implied_final_log_evidence = jnp.where(has_current_model_evidence, implied_final_log_evidence, -jnp.inf)
    estimated_correction = beta * implied_final_log_evidence - log_z_beta
    local_trust_weight = _correction_trust_weights(
        model_id,
        model_ids,
        n_particles,
        kernel_params,
        bridged_increment,
    )
    global_trust_weight = _global_correction_trust_weight(local_trust_weight, kernel_params)
    trust_weight = jnp.where(
        correction_trust_application == 1,
        jnp.ones_like(local_trust_weight) * global_trust_weight,
        local_trust_weight * global_trust_weight,
    )
    next_corrections, next_model_log_z = _next_corrections(
        method,
        model_log_z,
        log_ratio,
        gamma_prev,
        beta,
        corrections,
        missing_model_policy,
        trust_weight,
        untrusted_correction_policy,
        decay_power,
        correction_step_cap,
        correction_trust_application,
        estimated_correction,
    )
    standard_probs = model_probabilities(model_id, standard_normalized_log_weights, model_ids)
    has_previous_stability = gamma_prev > 0.0
    slope_stability_weight = _stability_weight(
        evidence_slope,
        previous_evidence_slope,
        float(kernel_params.get("correction_slope_stability_threshold", 0.0)),
        has_previous_stability,
    )
    ordering_stability_weight = _stability_weight(
        implied_final_log_evidence,
        previous_implied_final_log_evidence,
        float(kernel_params.get("correction_order_stability_threshold", 0.0)),
        has_previous_stability,
    )
    anchor_grid = kernel_params.get("correction_anchor_sensitivity_grid", (0.0, 0.25, 0.5, 0.75, 0.9))
    anchor_sensitivity, anchor_sensitivity_weight = _anchor_sensitivity_diagnostic(
        model_id,
        model_ids,
        bridged_increment,
        model_log_z,
        log_ratio,
        gamma_prev,
        beta,
        anchor_grid,
        float(kernel_params.get("correction_anchor_sensitivity_threshold", 0.0)),
        str(kernel_params.get("correction_anchor_sensitivity_mode", "smooth")).lower(),
        previous_anchor_sensitivity_weight,
        float(
            kernel_params.get(
                "correction_anchor_sensitivity_release_threshold",
                kernel_params.get("correction_anchor_sensitivity_threshold", 0.0),
            )
        ),
        float(kernel_params.get("correction_anchor_sensitivity_release_step", 1.0)),
    )
    stability_weight = jnp.minimum(
        jnp.minimum(slope_stability_weight, ordering_stability_weight), anchor_sensitivity_weight
    )
    next_corrections = stability_weight * next_corrections
    next_corrections = _clamp_centered_corrections(
        next_corrections,
        float(kernel_params.get("correction_max_centered_abs", 0.0)),
    )
    expected_counts_standard = n_particles * standard_probs
    pre_resample_counts = model_counts(model_id, model_ids)
    expected_counts_corrected, normalized_log_weights = _expected_counts_for_corrections(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        corrections,
        next_corrections,
        n_particles,
    )
    standard_entropy, corrected_entropy, entropy_drop, entropy_weight = _entropy_drop_weight(
        expected_counts_standard,
        expected_counts_corrected,
        n_particles,
        kernel_params,
        gamma_prev,
        beta,
    )
    fallback_corrections = _fallback_corrections(
        corrections,
        gamma_prev,
        beta,
        untrusted_correction_policy,
        decay_power,
    )
    next_corrections = entropy_weight * next_corrections + (1.0 - entropy_weight) * fallback_corrections
    expected_counts_corrected, normalized_log_weights = _expected_counts_for_corrections(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        corrections,
        next_corrections,
        n_particles,
    )
    hazard_weight = _expected_count_hazard_weight(
        pre_resample_counts,
        expected_counts_standard,
        expected_counts_corrected,
        kernel_params,
    )
    next_corrections = hazard_weight * next_corrections
    expected_counts_corrected, normalized_log_weights = _expected_counts_for_corrections(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        corrections,
        next_corrections,
        n_particles,
    )
    projection_release_fraction = jnp.asarray(0.0, dtype=llh.dtype)
    projection_update_fraction = jnp.asarray(1.0, dtype=llh.dtype)
    projection_ess_before = ess_from_log_weights(normalized_log_weights)
    projection_ess_after_release = projection_ess_before
    if target_ess is not None:
        (
            next_corrections,
            normalized_log_weights,
            log_norm,
            ess,
            expected_counts_corrected,
            projection_release_fraction,
            projection_update_fraction,
            projection_ess_before,
            projection_ess_after_release,
        ) = _project_correction_update_for_ess(
            model_id,
            model_ids,
            log_weights,
            bridged_increment,
            corrections,
            next_corrections,
            n_particles,
            target_ess,
            kernel_params,
            beta,
        )
        probs = expected_counts_corrected / float(n_particles)
    else:
        log_increment = (
            bridged_increment
            + _particle_corrections(model_id, model_ids, next_corrections)
            - _particle_corrections(model_id, model_ids, corrections)
        )
        updated_log_weights = log_weights + log_increment
        log_norm = logsumexp(updated_log_weights)
        normalized_log_weights = updated_log_weights - log_norm
        ess = ess_from_log_weights(normalized_log_weights)
        probs = model_probabilities(model_id, normalized_log_weights, model_ids)
        expected_counts_corrected = n_particles * probs
    remaining_increment = (1.0 - beta) * (llh + prior - initial)
    direct_final_log_evidence = log_z_beta + _estimate_model_weighted_log_ratio(
        model_id,
        remaining_increment,
        normalized_log_weights,
        model_ids,
    )
    direct_final_log_evidence = jnp.where(beta >= 1.0, log_z_beta, direct_final_log_evidence)
    direct_final_log_evidence = jnp.where(has_current_model_evidence, direct_final_log_evidence, -jnp.inf)
    return (
        next_corrections,
        next_model_log_z,
        normalized_log_weights,
        log_norm,
        ess,
        probs,
        conditional_ess_fraction,
        proxy_se,
        jackknife_se,
        trust_weight,
        evidence_slope,
        implied_final_log_evidence,
        anchor_temperature,
        anchor_sensitivity,
        anchor_sensitivity_weight,
        stability_weight,
        hazard_weight,
        standard_entropy,
        corrected_entropy,
        entropy_drop,
        entropy_weight,
        pre_resample_counts,
        expected_counts_standard,
        expected_counts_corrected,
        projection_release_fraction,
        projection_update_fraction,
        projection_ess_before,
        projection_ess_after_release,
        ess,
        direct_final_log_evidence,
        recycled_log_ratio,
        recycled_ess,
        recycled_ratio_used,
    )


def run_continuous_smc(
    key: jax.Array,
    temperatures: jnp.ndarray,
    n_particles: int,
    model_ids: jnp.ndarray,
    data,
    sample_prior_fn: Callable,
    log_likelihood_fn: Callable,
    log_prior_fn: Callable,
    mutation_kernel: MutationKernel,
    kernel_params: dict,
    n_mutations: int,
    method: int = 0,
    sample_initial_fn: Callable | None = None,
    log_initial_fn: Callable | None = None,
    final_mutations: int = 0,
) -> ContinuousSMCResult:
    """Run transdimensional SMC over a fixed temperature schedule.

    Parameters
    ----------
    key
        JAX random key controlling initialisation, resampling, and mutation.
    temperatures
        Strictly increasing one-dimensional schedule beginning at zero and
        ending at one.
    n_particles
        Number of particles in the shared transdimensional population.
    model_ids
        One-dimensional array of the discrete model identifiers, in the order
        used by all model-wise diagnostics and corrections.
    data
        Domain object forwarded unchanged to all density and kernel callbacks.
    sample_prior_fn
        Callback ``(key, n_particles, data) -> (model_id, theta)`` used when no
        separate initial sampler is supplied.
    log_likelihood_fn, log_prior_fn
        Vectorised callbacks returning one log density per particle.
    mutation_kernel
        Metropolis--Hastings mutation specification.  Its proposal must return
        padded parameter vectors with the same width as ``theta``.
    kernel_params
        Kernel and stabilisation options.  Tangent trust rules and OER are
        enabled through this mapping; unknown entries are ignored by the SMC
        driver and remain available to domain kernels.
    n_mutations
        Number of mutation sweeps after each intermediate reweighting step.
    method
        ``0`` for standard geometric SMC or ``1`` for tangent mass-stabilised
        SMC.
    sample_initial_fn, log_initial_fn
        Optional sampler and log density for an initial distribution different
        from the prior.  They must use the same callback conventions as the
        corresponding prior functions and must be supplied consistently.
    final_mutations
        Additional mutation sweeps at temperature one.  These alter the final
        particle approximation but not the accumulated evidence estimate.

    Returns
    -------
    ContinuousSMCResult
        Final particles together with evidence, model-probability, ESS,
        correction, recycling, and mutation diagnostics along the schedule.

    Raises
    ------
    ValueError
        If ``method`` is not one of the two supported algorithms or a named
        correction policy in ``kernel_params`` is invalid.

    Notes
    -----
    The function is JAX-oriented: density callbacks and mutation operations
    must be side-effect free and compatible with JAX transformations.  Model
    parameters are represented by fixed-width padded arrays.
    """

    temperatures = validate_temperature_schedule(temperatures)
    model_ids = validate_model_ids(model_ids)
    validate_run_counts(n_particles, n_mutations, final_mutations)
    if method not in {0, 1}:
        raise ValueError("method must be 0 (standard) or 1 (tangent)")

    key_init, key_scan = jax.random.split(key)
    if sample_initial_fn is None:
        sample_initial_fn = sample_prior_fn
    if log_initial_fn is None:
        log_initial_fn = log_prior_fn
    model_id, theta = sample_initial_fn(key_init, n_particles, data)
    validate_initial_population(model_id, theta, n_particles, model_ids)
    model_id = model_id.astype(model_ids.dtype)
    theta = theta.astype(jnp.float64)
    llh = log_likelihood_fn(model_id, theta, data).astype(jnp.float64)
    prior = log_prior_fn(model_id, theta, data).astype(jnp.float64)
    initial = log_initial_fn(model_id, theta, data).astype(jnp.float64)
    order = jnp.argsort(model_id)
    model_id = model_id[order]
    theta = theta[order]
    llh = llh[order]
    prior = prior[order]
    initial = initial[order]
    log_weights = jnp.full((n_particles,), -jnp.log(n_particles))
    corrections = jnp.zeros_like(model_ids, dtype=llh.dtype)
    model_log_z = jnp.zeros_like(model_ids, dtype=llh.dtype)
    key_kernel, key_scan = jax.random.split(key_scan)
    kernel_state = mutation_kernel.init_fn(key_kernel, model_ids, data, kernel_params)
    (
        missing_model_policy,
        untrusted_correction_policy,
        correction_trust_application,
        decay_power,
        correction_step_cap,
        resample_threshold_fraction,
    ) = _common_options(kernel_params)

    initial_ess = ess_from_log_weights(log_weights)
    initial_probs = model_probabilities(model_id, log_weights, model_ids)
    initial_counts = model_counts(model_id, model_ids)
    initial_conditional_ess = jnp.ones_like(model_ids, dtype=llh.dtype)
    initial_proxy_se = jnp.zeros_like(model_ids, dtype=llh.dtype)
    initial_jackknife_se = jnp.zeros_like(model_ids, dtype=llh.dtype)
    initial_trust_weight = jnp.ones_like(model_ids, dtype=llh.dtype)
    initial_accept = jnp.array(1.0)
    n_proposal_types = len(mutation_kernel.proposal_names)
    initial_proposal_accept = jnp.zeros((n_proposal_types,), dtype=llh.dtype)
    initial_proposal_attempt = jnp.zeros((n_proposal_types,), dtype=llh.dtype)
    initial_expected_counts = initial_counts.astype(llh.dtype)
    initial_evidence_slope = jnp.zeros_like(model_ids, dtype=llh.dtype)
    initial_implied_final_log_evidence = jnp.zeros_like(model_ids, dtype=llh.dtype)
    initial_anchor_sensitivity = jnp.asarray(0.0, dtype=llh.dtype)
    initial_anchor_sensitivity_weight = jnp.asarray(1.0, dtype=llh.dtype)
    initial_stability_weight = jnp.asarray(1.0, dtype=llh.dtype)
    initial_hazard_weight = jnp.asarray(1.0, dtype=llh.dtype)
    initial_entropy = _model_entropy_from_counts(initial_expected_counts, n_particles)
    initial_entropy_drop = jnp.asarray(0.0, dtype=llh.dtype)
    initial_entropy_weight = jnp.asarray(1.0, dtype=llh.dtype)
    initial_projection_release_fraction = jnp.asarray(0.0, dtype=llh.dtype)
    initial_projection_update_fraction = jnp.asarray(1.0, dtype=llh.dtype)
    initial_projection_ess = initial_ess
    recycling_enabled = _uses_recycling_archive(kernel_params)
    recycling_window = int(kernel_params.get("tangent_recycling_max_archive_components", 0))
    archive_base_length = temperatures.shape[0]
    archive_length = (
        min(archive_base_length, recycling_window)
        if recycling_enabled and recycling_window > 0
        else archive_base_length
    )
    if not recycling_enabled:
        archive_length = 1
    recycling_cache_enabled = (
        recycling_enabled
        and archive_length == archive_base_length
        and bool(kernel_params.get("tangent_recycling_cache", True))
    )
    archive_model_id = jnp.zeros((archive_length, n_particles), dtype=model_id.dtype).at[0, :].set(model_id)
    archive_base_log_density_ratio = (
        jnp.zeros((archive_length, n_particles), dtype=llh.dtype).at[0, :].set(llh + prior - initial)
    )
    archive_log_weights = jnp.zeros((archive_length, n_particles), dtype=llh.dtype).at[0, :].set(log_weights)
    archive_temperatures = jnp.zeros((archive_length,), dtype=llh.dtype).at[0].set(temperatures[0])
    archive_model_log_z = jnp.zeros((archive_length, model_ids.shape[0]), dtype=llh.dtype)
    archive_mask = jnp.zeros((archive_length,), dtype=bool).at[0].set(True)
    if recycling_cache_enabled:
        archive_log_denominator = _initial_recycling_log_denominator(
            archive_model_id,
            archive_base_log_density_ratio,
            archive_temperatures,
            archive_model_log_z,
            archive_mask,
            model_ids,
        )
    else:
        archive_log_denominator = jnp.zeros((model_ids.shape[0], 1, n_particles), dtype=llh.dtype)
    initial_direct_final_log_evidence = jnp.zeros_like(model_ids, dtype=llh.dtype)
    initial_recycled_log_ratio = jnp.full_like(model_ids, -jnp.inf, dtype=llh.dtype)
    initial_recycled_ess = jnp.zeros_like(model_ids, dtype=llh.dtype)
    initial_recycled_ratio_used = jnp.zeros_like(model_ids, dtype=llh.dtype)

    def step(carry, inputs):
        """Advance fixed-schedule SMC through one temperature interval."""
        (
            model_id,
            theta,
            llh,
            prior,
            initial,
            corrections,
            model_log_z,
            previous_evidence_slope,
            previous_implied_final_log_evidence,
            previous_anchor_sensitivity_weight,
            log_z,
            kernel_state,
            log_weights,
            archive_model_id,
            archive_base_log_density_ratio,
            archive_log_weights,
            archive_temperatures,
            archive_model_log_z,
            archive_mask,
            archive_log_denominator,
        ) = carry
        gamma_prev, beta, temperature_index, step_key = inputs
        (
            next_corrections,
            next_model_log_z,
            normalized_log_weights,
            log_norm,
            ess,
            probs,
            conditional_ess_fraction,
            proxy_se,
            jackknife_se,
            trust_weight,
            evidence_slope,
            implied_final_log_evidence,
            anchor_temperature,
            anchor_sensitivity,
            anchor_sensitivity_weight,
            stability_weight,
            hazard_weight,
            standard_entropy,
            corrected_entropy,
            entropy_drop,
            entropy_weight,
            pre_resample_counts,
            expected_counts_standard,
            expected_counts_corrected,
            projection_release_fraction,
            projection_update_fraction,
            projection_ess_before,
            projection_ess_after_release,
            projection_ess_after_projection,
            direct_final_log_evidence,
            recycled_log_ratio,
            recycled_ess,
            recycled_ratio_used,
        ) = _candidate_update(
            model_id,
            llh,
            prior,
            initial,
            log_weights,
            corrections,
            model_log_z,
            gamma_prev,
            beta,
            previous_evidence_slope,
            previous_implied_final_log_evidence,
            previous_anchor_sensitivity_weight,
            model_ids,
            n_particles,
            kernel_params,
            method,
            missing_model_policy,
            untrusted_correction_policy,
            correction_trust_application,
            decay_power,
            correction_step_cap,
            None,
            archive_model_id,
            archive_base_log_density_ratio,
            archive_log_weights,
            archive_temperatures,
            archive_model_log_z,
            archive_mask,
            archive_log_denominator if recycling_cache_enabled else None,
        )
        population, mutation_diagnostics = advance_particle_population(
            step_key,
            WeightedParticleState(model_id, theta, llh, prior, initial, normalized_log_weights),
            ess,
            beta,
            model_ids,
            next_corrections,
            data,
            log_likelihood_fn,
            log_prior_fn,
            log_initial_fn,
            mutation_kernel,
            kernel_state,
            kernel_params,
            n_mutations,
            resample_threshold_fraction * n_particles,
        )
        particle_state, kernel_state = population
        model_id = particle_state.model_id
        theta = particle_state.theta
        llh = particle_state.log_likelihood
        prior = particle_state.log_prior
        initial = particle_state.log_initial
        next_log_weights = particle_state.log_weights
        mean_accept, aggregate_proposal_accept, aggregate_proposal_attempt = mutation_diagnostics
        counts = model_counts(model_id, model_ids)
        if recycling_enabled:
            archive_slot = jnp.mod(temperature_index, archive_model_id.shape[0])
            next_archive_model_id = archive_model_id.at[archive_slot, :].set(model_id)
            next_archive_base_log_density_ratio = archive_base_log_density_ratio.at[archive_slot, :].set(
                llh + prior - initial
            )
            next_archive_log_weights = archive_log_weights.at[archive_slot, :].set(next_log_weights)
            next_archive_temperatures = archive_temperatures.at[archive_slot].set(beta)
            next_archive_model_log_z = archive_model_log_z.at[archive_slot, :].set(next_model_log_z)
            next_archive_mask = archive_mask.at[archive_slot].set(True)
            if recycling_cache_enabled:
                next_archive_log_denominator = _update_recycling_log_denominator(
                    next_archive_model_id,
                    next_archive_base_log_density_ratio,
                    next_archive_temperatures,
                    next_archive_model_log_z,
                    next_archive_mask,
                    archive_log_denominator,
                    archive_slot,
                    model_ids,
                )
            else:
                next_archive_log_denominator = archive_log_denominator
        else:
            next_archive_model_id = archive_model_id
            next_archive_base_log_density_ratio = archive_base_log_density_ratio
            next_archive_log_weights = archive_log_weights
            next_archive_temperatures = archive_temperatures
            next_archive_model_log_z = archive_model_log_z
            next_archive_mask = archive_mask
            next_archive_log_denominator = archive_log_denominator
        return (
            model_id,
            theta,
            llh,
            prior,
            initial,
            next_corrections,
            next_model_log_z,
            evidence_slope,
            implied_final_log_evidence,
            anchor_sensitivity_weight,
            log_z + log_norm,
            kernel_state,
            next_log_weights,
            next_archive_model_id,
            next_archive_base_log_density_ratio,
            next_archive_log_weights,
            next_archive_temperatures,
            next_archive_model_log_z,
            next_archive_mask,
            next_archive_log_denominator,
        ), (
            ess,
            probs,
            counts,
            conditional_ess_fraction,
            proxy_se,
            jackknife_se,
            trust_weight,
            mean_accept,
            aggregate_proposal_accept,
            aggregate_proposal_attempt,
            next_corrections,
            next_model_log_z,
            log_z + log_norm,
            evidence_slope,
            implied_final_log_evidence,
            anchor_temperature,
            anchor_sensitivity,
            anchor_sensitivity_weight,
            stability_weight,
            hazard_weight,
            standard_entropy,
            corrected_entropy,
            entropy_drop,
            entropy_weight,
            pre_resample_counts,
            expected_counts_standard,
            expected_counts_corrected,
            projection_release_fraction,
            projection_update_fraction,
            projection_ess_before,
            projection_ess_after_release,
            projection_ess_after_projection,
            direct_final_log_evidence,
            recycled_log_ratio,
            recycled_ess,
            recycled_ratio_used,
        )

    scan_keys = jax.random.split(key_scan, temperatures.shape[0] - 1)
    temperature_indices = jnp.arange(1, temperatures.shape[0])
    final, diag = jax.lax.scan(
        step,
        (
            model_id,
            theta,
            llh,
            prior,
            initial,
            corrections,
            model_log_z,
            initial_evidence_slope,
            initial_implied_final_log_evidence,
            initial_anchor_sensitivity_weight,
            jnp.asarray(0.0, dtype=llh.dtype),
            kernel_state,
            log_weights,
            archive_model_id,
            archive_base_log_density_ratio,
            archive_log_weights,
            archive_temperatures,
            archive_model_log_z,
            archive_mask,
            archive_log_denominator,
        ),
        (temperatures[:-1], temperatures[1:], temperature_indices, scan_keys),
    )
    (
        model_id,
        theta,
        llh,
        prior,
        initial,
        corrections,
        model_log_z,
        previous_evidence_slope,
        previous_implied_final_log_evidence,
        previous_anchor_sensitivity_weight,
        log_z,
        kernel_state,
        log_weights,
        archive_model_id,
        archive_base_log_density_ratio,
        archive_log_weights,
        archive_temperatures,
        archive_model_log_z,
        archive_mask,
        archive_log_denominator,
    ) = final
    terminal_result = _run_terminal_mutation_phases(
        jax.random.fold_in(key_scan, int(temperatures.shape[0])),
        model_id,
        theta,
        llh,
        prior,
        initial,
        log_weights,
        jnp.asarray(temperatures[-1], dtype=llh.dtype),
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
        int(final_mutations),
    )
    model_id, theta, llh, prior, initial, log_weights, endpoint_probs, endpoint_counts = terminal_result
    del corrections, model_log_z, previous_evidence_slope, previous_implied_final_log_evidence
    del previous_anchor_sensitivity_weight, kernel_state
    del archive_model_id, archive_base_log_density_ratio, archive_log_weights, archive_temperatures
    del archive_model_log_z, archive_mask
    del archive_log_denominator
    (
        ess_tail,
        probs_tail,
        counts_tail,
        conditional_ess_tail,
        proxy_se_tail,
        jackknife_se_tail,
        trust_weight_tail,
        accept_tail,
        proposal_accept_tail,
        proposal_attempt_tail,
        corr_tail,
        model_log_z_tail,
        log_z_path_tail,
        evidence_slope_tail,
        implied_final_log_evidence_tail,
        anchor_temperature_tail,
        anchor_sensitivity_tail,
        anchor_sensitivity_weight_tail,
        stability_weight_tail,
        hazard_weight_tail,
        standard_entropy_tail,
        corrected_entropy_tail,
        entropy_drop_tail,
        entropy_weight_tail,
        pre_resample_counts_tail,
        expected_counts_standard_tail,
        expected_counts_corrected_tail,
        projection_release_fraction_tail,
        projection_update_fraction_tail,
        projection_ess_before_tail,
        projection_ess_after_release_tail,
        projection_ess_after_projection_tail,
        direct_final_log_evidence_tail,
        recycled_log_ratio_tail,
        recycled_ess_tail,
        recycled_ratio_used_tail,
    ) = diag
    probs_tail = probs_tail.at[-1].set(endpoint_probs)
    counts_tail = counts_tail.at[-1].set(endpoint_counts)
    return ContinuousSMCResult.from_flat(
        model_id=model_id,
        theta=theta,
        log_likelihood=llh,
        log_prior=prior,
        log_initial=initial,
        log_z=log_z,
        log_z_path=jnp.concatenate([jnp.asarray([0.0], dtype=llh.dtype), log_z_path_tail]),
        ess=jnp.concatenate([initial_ess[None], ess_tail]),
        model_probs=jnp.concatenate([initial_probs[None, :], probs_tail]),
        model_counts=jnp.concatenate([initial_counts[None, :], counts_tail]),
        conditional_ess_fraction=jnp.concatenate([initial_conditional_ess[None, :], conditional_ess_tail]),
        log_increment_proxy_se=jnp.concatenate([initial_proxy_se[None, :], proxy_se_tail]),
        log_increment_jackknife_se=jnp.concatenate([initial_jackknife_se[None, :], jackknife_se_tail]),
        correction_trust_weight=jnp.concatenate([initial_trust_weight[None, :], trust_weight_tail]),
        accept_rate=jnp.concatenate([initial_accept[None], accept_tail]),
        proposal_accept_rate=jnp.concatenate([initial_proposal_accept[None, :], proposal_accept_tail]),
        proposal_attempt_rate=jnp.concatenate([initial_proposal_attempt[None, :], proposal_attempt_tail]),
        model_corrections=jnp.concatenate([jnp.zeros((1, model_ids.shape[0])), corr_tail]),
        model_log_evidence=jnp.concatenate([jnp.zeros((1, model_ids.shape[0])), model_log_z_tail]),
        model_log_evidence_slope=jnp.concatenate([jnp.zeros((1, model_ids.shape[0])), evidence_slope_tail]),
        model_implied_final_log_evidence=jnp.concatenate(
            [jnp.zeros((1, model_ids.shape[0])), implied_final_log_evidence_tail]
        ),
        correction_anchor_temperature=jnp.concatenate([jnp.asarray([0.0], dtype=llh.dtype), anchor_temperature_tail]),
        correction_anchor_sensitivity=jnp.concatenate([initial_anchor_sensitivity[None], anchor_sensitivity_tail]),
        correction_anchor_sensitivity_weight=jnp.concatenate(
            [initial_anchor_sensitivity_weight[None], anchor_sensitivity_weight_tail]
        ),
        correction_stability_weight=jnp.concatenate([initial_stability_weight[None], stability_weight_tail]),
        correction_expected_count_hazard_weight=jnp.concatenate([initial_hazard_weight[None], hazard_weight_tail]),
        model_entropy_standard=jnp.concatenate([initial_entropy[None], standard_entropy_tail]),
        model_entropy_corrected=jnp.concatenate([initial_entropy[None], corrected_entropy_tail]),
        correction_entropy_drop=jnp.concatenate([initial_entropy_drop[None], entropy_drop_tail]),
        correction_entropy_weight=jnp.concatenate([initial_entropy_weight[None], entropy_weight_tail]),
        pre_resample_model_counts=jnp.concatenate([initial_counts[None, :], pre_resample_counts_tail]),
        expected_model_counts_standard=jnp.concatenate(
            [initial_expected_counts[None, :], expected_counts_standard_tail]
        ),
        expected_model_counts_corrected=jnp.concatenate(
            [initial_expected_counts[None, :], expected_counts_corrected_tail]
        ),
        adaptive_correction_release_fraction=jnp.concatenate(
            [initial_projection_release_fraction[None], projection_release_fraction_tail]
        ),
        adaptive_correction_update_fraction=jnp.concatenate(
            [initial_projection_update_fraction[None], projection_update_fraction_tail]
        ),
        adaptive_correction_ess_before_projection=jnp.concatenate(
            [initial_projection_ess[None], projection_ess_before_tail]
        ),
        adaptive_correction_ess_after_release=jnp.concatenate(
            [initial_projection_ess[None], projection_ess_after_release_tail]
        ),
        adaptive_correction_ess_after_projection=jnp.concatenate(
            [initial_projection_ess[None], projection_ess_after_projection_tail]
        ),
        model_direct_final_log_evidence=jnp.concatenate(
            [initial_direct_final_log_evidence[None, :], direct_final_log_evidence_tail]
        ),
        model_recycled_log_ratio=jnp.concatenate([initial_recycled_log_ratio[None, :], recycled_log_ratio_tail]),
        model_recycled_ess=jnp.concatenate([initial_recycled_ess[None, :], recycled_ess_tail]),
        model_recycled_ratio_used=jnp.concatenate([initial_recycled_ratio_used[None, :], recycled_ratio_used_tail]),
    )


def run_adaptive_continuous_smc(*args: Any, **kwargs: Any) -> Never:
    """Reject adaptive temperature selection before drawing any particles."""
    message = ("Adaptive-temperature SMC is deprecated; do not use it. "
               "It does not support online evidence recycling. Supply a FixedSchedule instead.")
    warnings.warn(message, FutureWarning, stacklevel=2)
    raise NotImplementedError(message)
