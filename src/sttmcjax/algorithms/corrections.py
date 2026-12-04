"""Tangent correction construction, trust policies, and safeguards."""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from sttmcjax.algorithms.evidence import (
    _estimate_model_log_ratio,
    _model_conditional_ess_fraction,
    _model_conditional_ess_total_fraction,
    _model_log_increment_jackknife_se,
    _model_log_increment_proxy_se,
)
from sttmcjax.diagnostics import ess_from_log_weights, model_counts, model_probabilities


def _missing_model_policy_id(policy: str | int) -> int:
    """Translate a missing-model policy name to the integer code used inside JAX control flow."""
    if isinstance(policy, int):
        return policy
    policies = {"discard_missing": 0, "carry_forward": 1}
    try:
        return policies[policy]
    except KeyError as exc:
        raise ValueError("missing_model_policy must be 'discard_missing' or 'carry_forward'") from exc


def _untrusted_correction_policy_id(policy: str | int) -> int:
    """Translate an untrusted-correction policy name to its JAX control-flow code."""
    if isinstance(policy, int):
        return policy
    policies = {
        "carry_forward": 0,
        "schedule_decay": 1,
        "zero_correction": 2,
    }
    try:
        return policies[policy]
    except KeyError as exc:
        raise ValueError(
            "untrusted_correction_policy must be 'carry_forward', 'schedule_decay', or 'zero_correction'"
        ) from exc


def _correction_trust_application_id(policy: str | int) -> int:
    """Translate a correction-trust application policy to its JAX control-flow code."""
    if isinstance(policy, int):
        return policy
    policies = {
        "evidence_and_correction": 0,
        "destructive_evidence": 0,
        "correction_only_global": 1,
        "non_destructive": 1,
    }
    try:
        return policies[policy]
    except KeyError as exc:
        raise ValueError(
            "correction_trust_application must be 'evidence_and_correction' or 'correction_only_global'"
        ) from exc


def _next_corrections(
    method,
    model_log_z,
    log_z_ratio,
    gamma_prev,
    gamma_new,
    current_corrections=None,
    missing_model_policy: int = 0,
    trust_weight=None,
    untrusted_correction_policy: int = 0,
    decay_power: float = 1.0,
    correction_step_cap: float = 0.0,
    correction_trust_application: int = 0,
    estimated_correction=None,
):
    """Update model evidence estimates and tangent corrections across one temperature interval."""
    if current_corrections is None:
        current_corrections = jnp.zeros_like(model_log_z)
    if trust_weight is None:
        trust_weight = jnp.ones_like(model_log_z)
    trust_weight = jnp.clip(trust_weight, 0.0, 1.0)
    delta = gamma_new - gamma_prev
    positive_delta = delta > 0.0
    safe_delta = jnp.where(positive_delta, delta, 1.0)
    observed = jnp.isfinite(log_z_ratio) & jnp.isfinite(model_log_z)
    active_weight = jnp.where(observed, trust_weight, 0.0)
    safe_log_z_ratio = jnp.where(observed, log_z_ratio, 0.0)
    log_z_new = model_log_z + jnp.where(positive_delta, safe_log_z_ratio, 0.0)
    blended_log_z_new = model_log_z + jnp.where(positive_delta, active_weight * safe_log_z_ratio, 0.0)
    slope_to_one = safe_log_z_ratio * (1.0 - gamma_prev) / safe_delta
    if estimated_correction is None:
        estimated_correction = -(log_z_new - gamma_new * (model_log_z + slope_to_one))
    estimated_correction = jnp.where(jnp.isfinite(estimated_correction), estimated_correction, 0.0)
    remaining_prev = jnp.maximum(1.0 - gamma_prev, 0.0)
    remaining_new = jnp.maximum(1.0 - gamma_new, 0.0)
    base_decay_scale = jnp.where(remaining_prev > 0.0, remaining_new / remaining_prev, 0.0)
    decay_scale = base_decay_scale ** jnp.asarray(decay_power)
    decayed_correction = current_corrections * decay_scale
    carried_correction = jnp.where(gamma_new >= 1.0, jnp.zeros_like(current_corrections), current_corrections)
    zero_correction = jnp.zeros_like(current_corrections)
    fallback_correction = jnp.where(
        untrusted_correction_policy == 1,
        decayed_correction,
        jnp.where(untrusted_correction_policy == 2, zero_correction, carried_correction),
    )
    blended_correction = active_weight * estimated_correction + (1.0 - active_weight) * fallback_correction
    extinct = (missing_model_policy == 0) & (active_weight <= 0.0)
    evidence_correction = jnp.where(extinct, -jnp.inf, blended_correction)
    evidence_correction = jnp.where(positive_delta, evidence_correction, carried_correction)
    if correction_step_cap > 0.0:
        capped_correction = current_corrections + jnp.clip(
            evidence_correction - current_corrections,
            -correction_step_cap,
            correction_step_cap,
        )
        finite_update = jnp.isfinite(evidence_correction) & jnp.isfinite(current_corrections)
        evidence_correction = jnp.where(finite_update, capped_correction, evidence_correction)
    evidence_correction_method = method == 1
    corrections = jnp.where(evidence_correction_method, evidence_correction, jnp.zeros_like(evidence_correction))
    trusted_log_z_new = jnp.where(correction_trust_application == 1, log_z_new, blended_log_z_new)
    next_evidence = jnp.where(extinct, -jnp.inf, trusted_log_z_new)
    standard_diagnostic_evidence = jnp.where(extinct, -jnp.inf, log_z_new)
    next_log_z = jnp.where(
        evidence_correction_method, next_evidence, jnp.where(method == 0, standard_diagnostic_evidence, model_log_z)
    )
    return corrections, next_log_z


def _correction_trust_weights(model_id, model_ids, n_particles: int, kernel_params: dict, increment_values=None):
    """Combine configured model-wise diagnostics into tangent-correction trust weights."""
    threshold_type = str(kernel_params.get("correction_trust_threshold_type", "none")).lower()
    if "min_model_particle_fraction_for_correction" in kernel_params:
        threshold_type = "particle_fraction"
    elif "min_model_count_for_correction" in kernel_params:
        threshold_type = "particle_count"
    if "correction_trust_mode" in kernel_params:
        threshold_type = str(kernel_params["correction_trust_mode"]).lower()

    counts = model_counts(model_id, model_ids)
    trust_dtype = jnp.result_type(increment_values) if increment_values is not None else jnp.float64
    if threshold_type in {"none", "off"}:
        weights = jnp.ones_like(counts, dtype=trust_dtype)
        weights = _apply_conditional_ess_trust(weights, model_id, model_ids, kernel_params, increment_values)
        return _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params, increment_values)
    if threshold_type in {"particle_count", "hard_particle_count"}:
        threshold = jnp.asarray(kernel_params.get("min_model_count_for_correction", 1), dtype=counts.dtype)
        weights = (counts >= threshold).astype(trust_dtype)
        weights = _apply_conditional_ess_trust(weights, model_id, model_ids, kernel_params, increment_values)
        return _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params, increment_values)
    if threshold_type in {"particle_fraction", "hard_particle_fraction"}:
        fraction = float(kernel_params.get("min_model_particle_fraction_for_correction", 0.0))
        threshold = jnp.ceil(fraction * n_particles).astype(counts.dtype)
        weights = (counts >= jnp.maximum(threshold, jnp.asarray(1, dtype=counts.dtype))).astype(trust_dtype)
        weights = _apply_conditional_ess_trust(weights, model_id, model_ids, kernel_params, increment_values)
        return _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params, increment_values)
    if threshold_type == "graded_particle_fraction":
        lower = float(kernel_params.get("correction_trust_lower_fraction", 0.0))
        upper = float(kernel_params.get("correction_trust_upper_fraction", 0.0))
        fractions = counts.astype(trust_dtype) / float(n_particles)
        if upper <= lower:
            weights = jnp.where(fractions >= upper, 1.0, 0.0)
        else:
            weights = jnp.clip((fractions - lower) / (upper - lower), 0.0, 1.0)
        weights = _apply_conditional_ess_trust(weights, model_id, model_ids, kernel_params, increment_values)
        return _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params, increment_values)
    if threshold_type in {"conditional_ess_total_fraction", "total_conditional_ess_fraction", "overall_cess_fraction"}:
        if increment_values is None:
            weights = jnp.zeros_like(counts, dtype=trust_dtype)
            return _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params, increment_values)
        uniform_fraction = 1.0 / float(model_ids.shape[0])
        lower = float(kernel_params.get("correction_trust_lower_fraction", 0.25 * uniform_fraction))
        upper = float(kernel_params.get("correction_trust_upper_fraction", 0.75 * uniform_fraction))
        fractions = _model_conditional_ess_total_fraction(model_id, increment_values, model_ids, n_particles)
        if upper <= lower:
            weights = jnp.where(fractions >= upper, 1.0, 0.0)
        else:
            weights = jnp.clip((fractions - lower) / (upper - lower), 0.0, 1.0)
        return _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params, increment_values)
    raise ValueError(
        "correction_trust_threshold_type must be 'none', 'particle_count', "
        "'particle_fraction', 'graded_particle_fraction', or "
        "'conditional_ess_total_fraction'"
    )


def _apply_conditional_ess_trust(weights, model_id, model_ids, kernel_params: dict, increment_values=None):
    """Downweight corrections for models whose conditional ESS falls below configured thresholds."""
    if not bool(kernel_params.get("conditional_ess_trust", False)):
        return weights
    if increment_values is None:
        return weights
    lower = float(kernel_params.get("conditional_ess_trust_lower_fraction", 0.5))
    upper = float(kernel_params.get("conditional_ess_trust_upper_fraction", 0.9))
    ess_fraction = _model_conditional_ess_fraction(model_id, increment_values, model_ids)
    if upper <= lower:
        ess_weight = jnp.where(ess_fraction >= upper, 1.0, 0.0)
    else:
        ess_weight = jnp.clip((ess_fraction - lower) / (upper - lower), 0.0, 1.0)
    return weights * ess_weight


def _apply_log_increment_se_trust(weights, se, kernel_params: dict, prefix: str):
    """Downweight corrections when log-increment uncertainty exceeds configured thresholds."""
    lower = float(kernel_params.get(f"{prefix}_lower", 0.05))
    upper = float(kernel_params.get(f"{prefix}_upper", 0.25))
    if upper <= lower:
        se_weight = jnp.where(se <= lower, 1.0, 0.0)
    else:
        se_weight = jnp.clip((upper - se) / (upper - lower), 0.0, 1.0)
    return weights * se_weight


def _apply_evidence_se_trust(weights, model_id, model_ids, kernel_params: dict, increment_values=None):
    """Apply the configured evidence-standard-error trust rule model by model."""
    mode = str(kernel_params.get("evidence_se_trust", "off")).lower()
    if mode in {"false", "none", "off", "0"} or increment_values is None:
        return weights
    if mode in {"proxy", "delta", "delta_method"}:
        se = _model_log_increment_proxy_se(model_id, increment_values, model_ids)
        return _apply_log_increment_se_trust(weights, se, kernel_params, "evidence_se_trust")
    if mode in {"jackknife", "loo"}:
        se = _model_log_increment_jackknife_se(model_id, increment_values, model_ids)
        return _apply_log_increment_se_trust(weights, se, kernel_params, "evidence_se_trust")
    raise ValueError("evidence_se_trust must be 'off', 'proxy', or 'jackknife'")


def _global_correction_trust_weight(local_trust_weight, kernel_params: dict):
    """Reduce model-wise trust weights to the configured global correction multiplier."""
    mode = str(kernel_params.get("global_correction_damping", "off")).lower()
    if mode in {"false", "none", "off", "0"}:
        return jnp.asarray(1.0, dtype=local_trust_weight.dtype)
    if mode in {"true", "min", "1"}:
        return jnp.min(local_trust_weight)
    if mode == "mean":
        return jnp.mean(local_trust_weight)
    raise ValueError("global_correction_damping must be 'off', 'min', or 'mean'")


def _particle_corrections(model_id, model_ids, corrections):
    """Map model-wise correction values onto particles by model identifier."""
    return jnp.sum(jnp.where(model_ids[None, :] == model_id[:, None], corrections[None, :], 0.0), axis=1)


def _finite_center(values):
    """Centre finite entries around their finite mean while replacing non-finite entries by zero."""
    finite = jnp.isfinite(values)
    safe = jnp.where(finite, values, 0.0)
    count = jnp.maximum(jnp.sum(finite), 1)
    mean = jnp.sum(safe) / count
    return jnp.where(finite, values - mean, 0.0), mean


def _stability_weight(current, previous, threshold: float, has_previous):
    """Convert the change in successive corrections into a bounded stability weight."""
    if threshold <= 0.0:
        return jnp.asarray(1.0, dtype=current.dtype)
    current_centered, _ = _finite_center(current)
    previous_centered, _ = _finite_center(previous)
    max_change = jnp.max(jnp.abs(current_centered - previous_centered))
    raw = jnp.asarray(threshold, dtype=current.dtype) / jnp.maximum(max_change, 1.0e-30)
    return jnp.where(has_previous, jnp.clip(raw, 0.0, 1.0), jnp.asarray(1.0, dtype=current.dtype))


def _anchor_sensitivity_diagnostic(
    model_id,
    model_ids,
    bridged_increment,
    model_log_z,
    log_ratio,
    gamma_prev,
    beta,
    anchor_grid,
    threshold: float,
    mode: str = "smooth",
    previous_weight=None,
    release_threshold: float | None = None,
    release_step: float = 1.0,
):
    """Measure projected-final-evidence sensitivity to the correction anchor."""

    threshold = float(threshold)
    if threshold <= 0.0:
        return jnp.asarray(0.0, dtype=bridged_increment.dtype), jnp.asarray(1.0, dtype=bridged_increment.dtype)
    if previous_weight is None:
        previous_weight = jnp.asarray(1.0, dtype=bridged_increment.dtype)
    release_threshold = threshold if release_threshold is None else float(release_threshold)
    delta = beta - gamma_prev
    positive_delta = delta > 0.0
    grid = jnp.clip(jnp.asarray(anchor_grid, dtype=bridged_increment.dtype), 0.0, 0.999999)
    anchor_temperatures = gamma_prev + grid * delta
    anchor_increments = grid[:, None] * bridged_increment[None, :]
    log_ratio_anchor = jax.vmap(lambda values: _estimate_model_log_ratio(model_id, values, model_ids))(
        anchor_increments
    )
    interval = jnp.maximum(beta - anchor_temperatures, jnp.asarray(1.0e-30, dtype=bridged_increment.dtype))
    slopes = (log_ratio[None, :] - log_ratio_anchor) / interval[:, None]
    projected = model_log_z[None, :] + log_ratio_anchor + (1.0 - anchor_temperatures[:, None]) * slopes
    centered = jax.vmap(lambda row: _finite_center(row)[0])(projected)
    base = centered[0]
    sensitivity = jnp.max(jnp.abs(centered - base[None, :]))
    if mode == "hard":
        weight = jnp.where(
            sensitivity <= jnp.asarray(threshold, dtype=bridged_increment.dtype),
            jnp.asarray(1.0, dtype=bridged_increment.dtype),
            jnp.asarray(0.0, dtype=bridged_increment.dtype),
        )
    elif mode in {"hysteresis", "hysteresis_decay"}:
        was_off = previous_weight <= 0.0
        turn_off = sensitivity > jnp.asarray(threshold, dtype=bridged_increment.dtype)
        release = sensitivity <= jnp.asarray(release_threshold, dtype=bridged_increment.dtype)
        desired = jnp.where(
            was_off, release.astype(bridged_increment.dtype), (~turn_off).astype(bridged_increment.dtype)
        )
        if mode == "hysteresis_decay":
            step = jnp.asarray(jnp.clip(release_step, 0.0, 1.0), dtype=bridged_increment.dtype)
            released = jnp.minimum(previous_weight + step, jnp.asarray(1.0, dtype=bridged_increment.dtype))
            weight = jnp.where(desired > 0.0, released, jnp.asarray(0.0, dtype=bridged_increment.dtype))
        else:
            weight = desired
    else:
        raw_weight = jnp.asarray(threshold, dtype=bridged_increment.dtype) / jnp.maximum(sensitivity, 1.0e-30)
        weight = jnp.clip(raw_weight, 0.0, 1.0)
    weight = jnp.where(positive_delta, weight, jnp.asarray(1.0, dtype=bridged_increment.dtype))
    return sensitivity, weight


def _clamp_centered_corrections(corrections, max_abs: float):
    """Centre finite model corrections and optionally clamp their absolute magnitude."""
    if max_abs <= 0.0:
        return corrections
    centered, mean = _finite_center(corrections)
    clipped = jnp.clip(centered, -max_abs, max_abs)
    return jnp.where(jnp.isfinite(corrections), mean + clipped, corrections)


def _expected_counts_for_corrections(
    model_id,
    model_ids,
    log_weights,
    bridged_increment,
    previous_corrections,
    next_corrections,
    n_particles: int,
):
    """Compute expected post-reweighting model counts for a candidate correction vector."""
    correction_increment = _particle_corrections(model_id, model_ids, next_corrections) - _particle_corrections(
        model_id, model_ids, previous_corrections
    )
    candidate_log_weights = log_weights + bridged_increment + correction_increment
    normalized = candidate_log_weights - logsumexp(candidate_log_weights)
    probs = model_probabilities(model_id, normalized, model_ids)
    return n_particles * probs, normalized


def _candidate_weights_for_corrections(
    model_id,
    model_ids,
    log_weights,
    bridged_increment,
    previous_corrections,
    next_corrections,
):
    """Compute normalised particle log weights under candidate model corrections."""
    correction_increment = _particle_corrections(model_id, model_ids, next_corrections) - _particle_corrections(
        model_id, model_ids, previous_corrections
    )
    candidate_log_weights = log_weights + bridged_increment + correction_increment
    log_norm = logsumexp(candidate_log_weights)
    normalized = candidate_log_weights - log_norm
    return normalized, log_norm, ess_from_log_weights(normalized)


def _safe_correction_line_search(
    model_id,
    model_ids,
    log_weights,
    bridged_increment,
    previous_corrections,
    start_corrections,
    target_corrections,
    target_ess: float,
    max_fraction: float,
    search_steps: int,
):
    """Backtrack between two correction vectors until the configured ESS constraint is met."""
    max_fraction = float(max(0.0, min(1.0, max_fraction)))
    search_steps = int(max(search_steps, 0))
    start_normalized, _, start_ess = _candidate_weights_for_corrections(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        start_corrections,
    )
    if max_fraction <= 0.0 or float(start_ess) < float(target_ess):
        return 0.0, start_corrections, start_ess

    def evaluate(fraction):
        """Evaluate ESS and normalised weights at one correction interpolation fraction."""
        corrections = start_corrections + jnp.asarray(fraction, dtype=start_corrections.dtype) * (
            target_corrections - start_corrections
        )
        _, _, ess = _candidate_weights_for_corrections(
            model_id,
            model_ids,
            log_weights,
            bridged_increment,
            previous_corrections,
            corrections,
        )
        return corrections, ess

    full_corrections, full_ess = evaluate(max_fraction)
    if float(full_ess) >= float(target_ess):
        return max_fraction, full_corrections, full_ess

    safe_fraction = 0.0
    safe_corrections = start_corrections
    safe_ess = start_ess
    unsafe_fraction = max_fraction
    probe_fraction = 0.5 * max_fraction
    while probe_fraction > 1.0e-12:
        probe_corrections, probe_ess = evaluate(probe_fraction)
        if float(probe_ess) >= float(target_ess):
            safe_fraction = probe_fraction
            safe_corrections = probe_corrections
            safe_ess = probe_ess
            unsafe_fraction = min(max_fraction, 2.0 * probe_fraction)
            break
        unsafe_fraction = probe_fraction
        probe_fraction *= 0.5

    if safe_fraction <= 0.0:
        return 0.0, start_corrections, start_ess

    for _ in range(search_steps):
        mid_fraction = 0.5 * (safe_fraction + unsafe_fraction)
        mid_corrections, mid_ess = evaluate(mid_fraction)
        if float(mid_ess) >= float(target_ess):
            safe_fraction = mid_fraction
            safe_corrections = mid_corrections
            safe_ess = mid_ess
        else:
            unsafe_fraction = mid_fraction
    return safe_fraction, safe_corrections, safe_ess


def _project_correction_update_for_ess(
    model_id,
    model_ids,
    log_weights,
    bridged_increment,
    previous_corrections,
    raw_corrections,
    n_particles: int,
    target_ess: float,
    kernel_params: dict,
    beta,
):
    """Project a raw correction update onto release and ESS constraints."""
    raw_normalized, raw_log_norm, raw_ess = _candidate_weights_for_corrections(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        raw_corrections,
    )
    if not bool(kernel_params.get("adaptive_correction_projection", False)):
        probs = model_probabilities(model_id, raw_normalized, model_ids)
        return raw_corrections, raw_normalized, raw_log_norm, raw_ess, n_particles * probs, 0.0, 1.0, raw_ess, raw_ess

    terminal_tol = float(kernel_params.get("adaptive_correction_projection_terminal_tol", 1.0e-12))
    if float(beta) >= 1.0 - terminal_tol:
        probs = model_probabilities(model_id, raw_normalized, model_ids)
        return raw_corrections, raw_normalized, raw_log_norm, raw_ess, n_particles * probs, 0.0, 1.0, raw_ess, raw_ess

    release_max = float(kernel_params.get("adaptive_correction_release_max", 1.0))
    search_steps = int(kernel_params.get("adaptive_correction_projection_steps", 24))
    release_target = (1.0 - jnp.asarray(release_max, dtype=previous_corrections.dtype)) * previous_corrections
    release_fraction, released_corrections, release_ess = _safe_correction_line_search(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        previous_corrections,
        release_target,
        target_ess,
        1.0,
        search_steps,
    )
    update_fraction, projected_corrections, projected_ess = _safe_correction_line_search(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        released_corrections,
        raw_corrections,
        target_ess,
        1.0,
        search_steps,
    )
    normalized, log_norm, ess = _candidate_weights_for_corrections(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        projected_corrections,
    )
    probs = model_probabilities(model_id, normalized, model_ids)
    return (
        projected_corrections,
        normalized,
        log_norm,
        ess,
        n_particles * probs,
        release_fraction * release_max,
        update_fraction,
        raw_ess,
        release_ess,
    )


def _expected_count_hazard_weight(
    pre_counts,
    expected_counts_standard,
    expected_counts_corrected,
    kernel_params: dict,
):
    """Downweight corrections that would drive represented models below count safeguards."""
    floor = float(kernel_params.get("correction_expected_count_floor", 0.0))
    if floor <= 0.0:
        return jnp.asarray(1.0, dtype=expected_counts_corrected.dtype)
    min_ratio = float(kernel_params.get("correction_expected_count_min_ratio", 1.0))
    selected = (pre_counts > 0) & (
        (pre_counts.astype(expected_counts_corrected.dtype) <= floor) | (expected_counts_standard <= floor)
    )
    denominator = jnp.maximum(min_ratio * expected_counts_standard, 1.0e-30)
    ratios = jnp.where(
        selected & (expected_counts_corrected < denominator), expected_counts_corrected / denominator, 1.0
    )
    return jnp.clip(jnp.min(ratios), 0.0, 1.0)


def _model_entropy_from_counts(expected_counts, n_particles: int):
    """Compute entropy of model probabilities represented by expected particle counts."""
    probs = expected_counts / float(n_particles)
    return -jnp.sum(jnp.where(probs > 0.0, probs * jnp.log(jnp.maximum(probs, 1.0e-30)), 0.0))


def _fallback_corrections(
    current_corrections, gamma_prev, gamma_new, untrusted_correction_policy: int, decay_power: float
):
    """Construct correction values used when a new model-wise estimate is not trusted."""
    remaining_prev = jnp.maximum(1.0 - gamma_prev, 0.0)
    remaining_new = jnp.maximum(1.0 - gamma_new, 0.0)
    base_decay_scale = jnp.where(remaining_prev > 0.0, remaining_new / remaining_prev, 0.0)
    decayed = current_corrections * (base_decay_scale ** jnp.asarray(decay_power))
    carried = jnp.where(gamma_new >= 1.0, jnp.zeros_like(current_corrections), current_corrections)
    zeroed = jnp.zeros_like(current_corrections)
    return jnp.where(
        untrusted_correction_policy == 1, decayed, jnp.where(untrusted_correction_policy == 2, zeroed, carried)
    )


def _entropy_drop_weight(
    expected_counts_standard,
    expected_counts_corrected,
    n_particles: int,
    kernel_params: dict,
    gamma_prev=None,
    beta=None,
):
    """Convert a correction-induced model-entropy loss into a bounded trust weight."""
    upper_value = float(
        kernel_params.get(
            "correction_information_gain_upper",
            kernel_params.get("correction_entropy_drop_upper", 0.0),
        )
    )
    standard_entropy = _model_entropy_from_counts(expected_counts_standard, n_particles)
    corrected_entropy = _model_entropy_from_counts(expected_counts_corrected, n_particles)
    drop = jnp.maximum(standard_entropy - corrected_entropy, 0.0)
    if upper_value <= 0.0:
        return standard_entropy, corrected_entropy, drop, jnp.asarray(1.0, dtype=drop.dtype)
    lower_value = float(
        kernel_params.get(
            "correction_information_gain_lower",
            kernel_params.get("correction_entropy_drop_lower", 0.0),
        )
    )
    threshold_mode = str(kernel_params.get("correction_information_gain_threshold_mode", "per_step")).lower()
    upper = jnp.asarray(upper_value, dtype=drop.dtype)
    lower = jnp.asarray(lower_value, dtype=drop.dtype)
    if threshold_mode in {"per_temperature", "per_unit_temperature", "rate"}:
        if gamma_prev is None or beta is None:
            raise ValueError("per-temperature information-gain thresholds require gamma_prev and beta")
        delta = jnp.maximum(jnp.asarray(beta - gamma_prev, dtype=drop.dtype), jnp.asarray(0.0, dtype=drop.dtype))
        upper = upper * delta
        lower = lower * delta
    elif threshold_mode not in {"per_step", "step"}:
        raise ValueError("correction_information_gain_threshold_mode must be 'per_step' or 'per_temperature'")
    if upper_value <= lower_value:
        weight = jnp.where(drop <= upper, 1.0, 0.0)
    else:
        denominator = jnp.maximum(upper - lower, jnp.asarray(1.0e-30, dtype=drop.dtype))
        weight = jnp.clip((upper - drop) / denominator, 0.0, 1.0)
        weight = jnp.where(upper <= lower, jnp.where(drop <= upper, 1.0, 0.0), weight)
    return standard_entropy, corrected_entropy, drop, weight






def _resample_threshold_fraction(kernel_params: dict) -> float:
    """Resolve the fixed-schedule ESS resampling threshold fraction.

    ``resample_threshold_fraction`` is the public configuration key. The
    ``fixed_schedule_resample_ess_fraction`` alias is accepted for fixed-schedule
    experiments where the intent is to resample only when ESS falls below
    ``alpha * N``.
    """

    value = kernel_params.get(
        "fixed_schedule_resample_ess_fraction",
        kernel_params.get("resample_threshold_fraction", 1.0),
    )
    return float(value)


def _common_options(kernel_params: dict):
    """Validate and collect correction policies for the particle update."""
    return (
        _missing_model_policy_id(kernel_params.get("missing_model_policy", "discard_missing")),
        _untrusted_correction_policy_id(kernel_params.get("untrusted_correction_policy", "carry_forward")),
        _correction_trust_application_id(kernel_params.get("correction_trust_application", "evidence_and_correction")),
        float(kernel_params.get("correction_decay_power", 1.0)),
        float(kernel_params.get("max_correction_step", 0.0)),
        _resample_threshold_fraction(kernel_params),
    )


def _uses_recycling_archive(kernel_params: dict) -> bool:
    """Return whether the configured tangent estimator requires an OER particle archive."""
    tangent_ratio_estimator = str(kernel_params.get("tangent_ratio_estimator", "current")).lower()
    return bool(kernel_params.get("tangent_recycling", kernel_params.get("oer_tangent_recycling", False))) or (
        tangent_ratio_estimator in {"oer", "recycling", "evidence_recycling", "online_evidence_recycling"}
    )
