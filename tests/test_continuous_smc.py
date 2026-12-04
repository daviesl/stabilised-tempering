import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from sttmcjax.algorithms.continuous_smc import (
    run_adaptive_continuous_smc,
    run_continuous_smc,
)
from sttmcjax.algorithms.corrections import (
    _anchor_sensitivity_diagnostic,
    _correction_trust_weights,
    _entropy_drop_weight,
    _global_correction_trust_weight,
    _next_corrections,
    _project_correction_update_for_ess,
    _resample_threshold_fraction,
    _uses_recycling_archive,
)
from sttmcjax.algorithms.evidence import (
    _estimate_model_log_ratio,
    _model_conditional_ess_fraction,
    _model_conditional_ess_total_fraction,
    _model_log_increment_jackknife_se,
    _model_log_increment_proxy_se,
)
from sttmcjax.algorithms.recycling import (
    _initial_recycling_log_denominator,
    _recycled_model_log_ratio,
    _recycled_model_log_ratio_from_cache,
    _update_recycling_log_denominator,
)
from sttmcjax.algorithms.flows import identity_affine_flow_state
from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.examples.gmm.kernels import (
    _gmm_birth,
    _gmm_death,
    gmm_componentwise_birth_death_kernel,
    gmm_componentwise_birth_death_propose,
)
from sttmcjax.examples.popgen.kernels import (
    popgen_latent_jasra_move_a_kernel,
    popgen_latent_transport_kernel,
)
from sttmcjax.algorithms.mutation import affine_rj_propose_to_model, normal_logpdf
from sttmcjax.examples.robust_vs.kernels import (
    robust_vs_adaptive_transport_kernel,
    robust_vs_adaptive_transport_propose,
    robust_vs_propose,
    robust_vs_random_walk_kernel,
)
from sttmcjax.examples.gmm.domain import GMMData, gmm_log_likelihood, gmm_log_prior, gmm_sample_prior
from sttmcjax.examples.popgen.domain import PopgenData
from sttmcjax.examples.popgen.latent import (
    popgen_latent_log_likelihood,
    popgen_latent_log_prior,
    popgen_latent_log_uniform_model_initial,
    popgen_latent_param_dim,
    popgen_latent_sample_prior,
    popgen_latent_sample_prior_for_model_ids,
)
from sttmcjax.examples.robust_vs.domain import (
    make_robust_vs_data,
    robust_vs_active_masks,
    robust_vs_log_likelihood,
    robust_vs_log_prior,
    robust_vs_sample_prior,
)
from sttmcjax.experiments.popgen_latent_gold import posterior_probs_from_conditional_log_evidence


def _fixed_sample_initial(key, n_particles, data):
    del key, data
    model_id = jnp.arange(n_particles, dtype=jnp.int32) % 2
    theta = jnp.arange(n_particles, dtype=jnp.float32)[:, None]
    return model_id, theta


def _zero_log_likelihood(model_id, theta, data):
    del data
    return jnp.zeros(model_id.shape, dtype=theta.dtype)


def _theta_log_prior(model_id, theta, data):
    del model_id, data
    return theta[:, 0]


def _zero_log_initial(model_id, theta, data):
    del data
    return jnp.zeros(model_id.shape, dtype=theta.dtype)


def _identity_propose(key, model_id, theta, state, params, data):
    del key, state, params, data
    return model_id, theta, jnp.zeros(model_id.shape, dtype=theta.dtype)


def _identity_kernel():
    return MutationKernel(
        name="identity",
        init_fn=lambda key, model_ids, data, params: jnp.array(0.0),
        adapt_fn=lambda key, model_id, theta, llh, prior, log_weights, beta, data, state, params: state,
        propose_fn=_identity_propose,
    )


def _increment_propose(key, model_id, theta, state, params, data):
    del key, state, params, data
    return model_id, theta + 1.0, jnp.zeros(model_id.shape, dtype=theta.dtype)


def _increment_kernel():
    return MutationKernel(
        name="increment",
        init_fn=lambda key, model_ids, data, params: jnp.array(0.0),
        adapt_fn=lambda key, model_id, theta, llh, prior, log_weights, beta, data, state, params: state,
        propose_fn=_increment_propose,
    )


def _single_model_initial(key, n_particles, data):
    del key, data
    return jnp.zeros((n_particles,), dtype=jnp.int32), jnp.zeros((n_particles, 1), dtype=jnp.float64)


def _toggle_model_propose(key, model_id, theta, state, params, data):
    del key, state, params, data
    return 1 - model_id, theta, jnp.zeros(model_id.shape, dtype=theta.dtype)


def _toggle_model_kernel():
    return MutationKernel(
        name="toggle_model",
        init_fn=lambda key, model_ids, data, params: jnp.array(0.0),
        adapt_fn=lambda key, model_id, theta, llh, prior, log_weights, beta, data, state, params: state,
        propose_fn=_toggle_model_propose,
    )


def test_resample_threshold_fraction_alias_prefers_explicit_fixed_schedule_key():
    assert _resample_threshold_fraction({}) == 1.0
    assert _resample_threshold_fraction({"resample_threshold_fraction": 0.5}) == 0.5
    assert (
        _resample_threshold_fraction({"resample_threshold_fraction": 0.5, "fixed_schedule_resample_ess_fraction": 0.8})
        == 0.8
    )


def test_run_continuous_smc_final_mutations_run_endpoint_phases():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        8,
        jnp.asarray([0], dtype=jnp.int32),
        None,
        _single_model_initial,
        _zero_log_likelihood,
        _zero_log_initial,
        _increment_kernel(),
        {"resample_threshold_fraction": 0.0},
        2,
        0,
        _single_model_initial,
        _zero_log_initial,
        final_mutations=3,
    )

    assert result.model_probs.shape[0] == 2
    assert np.allclose(np.asarray(result.theta), 8.0)


def test_run_continuous_smc_final_diagnostics_match_terminal_model_state():
    result = run_continuous_smc(
        jax.random.PRNGKey(1),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        8,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _single_model_initial,
        _zero_log_likelihood,
        _zero_log_initial,
        _toggle_model_kernel(),
        {"resample_threshold_fraction": 0.0},
        1,
        0,
        _single_model_initial,
        _zero_log_initial,
        final_mutations=2,
    )

    expected_counts = np.bincount(np.asarray(result.model_id), minlength=2)
    assert np.array_equal(np.asarray(result.model_counts[-1]), expected_counts)
    assert np.allclose(np.asarray(result.model_probs[-1]), expected_counts / expected_counts.sum())
    assert np.array_equal(expected_counts, np.asarray([0, 8]))


def test_recycled_model_log_ratio_matches_single_component_mean_ratio():
    archive_model_id = jnp.asarray([[0, 0, 1, 1]], dtype=jnp.int32)
    archive_base = jnp.asarray([[0.0, jnp.log(2.0), 0.0, jnp.log(4.0)]], dtype=jnp.float64)
    archive_temperatures = jnp.asarray([0.0], dtype=jnp.float64)
    archive_model_log_z = jnp.zeros((1, 2), dtype=jnp.float64)
    archive_log_weights = jnp.full((1, 4), -jnp.log(4.0), dtype=jnp.float64)
    archive_mask = jnp.asarray([True])
    log_ratio, ess = _recycled_model_log_ratio(
        archive_model_id,
        archive_base,
        archive_log_weights,
        archive_temperatures,
        archive_model_log_z,
        archive_mask,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
    )
    assert np.allclose(np.asarray(log_ratio), np.log(np.asarray([1.5, 2.5])))
    assert np.all(np.asarray(ess) > 1.0)


def test_recycled_model_log_ratio_uses_conditional_archive_weights():
    archive_model_id = jnp.asarray([[0, 0, 1, 1]], dtype=jnp.int32)
    archive_base = jnp.log(jnp.asarray([[1.0, 3.0, 2.0, 6.0]], dtype=jnp.float64))
    archive_log_weights = jnp.log(jnp.asarray([[0.1, 0.3, 0.4, 0.2]], dtype=jnp.float64))
    log_ratio, _ = _recycled_model_log_ratio(
        archive_model_id,
        archive_base,
        archive_log_weights,
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.asarray([True]),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
    )
    expected = jnp.asarray(
        [
            (0.1 * 1.0 + 0.3 * 3.0) / (0.1 + 0.3),
            (0.4 * 2.0 + 0.2 * 6.0) / (0.4 + 0.2),
        ]
    )
    assert jnp.allclose(jnp.exp(log_ratio), expected)


def test_direct_recycled_model_log_ratio_uses_recursive_lower_normaliser():
    archive_model_id = jnp.asarray([[0, 0, 1, 1]], dtype=jnp.int32)
    archive_base = jnp.log(jnp.asarray([[1.0, 3.0, 2.0, 6.0]], dtype=jnp.float64))
    archive_log_weights = jnp.log(jnp.asarray([[0.1, 0.3, 0.4, 0.2]], dtype=jnp.float64))
    lower_model_log_z = jnp.log(jnp.asarray([2.0, 4.0], dtype=jnp.float64))
    log_ratio, ess = _recycled_model_log_ratio(
        archive_model_id,
        archive_base,
        archive_log_weights,
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.asarray([True]),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
        lower_model_log_z,
        "direct",
    )
    recycled_upper = jnp.asarray([2.5, 10.0 / 3.0])
    assert jnp.allclose(jnp.exp(log_ratio), recycled_upper / jnp.exp(lower_model_log_z))
    assert jnp.all(ess > 0.0)


def test_direct_control_variate_is_exact_at_anchor_and_centres_lower_error():
    archive_model_id = jnp.asarray([[0, 0, 1, 1]], dtype=jnp.int32)
    archive_base = jnp.log(jnp.asarray([[1.0, 3.0, 2.0, 6.0]], dtype=jnp.float64))
    archive_log_weights = jnp.log(jnp.asarray([[0.1, 0.3, 0.4, 0.2]], dtype=jnp.float64))
    lower_model_log_z = jnp.log(jnp.asarray([2.0, 4.0], dtype=jnp.float64))
    common_args = (
        archive_model_id,
        archive_base,
        archive_log_weights,
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.asarray([True]),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    anchor_log_ratio, _ = _recycled_model_log_ratio(
        *common_args,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
        lower_model_log_z,
        "direct_control_variate",
    )
    log_ratio, _ = _recycled_model_log_ratio(
        *common_args,
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
        lower_model_log_z,
        "direct_control_variate",
    )
    recycled_upper = jnp.asarray([2.5, 10.0 / 3.0])
    recycled_lower = jnp.ones((2,), dtype=jnp.float64)
    expected = 1.0 + (recycled_upper - recycled_lower) / jnp.exp(lower_model_log_z)
    assert jnp.allclose(anchor_log_ratio, 0.0)
    assert jnp.allclose(jnp.exp(log_ratio), expected)


def test_recycled_model_log_ratio_matches_dense_mixture_formula():
    archive_model_id = jnp.asarray([[0, 1, 1], [0, 0, 1]], dtype=jnp.int32)
    archive_base = jnp.asarray([[0.0, 0.5, 1.0], [0.2, 0.4, 0.8]], dtype=jnp.float64)
    archive_temperatures = jnp.asarray([0.1, 0.4], dtype=jnp.float64)
    archive_model_log_z = jnp.asarray([[0.1, 0.2], [0.3, 0.25]], dtype=jnp.float64)
    archive_log_weights = jnp.full((2, 3), -jnp.log(3.0), dtype=jnp.float64)
    archive_mask = jnp.asarray([True, True])
    gamma_prev = jnp.asarray(0.4, dtype=jnp.float64)
    beta = jnp.asarray(0.6, dtype=jnp.float64)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)

    log_ratio, ess = _recycled_model_log_ratio(
        archive_model_id,
        archive_base,
        archive_log_weights,
        archive_temperatures,
        archive_model_log_z,
        archive_mask,
        gamma_prev,
        beta,
        model_ids,
    )

    flat_model_id = archive_model_id.reshape((-1,))
    flat_base = archive_base.reshape((-1,))
    flat_source_valid = jnp.repeat(archive_mask, archive_model_id.shape[1])
    expected_log_ratio = []
    expected_ess = []
    for model_index, model_value in enumerate(np.asarray(model_ids)):
        model_component_counts = jnp.sum((archive_model_id == model_value) & archive_mask[:, None], axis=1)
        component_valid = (
            archive_mask & (model_component_counts > 0) & jnp.isfinite(archive_model_log_z[:, model_index])
        )
        n_components = jnp.sum(component_valid)
        log_component_weight = -jnp.log(jnp.maximum(n_components, 1).astype(jnp.float64))
        flat_component_count = jnp.repeat(model_component_counts, archive_model_id.shape[1])
        source_log_weight = log_component_weight - jnp.log(jnp.maximum(flat_component_count, 1).astype(jnp.float64))
        component_terms = (
            log_component_weight
            + archive_temperatures[:, None] * flat_base[None, :]
            - archive_model_log_z[:, model_index][:, None]
        )
        component_terms = jnp.where(component_valid[:, None], component_terms, -jnp.inf)
        log_mixture_density = logsumexp(component_terms, axis=0)
        particle_valid = flat_source_valid & (flat_model_id == model_value) & jnp.isfinite(log_mixture_density)
        log_w_prev = jnp.where(
            particle_valid,
            source_log_weight + gamma_prev * flat_base - log_mixture_density,
            -jnp.inf,
        )
        log_w_beta = jnp.where(
            particle_valid,
            source_log_weight + beta * flat_base - log_mixture_density,
            -jnp.inf,
        )
        log_sum_prev = logsumexp(log_w_prev)
        log_sum_beta = logsumexp(log_w_beta)
        expected_log_ratio.append(log_sum_beta - log_sum_prev)
        expected_ess.append(jnp.exp(2.0 * log_sum_prev - logsumexp(2.0 * log_w_prev)))

    assert jnp.allclose(log_ratio, jnp.stack(expected_log_ratio))
    assert jnp.allclose(ess, jnp.stack(expected_ess))


def test_cached_recycled_model_log_ratio_matches_streaming_estimator():
    archive_model_id = jnp.asarray([[0, 1, 1], [0, 0, 1]], dtype=jnp.int32)
    archive_base = jnp.asarray([[0.0, 0.5, 1.0], [0.2, 0.4, 0.8]], dtype=jnp.float64)
    archive_temperatures = jnp.asarray([0.1, 0.4], dtype=jnp.float64)
    archive_model_log_z = jnp.asarray([[0.1, 0.2], [0.3, 0.25]], dtype=jnp.float64)
    archive_log_weights = jnp.asarray(
        [[jnp.log(0.2), jnp.log(0.3), jnp.log(0.5)], [jnp.log(0.6), jnp.log(0.1), jnp.log(0.3)]],
        dtype=jnp.float64,
    )
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    initial_mask = jnp.asarray([True, False])
    full_mask = jnp.asarray([True, True])

    cache = _initial_recycling_log_denominator(
        archive_model_id,
        archive_base,
        archive_temperatures,
        archive_model_log_z,
        initial_mask,
        model_ids,
    )
    cache = _update_recycling_log_denominator(
        archive_model_id,
        archive_base,
        archive_temperatures,
        archive_model_log_z,
        full_mask,
        cache,
        jnp.asarray(1, dtype=jnp.int32),
        model_ids,
    )
    streaming_ratio, streaming_ess = _recycled_model_log_ratio(
        archive_model_id,
        archive_base,
        archive_log_weights,
        archive_temperatures,
        archive_model_log_z,
        full_mask,
        jnp.asarray(0.4, dtype=jnp.float64),
        jnp.asarray(0.6, dtype=jnp.float64),
        model_ids,
    )
    cached_ratio, cached_ess = _recycled_model_log_ratio_from_cache(
        archive_model_id,
        archive_base,
        archive_log_weights,
        full_mask,
        cache,
        jnp.asarray(0.4, dtype=jnp.float64),
        jnp.asarray(0.6, dtype=jnp.float64),
        model_ids,
    )
    assert jnp.allclose(cached_ratio, streaming_ratio)
    assert jnp.allclose(cached_ess, streaming_ess)

    lower_model_log_z = jnp.asarray([0.45, 0.35], dtype=jnp.float64)
    streaming_direct, streaming_direct_ess = _recycled_model_log_ratio(
        archive_model_id,
        archive_base,
        archive_log_weights,
        archive_temperatures,
        archive_model_log_z,
        full_mask,
        jnp.asarray(0.4, dtype=jnp.float64),
        jnp.asarray(0.6, dtype=jnp.float64),
        model_ids,
        lower_model_log_z,
        "direct",
    )
    cached_direct, cached_direct_ess = _recycled_model_log_ratio_from_cache(
        archive_model_id,
        archive_base,
        archive_log_weights,
        full_mask,
        cache,
        jnp.asarray(0.4, dtype=jnp.float64),
        jnp.asarray(0.6, dtype=jnp.float64),
        model_ids,
        lower_model_log_z,
        "direct",
    )
    assert jnp.allclose(cached_direct, streaming_direct)
    assert jnp.allclose(cached_direct_ess, streaming_direct_ess)


def test_continuous_smc_defaults_to_prior_start_density():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {"resample_threshold_fraction": 0.0},
        1,
        0,
    )
    assert jnp.all(result.log_initial == result.log_prior)
    assert jnp.allclose(result.log_z, 0.0)
    assert result.conditional_ess_fraction.shape == (2, 2)
    assert jnp.allclose(result.conditional_ess_fraction[0], 1.0)


def test_continuous_smc_bridges_from_non_prior_initial_density():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {"resample_threshold_fraction": 0.0},
        1,
        0,
        _fixed_sample_initial,
        _zero_log_initial,
    )
    expected_log_z = jax.scipy.special.logsumexp(jnp.asarray([0.0, 1.0, 2.0, 3.0])) - jnp.log(4.0)
    assert jnp.all(result.log_initial == 0.0)
    assert jnp.allclose(result.log_z, expected_log_z)
    assert result.conditional_ess_fraction.shape == (2, 2)


def test_continuous_smc_records_counterfactual_expected_counts():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {"resample_threshold_fraction": 0.0},
        1,
        0,
        _fixed_sample_initial,
        _zero_log_initial,
    )
    assert result.pre_resample_model_counts.shape == (2, 2)
    assert result.expected_model_counts_standard.shape == (2, 2)
    assert result.expected_model_counts_corrected.shape == (2, 2)
    assert result.log_z_path.shape == (2,)
    assert jnp.all(result.pre_resample_model_counts[0] == jnp.array([2, 2]))
    assert jnp.allclose(result.expected_model_counts_standard, result.expected_model_counts_corrected)
    assert jnp.allclose(jnp.sum(result.expected_model_counts_standard, axis=1), 4.0)


def test_continuous_smc_can_use_recycled_tangent_ratio_estimator():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {
            "resample_threshold_fraction": 0.0,
            "missing_model_policy": "carry_forward",
            "tangent_recycling": True,
            "tangent_recycling_policy": "all",
            "tangent_recycling_min_recycled_ess": 0.0,
        },
        1,
        1,
        _fixed_sample_initial,
        _zero_log_initial,
    )
    assert result.model_recycled_log_ratio.shape == (2, 2)
    assert result.model_recycled_ess.shape == (2, 2)
    assert result.model_recycled_ratio_used.shape == (2, 2)
    assert jnp.all(result.model_recycled_ratio_used[1] == 1.0)


def test_continuous_smc_can_use_direct_recycled_tangent_ratio_estimator():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 0.5, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {
            "resample_threshold_fraction": 0.0,
            "missing_model_policy": "carry_forward",
            "tangent_recycling": True,
            "tangent_recycling_policy": "all",
            "tangent_recycling_ratio_estimator": "direct",
            "tangent_recycling_min_recycled_ess": 0.0,
        },
        1,
        1,
        _fixed_sample_initial,
        _zero_log_initial,
    )
    assert result.model_recycled_log_ratio.shape == (3, 2)
    assert jnp.all(jnp.isfinite(result.model_recycled_log_ratio[1:]))
    assert jnp.all(result.model_recycled_ratio_used[1:] == 1.0)


def test_oer_uses_recycling_archive():
    assert _uses_recycling_archive({"tangent_recycling": True})
    assert _uses_recycling_archive({"tangent_ratio_estimator": "oer"})


def test_continuous_smc_records_shifted_anchor_diagnostics():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 0.5, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {
            "resample_threshold_fraction": 0.0,
            "missing_model_policy": "carry_forward",
            "correction_anchor_fraction": 0.8,
        },
        1,
        1,
        _fixed_sample_initial,
        _zero_log_initial,
    )
    assert result.model_log_evidence_slope.shape == (3, 2)
    assert result.model_implied_final_log_evidence.shape == (3, 2)
    assert result.correction_stability_weight.shape == (3,)
    assert result.correction_expected_count_hazard_weight.shape == (3,)
    assert result.correction_anchor_sensitivity.shape == (3,)
    assert result.correction_anchor_sensitivity_weight.shape == (3,)
    assert jnp.allclose(result.correction_anchor_temperature, jnp.asarray([0.0, 0.4, 0.9]))


def test_anchor_sensitivity_diagnostic_damps_unstable_projected_evidence():
    model_id = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    bridged_increment = jnp.asarray([0.0, 8.0, 0.0, 0.0])
    log_ratio = _estimate_model_log_ratio(model_id, bridged_increment, model_ids)
    sensitivity, weight = _anchor_sensitivity_diagnostic(
        model_id,
        model_ids,
        bridged_increment,
        jnp.zeros((2,)),
        log_ratio,
        jnp.asarray(0.0),
        jnp.asarray(0.5),
        jnp.asarray([0.0, 0.5, 0.9]),
        0.1,
    )
    assert float(sensitivity) > 0.1
    assert 0.0 < float(weight) < 1.0


def test_anchor_sensitivity_diagnostic_hard_switches_unstable_projected_evidence():
    model_id = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    bridged_increment = jnp.asarray([0.0, 8.0, 0.0, 0.0])
    log_ratio = _estimate_model_log_ratio(model_id, bridged_increment, model_ids)
    sensitivity, weight = _anchor_sensitivity_diagnostic(
        model_id,
        model_ids,
        bridged_increment,
        jnp.zeros((2,)),
        log_ratio,
        jnp.asarray(0.0),
        jnp.asarray(0.5),
        jnp.asarray([0.0, 0.5, 0.9]),
        0.1,
        "hard",
    )
    assert float(sensitivity) > 0.1
    assert float(weight) == 0.0


def test_anchor_sensitivity_diagnostic_hysteresis_requires_release_threshold():
    model_id = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    bridged_increment = jnp.asarray([0.0, 8.0, 0.0, 0.0])
    log_ratio = _estimate_model_log_ratio(model_id, bridged_increment, model_ids)
    _, held_off = _anchor_sensitivity_diagnostic(
        model_id,
        model_ids,
        bridged_increment,
        jnp.zeros((2,)),
        log_ratio,
        jnp.asarray(0.0),
        jnp.asarray(0.5),
        jnp.asarray([0.0, 0.5, 0.9]),
        0.5,
        "hysteresis",
        jnp.asarray(0.0),
        0.1,
    )
    _, released = _anchor_sensitivity_diagnostic(
        model_id,
        model_ids,
        bridged_increment,
        jnp.zeros((2,)),
        log_ratio,
        jnp.asarray(0.0),
        jnp.asarray(0.5),
        jnp.asarray([0.0, 0.5, 0.9]),
        0.5,
        "hysteresis",
        jnp.asarray(0.0),
        0.5,
    )
    assert float(held_off) == 0.0
    assert float(released) == 1.0


def test_anchor_sensitivity_diagnostic_hysteresis_decay_releases_gradually():
    model_id = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    bridged_increment = jnp.asarray([0.0, 8.0, 0.0, 0.0])
    log_ratio = _estimate_model_log_ratio(model_id, bridged_increment, model_ids)
    _, weight = _anchor_sensitivity_diagnostic(
        model_id,
        model_ids,
        bridged_increment,
        jnp.zeros((2,)),
        log_ratio,
        jnp.asarray(0.0),
        jnp.asarray(0.5),
        jnp.asarray([0.0, 0.5, 0.9]),
        0.5,
        "hysteresis_decay",
        jnp.asarray(0.0),
        0.5,
        0.25,
    )
    assert float(weight) == 0.25


def test_entropy_drop_weight_damps_large_model_entropy_drop():
    standard = jnp.asarray([50.0, 50.0])
    corrected = jnp.asarray([99.0, 1.0])

    standard_entropy, corrected_entropy, drop, weight = _entropy_drop_weight(
        standard,
        corrected,
        100,
        {"correction_entropy_drop_lower": 0.01, "correction_entropy_drop_upper": 0.1},
    )

    assert float(standard_entropy) > float(corrected_entropy)
    assert float(drop) > 0.1
    assert float(weight) == 0.0


def test_entropy_drop_weight_accepts_information_gain_threshold_names():
    standard = jnp.asarray([50.0, 50.0])
    corrected = jnp.asarray([99.0, 1.0])

    _, _, _, weight = _entropy_drop_weight(
        standard,
        corrected,
        100,
        {"correction_information_gain_lower": 0.01, "correction_information_gain_upper": 0.1},
    )

    assert float(weight) == 0.0


def test_entropy_drop_weight_can_scale_information_gain_threshold_by_temperature_step():
    standard = jnp.asarray([50.0, 50.0])
    corrected = jnp.asarray([60.0, 40.0])

    _, _, information_gain, large_step_weight = _entropy_drop_weight(
        standard,
        corrected,
        100,
        {
            "correction_information_gain_lower": 0.0,
            "correction_information_gain_upper": 0.1,
            "correction_information_gain_threshold_mode": "per_temperature",
        },
        jnp.asarray(0.0),
        jnp.asarray(0.5),
    )
    _, _, _, small_step_weight = _entropy_drop_weight(
        standard,
        corrected,
        100,
        {
            "correction_information_gain_lower": 0.0,
            "correction_information_gain_upper": 0.1,
            "correction_information_gain_threshold_mode": "per_temperature",
        },
        jnp.asarray(0.0),
        jnp.asarray(0.1),
    )

    assert float(information_gain) > 0.01
    assert float(large_step_weight) > 0.0
    assert float(small_step_weight) == 0.0


def test_entropy_drop_weight_is_finite_on_zero_temperature_step():
    standard = jnp.asarray([50.0, 50.0])
    corrected = jnp.asarray([60.0, 40.0])

    _, _, _, weight = _entropy_drop_weight(
        standard,
        corrected,
        100,
        {
            "correction_information_gain_lower": 0.0,
            "correction_information_gain_upper": 50.0,
            "correction_information_gain_threshold_mode": "per_temperature",
        },
        jnp.asarray(1.0),
        jnp.asarray(1.0),
    )

    assert jnp.isfinite(weight)
    assert float(weight) == 0.0


def test_entropy_drop_weight_does_not_limit_entropy_increases():
    standard = jnp.asarray([99.0, 1.0])
    corrected = jnp.asarray([50.0, 50.0])

    standard_entropy, corrected_entropy, information_gain, weight = _entropy_drop_weight(
        standard,
        corrected,
        100,
        {"correction_information_gain_lower": 0.0, "correction_information_gain_upper": 0.01},
    )

    assert float(corrected_entropy) > float(standard_entropy)
    assert float(information_gain) == 0.0
    assert float(weight) == 1.0


def _synthetic_candidate_state(ess: float, information_gain: float):
    state = [None] * 21
    state[4] = jnp.asarray(ess, dtype=jnp.float64)
    state[19] = jnp.asarray(information_gain, dtype=jnp.float64)
    return tuple(state)






def test_continuous_smc_clamps_centered_correction():
    result = run_continuous_smc(
        jax.random.PRNGKey(0),
        jnp.asarray([0.0, 0.5, 1.0]),
        4,
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        _fixed_sample_initial,
        _zero_log_likelihood,
        _theta_log_prior,
        _identity_kernel(),
        {
            "resample_threshold_fraction": 0.0,
            "missing_model_policy": "carry_forward",
            "correction_max_centered_abs": 0.1,
        },
        1,
        1,
        _fixed_sample_initial,
        _zero_log_initial,
    )
    centered = result.model_corrections - jnp.mean(result.model_corrections, axis=1, keepdims=True)
    assert jnp.max(jnp.abs(centered)) <= 0.100001


def test_continuous_smc_rejects_retired_method():
    with pytest.raises(ValueError, match="method must be"):
        run_continuous_smc(
            jax.random.PRNGKey(0),
            jnp.asarray([0.0, 1.0]),
            4,
            jnp.asarray([0, 1], dtype=jnp.int32),
            None,
            _fixed_sample_initial,
            _zero_log_likelihood,
            _theta_log_prior,
            _identity_kernel(),
            {},
            1,
            2,
        )


def test_retired_temperature_runner_warns_before_execution():
    with pytest.warns(FutureWarning, match="do not use"), pytest.raises(NotImplementedError):
        run_adaptive_continuous_smc()


def test_adaptive_correction_projection_damps_unsafe_raw_update():
    model_id = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    log_weights = jnp.full((4,), -jnp.log(4.0))
    bridged_increment = jnp.zeros((4,))
    previous_corrections = jnp.zeros((2,))
    raw_corrections = jnp.asarray([8.0, 0.0])
    (
        projected,
        normalized,
        _,
        ess,
        expected_counts,
        release_fraction,
        update_fraction,
        raw_ess,
        release_ess,
    ) = _project_correction_update_for_ess(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        raw_corrections,
        4,
        3.0,
        {"adaptive_correction_projection": True, "adaptive_correction_projection_steps": 16},
        jnp.asarray(0.5),
    )

    assert float(raw_ess) < 3.0
    assert float(ess) >= 3.0 - 1.0e-8
    assert float(update_fraction) < 1.0
    assert float(release_fraction) == 1.0
    assert jnp.allclose(jnp.sum(jnp.exp(normalized)), 1.0)
    assert jnp.allclose(jnp.sum(expected_counts), 4.0)
    assert float(release_ess) == 4.0
    assert projected.shape == raw_corrections.shape


def test_adaptive_correction_projection_can_release_stale_correction():
    model_id = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    model_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    log_weights = jnp.full((4,), -jnp.log(4.0))
    bridged_increment = jnp.zeros((4,))
    previous_corrections = jnp.asarray([0.2, 0.0])
    raw_corrections = previous_corrections
    (
        projected,
        _,
        _,
        ess,
        _,
        release_fraction,
        update_fraction,
        raw_ess,
        release_ess,
    ) = _project_correction_update_for_ess(
        model_id,
        model_ids,
        log_weights,
        bridged_increment,
        previous_corrections,
        raw_corrections,
        4,
        3.0,
        {"adaptive_correction_projection": True, "adaptive_correction_projection_steps": 16},
        jnp.asarray(0.5),
    )

    assert float(raw_ess) == 4.0
    assert float(release_fraction) == 1.0
    assert float(update_fraction) == 1.0
    assert float(release_ess) >= 3.0
    assert float(ess) >= 3.0
    assert jnp.allclose(projected, raw_corrections)


def test_robust_vs_proposal_shapes():
    data = make_robust_vs_data(jnp.eye(6)[:4], jnp.array([1.0, -1.0, 0.5, 2.0]))
    model_id, theta = robust_vs_sample_prior(jax.random.PRNGKey(0), 16, data)
    state = robust_vs_random_walk_kernel().init_fn(jax.random.PRNGKey(3), jnp.arange(8), data, {})
    prop_model, prop_theta, log_q = jax.jit(robust_vs_propose)(
        jax.random.PRNGKey(1), model_id, theta, state, {"rw_scale": 0.1, "toggle_prob": 0.5}, data
    )
    assert prop_model.shape == model_id.shape
    assert prop_theta.shape == theta.shape
    assert log_q.shape == model_id.shape


def test_sttmc_missing_model_correction_discards_unrepresented_model():
    model_id = jnp.array([0, 0, 1])
    model_ids = jnp.array([0, 1, 2])
    values = jnp.array([0.1, 0.2, 0.3])
    log_ratio = _estimate_model_log_ratio(model_id, values, model_ids)
    corrections, next_log_z = _next_corrections(1, jnp.zeros(3), log_ratio, 0.0, 0.5)
    assert jnp.isneginf(log_ratio[2])
    assert jnp.isneginf(corrections[2])
    assert jnp.isneginf(next_log_z[2])


def test_sttmc_missing_model_correction_can_carry_forward_until_final_target():
    model_id = jnp.array([0, 0, 1])
    model_ids = jnp.array([0, 1, 2])
    values = jnp.array([0.1, 0.2, 0.3])
    log_ratio = _estimate_model_log_ratio(model_id, values, model_ids)
    model_log_z = jnp.array([0.5, 0.25, -0.5])
    current_corrections = jnp.array([0.0, 0.1, 0.2])

    corrections, next_log_z = _next_corrections(1, model_log_z, log_ratio, 0.0, 0.5, current_corrections, 1)
    assert jnp.isfinite(corrections[2])
    assert corrections[2] == current_corrections[2]
    assert next_log_z[2] == model_log_z[2]

    final_corrections, final_log_z = _next_corrections(1, model_log_z, log_ratio, 0.5, 1.0, current_corrections, 1)
    assert final_corrections[2] == 0.0
    assert final_log_z[2] == model_log_z[2]


def test_sttmc_correction_handles_repeated_target_temperature():
    model_log_z = jnp.array([0.5, 0.25])
    current_corrections = jnp.array([0.0, 0.1])
    log_ratio = jnp.array([0.0, 0.0])
    corrections, next_log_z = _next_corrections(1, model_log_z, log_ratio, 1.0, 1.0, current_corrections, 1)
    assert jnp.all(corrections == 0.0)
    assert jnp.all(next_log_z == model_log_z)


def test_sttmc_untrusted_model_correction_carries_forward():
    model_log_z = jnp.array([0.5, 0.25])
    current_corrections = jnp.array([0.0, 0.1])
    log_ratio = jnp.array([0.2, 10.0])
    trust_weight = jnp.array([1.0, 0.0])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.0,
        0.5,
        current_corrections,
        1,
        trust_weight,
    )
    assert jnp.isfinite(corrections[0])
    assert corrections[1] == current_corrections[1]
    assert next_log_z[0] == model_log_z[0] + log_ratio[0]
    assert next_log_z[1] == model_log_z[1]


def test_sttmc_untrusted_model_correction_decays_with_remaining_schedule():
    model_log_z = jnp.array([0.5, 0.25])
    current_corrections = jnp.array([0.0, 0.8])
    log_ratio = jnp.array([0.2, 10.0])
    trust_weight = jnp.array([1.0, 0.0])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.25,
        0.5,
        current_corrections,
        1,
        trust_weight,
        1,
    )
    assert jnp.isfinite(corrections[0])
    assert jnp.allclose(corrections[1], current_corrections[1] * (0.5 / 0.75))
    assert next_log_z[0] == model_log_z[0] + log_ratio[0]
    assert next_log_z[1] == model_log_z[1]


def test_sttmc_untrusted_model_correction_uses_power_decay():
    model_log_z = jnp.array([0.25])
    current_corrections = jnp.array([0.81])
    log_ratio = jnp.array([10.0])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.25,
        0.5,
        current_corrections,
        1,
        jnp.array([0.0]),
        1,
        4.0,
    )
    assert jnp.allclose(corrections[0], current_corrections[0] * (0.5 / 0.75) ** 4)
    assert next_log_z[0] == model_log_z[0]


def test_sttmc_untrusted_model_correction_can_crossfade_to_zero():
    model_log_z = jnp.array([0.5])
    current_corrections = jnp.array([0.8])
    log_ratio = jnp.array([0.2])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.25,
        0.5,
        current_corrections,
        1,
        jnp.array([0.25]),
        2,
        1.0,
        0.0,
        1,
    )
    raw_log_z = model_log_z[0] + log_ratio[0]
    raw_correction = -(raw_log_z - 0.5 * (model_log_z[0] + log_ratio[0] * 0.75 / 0.25))
    assert jnp.allclose(next_log_z[0], raw_log_z)
    assert jnp.allclose(corrections[0], 0.25 * raw_correction)


def test_sttmc_correction_step_cap_limits_finite_updates():
    model_log_z = jnp.array([0.5])
    current_corrections = jnp.array([0.1])
    log_ratio = jnp.array([10.0])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.0,
        0.5,
        current_corrections,
        1,
        jnp.array([1.0]),
        1,
        1.0,
        0.25,
    )
    assert jnp.allclose(corrections[0], current_corrections[0] - 0.25)
    assert next_log_z[0] == model_log_z[0] + log_ratio[0]


def test_sttmc_partially_trusted_model_blends_correction_and_evidence():
    model_log_z = jnp.array([0.5])
    current_corrections = jnp.array([0.8])
    log_ratio = jnp.array([0.2])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.25,
        0.5,
        current_corrections,
        1,
        jnp.array([0.25]),
        1,
    )
    raw_log_z = model_log_z[0] + log_ratio[0]
    raw_correction = -(raw_log_z - 0.5 * (model_log_z[0] + log_ratio[0] * 0.75 / 0.25))
    decayed = current_corrections[0] * (0.5 / 0.75)
    assert jnp.allclose(next_log_z[0], model_log_z[0] + 0.25 * log_ratio[0])
    assert jnp.allclose(corrections[0], 0.25 * raw_correction + 0.75 * decayed)


def test_sttmc_non_destructive_trust_keeps_raw_evidence_update():
    model_log_z = jnp.array([0.5])
    current_corrections = jnp.array([0.8])
    log_ratio = jnp.array([0.2])
    corrections, next_log_z = _next_corrections(
        1,
        model_log_z,
        log_ratio,
        0.25,
        0.5,
        current_corrections,
        1,
        jnp.array([0.25]),
        1,
        1.0,
        0.0,
        1,
    )
    raw_log_z = model_log_z[0] + log_ratio[0]
    raw_correction = -(raw_log_z - 0.5 * (model_log_z[0] + log_ratio[0] * 0.75 / 0.25))
    decayed = current_corrections[0] * (0.5 / 0.75)
    assert jnp.allclose(next_log_z[0], raw_log_z)
    assert jnp.allclose(corrections[0], 0.25 * raw_correction + 0.75 * decayed)


def test_graded_particle_fraction_trust_weights():
    weights = _correction_trust_weights(
        jnp.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 2]),
        jnp.array([0, 1, 2]),
        10,
        {
            "correction_trust_mode": "graded_particle_fraction",
            "correction_trust_lower_fraction": 0.2,
            "correction_trust_upper_fraction": 0.5,
        },
    )
    assert jnp.allclose(weights, jnp.array([0.0, 1.0 / 3.0, 1.0]))


def test_conditional_ess_fraction_and_trust_weights():
    model_id = jnp.array([0, 0, 1, 1])
    model_ids = jnp.array([0, 1])
    values = jnp.array([0.0, 0.0, 0.0, 10.0])
    ess_fraction = _model_conditional_ess_fraction(model_id, values, model_ids)
    weights = _correction_trust_weights(
        model_id,
        model_ids,
        4,
        {
            "conditional_ess_trust": True,
            "conditional_ess_trust_lower_fraction": 0.5,
            "conditional_ess_trust_upper_fraction": 1.0,
        },
        values,
    )
    assert jnp.allclose(ess_fraction[0], 1.0)
    assert ess_fraction[1] < 0.51
    assert jnp.allclose(weights[0], 1.0)
    assert weights[1] < 0.05


def test_conditional_ess_total_fraction_trust_uses_total_particle_scale():
    model_id = jnp.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    model_ids = jnp.array([0, 1])
    values = jnp.zeros(10)
    total_fraction = _model_conditional_ess_total_fraction(model_id, values, model_ids, 10)
    weights = _correction_trust_weights(
        model_id,
        model_ids,
        10,
        {
            "correction_trust_mode": "conditional_ess_total_fraction",
            "correction_trust_lower_fraction": 0.25,
            "correction_trust_upper_fraction": 0.75,
        },
        values,
    )

    assert jnp.allclose(total_fraction, jnp.array([0.8, 0.2]))
    assert jnp.allclose(weights[0], 1.0)
    assert jnp.allclose(weights[1], 0.0)


def test_log_increment_se_diagnostics_detect_noisy_model_estimate():
    model_id = jnp.array([0, 0, 0, 1, 1, 1])
    model_ids = jnp.array([0, 1])
    values = jnp.array([0.0, 0.0, 0.0, -5.0, 0.0, 5.0])

    proxy_se = _model_log_increment_proxy_se(model_id, values, model_ids)
    jackknife_se = _model_log_increment_jackknife_se(model_id, values, model_ids)

    assert proxy_se[0] < proxy_se[1]
    assert jackknife_se[0] < jackknife_se[1]
    assert jnp.all(jnp.isfinite(proxy_se))
    assert jnp.all(jnp.isfinite(jackknife_se))


def test_proxy_and_jackknife_se_trust_weights_downweight_noisy_model():
    model_id = jnp.array([0, 0, 0, 1, 1, 1])
    model_ids = jnp.array([0, 1])
    values = jnp.array([0.0, 0.0, 0.0, -5.0, 0.0, 5.0])

    proxy_weights = _correction_trust_weights(
        model_id,
        model_ids,
        6,
        {
            "evidence_se_trust": "proxy",
            "evidence_se_trust_lower": 0.01,
            "evidence_se_trust_upper": 0.5,
        },
        values,
    )
    jackknife_weights = _correction_trust_weights(
        model_id,
        model_ids,
        6,
        {
            "evidence_se_trust": "jackknife",
            "evidence_se_trust_lower": 0.01,
            "evidence_se_trust_upper": 0.5,
        },
        values,
    )

    assert jnp.allclose(proxy_weights[0], 1.0)
    assert proxy_weights[1] < proxy_weights[0]
    assert jnp.allclose(jackknife_weights[0], 1.0)
    assert jackknife_weights[1] < jackknife_weights[0]


def test_global_correction_trust_weight():
    weights = jnp.array([1.0, 0.25, 0.5])
    assert jnp.allclose(_global_correction_trust_weight(weights, {}), 1.0)
    assert jnp.allclose(_global_correction_trust_weight(weights, {"global_correction_damping": "min"}), 0.25)
    assert jnp.allclose(
        _global_correction_trust_weight(weights, {"global_correction_damping": "mean"}), jnp.mean(weights)
    )


def test_popgen_latent_target_and_jasra_move_a_kernel_are_finite():
    y = jnp.asarray(
        [
            [[1, 1], [2, 2]],
            [[1, 2], [1, 2]],
            [[2, 2], [1, 1]],
        ],
        dtype=jnp.int32,
    )
    data = PopgenData(y=y, max_components=4)
    model_id, theta = popgen_latent_sample_prior(jax.random.PRNGKey(69), 16, data)
    assert theta.shape == (16, popgen_latent_param_dim(data))
    assert jnp.all(jnp.isfinite(popgen_latent_log_prior(model_id, theta, data)))
    assert jnp.all(jnp.isfinite(popgen_latent_log_likelihood(model_id, theta, data)))

    kernel = popgen_latent_jasra_move_a_kernel()
    state = kernel.init_fn(jax.random.PRNGKey(70), jnp.arange(1, 5), data, {})
    for mutation_index in range(3):
        result = jax.jit(kernel.propose_fn)(
            jax.random.PRNGKey(71 + mutation_index),
            model_id,
            theta,
            state,
            {"mutation_index": mutation_index, "beta": 0.5, "min_model": 1, "max_model": 4},
            data,
        )
        assert result.proposed_theta.shape == theta.shape
        assert jnp.all((result.proposed_model_id >= 1) & (result.proposed_model_id <= 4))
        assert jnp.any(jnp.isfinite(result.log_q_ratio))


def test_popgen_latent_uniform_initial_excludes_label_symmetry_factor():
    y = jnp.asarray([[[1, 2]], [[2, 1]]], dtype=jnp.int32)
    data = PopgenData(y=y, max_components=4)
    model_id = jnp.arange(1, 5, dtype=jnp.int32)
    theta = popgen_latent_sample_prior_for_model_ids(jax.random.PRNGKey(176), model_id, data)

    log_prior = popgen_latent_log_prior(model_id, theta, data)
    log_initial = popgen_latent_log_uniform_model_initial(model_id, theta, data)

    assert np.allclose(
        np.asarray(log_prior - log_initial),
        np.asarray(jax.scipy.special.gammaln(model_id + 1.0)),
    )


def test_popgen_latent_kernel_constant_model_temperatures_match_scalar_beta():
    y = jnp.asarray(
        [
            [[1, 1], [2, 2]],
            [[1, 2], [1, 2]],
            [[2, 2], [1, 1]],
        ],
        dtype=jnp.int32,
    )
    data = PopgenData(y=y, max_components=4)
    model_ids = jnp.arange(1, 5, dtype=jnp.int32)
    model_id, theta = popgen_latent_sample_prior(jax.random.PRNGKey(169), 16, data)
    kernel = popgen_latent_jasra_move_a_kernel()
    state = kernel.init_fn(jax.random.PRNGKey(170), model_ids, data, {})
    scalar_params = {"mutation_index": 2, "beta": 0.5, "min_model": 1, "max_model": 4}
    vector_params = {
        **scalar_params,
        "model_temperatures": jnp.full((4,), 0.5, dtype=theta.dtype),
        "model_temperature_ids": model_ids,
    }
    scalar_result = kernel.propose_fn(jax.random.PRNGKey(171), model_id, theta, state, scalar_params, data)
    vector_result = kernel.propose_fn(jax.random.PRNGKey(171), model_id, theta, state, vector_params, data)
    assert np.allclose(np.asarray(vector_result.proposed_model_id), np.asarray(scalar_result.proposed_model_id))
    assert np.allclose(np.asarray(vector_result.proposed_theta), np.asarray(scalar_result.proposed_theta))
    assert np.allclose(np.asarray(vector_result.log_q_ratio), np.asarray(scalar_result.log_q_ratio))


def test_popgen_latent_transport_kernel_accepts_model_specific_temperatures():
    y = jnp.asarray(
        [
            [[1, 1], [2, 2]],
            [[1, 2], [2, 1]],
            [[2, 2], [1, 1]],
            [[2, 1], [1, 2]],
        ],
        dtype=jnp.int32,
    )
    data = PopgenData(y=y, max_components=4)
    model_ids = jnp.arange(1, 5, dtype=jnp.int32)
    model_id, theta = popgen_latent_sample_prior(jax.random.PRNGKey(172), 24, data)
    llh = popgen_latent_log_likelihood(model_id, theta, data)
    prior = popgen_latent_log_prior(model_id, theta, data)
    log_weights = jnp.full((24,), -jnp.log(24.0))
    kernel = popgen_latent_transport_kernel()
    state = kernel.init_fn(jax.random.PRNGKey(173), model_ids, data, {})
    state = kernel.adapt_fn(
        jax.random.PRNGKey(174),
        model_id,
        theta,
        llh,
        prior,
        log_weights,
        0.5,
        data,
        state,
        {},
    )
    result = kernel.propose_fn(
        jax.random.PRNGKey(175),
        model_id,
        theta,
        state,
        {
            "mutation_index": 2,
            "beta": 0.5,
            "jump_prob": 1.0,
            "min_model": 1,
            "max_model": 4,
            "model_temperatures": jnp.asarray([0.1, 0.3, 0.7, 0.9], dtype=theta.dtype),
            "model_temperature_ids": model_ids,
        },
        data,
    )
    assert result.proposed_theta.shape == theta.shape
    assert jnp.all((result.proposed_model_id >= 1) & (result.proposed_model_id <= 4))
    assert jnp.any(jnp.isfinite(result.log_q_ratio))


def test_popgen_latent_transport_kernel_is_finite():
    y = jnp.asarray(
        [
            [[1, 1], [2, 2]],
            [[1, 2], [2, 1]],
            [[2, 2], [1, 1]],
            [[2, 1], [1, 2]],
        ],
        dtype=jnp.int32,
    )
    data = PopgenData(y=y, max_components=4)
    model_ids = jnp.arange(1, 5, dtype=jnp.int32)
    model_id, theta = popgen_latent_sample_prior(jax.random.PRNGKey(72), 24, data)
    llh = popgen_latent_log_likelihood(model_id, theta, data)
    prior = popgen_latent_log_prior(model_id, theta, data)
    log_weights = jnp.full((24,), -jnp.log(24.0))

    kernel = popgen_latent_transport_kernel()
    state = kernel.init_fn(jax.random.PRNGKey(73), model_ids, data, {})
    state = kernel.adapt_fn(
        jax.random.PRNGKey(74),
        model_id,
        theta,
        llh,
        prior,
        log_weights,
        0.5,
        data,
        state,
        {},
    )
    result = kernel.propose_fn(
        jax.random.PRNGKey(75),
        model_id,
        theta,
        state,
        {"mutation_index": 2, "beta": 0.5, "jump_prob": 0.5, "min_model": 1, "max_model": 4},
        data,
    )
    assert result.proposed_theta.shape == theta.shape
    assert jnp.all((result.proposed_model_id >= 1) & (result.proposed_model_id <= 4))
    assert jnp.any(jnp.isfinite(result.log_q_ratio))


def test_popgen_latent_gold_probabilities_include_label_symmetry():
    probs = posterior_probs_from_conditional_log_evidence([1, 2], 2, np.asarray([0.0, 0.0]))
    assert np.allclose(probs, np.asarray([1.0 / 3.0, 2.0 / 3.0]))


def test_gmm_componentwise_proposal_shapes_and_finite_particles():
    data = GMMData(y=jnp.array([-1.0, 0.0, 1.0]), max_components=4)
    model_id, theta = gmm_sample_prior(jax.random.PRNGKey(18), 32, data)
    state = gmm_componentwise_birth_death_kernel().init_fn(jax.random.PRNGKey(19), jnp.arange(2, 5), data, {})
    prop_model, prop_theta, log_q = jax.jit(gmm_componentwise_birth_death_propose)(
        jax.random.PRNGKey(20),
        model_id,
        theta,
        state,
        {"weights_alpha": 1.0, "imds_alpha": 1.0, "sigma_rw_scale": 1.0},
        data,
    )
    assert prop_model.shape == model_id.shape
    assert prop_theta.shape == theta.shape
    assert log_q.shape == model_id.shape
    valid = jnp.isfinite(log_q)
    assert jnp.any(valid)
    assert jnp.all(jnp.isfinite(gmm_log_prior(prop_model[valid], prop_theta[valid], data)))


def test_gmm_componentwise_forced_moves_match_mixture_contract():
    data = GMMData(y=jnp.array([-1.0, 0.0, 1.0]), max_components=4)
    model_id, theta = gmm_sample_prior(jax.random.PRNGKey(26), 64, data)
    state = gmm_componentwise_birth_death_kernel().init_fn(jax.random.PRNGKey(27), jnp.arange(2, 5), data, {})
    base_params = {"weights_alpha": 1.0, "imds_alpha": 1.0, "sigma_rw_scale": 1.0}
    for move in range(3):
        prop_model, prop_theta, log_q = jax.jit(gmm_componentwise_birth_death_propose)(
            jax.random.PRNGKey(30 + move),
            model_id,
            theta,
            state,
            {**base_params, "force_move": move},
            data,
        )
        assert jnp.all(prop_model == model_id)
        assert prop_theta.shape == theta.shape
        assert jnp.all(jnp.isfinite(log_q))

    prop_model, prop_theta, log_q = jax.jit(gmm_componentwise_birth_death_propose)(
        jax.random.PRNGKey(33),
        model_id,
        theta,
        state,
        {**base_params, "force_move": 3},
        data,
    )
    assert prop_theta.shape == theta.shape
    assert jnp.all((jnp.abs(prop_model - model_id) == 1) | ~jnp.isfinite(log_q))


def test_gmm_birth_death_log_ratios_are_finite_for_valid_moves():
    data = GMMData(y=jnp.array([-1.0, 0.0, 1.0]), max_components=5)
    model_id, theta = gmm_sample_prior(jax.random.PRNGKey(34), 64, data)
    birth_model_id = jnp.minimum(model_id, data.max_components - 1)
    birth_model, birth_theta, birth_log_q = jax.jit(_gmm_birth, static_argnames=("weights_alpha",))(
        jax.random.PRNGKey(35),
        birth_model_id,
        theta,
        data,
        1.0,
    )
    assert jnp.all(birth_model == birth_model_id + 1)
    assert jnp.all(jnp.isfinite(birth_log_q))
    assert jnp.all(jnp.isfinite(gmm_log_prior(birth_model, birth_theta, data)))

    death_model_id = jnp.maximum(model_id, 3)
    death_model, death_theta, death_log_q = jax.jit(_gmm_death, static_argnames=("weights_alpha",))(
        jax.random.PRNGKey(36),
        death_model_id,
        theta,
        data,
        1.0,
    )
    assert jnp.all(death_model == death_model_id - 1)
    assert jnp.all(jnp.isfinite(death_log_q))
    assert jnp.all(jnp.isfinite(gmm_log_prior(death_model, death_theta, data)))


def test_robust_vs_adaptive_transport_kernel_adapts_model_probabilities_and_proposes():
    data = make_robust_vs_data(jnp.eye(6)[:4], jnp.array([1.0, -1.0, 0.5, 2.0]))
    model_id, theta = robust_vs_sample_prior(jax.random.PRNGKey(22), 32, data)
    log_weights = jnp.full((32,), -jnp.log(32.0))
    kernel = robust_vs_adaptive_transport_kernel()
    state = kernel.init_fn(jax.random.PRNGKey(23), jnp.arange(8), data, {})
    state = jax.jit(kernel.adapt_fn)(
        jax.random.PRNGKey(24),
        model_id,
        theta,
        jnp.zeros((32,)),
        jnp.zeros((32,)),
        log_weights,
        0.5,
        data,
        state,
        {"ridge": 1e-3},
    )
    assert state.flow.loc.shape == (8, 6)
    assert jnp.allclose(jnp.sum(jnp.exp(state.log_model_probs)), 1.0)
    prop_model, prop_theta, log_q = jax.jit(robust_vs_adaptive_transport_propose)(
        jax.random.PRNGKey(25),
        model_id,
        theta,
        state,
        {"within_scale": 0.1},
        data,
    )
    assert prop_model.shape == model_id.shape
    assert prop_theta.shape == theta.shape
    assert jnp.all(jnp.isfinite(log_q))


def test_affine_rj_log_ratio_matches_identity_flow_auxiliary_density():
    active_masks = robust_vs_active_masks()
    state = identity_affine_flow_state(jnp.arange(8), active_masks)
    theta = jnp.zeros((1, 6))
    proposed_theta, log_q = affine_rj_propose_to_model(
        jax.random.PRNGKey(16),
        jnp.array([0]),
        theta,
        jnp.array([1]),
        jnp.array([0.0]),
        jnp.array([0.0]),
        state,
    )
    birth_mask = active_masks[1] & ~active_masks[0]
    expected_birth = -jnp.sum(jnp.where(birth_mask, normal_logpdf(proposed_theta[0], 1.0), 0.0))
    assert jnp.allclose(log_q[0], expected_birth)

    theta = jnp.array([[0.0, 1.25, 0.0, 0.0, 0.0, 0.0]])
    proposed_theta, log_q = affine_rj_propose_to_model(
        jax.random.PRNGKey(17),
        jnp.array([1]),
        theta,
        jnp.array([0]),
        jnp.array([0.0]),
        jnp.array([0.0]),
        state,
    )
    death_mask = active_masks[1] & ~active_masks[0]
    expected_death = jnp.sum(jnp.where(death_mask, normal_logpdf(theta[0], 1.0), 0.0))
    assert proposed_theta[0, 1] == 0.0
    assert jnp.allclose(log_q[0], expected_death)


def test_robust_vs_continuous_smc_standard_and_sttmc_are_jittable():
    data = make_robust_vs_data(jnp.eye(6)[:4], jnp.array([1.0, -1.0, 0.5, 2.0]))
    temps = jnp.array([0.0, 0.5, 1.0])
    model_ids = jnp.arange(8)
    run = jax.jit(
        run_continuous_smc,
        static_argnames=(
            "n_particles",
            "sample_prior_fn",
            "log_likelihood_fn",
            "log_prior_fn",
            "mutation_kernel",
            "n_mutations",
            "method",
        ),
    )
    result = run(
        jax.random.PRNGKey(2),
        temps,
        32,
        model_ids,
        data,
        robust_vs_sample_prior,
        robust_vs_log_likelihood,
        robust_vs_log_prior,
        robust_vs_adaptive_transport_kernel(),
        {"within_scale": 0.1, "ridge": 1e-3},
        2,
        1,
    )
    assert result.ess.shape == (3,)
    assert result.model_probs.shape == (3, 8)
    assert result.accept_rate.shape == (3,)
    assert jnp.isfinite(result.log_z)


def test_gmm_continuous_smc_componentwise_kernel_is_jittable():
    data = GMMData(y=jnp.array([-1.0, 0.0, 1.0]), max_components=4)
    temps = jnp.array([0.0, 0.5, 1.0])
    model_ids = jnp.arange(2, 5)
    run = jax.jit(
        run_continuous_smc,
        static_argnames=(
            "n_particles",
            "sample_prior_fn",
            "log_likelihood_fn",
            "log_prior_fn",
            "mutation_kernel",
            "n_mutations",
            "method",
        ),
    )
    result = run(
        jax.random.PRNGKey(21),
        temps,
        32,
        model_ids,
        data,
        gmm_sample_prior,
        gmm_log_likelihood,
        gmm_log_prior,
        gmm_componentwise_birth_death_kernel(),
        {"weights_alpha": 1.0, "imds_alpha": 1.0, "sigma_rw_scale": 1.0},
        2,
        1,
    )
    assert result.ess.shape == (3,)
    assert result.model_probs.shape == (3, 3)
    assert jnp.isfinite(result.log_z)
