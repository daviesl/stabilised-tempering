import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sttmcjax.algorithms.jasra_interacting_smc import (
    extension_transition_matrix,
    product_model_probabilities,
    prior_refresh_extension_proposal,
    resolve_common_support_combine_index,
    run_faithful_continuous_interacting_smc,
)
from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import no_kernel_state_adapt, no_kernel_state_init
from sttmcjax.examples.popgen.domain import (
    PopgenData,
    popgen_log_parameter_prior,
    popgen_log_prior,
    popgen_sample_prior_for_model_ids,
)
from sttmcjax.examples.popgen.latent import (
    popgen_latent_log_parameter_prior,
    popgen_latent_log_prior,
    popgen_latent_sample_prior_for_model_ids,
)
from sttmcjax.experiments.executors import _popgen_restricted_schedules, _restricted_masks_from_schedules


def test_extension_transition_stays_or_moves_within_new_restricted_support():
    transition = extension_transition_matrix(jnp.asarray([True, False, True]), 0.8)
    assert jnp.allclose(jnp.sum(transition, axis=1), jnp.ones(3), atol=1e-12)
    assert jnp.allclose(transition[:, 1], jnp.zeros(3), atol=1e-12)
    assert jnp.allclose(transition[0, 0], 0.8, atol=1e-12)
    assert jnp.allclose(transition[0, 2], 0.2, atol=1e-12)


def test_restricted_masks_from_schedules_use_stepwise_bounds():
    masks = _restricted_masks_from_schedules(
        jnp.asarray([1, 2, 3, 4], dtype=jnp.int32),
        [[(1, (1, 2)), (3, (1, 4))], [(2, (3, 4)), (3, (1, 4))]],
        4,
    )
    expected = np.asarray(
        [
            [[True, True, False, False], [False, False, True, True]],
            [[True, True, False, False], [False, False, True, True]],
            [[True, True, True, True], [False, False, True, True]],
            [[True, True, True, True], [True, True, True, True]],
        ]
    )
    assert np.array_equal(np.asarray(masks), expected)


def test_popgen_delayed_combine_is_after_common_support_boundary():
    model_ids = jnp.arange(1, 8, dtype=jnp.int32)
    masks = _restricted_masks_from_schedules(
        model_ids,
        _popgen_restricted_schedules(7, expand_index=1000),
        1501,
    )

    assert resolve_common_support_combine_index(masks, "auto") == 1001
    assert resolve_common_support_combine_index(masks, 1200) == 1200


def test_combine_boundary_rejects_restricted_or_later_changing_support():
    masks = jnp.asarray(
        [
            [[True, False], [False, True]],
            [[True, True], [True, True]],
            [[True, False], [True, True]],
        ]
    )

    with pytest.raises(ValueError, match="never reach and retain"):
        resolve_common_support_combine_index(masks, "auto")

    persistent_masks = masks.at[2].set(jnp.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="precedes the full common-support boundary at index 1"):
        resolve_common_support_combine_index(persistent_masks, 0)
    assert resolve_common_support_combine_index(persistent_masks, 1) == 1


def test_popgen_conditional_extension_density_excludes_model_prior():
    data = PopgenData(y=jnp.ones((2, 2, 1), dtype=jnp.int32), max_components=3)
    model_id = jnp.asarray([1, 3], dtype=jnp.int32)
    theta = popgen_sample_prior_for_model_ids(jax.random.PRNGKey(22), model_id, data)
    conditional = popgen_log_parameter_prior(model_id, theta, data)
    joint = popgen_log_prior(model_id, theta, data)
    assert jnp.all(jnp.isfinite(conditional))
    assert jnp.allclose(joint - conditional, -jnp.log(3.0), atol=1e-8)


def test_popgen_latent_conditional_extension_density_matches_sampling_convention():
    data = PopgenData(y=jnp.ones((2, 2, 1), dtype=jnp.int32), max_components=3)
    model_id = jnp.asarray([1, 3], dtype=jnp.int32)
    theta = popgen_latent_sample_prior_for_model_ids(jax.random.PRNGKey(23), model_id, data)
    conditional = popgen_latent_log_parameter_prior(model_id, theta, data)
    joint = popgen_latent_log_prior(model_id, theta, data)
    expected_difference = -jnp.log(3.0) + jax.scipy.special.gammaln(model_id.astype(jnp.float64) + 1.0)
    assert jnp.all(jnp.isfinite(conditional))
    assert jnp.allclose(joint - conditional, expected_difference, atol=1e-8)


def _sample_toy_initial(key, n_particles, data, min_model=0, max_model=1):
    del key, data
    model_id = jnp.arange(n_particles, dtype=jnp.int32) % (max_model - min_model + 1) + min_model
    return model_id, jnp.zeros((n_particles, 1), dtype=jnp.float64)


def _sample_toy_theta_for_model_ids(key, model_id, data):
    del key, data
    return jnp.zeros((model_id.shape[0], 1), dtype=jnp.float64)


def _toy_log_likelihood(model_id, theta, data):
    del theta, data
    return jnp.where(model_id == 0, 0.0, jnp.log(4.0))


def _toy_log_prior(model_id, theta, data):
    del model_id, data
    return jnp.full((theta.shape[0],), -jnp.log(2.0), dtype=theta.dtype)


def _toy_log_proposal(model_id, theta, data):
    del model_id, data
    return jnp.zeros((theta.shape[0],), dtype=theta.dtype)


def _toy_model_dependent_log_proposal(model_id, theta, data):
    del theta, data
    return jnp.where(model_id == 0, 0.0, -jnp.log(2.0))


def _toy_within_model_proposal(key, model_id, theta, data, params):
    del key, data, params
    return (
        theta + 1.0,
        jnp.full(model_id.shape, 2.0, dtype=theta.dtype),
        jnp.full(model_id.shape, 3.0, dtype=theta.dtype),
    )


def _toy_identity_propose(key, model_id, theta, state, params, data):
    del key, state, params, data
    return model_id, theta, jnp.zeros((model_id.shape[0],), dtype=theta.dtype)


def _terminal_to_model_one_propose(key, model_id, theta, state, params, data):
    del key, state, data
    proposed_model = jnp.ones_like(model_id) if "final_mutation_phase" in params else model_id
    return proposed_model, theta, jnp.zeros((model_id.shape[0],), dtype=theta.dtype)


def test_prior_refresh_extension_proposal_includes_parameter_density_ratio():
    extension = prior_refresh_extension_proposal(
        _sample_toy_theta_for_model_ids,
        _toy_model_dependent_log_proposal,
    )
    result = extension.propose_fn(
        jax.random.PRNGKey(11),
        jnp.asarray([0, 0], dtype=jnp.int32),
        jnp.zeros((2, 1), dtype=jnp.float64),
        jnp.asarray([True, False]),
        jnp.asarray([True, True]),
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        {"extension_stay_probability": 0.0},
    )
    assert jnp.all(result.proposed_model_id == 1)
    assert jnp.allclose(result.log_forward_density, -jnp.log(2.0))
    assert jnp.allclose(result.log_backward_density, 0.0)


def test_prior_refresh_extension_uses_within_model_proposal_when_model_is_retained():
    extension = prior_refresh_extension_proposal(
        _sample_toy_theta_for_model_ids,
        _toy_log_proposal,
        _toy_within_model_proposal,
    )
    result = extension.propose_fn(
        jax.random.PRNGKey(12),
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.zeros((2, 1), dtype=jnp.float64),
        jnp.asarray([True, True]),
        jnp.asarray([True, True]),
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        {"extension_stay_probability": 1.0},
    )
    assert jnp.array_equal(result.proposed_model_id, jnp.asarray([0, 1]))
    assert jnp.allclose(result.proposed_theta, 1.0)
    assert jnp.allclose(result.log_forward_density, 2.0)
    assert jnp.allclose(result.log_backward_density, 3.0)


def test_prior_refresh_extension_backward_kernel_cancels_model_transition_ratio():
    extension = prior_refresh_extension_proposal(
        _sample_toy_theta_for_model_ids,
        _toy_model_dependent_log_proposal,
        _toy_within_model_proposal,
    )
    n_particles = 256
    result = extension.propose_fn(
        jax.random.PRNGKey(14),
        jnp.zeros((n_particles,), dtype=jnp.int32),
        jnp.zeros((n_particles, 1), dtype=jnp.float64),
        jnp.asarray([True, False]),
        jnp.asarray([True, True]),
        jnp.asarray([0, 1], dtype=jnp.int32),
        None,
        {"extension_stay_probability": 0.8},
    )
    changed = result.proposed_model_id == 1
    assert jnp.any(changed)
    assert jnp.any(~changed)
    assert jnp.allclose(result.log_forward_density[changed], -jnp.log(2.0))
    assert jnp.allclose(result.log_backward_density[changed], 0.0)
    assert jnp.allclose(result.log_forward_density[~changed], 2.0)
    assert jnp.allclose(result.log_backward_density[~changed], 3.0)


def test_faithful_continuous_interacting_smc_uses_extension_interface():
    kernel = MutationKernel(
        name="identity",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=_toy_identity_propose,
    )
    temperatures = jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64)
    restricted_masks = jnp.asarray(
        [
            [[True, False], [False, True]],
            [[True, True], [True, True]],
            [[True, True], [True, True]],
        ]
    )
    extension = prior_refresh_extension_proposal(_sample_toy_theta_for_model_ids, _toy_log_proposal)
    result = run_faithful_continuous_interacting_smc(
        jax.random.PRNGKey(4),
        temperatures,
        n_particles_per_sampler=256,
        model_ids=jnp.asarray([0, 1], dtype=jnp.int32),
        restricted_masks=restricted_masks,
        combine_index=1,
        data=None,
        sample_prior_fn=_sample_toy_initial,
        log_likelihood_fn=_toy_log_likelihood,
        log_prior_fn=_toy_log_prior,
        mutation_kernel=kernel,
        kernel_params={"resample_threshold_fraction": 0.0},
        n_mutations=0,
        extension_proposal=extension,
        extension_params={"extension_stay_probability": 0.5},
    )
    assert result.product_model_id.shape == (256, 2)
    assert result.product_theta.shape == (256, 2, 1)
    assert result.model_probs.shape == (3, 2)
    assert result.component_model_probs.shape == (3, 2, 2)
    assert jnp.isfinite(result.log_z)
    assert jnp.all(result.extension_attempt_rate[1:] >= 0.0)


def test_faithful_continuous_interacting_smc_pairs_product_coordinates_independently():
    kernel = MutationKernel(
        name="identity",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=_toy_identity_propose,
    )
    restricted_masks = jnp.ones((2, 2, 2), dtype=bool)
    extension = prior_refresh_extension_proposal(_sample_toy_theta_for_model_ids, _toy_log_proposal)
    result = run_faithful_continuous_interacting_smc(
        jax.random.PRNGKey(41),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        n_particles_per_sampler=4096,
        model_ids=jnp.asarray([0, 1], dtype=jnp.int32),
        restricted_masks=restricted_masks,
        combine_index=0,
        data=None,
        sample_prior_fn=_sample_toy_initial,
        log_likelihood_fn=_toy_log_likelihood,
        log_prior_fn=_toy_log_prior,
        mutation_kernel=kernel,
        kernel_params={"resample_threshold_fraction": 0.0},
        n_mutations=0,
        extension_proposal=extension,
    )

    assert jnp.allclose(result.model_probs[-1], jnp.asarray([0.2, 0.8]), atol=0.02)


def test_faithful_continuous_interacting_smc_only_uses_extension_when_support_expands():
    kernel = MutationKernel(
        name="identity",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=_toy_identity_propose,
    )
    masks = jnp.asarray(
        [
            [[True, False], [False, True]],
            [[True, False], [False, True]],
            [[True, True], [True, True]],
        ]
    )
    extension = prior_refresh_extension_proposal(_sample_toy_theta_for_model_ids, _toy_log_proposal)
    result = run_faithful_continuous_interacting_smc(
        jax.random.PRNGKey(13),
        jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64),
        n_particles_per_sampler=256,
        model_ids=jnp.asarray([0, 1], dtype=jnp.int32),
        restricted_masks=masks,
        combine_index=2,
        data=None,
        sample_prior_fn=_sample_toy_initial,
        log_likelihood_fn=_toy_log_likelihood,
        log_prior_fn=_toy_log_prior,
        mutation_kernel=kernel,
        kernel_params={"resample_threshold_fraction": 0.0},
        n_mutations=1,
        extension_proposal=extension,
        extension_params={"extension_stay_probability": 0.5},
    )
    assert float(result.extension_attempt_rate[1]) == 0.0
    assert float(result.extension_attempt_rate[2]) > 0.0


def test_faithful_continuous_interacting_smc_records_post_terminal_endpoint():
    kernel = MutationKernel(
        name="terminal_to_model_one",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=_terminal_to_model_one_propose,
    )
    extension = prior_refresh_extension_proposal(_sample_toy_theta_for_model_ids, _toy_log_proposal)
    result = run_faithful_continuous_interacting_smc(
        jax.random.PRNGKey(5),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        n_particles_per_sampler=16,
        model_ids=jnp.asarray([0, 1], dtype=jnp.int32),
        restricted_masks=jnp.ones((2, 2, 2), dtype=bool),
        combine_index=1,
        data=None,
        sample_prior_fn=_sample_toy_initial,
        log_likelihood_fn=_toy_log_likelihood,
        log_prior_fn=_toy_log_prior,
        mutation_kernel=kernel,
        kernel_params={"resample_threshold_fraction": 0.0},
        n_mutations=1,
        extension_proposal=extension,
        final_mutations=1,
    )

    expected_counts = np.bincount(np.asarray(result.product_model_id).reshape(-1), minlength=2)
    expected_probs = product_model_probabilities(
        result.product_model_id,
        result.product_log_weights,
        jnp.asarray([0, 1], dtype=jnp.int32),
    )
    assert np.array_equal(np.asarray(result.model_counts[-1]), expected_counts)
    assert np.allclose(np.asarray(result.model_probs[-1]), np.asarray(expected_probs))
