import jax
import jax.numpy as jnp
import numpy as np

from sttmcjax.examples.factor_analysis.kernels import (
    factor_analysis_affine_kernel,
    factor_analysis_affine_state_adapt,
)
from sttmcjax.examples.factor_analysis.domain import (
    MAX_FACTORS,
    N_LOADING_PARAMS,
    PARAM_DIM,
    factor_analysis_loading_matrix,
    factor_analysis_log_likelihood,
    factor_analysis_log_prior,
    factor_analysis_sample_prior,
    factor_analysis_sample_fixed_model_prior,
    make_factor_analysis_data,
)


def test_factor_analysis_likelihood_matches_direct_gaussian_calculation():
    y = jnp.asarray(
        [
            [0.2, -0.4, 0.1, 0.7, -0.3, 0.5],
            [-0.1, 0.3, 0.8, -0.2, 0.4, -0.6],
        ],
        dtype=jnp.float64,
    )
    data = make_factor_analysis_data(y)
    model_id = jnp.arange(1, MAX_FACTORS + 1, dtype=jnp.int32)
    theta = jnp.zeros((MAX_FACTORS, PARAM_DIM), dtype=jnp.float64)
    theta = theta.at[:, N_LOADING_PARAMS:].set(jnp.log(0.7))
    theta = theta.at[0, 1:6].set(jnp.asarray([0.2, -0.1, 0.3, 0.4, -0.2]))
    theta = theta.at[1, 1:11].set(jnp.linspace(-0.25, 0.3, 10))
    theta = theta.at[2, 1:15].set(jnp.linspace(-0.25, 0.3, 14))
    theta = theta.at[3, 1:18].set(jnp.linspace(-0.25, 0.3, 17))

    actual = np.asarray(factor_analysis_log_likelihood(model_id, theta, data))
    loadings = np.asarray(factor_analysis_loading_matrix(model_id, theta, data))
    expected = []
    for particle in range(MAX_FACTORS):
        covariance = loadings[particle] @ loadings[particle].T + 0.7 * np.eye(6)
        sign, log_det = np.linalg.slogdet(covariance)
        assert sign == 1.0
        quadratic = np.einsum("ni,ij,nj->", np.asarray(y), np.linalg.inv(covariance), np.asarray(y))
        expected.append(-0.5 * (y.shape[0] * (6 * np.log(2.0 * np.pi) + log_det) + quadratic))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_factor_analysis_prior_samples_have_correct_active_coordinates():
    data = make_factor_analysis_data(jnp.zeros((4, 6), dtype=jnp.float64))
    model_id, theta = factor_analysis_sample_prior(jax.random.PRNGKey(7), 200, data)
    assert set(np.asarray(model_id).tolist()) == {1, 2, 3, 4}
    assert bool(jnp.all(theta[model_id == 1, 6:N_LOADING_PARAMS] == 0.0))
    assert bool(jnp.all(theta[model_id == 2, 11:N_LOADING_PARAMS] == 0.0))
    assert bool(jnp.all(theta[model_id == 3, 15:N_LOADING_PARAMS] == 0.0))
    assert bool(jnp.all(jnp.isfinite(factor_analysis_log_prior(model_id, theta, data))))
    assert bool(jnp.all(jnp.isfinite(factor_analysis_log_likelihood(model_id, theta, data))))


def test_factor_analysis_respects_configured_model_subset():
    data = make_factor_analysis_data(
        jnp.zeros((4, 6), dtype=jnp.float64),
        jnp.asarray([1, 2, 3], dtype=jnp.int32),
    )
    model_id, theta = factor_analysis_sample_prior(jax.random.PRNGKey(17), 200, data)
    assert set(np.asarray(model_id).tolist()) == {1, 2, 3}
    kernel = factor_analysis_affine_kernel()
    state = kernel.init_fn(jax.random.PRNGKey(18), data.model_ids, data, {})
    proposed_model, _, _ = kernel.propose_fn(
        jax.random.PRNGKey(19),
        model_id,
        theta,
        state,
        {"toggle_prob": 1.0},
        data,
    )
    assert set(np.asarray(proposed_model).tolist()).issubset({1, 2, 3})


def test_factor_analysis_fixed_model_prior_samples_requested_model():
    data = make_factor_analysis_data(jnp.zeros((4, 6), dtype=jnp.float64))
    for model in range(1, MAX_FACTORS + 1):
        model_id, theta = factor_analysis_sample_fixed_model_prior(jax.random.PRNGKey(model), 20, data, model)
        assert bool(jnp.all(model_id == model))
        assert bool(jnp.all(theta[:, ~data.active_masks[model]] == 0.0))
        assert bool(jnp.all(jnp.isfinite(factor_analysis_log_prior(model_id, theta, data))))


def test_factor_analysis_affine_rj_proposal_is_finite_and_toggles_models():
    data = make_factor_analysis_data(jnp.zeros((4, 6), dtype=jnp.float64))
    model_id, theta = factor_analysis_sample_prior(jax.random.PRNGKey(3), 16, data)
    kernel = factor_analysis_affine_kernel()
    model_ids = jnp.arange(1, MAX_FACTORS + 1, dtype=jnp.int32)
    state = kernel.init_fn(jax.random.PRNGKey(4), model_ids, data, {})
    proposed_model, proposed_theta, log_q = kernel.propose_fn(
        jax.random.PRNGKey(5),
        model_id,
        theta,
        state,
        {"toggle_prob": 1.0},
        data,
    )
    assert bool(jnp.all(proposed_model != model_id))
    assert set(np.asarray(proposed_model).tolist()).issubset({1, 2, 3, 4})
    assert bool(jnp.all(jnp.isfinite(proposed_theta)))
    assert bool(jnp.all(jnp.isfinite(log_q)))


def test_factor_analysis_affine_adaptation_retains_flow_for_missing_model():
    data = make_factor_analysis_data(jnp.zeros((4, 6), dtype=jnp.float64))
    kernel = factor_analysis_affine_kernel()
    model_ids = jnp.arange(1, MAX_FACTORS + 1, dtype=jnp.int32)
    state = kernel.init_fn(jax.random.PRNGKey(4), model_ids, data, {})
    model_id, theta = factor_analysis_sample_prior(jax.random.PRNGKey(8), 100, data)
    model_id = jnp.full_like(model_id, 1)
    theta = theta * data.active_masks[model_id]
    adapted = factor_analysis_affine_state_adapt(
        jax.random.PRNGKey(9),
        model_id,
        theta,
        jnp.zeros((100,)),
        jnp.zeros((100,)),
        jnp.full((100,), -jnp.log(100.0)),
        0.5,
        data,
        state,
        {"flow_min_conditional_ess_factor": 2.0},
    )
    np.testing.assert_allclose(np.asarray(adapted.loc[1:]), np.asarray(state.loc[1:]))
    np.testing.assert_allclose(np.asarray(adapted.chol[1:]), np.asarray(state.chol[1:]))
    assert not np.allclose(np.asarray(adapted.loc[0]), np.asarray(state.loc[0]))
