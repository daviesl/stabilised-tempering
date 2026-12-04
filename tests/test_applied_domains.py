import jax
import jax.numpy as jnp
from math import lgamma
import numpy as np
import subprocess
import sys

from sttmcjax.examples.gmm.domain import (
    GMMData,
    gmm_active_simplex_log_jac_det,
    gmm_log_likelihood,
    gmm_log_prior,
    gmm_param_dim,
    gmm_sample_prior,
    simplex_backward,
    simplex_forward,
)
from sttmcjax.examples.robust_vs.domain import make_robust_vs_data, robust_vs_log_likelihood, robust_vs_sample_prior


def _reference_simplex_backward(raw):
    full = np.concatenate([raw, -np.sum(raw, keepdims=True)])
    shifted = np.exp(full - np.max(full))
    return shifted / np.sum(shifted)


def _reference_log_jac_det(raw):
    n_dim = raw.shape[-1] + 1
    total = np.sum(raw, keepdims=True)
    expanded = np.concatenate([raw + total, np.zeros_like(total)])
    return float(np.log(n_dim) + n_dim * total[0] - n_dim * np.log(np.sum(np.exp(expanded))))


def _reference_gmm_log_likelihood(model_id, theta, y, max_components):
    out = []
    for k, row in zip(np.asarray(model_id), np.asarray(theta), strict=True):
        w_raw = row[: k - 1]
        imd_raw = row[max_components - 1 : max_components - 1 + k]
        log_sigma = row[2 * max_components - 1 : 2 * max_components - 1 + k]
        weights = _reference_simplex_backward(w_raw)
        imds = _reference_simplex_backward(imd_raw)
        cumulative = np.cumsum(imds[:-1]) * (1.0 - 2e-15) + 1e-15
        means = 10.0 * np.sqrt(np.pi / 8.0) * (np.log(cumulative) - np.log1p(-cumulative))
        sigma = np.exp(log_sigma)
        z = (np.asarray(y)[:, None] - means[None, :]) / sigma[None, :]
        log_component = -0.5 * np.log(2.0 * np.pi) - log_sigma[None, :] - 0.5 * z**2 + np.log(weights)[None, :]
        row_max = np.max(log_component, axis=1)
        out.append(float(np.sum(row_max + np.log(np.sum(np.exp(log_component - row_max[:, None]), axis=1)))))
    return np.asarray(out)


def _reference_gmm_log_prior(model_id, theta, max_components):
    out = []
    log_model_prior = -np.log(max_components - 1.0)
    for k, row in zip(np.asarray(model_id), np.asarray(theta), strict=True):
        w_raw = row[: k - 1]
        imd_raw = row[max_components - 1 : max_components - 1 + k]
        log_sigma = row[2 * max_components - 1 : 2 * max_components - 1 + k]
        sigma = np.exp(log_sigma)
        log_halfnormal = np.log(2.0) - 0.5 * np.log(2.0 * np.pi) - np.log(10.0) - 0.5 * (sigma / 10.0) ** 2 + log_sigma
        dirichlet_constants = lgamma(k) + lgamma(k + 1)
        out.append(
            log_model_prior
            + dirichlet_constants
            + _reference_log_jac_det(w_raw)
            + _reference_log_jac_det(imd_raw)
            + float(np.sum(log_halfnormal))
        )
    return np.asarray(out)


def test_robust_vs_likelihood_and_prior_sampler_are_jittable():
    x = jnp.eye(6)[:4]
    y = jnp.array([1.0, -1.0, 0.5, 2.0])
    data = make_robust_vs_data(x, y)
    model_id, theta = robust_vs_sample_prior(jax.random.PRNGKey(0), 8, data)
    llh = jax.jit(robust_vs_log_likelihood)(model_id, theta, data)
    assert llh.shape == (8,)
    assert jnp.all(jnp.isfinite(llh))


def test_simplex_transform_roundtrip():
    simplex = jnp.array([0.2, 0.3, 0.5])
    assert jnp.allclose(simplex_backward(simplex_forward(simplex)), simplex)


def test_gmm_likelihood_is_jittable():
    data = GMMData(y=jnp.array([-1.0, 0.0, 1.0]), max_components=4)
    theta = jnp.zeros((2, gmm_param_dim(4)))
    model_id = jnp.array([2, 3])
    llh = jax.jit(gmm_log_likelihood)(model_id, theta, data)
    assert llh.shape == (2,)
    assert jnp.all(jnp.isfinite(llh))


def test_gmm_prior_sampler_has_finite_prior_density():
    data = GMMData(y=jnp.array([-1.0, 0.0, 1.0]), max_components=4)
    model_id, theta = gmm_sample_prior(jax.random.PRNGKey(1), 16, data)
    log_prior = jax.jit(gmm_log_prior)(model_id, theta, data)
    assert theta.shape == (16, gmm_param_dim(4))
    assert jnp.all(jnp.isfinite(log_prior))


def test_gmm_target_matches_reference_formulas():
    data = GMMData(y=jnp.array([-2.0, -0.5, 0.25, 1.5]), max_components=4)
    theta = jnp.zeros((2, gmm_param_dim(4)))
    theta = theta.at[0, :1].set(jnp.array([0.4]))
    theta = theta.at[0, 3:5].set(jnp.array([-0.3, 0.2]))
    theta = theta.at[0, 7:9].set(jnp.array([0.1, -0.4]))
    theta = theta.at[1, :2].set(jnp.array([0.2, -0.5]))
    theta = theta.at[1, 3:6].set(jnp.array([0.1, -0.4, 0.25]))
    theta = theta.at[1, 7:10].set(jnp.array([-0.2, 0.3, 0.05]))
    model_id = jnp.array([2, 3])

    llh = np.asarray(gmm_log_likelihood(model_id, theta, data))
    prior = np.asarray(gmm_log_prior(model_id, theta, data))
    assert np.allclose(llh, _reference_gmm_log_likelihood(model_id, theta, data.y, data.max_components), rtol=1e-6)
    assert np.allclose(prior, _reference_gmm_log_prior(model_id, theta, data.max_components), rtol=1e-6)


def test_gmm_active_simplex_log_jacobian_matches_target_transform():
    raw = jnp.array([0.2, -0.3, 0.1])
    assert np.allclose(
        float(gmm_active_simplex_log_jac_det(raw, jnp.array(4), 4)),
        _reference_log_jac_det(np.asarray(raw)),
        rtol=1e-6,
    )


def test_popgen_surrogate_generator_writes_minimal_artifacts(tmp_path):
    script = "data/popgen/generate_popgen_surrogate.py"
    subprocess.run(
        [
            sys.executable,
            script,
            "--output-dir",
            str(tmp_path),
            "--seed",
            "77",
            "--individuals",
            "12",
            "--loci",
            "6",
            "--subset-individuals",
            "8",
            "--subset-loci",
            "3",
            "--classes",
            "4",
        ],
        check=True,
    )
    data = np.load(tmp_path / "popgen_surrogate_reduced_50x10.npz")
    assert data["y"].shape == (8, 3, 2)
    assert (tmp_path / "generation_metadata.json").exists()
