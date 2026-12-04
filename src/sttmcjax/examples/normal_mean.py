"""Fit a spike-and-slab normal mean; run with python -m sttmcjax.examples.normal_mean."""

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from sttmcjax import configure_jax
from sttmcjax.algorithms import FixedSchedule, ModelSpec, MutationKernel, SMCConfig, SMCMethod, run_smc


def sample_initial(key, n_particles, data):
    """Draw from the joint prior: equal model odds, point mass or N(0,1) mean."""
    model_key, mean_key = jax.random.split(key)
    model = jax.random.randint(model_key, (n_particles,), 0, 2)
    mean = jnp.where(model == 1, jax.random.normal(mean_key, model.shape), 0.0)
    return model, mean[:, None]


def log_prior(model, theta, data):
    """Only the slab model has a continuous parameter; zero is padding for the spike."""
    return -jnp.log(2.0) + jnp.where(model == 1, norm.logpdf(theta[:, 0]), 0.0)


def log_likelihood(model, theta, data):
    """Evaluate the N(mean,1) observation density for each particle."""
    return norm.logpdf(data, loc=jnp.where(model == 1, theta[:, 0], 0.0))


def propose(key, model, theta, state, options, data):
    """Independently propose from the joint prior, allowing moves between dimensions."""
    new_model, new_theta = sample_initial(key, model.size, data)
    log_reverse_minus_forward = log_prior(model, theta, data) - log_prior(new_model, new_theta, data)
    return new_model, new_theta, log_reverse_minus_forward


def fit(observation=2.0, *, n_particles=4000, seed=42):
    """Fit the two models and return estimated and analytic endpoint probabilities."""
    model = ModelSpec(jnp.arange(2), observation, sample_initial, log_prior, log_likelihood, log_prior)
    result, _ = run_smc(
        jax.random.key(seed), model, MutationKernel.stateless("prior_refresh", propose),
        SMCConfig(n_particles, n_mutations=2, method=SMCMethod.TANGENT),
        FixedSchedule(jnp.linspace(0.0, 1.0, 17)),
    )
    # Integrating the N(0,1) slab against N(y;mean,1) gives N(y;0,2).
    exact = jax.nn.softmax(norm.logpdf(observation, scale=jnp.sqrt(jnp.array([1.0, 2.0]))))
    return result.core.model_probs[-1], exact


if __name__ == "__main__":
    configure_jax(enable_x64=True)
    estimate, exact = fit()
    print("P(model | y), ordered [spike, slab]")
    print("SMC:  ", estimate)
    print("Exact:", exact)
