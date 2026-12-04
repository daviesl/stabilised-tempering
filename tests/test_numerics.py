import jax
import jax.numpy as jnp

from sttmcjax.algorithms import sigmoid_temperature_schedule, systematic_resample
from sttmcjax.diagnostics import ess_from_log_weights, model_counts, model_probabilities


def test_weight_diagnostics_are_jittable():
    log_w = jnp.log(jnp.array([0.2, 0.3, 0.5]))
    assert jnp.allclose(jax.jit(ess_from_log_weights)(log_w), 1.0 / jnp.sum(jnp.exp(log_w) ** 2))


def test_model_probabilities_and_counts():
    model_id = jnp.array([0, 1, 1, 2])
    log_w = jnp.log(jnp.array([0.1, 0.2, 0.3, 0.4]))
    model_ids = jnp.array([0, 1, 2])
    assert jnp.allclose(model_probabilities(model_id, log_w, model_ids), jnp.array([0.1, 0.5, 0.4]))
    assert jnp.all(model_counts(model_id, model_ids) == jnp.array([1, 2, 1]))


def test_systematic_resample_shape_and_range():
    idx = jax.jit(systematic_resample)(jax.random.PRNGKey(0), jnp.array([0.1, 0.2, 0.7]))
    assert idx.shape == (3,)
    assert jnp.all((idx >= 0) & (idx < 3))


def test_sigmoid_schedule_endpoints():
    temps = sigmoid_temperature_schedule(5)
    assert temps[0] == 0.0
    assert temps[-1] == 1.0
    assert jnp.all(temps[1:] >= temps[:-1])
