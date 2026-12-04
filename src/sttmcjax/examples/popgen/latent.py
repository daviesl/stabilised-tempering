"""Latent-allocation population-genetics mixture domain."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, logsumexp

from sttmcjax.examples.popgen.domain import PopgenData, load_popgen_data


def popgen_latent_param_dim(data: PopgenData) -> int:
    """Return the padded width of Popgen logits and latent allocations.

    The layout is fixed by maximum population count, loci, and individuals."""
    return data.max_components * data.n_loci + data.y.size


def popgen_latent_parts(theta: jnp.ndarray, data: PopgenData) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Unpack padded Popgen latent parameters into logits and allocations.

    The particle leading dimension and saturated inactive coordinates are retained."""
    logit_dim = data.max_components * data.n_loci
    logits = theta[:, :logit_dim].reshape((theta.shape[0], data.max_components, data.n_loci))
    allocations = jnp.rint(theta[:, logit_dim:]).astype(jnp.int32).reshape((theta.shape[0],) + data.y.shape)
    allocations = jnp.clip(allocations, 0, data.max_components - 1)
    return logits, allocations


def popgen_latent_pack(logits: jnp.ndarray, allocations: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Pack Popgen logits and allocations into the common saturated parameter vector.

    Allocations are represented in the floating array but interpreted as integer labels."""
    return jnp.concatenate(
        [
            logits.reshape((logits.shape[0], data.max_components * data.n_loci)),
            allocations.reshape((allocations.shape[0], data.y.size)).astype(logits.dtype),
        ],
        axis=1,
    )


def _log_beta11_logit_prior(logit_p):
    """Evaluate the transformed Beta(1, 1) density on a logit coordinate."""
    return jax.nn.log_sigmoid(logit_p) + jax.nn.log_sigmoid(-logit_p)


def _allele_log_prob(logits: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Evaluate allele log prob."""
    allele_is_two = (data.y == 2)[None, None, :, :, :]
    log_p2 = jax.nn.log_sigmoid(logits)[:, :, None, :, None]
    log_p1 = jax.nn.log_sigmoid(-logits)[:, :, None, :, None]
    return jnp.where(
        allele_is_two,
        log_p2,
        log_p1,
    )


def popgen_latent_log_likelihood(model_id: jnp.ndarray, theta: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Evaluate the complete-data Popgen log likelihood conditional on allocations.

    The computation is vectorised over particles and loci."""
    logits, allocations = popgen_latent_parts(theta, data)
    log_prob = _allele_log_prob(logits, data)

    def one_particle(k, particle_log_prob, particle_z):
        """Evaluate the enclosing density calculation for one particle."""
        gathered = jnp.take_along_axis(particle_log_prob, particle_z[None, :, :, :], axis=0)[0]
        valid = particle_z < k
        return jnp.where(jnp.all(valid), jnp.sum(gathered), -jnp.inf)

    return jax.vmap(one_particle)(model_id, log_prob, allocations)


def popgen_latent_log_prior(model_id: jnp.ndarray, theta: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Evaluate model, allele-frequency, and allocation priors for latent Popgen particles.

    Inactive logits and invalid allocations receive no finite target density."""
    logits, allocations = popgen_latent_parts(theta, data)
    component_idx = jnp.arange(data.max_components)
    n_allocation_sites = data.y.size
    log_model_prior = -jnp.log(jnp.asarray(data.max_components, dtype=theta.dtype))

    def one_particle(k, particle_logits, particle_z):
        """Evaluate the enclosing density calculation for one particle."""
        active = component_idx[:, None] < k
        log_theta_prior = jnp.sum(jnp.where(active, _log_beta11_logit_prior(particle_logits), 0.0))
        log_z_prior = -jnp.asarray(n_allocation_sites, dtype=theta.dtype) * jnp.log(k.astype(theta.dtype))
        log_label_symmetry = gammaln(k.astype(theta.dtype) + 1.0)
        valid = jnp.all(particle_z < k)
        return jnp.where(valid, log_model_prior + log_label_symmetry + log_theta_prior + log_z_prior, -jnp.inf)

    return jax.vmap(one_particle)(model_id, logits, allocations)


def popgen_latent_log_parameter_prior(model_id: jnp.ndarray, theta: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Conditional latent-popgen proposal density induced by ``sample_prior``.

    The target prior includes the label-symmetry factor used for model evidence
    accounting.  The initial proposal sampler itself draws ordered labels
    directly, so its conditional density excludes both the model prior and that
    symmetry factor.
    """

    logits, allocations = popgen_latent_parts(theta, data)
    component_idx = jnp.arange(data.max_components)
    n_allocation_sites = data.y.size

    def one_particle(k, particle_logits, particle_z):
        """Evaluate the enclosing density calculation for one particle."""
        active = component_idx[:, None] < k
        log_theta_prior = jnp.sum(jnp.where(active, _log_beta11_logit_prior(particle_logits), 0.0))
        log_z_prior = -jnp.asarray(n_allocation_sites, dtype=theta.dtype) * jnp.log(k.astype(theta.dtype))
        valid = jnp.all(particle_z < k)
        return jnp.where(valid, log_theta_prior + log_z_prior, -jnp.inf)

    return jax.vmap(one_particle)(model_id, logits, allocations)


def popgen_latent_log_uniform_model_initial(
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    data: PopgenData,
) -> jnp.ndarray:
    """Log density of the uniform-model initial distribution.

    The final unnormalised prior includes the model-specific label-symmetry
    factor ``k!``.  The initial sampler draws ``k`` uniformly and therefore
    excludes that factor.
    """

    log_model_initial = -jnp.log(jnp.asarray(data.max_components, dtype=theta.dtype))
    return log_model_initial + popgen_latent_log_parameter_prior(model_id, theta, data)


def popgen_latent_sample_prior_for_model_ids(key: jax.Array, model_id: jnp.ndarray, data: PopgenData) -> jnp.ndarray:
    """Draw latent Popgen states conditional on supplied population counts.

    Allele-frequency logits and categorical allocations are returned in padded packed form."""

    key_param, key_z = jax.random.split(key)
    n_particles = model_id.shape[0]
    uniform = jax.random.uniform(
        key_param,
        (n_particles, data.max_components, data.n_loci),
        minval=1.0e-4,
        maxval=1.0 - 1.0e-4,
    )
    logits = jnp.log(uniform) - jnp.log1p(-uniform)
    raw_z = jax.random.uniform(key_z, (n_particles,) + data.y.shape)
    allocations = jnp.floor(raw_z * model_id[:, None, None, None]).astype(jnp.int32)
    return popgen_latent_pack(logits, allocations, data)


def popgen_latent_sample_prior(
    key: jax.Array,
    n_particles: int,
    data: PopgenData,
    min_components: int = 1,
    max_components: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw population counts uniformly over a configured range and sample latent states.

    Return model identifiers and packed fixed-width parameters."""
    if max_components is None:
        max_components = data.max_components
    key_model, key_param = jax.random.split(key)
    model_id = jax.random.randint(key_model, (n_particles,), min_components, max_components + 1)
    theta = popgen_latent_sample_prior_for_model_ids(key_param, model_id, data)
    return model_id, theta


def popgen_latent_z_log_conditional(
    logits: jnp.ndarray,
    model_id: jnp.ndarray,
    beta: float,
    data: PopgenData,
) -> jnp.ndarray:
    """Compute categorical log probabilities for latent allocations.

    Probabilities combine the population weights and tempered genotype likelihood at ``beta``."""
    log_prob = _allele_log_prob(logits, data)
    beta = jnp.asarray(beta, dtype=logits.dtype)
    beta = jnp.reshape(beta, (-1, 1, 1, 1, 1)) if beta.ndim > 0 else beta
    component_idx = jnp.arange(data.max_components)
    active = component_idx[None, :, None, None, None] < model_id[:, None, None, None, None]
    log_prob = jnp.where(active, beta * log_prob, -jnp.inf)
    return log_prob - logsumexp(log_prob, axis=1, keepdims=True)


def popgen_latent_sample_z_conditional(
    key: jax.Array,
    logits: jnp.ndarray,
    model_id: jnp.ndarray,
    beta: float,
    data: PopgenData,
) -> jnp.ndarray:
    """Sample all latent allocations from their tempered categorical conditional.

    The output has one population label per individual and particle."""
    log_cond = popgen_latent_z_log_conditional(logits, model_id, beta, data)
    flat = jnp.moveaxis(log_cond, 1, -1).reshape((-1, data.max_components))
    sampled = jax.random.categorical(key, flat).reshape((logits.shape[0],) + data.y.shape)
    return sampled.astype(jnp.int32)


def popgen_latent_log_z_conditional_density(
    allocations: jnp.ndarray,
    logits: jnp.ndarray,
    model_id: jnp.ndarray,
    beta: float,
    data: PopgenData,
) -> jnp.ndarray:
    """Evaluate the tempered conditional log density of supplied allocations.

    The density is summed over individuals for each particle."""
    log_cond = popgen_latent_z_log_conditional(logits, model_id, beta, data)
    selected = jnp.take_along_axis(log_cond, allocations[:, None, :, :, :], axis=1)[:, 0]
    return jnp.sum(selected, axis=(1, 2, 3))


def popgen_latent_sample_logits_conditional(
    key: jax.Array,
    allocations: jnp.ndarray,
    model_id: jnp.ndarray,
    beta: float,
    data: PopgenData,
) -> jnp.ndarray:
    """Sample allele-frequency logits from their conjugate tempered conditionals.

    Only populations active in each model are updated."""
    beta = jnp.asarray(beta)
    beta = jnp.reshape(beta, (-1, 1, 1)) if beta.ndim > 0 else beta
    y_two = (data.y == 2)[None, None, :, :, :]
    component_idx = jnp.arange(data.max_components)
    active = component_idx[None, :, None] < model_id[:, None, None]
    z_component = allocations[:, None, :, :, :] == component_idx[None, :, None, None, None]
    count_two = jnp.sum(jnp.where(z_component & y_two, 1.0, 0.0), axis=(2, 4))
    count_one = jnp.sum(jnp.where(z_component & ~y_two, 1.0, 0.0), axis=(2, 4))
    alpha = 1.0 + beta * count_two
    beta_param = 1.0 + beta * count_one
    p = jax.random.beta(key, alpha, beta_param)
    p = jnp.clip(p, 1.0e-4, 1.0 - 1.0e-4)
    logits = jnp.log(p) - jnp.log1p(-p)
    return jnp.where(active, logits, 0.0)


__all__ = [
    "PopgenData",
    "load_popgen_data",
    "popgen_latent_log_likelihood",
    "popgen_latent_log_parameter_prior",
    "popgen_latent_log_prior",
    "popgen_latent_param_dim",
    "popgen_latent_parts",
    "popgen_latent_pack",
    "popgen_latent_sample_logits_conditional",
    "popgen_latent_sample_prior_for_model_ids",
    "popgen_latent_sample_prior",
    "popgen_latent_sample_z_conditional",
    "popgen_latent_log_z_conditional_density",
]
