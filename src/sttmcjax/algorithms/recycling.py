"""Online evidence recycling archive estimators and caches."""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


def _recycled_model_log_ratio(
    archive_model_id,
    archive_base_log_density_ratio,
    archive_log_weights,
    archive_temperatures,
    archive_model_log_z,
    archive_mask,
    gamma_prev,
    beta,
    model_ids,
    lower_model_log_z=None,
    estimator: str = "ratio_of_estimators",
):
    """Estimate model-wise power-posterior increments from historical particles.

    The estimator uses a mixture of archived populations,
    specialised to the model-conditional power posterior path.  It is used only
    for estimating model-wise tangent ratios; it does not add particles to the
    active SMC population.
    """

    direct = estimator in {"direct", "direct_control_variate"}
    if direct and lower_model_log_z is None:
        raise ValueError("direct recycled ratios require lower_model_log_z")
    archive_mask = jnp.asarray(archive_mask, dtype=bool)
    flat_model_id = archive_model_id.reshape((-1,))
    flat_base = archive_base_log_density_ratio.reshape((-1,))
    flat_source_valid = jnp.repeat(archive_mask, archive_model_id.shape[1])

    def one_model(model_index, model_value):
        """Evaluate the recycled ratio and effective sample size for one model."""
        model_component_counts = jnp.sum(
            (archive_model_id == model_value) & archive_mask[:, None],
            axis=1,
        )
        component_valid = (
            archive_mask & (model_component_counts > 0) & jnp.isfinite(archive_model_log_z[:, model_index])
        )
        n_components = jnp.sum(component_valid)
        log_component_weight = -jnp.log(jnp.maximum(n_components, 1).astype(flat_base.dtype))
        model_particle_mask = archive_model_id == model_value
        component_log_weight = logsumexp(
            jnp.where(model_particle_mask, archive_log_weights, -jnp.inf),
            axis=1,
        )
        conditional_log_weight = jnp.where(
            model_particle_mask,
            archive_log_weights - component_log_weight[:, None],
            -jnp.inf,
        )
        source_log_weight = log_component_weight + conditional_log_weight.reshape((-1,))

        def accumulate_log_mixture(current, component_input):
            """Add one valid archive component to the model-conditional log-mixture density."""
            component_temperature, component_log_z, valid = component_input
            component_term = log_component_weight + component_temperature * flat_base - component_log_z
            component_term = jnp.where(valid, component_term, -jnp.inf)
            return jnp.logaddexp(current, component_term), None

        log_mixture_density, _ = jax.lax.scan(
            accumulate_log_mixture,
            jnp.full_like(flat_base, -jnp.inf),
            (archive_temperatures, archive_model_log_z[:, model_index], component_valid),
        )
        particle_valid = flat_source_valid & (flat_model_id == model_value) & jnp.isfinite(log_mixture_density)
        log_w_prev = source_log_weight + gamma_prev * flat_base - log_mixture_density
        log_w_beta = source_log_weight + beta * flat_base - log_mixture_density
        log_w_prev = jnp.where(particle_valid, log_w_prev, -jnp.inf)
        log_w_beta = jnp.where(particle_valid, log_w_beta, -jnp.inf)
        log_sum_prev = logsumexp(log_w_prev)
        log_sum_beta = logsumexp(log_w_beta)
        log_ratio = log_sum_beta - log_sum_prev
        log_ess_weights = log_w_prev
        if direct:
            log_ratio = log_sum_beta - lower_model_log_z[model_index]
            log_ess_weights = log_w_beta
        if estimator == "direct_control_variate":
            direct_upper = jnp.exp(log_sum_beta - lower_model_log_z[model_index])
            direct_lower = jnp.exp(log_sum_prev - lower_model_log_z[model_index])
            centred_ratio = 1.0 + direct_upper - direct_lower
            log_ratio = jnp.where(
                centred_ratio > 0.0,
                jnp.log(jnp.maximum(centred_ratio, jnp.finfo(centred_ratio.dtype).tiny)),
                -jnp.inf,
            )
        log_ess_sum = logsumexp(log_ess_weights)
        log_ess_sum_sq = logsumexp(2.0 * log_ess_weights)
        ess = jnp.exp(2.0 * log_ess_sum - log_ess_sum_sq)
        valid = (n_components > 0) & jnp.isfinite(log_ratio) & jnp.isfinite(log_ess_sum)
        return (
            jnp.where(valid, log_ratio, -jnp.inf),
            jnp.where(valid, ess, 0.0),
        )

    model_indices = jnp.arange(model_ids.shape[0])
    return jax.vmap(one_model)(model_indices, model_ids)


def _initial_recycling_log_denominator(
    archive_model_id,
    archive_base_log_density_ratio,
    archive_temperatures,
    archive_model_log_z,
    archive_mask,
    model_ids,
):
    """Initial full-history OER mixture denominator cache.

    The cache omits the common archive-component averaging constant, which
    cancels in the OER self-normalised ratio.
    """

    active_counts = jnp.sum(archive_model_id[0][None, :] == model_ids[:, None], axis=1)
    valid_model = (archive_mask[0]) & (active_counts > 0) & jnp.isfinite(archive_model_log_z[0, :])
    valid_position = archive_mask[None, :, None]
    initial_term = (
        archive_temperatures[0] * archive_base_log_density_ratio[None, :, :] - archive_model_log_z[0, :, None, None]
    )
    return jnp.where(
        valid_model[:, None, None] & valid_position,
        initial_term,
        jnp.full(
            (model_ids.shape[0], archive_model_id.shape[0], archive_model_id.shape[1]),
            -jnp.inf,
            dtype=archive_base_log_density_ratio.dtype,
        ),
    )


def _update_recycling_log_denominator(
    archive_model_id,
    archive_base_log_density_ratio,
    archive_temperatures,
    archive_model_log_z,
    archive_mask,
    archive_log_denominator,
    archive_slot,
    model_ids,
):
    """Incrementally update the full-history OER mixture denominator cache."""

    component_counts = jnp.sum(archive_model_id[None, :, :] == model_ids[:, None, None], axis=2)
    component_valid = archive_mask[None, :] & (component_counts > 0) & jnp.isfinite(archive_model_log_z.T)

    slot_log_z = archive_model_log_z[archive_slot, :]
    slot_valid = component_valid[:, archive_slot]
    slot_temperature = archive_temperatures[archive_slot]
    new_component_term = slot_temperature * archive_base_log_density_ratio[None, :, :] - slot_log_z[:, None, None]
    new_component_term = jnp.where(
        slot_valid[:, None, None] & archive_mask[None, :, None],
        new_component_term,
        -jnp.inf,
    )
    updated = jnp.logaddexp(archive_log_denominator, new_component_term)

    new_base = archive_base_log_density_ratio[archive_slot, :]

    def add_component(current, component_input):
        """Add one valid archive component to the cached OER denominator."""
        component_temperature, component_log_z, valid = component_input
        term = component_temperature * new_base[None, :] - component_log_z[:, None]
        term = jnp.where(valid[:, None], term, -jnp.inf)
        return jnp.logaddexp(current, term), None

    new_slot_denominator, _ = jax.lax.scan(
        add_component,
        jnp.full((model_ids.shape[0], archive_model_id.shape[1]), -jnp.inf, dtype=archive_base_log_density_ratio.dtype),
        (archive_temperatures, archive_model_log_z, component_valid.T),
    )
    return updated.at[:, archive_slot, :].set(new_slot_denominator)


def _recycled_model_log_ratio_from_cache(
    archive_model_id,
    archive_base_log_density_ratio,
    archive_log_weights,
    archive_mask,
    archive_log_denominator,
    gamma_prev,
    beta,
    model_ids,
    lower_model_log_z=None,
    estimator: str = "ratio_of_estimators",
):
    """Estimate OER model-wise increments using a cached mixture denominator."""

    direct = estimator in {"direct", "direct_control_variate"}
    if direct and lower_model_log_z is None:
        raise ValueError("direct recycled ratios require lower_model_log_z")

    flat_model_id = archive_model_id.reshape((-1,))
    flat_base = archive_base_log_density_ratio.reshape((-1,))
    flat_archive_log_weights = archive_log_weights.reshape((-1,))
    flat_denominator = archive_log_denominator.reshape((model_ids.shape[0], -1))
    flat_source_valid = jnp.repeat(jnp.asarray(archive_mask, dtype=bool), archive_model_id.shape[1])

    def one_model(model_index, model_value):
        """Evaluate the recycled ratio and effective sample size for one model."""
        model_particle_mask = archive_model_id == model_value
        component_log_weight = logsumexp(
            jnp.where(model_particle_mask, archive_log_weights, -jnp.inf),
            axis=1,
        )
        source_log_weight = jnp.where(
            model_particle_mask.reshape((-1,)),
            flat_archive_log_weights - jnp.repeat(component_log_weight, archive_model_id.shape[1]),
            -jnp.inf,
        )
        log_mixture_density = flat_denominator[model_index]
        particle_valid = flat_source_valid & (flat_model_id == model_value) & jnp.isfinite(log_mixture_density)
        log_w_prev = source_log_weight + gamma_prev * flat_base - log_mixture_density
        log_w_beta = source_log_weight + beta * flat_base - log_mixture_density
        log_w_prev = jnp.where(particle_valid, log_w_prev, -jnp.inf)
        log_w_beta = jnp.where(particle_valid, log_w_beta, -jnp.inf)
        log_sum_prev = logsumexp(log_w_prev)
        log_sum_beta = logsumexp(log_w_beta)
        log_ratio = log_sum_beta - log_sum_prev
        log_ess_weights = log_w_prev
        if direct:
            log_ratio = log_sum_beta - lower_model_log_z[model_index]
            log_ess_weights = log_w_beta
        if estimator == "direct_control_variate":
            direct_upper = jnp.exp(log_sum_beta - lower_model_log_z[model_index])
            direct_lower = jnp.exp(log_sum_prev - lower_model_log_z[model_index])
            centred_ratio = 1.0 + direct_upper - direct_lower
            log_ratio = jnp.where(
                centred_ratio > 0.0,
                jnp.log(jnp.maximum(centred_ratio, jnp.finfo(centred_ratio.dtype).tiny)),
                -jnp.inf,
            )
        log_ess_sum = logsumexp(log_ess_weights)
        log_ess_sum_sq = logsumexp(2.0 * log_ess_weights)
        ess = jnp.exp(2.0 * log_ess_sum - log_ess_sum_sq)
        valid = jnp.isfinite(log_ratio) & jnp.isfinite(log_ess_sum)
        return (
            jnp.where(valid, log_ratio, -jnp.inf),
            jnp.where(valid, ess, 0.0),
        )

    model_indices = jnp.arange(model_ids.shape[0])
    return jax.vmap(one_model)(model_indices, model_ids)
