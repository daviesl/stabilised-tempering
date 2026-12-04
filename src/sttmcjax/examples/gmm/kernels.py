"""Gaussian mixture model mutation kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.mutation import (
    no_kernel_state_adapt,
    no_kernel_state_init,
)
from sttmcjax.examples.gmm.domain import (
    GMMData,
    gmm_active_simplex,
    gmm_active_simplex_forward,
    gmm_active_simplex_log_jac_det,
    gmm_log_halfnormal_logsigma,
)


def _beta_logpdf(x: jnp.ndarray, alpha: float) -> jnp.ndarray:
    """Evaluate beta logpdf."""
    alpha = jnp.asarray(alpha, dtype=x.dtype)
    clipped = jnp.clip(x, 1e-30, 1.0 - 1e-7)
    log_norm = jax.scipy.special.gammaln(2.0 * alpha) - 2.0 * jax.scipy.special.gammaln(alpha)
    return log_norm + (alpha - 1.0) * (jnp.log(clipped) + jnp.log1p(-clipped))


def _insert_value(
    values: jnp.ndarray, index: jnp.ndarray, inserted: jnp.ndarray, active_dim: jnp.ndarray
) -> jnp.ndarray:
    """Insert one scalar into an active prefix while preserving the fixed padded width."""
    coord = jnp.arange(values.shape[1])
    before = coord[None, :] < index[:, None]
    at = coord[None, :] == index[:, None]
    after = (coord[None, :] > index[:, None]) & (coord[None, :] < active_dim[:, None] + 1)
    shifted = jnp.take_along_axis(values, jnp.maximum(coord[None, :] - 1, 0), axis=1)
    out = jnp.where(before, values, 0.0)
    out = jnp.where(at, inserted[:, None], out)
    out = jnp.where(after, shifted, out)
    return jnp.where(coord[None, :] < active_dim[:, None] + 1, out, 0.0)


def _delete_merge(
    values: jnp.ndarray, left_index: jnp.ndarray, right_index: jnp.ndarray, active_dim: jnp.ndarray
) -> jnp.ndarray:
    """Merge adjacent active entries and shift the remaining padded values left."""
    coord = jnp.arange(values.shape[1])
    before = coord[None, :] < left_index[:, None]
    at = coord[None, :] == left_index[:, None]
    after = (coord[None, :] > left_index[:, None]) & (coord[None, :] < active_dim[:, None] - 1)
    shifted = jnp.take_along_axis(values, jnp.minimum(coord[None, :] + 1, values.shape[1] - 1), axis=1)
    left = jnp.take_along_axis(values, left_index[:, None], axis=1)[:, 0]
    right = jnp.take_along_axis(values, right_index[:, None], axis=1)[:, 0]
    out = jnp.where(before, values, 0.0)
    out = jnp.where(at, (left + right)[:, None], out)
    out = jnp.where(after, shifted, out)
    return jnp.where(coord[None, :] < active_dim[:, None] - 1, out, 0.0)


def _delete_value(values: jnp.ndarray, index: jnp.ndarray, active_dim: jnp.ndarray) -> jnp.ndarray:
    """Delete one active entry and shift the remaining padded values left."""
    coord = jnp.arange(values.shape[1])
    before = coord[None, :] < index[:, None]
    after = (coord[None, :] >= index[:, None]) & (coord[None, :] < active_dim[:, None] - 1)
    shifted = jnp.take_along_axis(values, jnp.minimum(coord[None, :] + 1, values.shape[1] - 1), axis=1)
    out = jnp.where(before, values, 0.0)
    out = jnp.where(after, shifted, out)
    return jnp.where(coord[None, :] < active_dim[:, None] - 1, out, 0.0)


def _set_gmm_parts(theta, weight_raw, imd_raw, log_sigma, max_components):
    """Repack transformed component parameters into the padded particle array."""
    theta = theta.at[:, : max_components - 1].set(weight_raw[:, : max_components - 1])
    theta = theta.at[:, max_components - 1 : 2 * max_components - 1].set(imd_raw[:, :max_components])
    start = 2 * max_components - 1
    return theta.at[:, start : start + max_components].set(log_sigma[:, :max_components])


def _gmm_simplex_pair_propose(key, model_id, theta, data, part: str, alpha: float):
    """Generate a gmm simplex pair proposal and its log proposal ratio."""
    max_k = data.max_components
    weight_raw = theta[:, : max_k - 1]
    imd_raw = theta[:, max_k - 1 : 2 * max_k - 1]
    log_sigma = theta[:, 2 * max_k - 1 : 3 * max_k - 1]
    raw = weight_raw if part == "weight" else imd_raw
    active_dim = model_id if part == "weight" else model_id + 1
    max_dim = max_k if part == "weight" else max_k + 1
    simplex = jax.vmap(gmm_active_simplex, in_axes=(0, 0, None))(raw, active_dim, max_dim)
    key_comp, key_beta = jax.random.split(key)
    n_particles = model_id.shape[0]
    comp = jnp.floor(jax.random.uniform(key_comp, (n_particles,)) * (active_dim - 1)).astype(jnp.int32)
    comp = jnp.clip(comp, 0, max_dim - 2)
    u = jax.random.beta(key_beta, alpha, alpha, (n_particles,))
    x1 = jnp.take_along_axis(simplex, comp[:, None], axis=1)[:, 0]
    x2 = jnp.take_along_axis(simplex, (comp + 1)[:, None], axis=1)[:, 0]
    pair = x1 + x2
    old_u = x1 / pair
    proposed = simplex.at[jnp.arange(n_particles), comp].set(u * pair)
    proposed = proposed.at[jnp.arange(n_particles), comp + 1].set((1.0 - u) * pair)
    proposed_raw = jax.vmap(gmm_active_simplex_forward)(proposed, active_dim)
    old_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(raw, active_dim, max_dim)
    new_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(proposed_raw, active_dim, max_dim)
    log_q_ratio = _beta_logpdf(old_u, alpha) - _beta_logpdf(u, alpha) + old_ld - new_ld
    if part == "weight":
        proposed_theta = _set_gmm_parts(theta, proposed_raw, imd_raw, log_sigma, max_k)
    else:
        proposed_theta = _set_gmm_parts(theta, weight_raw, proposed_raw, log_sigma, max_k)
    return model_id, proposed_theta, log_q_ratio


def _gmm_sigma_component_propose(key, model_id, theta, data, scale: float):
    """Generate a gmm sigma component proposal and its log proposal ratio."""
    max_k = data.max_components
    weight_raw = theta[:, : max_k - 1]
    imd_raw = theta[:, max_k - 1 : 2 * max_k - 1]
    log_sigma = theta[:, 2 * max_k - 1 : 3 * max_k - 1]
    key_comp, key_noise = jax.random.split(key)
    n_particles = model_id.shape[0]
    comp = jnp.floor(jax.random.uniform(key_comp, (n_particles,)) * model_id).astype(jnp.int32)
    noise = scale * jax.random.normal(key_noise, (n_particles,))
    proposed_sigma = log_sigma.at[jnp.arange(n_particles), comp].add(noise)
    return model_id, _set_gmm_parts(theta, weight_raw, imd_raw, proposed_sigma, max_k), jnp.zeros((n_particles,))


def _gmm_birth(key, model_id, theta, data, weights_alpha: float):
    """Propose a component birth and return its reversible-jump proposal and Jacobian terms."""
    max_k = data.max_components
    n_particles = model_id.shape[0]
    calc_model = jnp.minimum(model_id, max_k - 1)
    weight_raw = theta[:, : max_k - 1]
    imd_raw = theta[:, max_k - 1 : 2 * max_k - 1]
    log_sigma = theta[:, 2 * max_k - 1 : 3 * max_k - 1]
    weights = jax.vmap(gmm_active_simplex, in_axes=(0, 0, None))(weight_raw, calc_model, max_k)
    imds = jax.vmap(gmm_active_simplex, in_axes=(0, 0, None))(imd_raw, calc_model + 1, max_k + 1)
    key_imd, key_weight, key_sigma = jax.random.split(key, 3)
    imd_u = jax.random.uniform(key_imd, (n_particles,))
    c_imd = jnp.cumsum(imds, axis=1)
    imd_idx = jnp.argmax(c_imd > imd_u[:, None], axis=1)
    c_before_last = jnp.cumsum(imds[:, :-1], axis=1)
    weight_distance = jnp.abs(c_before_last - imd_u[:, None])
    weight_distance = jnp.where(jnp.arange(max_k)[None, :] < calc_model[:, None], weight_distance, jnp.inf)
    weight_idx = jnp.argmin(weight_distance, axis=1)
    weight_u = jax.random.beta(key_weight, weights_alpha, weights_alpha, (n_particles,))
    old_weight = jnp.take_along_axis(weights, weight_idx[:, None], axis=1)[:, 0]
    left_weight = weight_u * old_weight
    right_weight = (1.0 - weight_u) * old_weight
    new_weights = _insert_value(weights, weight_idx, left_weight, calc_model)
    new_weights = new_weights.at[jnp.arange(n_particles), weight_idx + 1].set(right_weight)
    sigma_u = jnp.log(jnp.maximum(jnp.abs(10.0 * jax.random.normal(key_sigma, (n_particles,))), 1e-30))
    new_log_sigma = _insert_value(log_sigma, weight_idx, sigma_u, calc_model)
    imd_delta = jnp.take_along_axis(imds, imd_idx[:, None], axis=1)[:, 0]
    c_at_idx = jnp.take_along_axis(c_imd, imd_idx[:, None], axis=1)[:, 0]
    left_imd = imd_delta - (c_at_idx - imd_u)
    right_imd = imd_delta - left_imd
    new_imds = _insert_value(imds, imd_idx, left_imd, calc_model + 1)
    new_imds = new_imds.at[jnp.arange(n_particles), imd_idx + 1].set(right_imd)
    new_model = calc_model + 1
    new_weight_raw = jax.vmap(gmm_active_simplex_forward)(new_weights, new_model)
    new_imd_raw = jax.vmap(gmm_active_simplex_forward)(new_imds, new_model + 1)
    old_w_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(weight_raw, calc_model, max_k)
    new_w_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(new_weight_raw, new_model, max_k)
    old_i_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(imd_raw, calc_model + 1, max_k + 1)
    new_i_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(new_imd_raw, new_model + 1, max_k + 1)
    log_q_ratio = (
        jnp.log(old_weight)
        - _beta_logpdf(weight_u, weights_alpha)
        - jnp.log((calc_model + 1).astype(old_weight.dtype))
        - gmm_log_halfnormal_logsigma(sigma_u)
        + old_w_ld
        - new_w_ld
        + old_i_ld
        - new_i_ld
    )
    proposed_theta = _set_gmm_parts(theta, new_weight_raw, new_imd_raw, new_log_sigma, max_k)
    valid = model_id < max_k
    return (
        jnp.where(valid, new_model, model_id),
        jnp.where(valid[:, None], proposed_theta, theta),
        jnp.where(valid, log_q_ratio, -jnp.inf),
    )


def _gmm_death(key, model_id, theta, data, weights_alpha: float):
    """Propose a component death and return its reversible-jump proposal and Jacobian terms."""
    max_k = data.max_components
    weight_raw = theta[:, : max_k - 1]
    imd_raw = theta[:, max_k - 1 : 2 * max_k - 1]
    log_sigma = theta[:, 2 * max_k - 1 : 3 * max_k - 1]
    weights = jax.vmap(gmm_active_simplex, in_axes=(0, 0, None))(weight_raw, model_id, max_k)
    imds = jax.vmap(gmm_active_simplex, in_axes=(0, 0, None))(imd_raw, model_id + 1, max_k + 1)
    imd_idx = jnp.floor(jax.random.uniform(key, model_id.shape) * model_id).astype(jnp.int32)
    imd_idx = jnp.clip(imd_idx, 0, max_k - 1)
    imd_left = jnp.take_along_axis(imds, imd_idx[:, None], axis=1)[:, 0]
    imd_right = jnp.take_along_axis(imds, (imd_idx + 1)[:, None], axis=1)[:, 0]
    use_left = imd_left < imd_right
    nonzero = imd_idx > 0
    ismax = imd_idx == (model_id - 1)
    left_idx = imd_idx - (ismax | (use_left & nonzero)).astype(jnp.int32)
    right_idx = left_idx + 1
    left_weight = jnp.take_along_axis(weights, left_idx[:, None], axis=1)[:, 0]
    right_weight = jnp.take_along_axis(weights, right_idx[:, None], axis=1)[:, 0]
    weight_u = left_weight / (left_weight + right_weight)
    sigma_u = jnp.take_along_axis(log_sigma, imd_idx[:, None], axis=1)[:, 0]
    new_weights = _delete_merge(weights, left_idx, right_idx, model_id)
    new_imds = _delete_merge(imds, imd_idx, imd_idx + 1, model_id + 1)
    new_log_sigma = _delete_value(log_sigma, imd_idx, model_id)
    new_model = model_id - 1
    new_weight_raw = jax.vmap(gmm_active_simplex_forward)(new_weights, new_model)
    new_imd_raw = jax.vmap(gmm_active_simplex_forward)(new_imds, new_model + 1)
    old_w_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(weight_raw, model_id, max_k)
    new_w_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(new_weight_raw, new_model, max_k)
    old_i_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(imd_raw, model_id + 1, max_k + 1)
    new_i_ld = jax.vmap(gmm_active_simplex_log_jac_det, in_axes=(0, 0, None))(new_imd_raw, new_model + 1, max_k + 1)
    log_q_ratio = (
        -jnp.log(left_weight + right_weight)
        + _beta_logpdf(weight_u, weights_alpha)
        + jnp.log(model_id.astype(left_weight.dtype))
        + gmm_log_halfnormal_logsigma(sigma_u)
        + old_w_ld
        - new_w_ld
        + old_i_ld
        - new_i_ld
    )
    proposed_theta = _set_gmm_parts(theta, new_weight_raw, new_imd_raw, new_log_sigma, max_k)
    valid = model_id > 2
    return (
        jnp.where(valid, new_model, model_id),
        jnp.where(valid[:, None], proposed_theta, theta),
        jnp.where(valid, log_q_ratio, -jnp.inf),
    )


def _gmm_birth_death_propose(key, model_id, theta, data, weights_alpha: float):
    """Generate a gmm birth death proposal and its log proposal ratio."""
    key_dir, key_move = jax.random.split(key)
    birth = jax.random.bernoulli(key_dir, 0.5, model_id.shape)
    birth_model, birth_theta, birth_log_q = _gmm_birth(key_move, model_id, theta, data, weights_alpha)
    death_model, death_theta, death_log_q = _gmm_death(key_move, model_id, theta, data, weights_alpha)
    return (
        jnp.where(birth, birth_model, death_model),
        jnp.where(birth[:, None], birth_theta, death_theta),
        jnp.where(birth, birth_log_q, death_log_q),
    )


def _select_gmm_componentwise_move(
    move,
    model_id,
    theta,
    data,
    weights_alpha: float,
    imds_alpha: float,
    sigma_rw_scale: float,
    key_move,
):
    """Select and apply a within-model, birth, or death GMM proposal."""
    weight_model, weight_theta, weight_log_q = _gmm_simplex_pair_propose(
        key_move, model_id, theta, data, "weight", weights_alpha
    )
    imd_model, imd_theta, imd_log_q = _gmm_simplex_pair_propose(key_move, model_id, theta, data, "imd", imds_alpha)
    sigma_model, sigma_theta, sigma_log_q = _gmm_sigma_component_propose(
        key_move, model_id, theta, data, sigma_rw_scale
    )
    rj_model, rj_theta, rj_log_q = _gmm_birth_death_propose(key_move, model_id, theta, data, weights_alpha)
    proposed_model = jnp.where(move == 0, weight_model, model_id)
    proposed_theta = jnp.where((move == 0)[:, None], weight_theta, theta)
    log_q = jnp.where(move == 0, weight_log_q, 0.0)
    proposed_model = jnp.where(move == 1, imd_model, proposed_model)
    proposed_theta = jnp.where((move == 1)[:, None], imd_theta, proposed_theta)
    log_q = jnp.where(move == 1, imd_log_q, log_q)
    proposed_model = jnp.where(move == 2, sigma_model, proposed_model)
    proposed_theta = jnp.where((move == 2)[:, None], sigma_theta, proposed_theta)
    log_q = jnp.where(move == 2, sigma_log_q, log_q)
    proposed_model = jnp.where(move == 3, rj_model, proposed_model)
    proposed_theta = jnp.where((move == 3)[:, None], rj_theta, proposed_theta)
    log_q = jnp.where(move == 3, rj_log_q, log_q)
    return proposed_model, proposed_theta, log_q


def gmm_componentwise_birth_death_propose(
    key: jax.Array,
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    state,
    params: dict,
    data: GMMData,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate one componentwise GMM mutation.

    The move family includes simplex updates, scale updates, and dimension-changing birth or death moves with the
    required Jacobian and proposal terms."""
    del state
    key_choice, key_move = jax.random.split(key)
    n_particles = model_id.shape[0]
    move = jax.random.randint(key_choice, (n_particles,), 0, 4)
    forced_move = params.get("force_move")
    if forced_move is not None:
        move = jnp.full_like(move, jnp.asarray(forced_move, dtype=jnp.int32))
    weights_alpha = params.get("weights_alpha", 1.0)
    imds_alpha = params.get("imds_alpha", 1.0)
    sigma_rw_scale = params.get("sigma_rw_scale", 1.0)
    return _select_gmm_componentwise_move(
        move,
        model_id,
        theta,
        data,
        weights_alpha,
        imds_alpha,
        sigma_rw_scale,
        key_move,
    )


def gmm_componentwise_birth_death_kernel() -> MutationKernel:
    """Construct the componentwise GMM birth--death mutation kernel.

    The returned specification is stateless and exposes proposal-family names for acceptance diagnostics."""
    return MutationKernel(
        name="gmm_componentwise_birth_death",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=gmm_componentwise_birth_death_propose,
    )
