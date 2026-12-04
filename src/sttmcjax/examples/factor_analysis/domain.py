"""One- through four-factor Gaussian factor-analysis target."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


N_OBSERVED = 6
MAX_FACTORS = 4
N_LOADING_PARAMS = 18
PARAM_DIM = 24
UNIQUENESS_SHAPE = 1.1
UNIQUENESS_SCALE = 0.05

LOADING_ROWS = jnp.asarray(
    [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5],
    dtype=jnp.int32,
)
LOADING_COLS = jnp.asarray(
    [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3],
    dtype=jnp.int32,
)
DIAGONAL_LOADING_COORDS = jnp.asarray([0, 6, 11, 15], dtype=jnp.int32)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FactorAnalysisData:
    """Observed factor-analysis matrix and fixed-width parameter-layout metadata."""

    y: jnp.ndarray
    active_masks: jnp.ndarray
    model_ids: jnp.ndarray

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (self.y, self.active_masks, self.model_ids), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


def factor_analysis_active_masks() -> jnp.ndarray:
    """Return saturated-coordinate masks indexed by the factor count."""

    masks = jnp.zeros((MAX_FACTORS + 1, PARAM_DIM), dtype=bool)
    masks = masks.at[1, :6].set(True)
    masks = masks.at[1, N_LOADING_PARAMS:].set(True)
    masks = masks.at[2, :11].set(True)
    masks = masks.at[2, N_LOADING_PARAMS:].set(True)
    masks = masks.at[3, :15].set(True)
    masks = masks.at[3, N_LOADING_PARAMS:].set(True)
    masks = masks.at[4, :].set(True)
    return masks


def make_factor_analysis_data(
    y: jnp.ndarray,
    model_ids: jnp.ndarray | None = None,
) -> FactorAnalysisData:
    """Validate observations and construct factor-analysis layout metadata.

    The returned object fixes model identifiers, saturated loading width, and uniqueness-coordinate slices."""
    if y.ndim != 2 or y.shape[1] != N_OBSERVED:
        raise ValueError(f"factor-analysis data must have shape (n, {N_OBSERVED})")
    if model_ids is None:
        model_ids = jnp.arange(1, MAX_FACTORS + 1, dtype=jnp.int32)
    return FactorAnalysisData(
        y=y,
        active_masks=factor_analysis_active_masks(),
        model_ids=jnp.asarray(model_ids, dtype=jnp.int32),
    )


def factor_analysis_loading_matrix(
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    data: FactorAnalysisData,
) -> jnp.ndarray:
    """Decode padded unconstrained parameters into lower-triangular loading matrices.

    Positive diagonal entries are obtained by exponentiation for active factors."""

    active = data.active_masks[model_id]
    loading_theta = theta[:, :N_LOADING_PARAMS]
    diagonal_mask = jnp.zeros((N_LOADING_PARAMS,), dtype=bool).at[DIAGONAL_LOADING_COORDS].set(True)
    loading_values = jnp.where(diagonal_mask[None, :], jnp.exp(loading_theta), loading_theta)
    loading_values = loading_values * active[:, :N_LOADING_PARAMS]
    matrices = jnp.zeros((theta.shape[0], N_OBSERVED, MAX_FACTORS), dtype=theta.dtype)
    return matrices.at[:, LOADING_ROWS, LOADING_COLS].set(loading_values)


def factor_analysis_log_likelihood(
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    data: FactorAnalysisData,
) -> jnp.ndarray:
    """Evaluate the zero-mean Gaussian factor-analysis log likelihood.

    Inputs are vectorised over particles and inactive saturated coordinates are ignored."""

    loadings = factor_analysis_loading_matrix(model_id, theta, data)
    uniqueness = jnp.exp(theta[:, N_LOADING_PARAMS:])
    covariance = jnp.einsum("nif,njf->nij", loadings, loadings)
    covariance = covariance.at[:, jnp.arange(N_OBSERVED), jnp.arange(N_OBSERVED)].add(uniqueness)
    scatter = data.y.T @ data.y

    def one_particle(covariance_matrix):
        """Evaluate the enclosing density calculation for one particle."""
        chol = jnp.linalg.cholesky(covariance_matrix)
        lower_solution = solve_triangular(chol, scatter, lower=True)
        covariance_solution = solve_triangular(chol.T, lower_solution, lower=False)
        log_det = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        quadratic = jnp.trace(covariance_solution)
        return -0.5 * (data.y.shape[0] * (N_OBSERVED * math.log(2.0 * math.pi) + log_det) + quadratic)

    return jax.vmap(one_particle)(covariance)


def factor_analysis_log_prior(
    model_id: jnp.ndarray,
    theta: jnp.ndarray,
    data: FactorAnalysisData,
) -> jnp.ndarray:
    """Evaluate the model and parameter prior in unconstrained coordinates.

    The result includes Jacobians for positive loading diagonals and uniqueness entries."""

    active = data.active_masks[model_id]
    loading_theta = theta[:, :N_LOADING_PARAMS]
    diagonal_mask = jnp.zeros((N_LOADING_PARAMS,), dtype=bool).at[DIAGONAL_LOADING_COORDS].set(True)
    normal_log_density = -0.5 * (math.log(2.0 * math.pi) + loading_theta**2)
    half_normal_transformed = 0.5 * math.log(2.0 / math.pi) - 0.5 * jnp.exp(2.0 * loading_theta) + loading_theta
    loading_log_prior = jnp.where(diagonal_mask[None, :], half_normal_transformed, normal_log_density)
    loading_log_prior = jnp.sum(jnp.where(active[:, :N_LOADING_PARAMS], loading_log_prior, 0.0), axis=1)

    log_uniqueness = theta[:, N_LOADING_PARAMS:]
    uniqueness_log_prior = (
        UNIQUENESS_SHAPE * math.log(UNIQUENESS_SCALE)
        - math.lgamma(UNIQUENESS_SHAPE)
        - UNIQUENESS_SHAPE * log_uniqueness
        - UNIQUENESS_SCALE * jnp.exp(-log_uniqueness)
    )
    return loading_log_prior + jnp.sum(uniqueness_log_prior, axis=1) - jnp.log(data.model_ids.shape[0])


def factor_analysis_sample_prior(
    key: jax.Array,
    n_particles: int,
    data: FactorAnalysisData,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw models uniformly and parameters from their factor-analysis priors.

    Return model identifiers and fixed-width padded unconstrained parameter vectors."""

    key_model, key_loading, key_uniqueness = jax.random.split(key, 3)
    model_index = jax.random.randint(key_model, (n_particles,), 0, data.model_ids.shape[0])
    model_id = data.model_ids[model_index]
    loading = jax.random.normal(key_loading, (n_particles, N_LOADING_PARAMS))
    diagonal_values = jnp.log(jnp.maximum(jnp.abs(loading[:, DIAGONAL_LOADING_COORDS]), 1.0e-12))
    loading = loading.at[:, DIAGONAL_LOADING_COORDS].set(diagonal_values)
    gamma_draw = jax.random.gamma(key_uniqueness, UNIQUENESS_SHAPE, (n_particles, N_OBSERVED))
    log_uniqueness = jnp.log(UNIQUENESS_SCALE / gamma_draw)
    theta = jnp.concatenate([loading, log_uniqueness], axis=1)
    return model_id, theta * data.active_masks[model_id]


def factor_analysis_sample_fixed_model_prior(
    key: jax.Array,
    n_particles: int,
    data: FactorAnalysisData,
    model: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw factor-analysis parameters conditional on one factor-count model.

    The returned model array is constant and parameters retain the common saturated width."""

    key_loading, key_uniqueness = jax.random.split(key)
    model_id = jnp.full((n_particles,), model, dtype=jnp.int32)
    loading = jax.random.normal(key_loading, (n_particles, N_LOADING_PARAMS))
    diagonal_values = jnp.log(jnp.maximum(jnp.abs(loading[:, DIAGONAL_LOADING_COORDS]), 1.0e-12))
    loading = loading.at[:, DIAGONAL_LOADING_COORDS].set(diagonal_values)
    gamma_draw = jax.random.gamma(key_uniqueness, UNIQUENESS_SHAPE, (n_particles, N_OBSERVED))
    log_uniqueness = jnp.log(UNIQUENESS_SCALE / gamma_draw)
    theta = jnp.concatenate([loading, log_uniqueness], axis=1)
    return model_id, theta * data.active_masks[model_id]
