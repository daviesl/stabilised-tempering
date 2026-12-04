"""Exact sparse normal means tempering paths."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


LOG_2PI = math.log(2.0 * math.pi)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SparseNormalMeansSpec:
    """Finite sparse-normal-means model specification and enumerated inclusion masks."""

    y: jnp.ndarray
    slab_sd: float
    inclusion_prob: float
    model_ids: jnp.ndarray
    model_mask: jnp.ndarray

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (
            (
                self.y,
                jnp.asarray(self.slab_sd),
                jnp.asarray(self.inclusion_prob),
                self.model_ids,
                self.model_mask,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        y, slab_sd, inclusion_prob, model_ids, model_mask = children
        return cls(y, slab_sd, inclusion_prob, model_ids, model_mask)


def make_sparse_normal_means_spec(
    y: jnp.ndarray = jnp.array([3.0, 3.0]),
    slab_sd: float = 30.0,
    inclusion_prob: float = 0.5,
) -> SparseNormalMeansSpec:
    """Construct a finite sparse normal means model over all inclusion masks."""

    n_dim = int(y.shape[0])
    model_ids = jnp.arange(2**n_dim)
    bits = ((model_ids[:, None] >> jnp.arange(n_dim)) & 1).astype(bool)
    return SparseNormalMeansSpec(
        y=y,
        slab_sd=slab_sd,
        inclusion_prob=inclusion_prob,
        model_ids=model_ids,
        model_mask=bits,
    )


def _normal_logpdf(x: jnp.ndarray, mean: float, var: jnp.ndarray) -> jnp.ndarray:
    """Evaluate normal logpdf."""
    return -0.5 * (jnp.log(2.0 * jnp.pi * var) + (x - mean) ** 2 / var)


def active_log_evidence_beta(gamma: float, y: jnp.ndarray, slab_sd: float) -> jnp.ndarray:
    """Log integral of N(y|theta,1)^gamma N(theta|0,slab_sd^2)."""

    def nonzero_case(g):
        """Evaluate the active-coordinate expression away from zero temperature."""
        slab_var = slab_sd**2
        denom = 1.0 + g * slab_var
        return -0.5 * jnp.log(denom) - 0.5 * g * LOG_2PI - 0.5 * y**2 * g / denom

    return jax.lax.cond(gamma == 0.0, lambda _: jnp.zeros_like(y), nonzero_case, gamma)


def active_log_evidence_beta_derivative(
    gamma: float,
    y: jnp.ndarray,
    slab_sd: float,
) -> jnp.ndarray:
    """Derivative in beta of active sparse normal means log evidence."""

    slab_var = slab_sd**2
    denom = 1.0 + gamma * slab_var
    return -0.5 * (slab_var / denom + LOG_2PI + y**2 / denom**2)


def log_evidence_by_model(temperatures: jnp.ndarray, spec: SparseNormalMeansSpec) -> jnp.ndarray:
    """Per-temperature, per-model log evidence excluding model prior."""

    inactive_loglik = _normal_logpdf(spec.y, 0.0, 1.0)

    def at_temp(gamma):
        """Evaluate the enclosing model-wise quantity at one temperature."""
        active_terms = active_log_evidence_beta(gamma, spec.y, spec.slab_sd)
        inactive_terms = gamma * inactive_loglik
        per_dim = jnp.where(spec.model_mask, active_terms[None, :], inactive_terms[None, :])
        return jnp.sum(per_dim, axis=1)

    return jax.vmap(at_temp)(temperatures)


def log_evidence_derivative_by_model(
    temperatures: jnp.ndarray,
    spec: SparseNormalMeansSpec,
) -> jnp.ndarray:
    """Derivative of per-model log evidence with respect to temperature."""

    inactive_derivative = _normal_logpdf(spec.y, 0.0, 1.0)

    def at_temp(gamma):
        """Evaluate the enclosing model-wise quantity at one temperature."""
        active_terms = active_log_evidence_beta_derivative(gamma, spec.y, spec.slab_sd)
        per_dim = jnp.where(spec.model_mask, active_terms[None, :], inactive_derivative[None, :])
        return jnp.sum(per_dim, axis=1)

    return jax.vmap(at_temp)(temperatures)


def log_model_prior(spec: SparseNormalMeansSpec) -> jnp.ndarray:
    """Return log prior masses for every enumerated inclusion model.

    Coordinate indicators are independent with the inclusion probability stored in the specification."""
    n_active = jnp.sum(spec.model_mask, axis=1)
    n_dim = spec.y.shape[0]
    return n_active * jnp.log(spec.inclusion_prob) + (n_dim - n_active) * jnp.log(1.0 - spec.inclusion_prob)


def standard_log_model_path(temperatures: jnp.ndarray, spec: SparseNormalMeansSpec) -> jnp.ndarray:
    """Compute normalised model log probabilities under standard likelihood tempering.

    Rows correspond to temperatures and columns to enumerated inclusion masks."""
    log_unnorm = log_evidence_by_model(temperatures, spec) + log_model_prior(spec)[None, :]
    return log_unnorm - logsumexp(log_unnorm, axis=1, keepdims=True)


def ideal_log_model_path(temperatures: jnp.ndarray, spec: SparseNormalMeansSpec) -> jnp.ndarray:
    """Compute the endpoint-geometric marginal model path.

    This path makes every pairwise marginal log-odds derivative constant in temperature."""
    final_log_evidence = log_evidence_by_model(jnp.array([1.0]), spec)[0]

    def at_temp(gamma):
        """Evaluate the enclosing model-wise quantity at one temperature."""
        log_unnorm = gamma * final_log_evidence + log_model_prior(spec)
        return log_unnorm - logsumexp(log_unnorm)

    return jax.vmap(at_temp)(temperatures)


def dense_stabilized_log_model_path(
    temperatures: jnp.ndarray,
    spec: SparseNormalMeansSpec,
) -> jnp.ndarray:
    """Return the dense-regime tangent mass-stabilised marginal path."""

    phi = log_evidence_by_model(temperatures, spec)
    phi_prime = log_evidence_derivative_by_model(temperatures, spec)
    beta = temperatures[:, None]
    log_unnorm = beta * (phi + (1.0 - beta) * phi_prime) + log_model_prior(spec)[None, :]
    return log_unnorm - logsumexp(log_unnorm, axis=1, keepdims=True)
