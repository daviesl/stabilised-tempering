"""Typed protocols for models, densities, samplers, and schedule controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import jax
import jax.numpy as jnp


DataT = TypeVar("DataT")
DataT_contra = TypeVar("DataT_contra", contravariant=True)
Array = jax.Array


class InitialSampler(Protocol[DataT_contra]):
    """Protocol for vectorised initial-distribution samplers."""

    def __call__(self, key: Array, n_particles: int, data: DataT_contra) -> tuple[Array, Array]:
        """Draw model identifiers and fixed-width parameter vectors."""


class LogDensity(Protocol[DataT_contra]):
    """Protocol for vectorised particle log-density callbacks."""

    def __call__(self, model_id: Array, theta: Array, data: DataT_contra) -> Array:
        """Return one finite or negative-infinite log density per particle."""


@runtime_checkable
class TransdimensionalModel(Protocol[DataT]):
    """Complete model contract required by the generic SMC engine."""

    model_ids: Array
    data: DataT
    sample_initial: InitialSampler[DataT]
    log_initial: LogDensity[DataT]
    log_likelihood: LogDensity[DataT]
    log_prior: LogDensity[DataT]


@dataclass(frozen=True)
class ModelSpec(Generic[DataT]):
    """A batched model on the disjoint union of model-specific parameter spaces.

    sample_initial(key, N, data) returns integer IDs (N,) and parameters
    padded to (N, D). log_initial and log_prior include the discrete model
    mass and the conditional density of the active coordinates. log_likelihood
    contains only the data contribution. Each returns an (N,) vector. Include
    normalising constants that differ across models; padding has no density.
    """

    model_ids: Array
    data: DataT
    sample_initial: InitialSampler[DataT]
    log_initial: LogDensity[DataT]
    log_likelihood: LogDensity[DataT]
    log_prior: LogDensity[DataT]

    def __post_init__(self) -> None:
        """Validate ordered, unique model identifiers outside JAX tracing."""

        model_ids = jnp.asarray(self.model_ids)
        if model_ids.ndim != 1 or model_ids.size == 0:
            raise ValueError("model_ids must be a non-empty one-dimensional array")
        if bool(jnp.any(model_ids[1:] <= model_ids[:-1])):
            raise ValueError("model_ids must be strictly increasing and unique")


PyTree = Any
