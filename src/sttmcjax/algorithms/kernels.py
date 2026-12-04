"""Functional mutation-kernel interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

import jax
import jax.numpy as jnp


Array = jnp.ndarray
PyTree = Any
KernelStateT = TypeVar("KernelStateT")


@dataclass(frozen=True)
class KernelSpec:
    """Static kernel configuration.

    `kind` is interpreted by orchestration code. Hot-path proposal functions should
    receive already-resolved parameters and avoid Python dispatch inside `jit`.
    """

    kind: str
    params: PyTree | None = None


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ProposalResult:
    """Proposed model IDs (N,), padded parameters (N,D), log ratios and move IDs (N,).

    Add log q(reverse) - log q(forward), including any RJ log absolute
    Jacobian, in log_q_ratio. The engine adds the target log-density difference.
    proposal_id indexes the kernel's proposal_names for diagnostics.
    """

    proposed_model_id: Array
    proposed_theta: Array
    log_q_ratio: Array
    proposal_id: Array

    def tree_flatten(self):
        """Return the children and static metadata used to represent this object as a JAX pytree."""
        return (
            self.proposed_model_id,
            self.proposed_theta,
            self.log_q_ratio,
            self.proposal_id,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct an instance from JAX pytree children and static metadata."""
        del aux_data
        return cls(*children)


@dataclass(frozen=True)
class MutationKernel(Generic[KernelStateT]):
    """Functional adaptive mutation-kernel lifecycle.

    init_fn(key, model_ids, data, options) returns a fixed-shape JAX pytree.
    adapt_fn(key, model_id, theta, log_likelihood, log_prior, log_weights,
    beta, data, state, options) updates it after weighting, before resampling.
    propose_fn(key, model_id, theta, state, options, data) proposes one move
    per particle, returning a ProposalResult or (model_id, theta, log_q_ratio).
    Keep callbacks vectorised and compatible with JAX tracing.
    """

    name: str
    init_fn: Callable[[Array, Array, Any, Any], KernelStateT]
    adapt_fn: Callable[[Array, Array, Array, Array, Array, Array, Array, Any, KernelStateT, Any], KernelStateT]
    propose_fn: Callable[[Array, Array, Array, KernelStateT, Any, Any], ProposalResult | tuple[Array, Array, Array]]
    proposal_names: tuple[str, ...] = ("within_model", "rj")

    @classmethod
    def stateless(
        cls,
        name: str,
        propose_fn: Callable[[Array, Array, Array, Array, Any, Any], ProposalResult | tuple[Array, Array, Array]],
        proposal_names: tuple[str, ...] = ("within_model", "rj"),
    ) -> "MutationKernel[Array]":
        """Construct a kernel from a proposal alone, with no fitting or mutable state."""
        from sttmcjax.algorithms.mutation import no_kernel_state_adapt, no_kernel_state_init

        return MutationKernel(name, no_kernel_state_init, no_kernel_state_adapt, propose_fn, proposal_names)
