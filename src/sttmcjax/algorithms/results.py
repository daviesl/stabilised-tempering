"""Structured particle state and diagnostics returned by SMC engines."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import jax
import jax.numpy as jnp


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ParticleState:
    """Final transdimensional particle population and cached target components."""

    model_id: jnp.ndarray
    theta: jnp.ndarray
    log_likelihood: jnp.ndarray
    log_prior: jnp.ndarray
    log_initial: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        """Return particle arrays as JAX pytree children."""

        return (
            self.model_id,
            self.theta,
            self.log_likelihood,
            self.log_prior,
            self.log_initial,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jnp.ndarray, ...]) -> ParticleState:
        """Reconstruct particle state from JAX pytree children."""

        del aux_data
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CoreDiagnostics:
    """Diagnostics produced by every standard or stabilised SMC run."""

    log_z: jnp.ndarray
    log_z_path: jnp.ndarray
    ess: jnp.ndarray
    model_probs: jnp.ndarray
    model_counts: jnp.ndarray
    accept_rate: jnp.ndarray
    proposal_accept_rate: jnp.ndarray
    proposal_attempt_rate: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        """Return core diagnostic arrays as JAX pytree children."""

        return tuple(getattr(self, item.name) for item in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jnp.ndarray, ...]) -> CoreDiagnostics:
        """Reconstruct core diagnostics from JAX pytree children."""

        del aux_data
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TangentDiagnostics:
    """Model-evidence, correction, and finite-particle safeguard diagnostics."""

    conditional_ess_fraction: jnp.ndarray
    log_increment_proxy_se: jnp.ndarray
    log_increment_jackknife_se: jnp.ndarray
    correction_trust_weight: jnp.ndarray
    model_corrections: jnp.ndarray
    model_log_evidence: jnp.ndarray
    model_log_evidence_slope: jnp.ndarray
    model_implied_final_log_evidence: jnp.ndarray
    correction_anchor_temperature: jnp.ndarray
    correction_anchor_sensitivity: jnp.ndarray
    correction_anchor_sensitivity_weight: jnp.ndarray
    correction_stability_weight: jnp.ndarray
    correction_expected_count_hazard_weight: jnp.ndarray
    model_entropy_standard: jnp.ndarray
    model_entropy_corrected: jnp.ndarray
    correction_entropy_drop: jnp.ndarray
    correction_entropy_weight: jnp.ndarray
    pre_resample_model_counts: jnp.ndarray
    expected_model_counts_standard: jnp.ndarray
    expected_model_counts_corrected: jnp.ndarray
    adaptive_correction_release_fraction: jnp.ndarray
    adaptive_correction_update_fraction: jnp.ndarray
    adaptive_correction_ess_before_projection: jnp.ndarray
    adaptive_correction_ess_after_release: jnp.ndarray
    adaptive_correction_ess_after_projection: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        """Return tangent diagnostic arrays as JAX pytree children."""

        return tuple(getattr(self, item.name) for item in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jnp.ndarray, ...]) -> TangentDiagnostics:
        """Reconstruct tangent diagnostics from JAX pytree children."""

        del aux_data
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class RecyclingDiagnostics:
    """Online evidence recycling estimates and reliability diagnostics."""

    model_direct_final_log_evidence: jnp.ndarray
    model_recycled_log_ratio: jnp.ndarray
    model_recycled_ess: jnp.ndarray
    model_recycled_ratio_used: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], None]:
        """Return recycling diagnostic arrays as JAX pytree children."""

        return tuple(getattr(self, item.name) for item in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jnp.ndarray, ...]) -> RecyclingDiagnostics:
        """Reconstruct recycling diagnostics from JAX pytree children."""

        del aux_data
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ContinuousSMCResult:
    """Structured SMC result with compatibility access to flat fields.

    New code should access ``particles``, ``core``, ``tangent``, and
    ``recycling`` explicitly.  Attribute forwarding preserves the former flat
    result API for paper scripts and downstream users during migration.
    """

    particles: ParticleState
    core: CoreDiagnostics
    tangent: TangentDiagnostics
    recycling: RecyclingDiagnostics

    @classmethod
    def from_flat(cls, **values: jnp.ndarray) -> ContinuousSMCResult:
        """Build the structured result from flat keyword fields."""

        sections: list[Any] = []
        remaining = dict(values)
        for section_type in (ParticleState, CoreDiagnostics, TangentDiagnostics, RecyclingDiagnostics):
            names = [item.name for item in fields(section_type)]
            sections.append(section_type(**{name: remaining.pop(name) for name in names}))
        if remaining:
            raise TypeError(f"unexpected SMC result fields: {sorted(remaining)}")
        return cls(*sections)

    def __getattr__(self, name: str) -> Any:
        """Forward flat field access to the appropriate structured section."""

        for section_name in ("particles", "core", "tangent", "recycling"):
            section = object.__getattribute__(self, section_name)
            if hasattr(section, name):
                return getattr(section, name)
        raise AttributeError(name)

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        """Return structured result sections as JAX pytree children."""

        return (self.particles, self.core, self.tangent, self.recycling), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[Any, ...]) -> ContinuousSMCResult:
        """Reconstruct a structured result from JAX pytree sections."""

        del aux_data
        return cls(*children)
