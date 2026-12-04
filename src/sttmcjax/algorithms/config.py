"""Typed configuration for continuous-state transdimensional SMC."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class SMCMethod(str, Enum):
    """Supported model-marginal path constructions."""

    STANDARD = "standard"
    TANGENT = "tangent"


class MissingModelPolicy(str, Enum):
    """Treatment of tangent evidence for an unrepresented model."""

    DISCARD = "discard_missing"
    CARRY_FORWARD = "carry_forward"


class UntrustedCorrectionPolicy(str, Enum):
    """Fallback applied when a tangent correction is not trusted."""

    CARRY_FORWARD = "carry_forward"
    SCHEDULE_DECAY = "schedule_decay"
    ZERO = "zero_correction"


class CorrectionTrustApplication(str, Enum):
    """Stage at which model-wise trust weights modify tangent estimates."""

    EVIDENCE_AND_CORRECTION = "evidence_and_correction"
    CORRECTION_ONLY_GLOBAL = "correction_only_global"


@dataclass(frozen=True)
class OERConfig:
    """Online evidence recycling configuration.

    Parameters control which historical particle populations are retained and
    when a recycled model-wise ratio is considered reliable enough to replace
    the current-population estimate.
    """

    enabled: bool = False
    ratio_estimator: str = "ratio_of_estimators"
    policy: str = "low_count"
    max_archive_components: int = 0
    min_current_count: int = 1
    min_recycled_ess: float = 0.0
    cache_denominator: bool = True

    def __post_init__(self) -> None:
        """Validate archive sizes and estimator thresholds."""

        if self.max_archive_components < 0:
            raise ValueError("max_archive_components must be non-negative")
        if self.min_current_count < 0:
            raise ValueError("min_current_count must be non-negative")
        if self.min_recycled_ess < 0.0:
            raise ValueError("min_recycled_ess must be non-negative")
        if self.ratio_estimator not in {
            "ratio_of_estimators",
            "direct",
            "direct_control_variate",
        }:
            raise ValueError("unsupported OER ratio estimator")
        if self.policy not in {"low_count", "all", "always", "missing", "absent"}:
            raise ValueError("unsupported OER selection policy")

    def as_options(self) -> dict[str, Any]:
        """Return backward-compatible option names consumed by the JAX core."""

        return {
            "tangent_recycling": self.enabled,
            "tangent_ratio_estimator": "oer" if self.enabled else "current",
            "tangent_recycling_ratio_estimator": self.ratio_estimator,
            "tangent_recycling_policy": self.policy,
            "tangent_recycling_max_archive_components": self.max_archive_components,
            "tangent_recycling_min_current_count": self.min_current_count,
            "tangent_recycling_min_recycled_ess": self.min_recycled_ess,
            "tangent_recycling_cache": self.cache_denominator,
        }


@dataclass(frozen=True)
class CorrectionTrustConfig:
    """Safeguards for finite-particle tangent correction estimates."""

    min_model_count: int = 1
    min_model_particle_fraction: float = 0.0
    conditional_ess: bool = False
    conditional_ess_lower_fraction: float = 0.0
    conditional_ess_upper_fraction: float = 0.0
    evidence_se: bool = False
    trust_threshold_type: str = "proxy"
    trust_lower_fraction: float = 0.0
    trust_upper_fraction: float = 0.0
    global_damping: str = "off"
    max_centered_correction: float = 0.0
    expected_count_floor: float = 0.0
    expected_count_min_ratio: float = 0.0
    entropy_drop_lower: float = 0.0
    entropy_drop_upper: float = 0.0

    def __post_init__(self) -> None:
        """Validate count, fraction, and damping safeguards."""

        if self.min_model_count < 0:
            raise ValueError("min_model_count must be non-negative")
        fractions = (
            self.min_model_particle_fraction,
            self.conditional_ess_lower_fraction,
            self.conditional_ess_upper_fraction,
        )
        if any(value < 0.0 or value > 1.0 for value in fractions):
            raise ValueError("trust fractions must lie in [0, 1]")
        if self.global_damping not in {"off", "min", "mean"}:
            raise ValueError("global_damping must be 'off', 'min', or 'mean'")

    def as_options(self) -> dict[str, Any]:
        """Return backward-compatible trust option names."""

        return {
            "min_model_count_for_correction": self.min_model_count,
            "min_model_particle_fraction_for_correction": self.min_model_particle_fraction,
            "conditional_ess_trust": self.conditional_ess,
            "conditional_ess_trust_lower_fraction": self.conditional_ess_lower_fraction,
            "conditional_ess_trust_upper_fraction": self.conditional_ess_upper_fraction,
            "evidence_se_trust": self.evidence_se,
            "correction_trust_threshold_type": self.trust_threshold_type,
            "correction_trust_lower_fraction": self.trust_lower_fraction,
            "correction_trust_upper_fraction": self.trust_upper_fraction,
            "global_correction_damping": self.global_damping,
            "correction_max_centered_abs": self.max_centered_correction,
            "correction_expected_count_floor": self.expected_count_floor,
            "correction_expected_count_min_ratio": self.expected_count_min_ratio,
            "correction_entropy_drop_lower": self.entropy_drop_lower,
            "correction_entropy_drop_upper": self.entropy_drop_upper,
        }


@dataclass(frozen=True)
class TangentConfig:
    """Configuration of tangent mass stabilisation and its safeguards."""

    missing_model_policy: MissingModelPolicy = MissingModelPolicy.DISCARD
    untrusted_policy: UntrustedCorrectionPolicy = UntrustedCorrectionPolicy.CARRY_FORWARD
    trust_application: CorrectionTrustApplication = CorrectionTrustApplication.EVIDENCE_AND_CORRECTION
    correction_decay_power: float = 1.0
    max_correction_step: float = 0.0
    anchor_fraction: float = 0.0
    slope_stability_threshold: float = 0.0
    order_stability_threshold: float = 0.0
    trust: CorrectionTrustConfig = field(default_factory=CorrectionTrustConfig)
    oer: OERConfig = field(default_factory=OERConfig)
    extra_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate correction-rate and step-size parameters."""

        if self.correction_decay_power < 0.0:
            raise ValueError("correction_decay_power must be non-negative")
        if self.max_correction_step < 0.0:
            raise ValueError("max_correction_step must be non-negative")
        if self.anchor_fraction < 0.0 or self.anchor_fraction > 1.0:
            raise ValueError("anchor_fraction must lie in [0, 1]")

    def as_options(self) -> dict[str, Any]:
        """Return the validated option mapping consumed by numerical kernels."""

        options = {
            "missing_model_policy": self.missing_model_policy.value,
            "untrusted_correction_policy": self.untrusted_policy.value,
            "correction_trust_application": self.trust_application.value,
            "correction_decay_power": self.correction_decay_power,
            "max_correction_step": self.max_correction_step,
            "correction_anchor_fraction": self.anchor_fraction,
            "correction_slope_stability_threshold": self.slope_stability_threshold,
            "correction_order_stability_threshold": self.order_stability_threshold,
        }
        options.update(self.trust.as_options())
        options.update(self.oer.as_options())
        options.update(dict(self.extra_options))
        return options


@dataclass(frozen=True)
class SMCConfig:
    """Validated configuration shared by fixed and adaptive SMC runs."""

    n_particles: int
    n_mutations: int
    method: SMCMethod = SMCMethod.STANDARD
    final_mutations: int = 0
    resample_threshold_fraction: float = 1.0
    tangent: TangentConfig = field(default_factory=TangentConfig)
    mutation_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate particle counts, mutation counts, and ESS thresholds."""

        object.__setattr__(self, "method", SMCMethod(self.method))
        if self.n_particles <= 0:
            raise ValueError("n_particles must be positive")
        if self.n_mutations < 0 or self.final_mutations < 0:
            raise ValueError("mutation counts must be non-negative")
        if not 0.0 <= self.resample_threshold_fraction <= 1.0:
            raise ValueError("resample_threshold_fraction must lie in [0, 1]")

    @property
    def method_code(self) -> int:
        """Return the integer method code consumed by JAX control flow."""

        return 0 if self.method is SMCMethod.STANDARD else 1

    def resolved_options(self) -> dict[str, Any]:
        """Merge mutation and algorithm options without mutating either input."""

        options = dict(self.mutation_options)
        options.update(self.tangent.as_options())
        options["resample_threshold_fraction"] = self.resample_threshold_fraction
        return options


@dataclass(frozen=True)
class AdaptiveScheduleConfig:
    """Deprecated configuration retained so previous callers receive a migration error."""

    ess_threshold_fraction: float = 0.5
    max_temperatures: int = 1000
    bisection_steps: int = 32
    min_temperature_step: float = 1.0e-15

    def __post_init__(self) -> None:
        """Validate schedule-selection limits."""

        if not 0.0 < self.ess_threshold_fraction <= 1.0:
            raise ValueError("ess_threshold_fraction must lie in (0, 1]")
        if self.max_temperatures < 2:
            raise ValueError("max_temperatures must be at least two")
        if self.bisection_steps <= 0:
            raise ValueError("bisection_steps must be positive")
        if self.min_temperature_step <= 0.0 or self.min_temperature_step > 1.0:
            raise ValueError("min_temperature_step must lie in (0, 1]")
