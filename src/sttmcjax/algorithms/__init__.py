"""Public algorithms, configuration, schedules, and result types."""

from sttmcjax.algorithms.config import (
    AdaptiveScheduleConfig as AdaptiveScheduleConfig,
    CorrectionTrustApplication,
    CorrectionTrustConfig,
    MissingModelPolicy,
    OERConfig,
    SMCConfig,
    SMCMethod,
    TangentConfig,
    UntrustedCorrectionPolicy,
)
from sttmcjax.algorithms.continuous_smc import (
    run_adaptive_continuous_smc as run_adaptive_continuous_smc,
    run_continuous_smc,
)
from sttmcjax.algorithms.engine import SMCEngine, run_smc
from sttmcjax.algorithms.jasra_interacting_smc import (
    ContinuousExtensionProposal,
    ContinuousExtensionProposalResult,
    JasraContinuousInteractingSMCResult,
    prior_refresh_extension_proposal,
    resolve_common_support_combine_index,
    run_faithful_continuous_interacting_smc,
)
from sttmcjax.algorithms.kernels import KernelSpec, MutationKernel, ProposalResult
from sttmcjax.algorithms.protocols import ModelSpec, TransdimensionalModel
from sttmcjax.algorithms.resampling import systematic_resample
from sttmcjax.algorithms.results import (
    ContinuousSMCResult,
    CoreDiagnostics,
    ParticleState,
    RecyclingDiagnostics,
    TangentDiagnostics,
)
from sttmcjax.algorithms.schedules import AdaptiveSchedule as AdaptiveSchedule, FixedSchedule
from sttmcjax.algorithms.state import WeightedParticleState
from sttmcjax.algorithms.sttmc import (
    evidence_secant_log_inverse_weight,
    stabilized_log_unnormalized_model_path,
)
from sttmcjax.algorithms.tempering import sigmoid_temperature_schedule

__all__ = [
    "ContinuousExtensionProposal",
    "ContinuousExtensionProposalResult",
    "ContinuousSMCResult",
    "CoreDiagnostics",
    "CorrectionTrustApplication",
    "CorrectionTrustConfig",
    "FixedSchedule",
    "JasraContinuousInteractingSMCResult",
    "KernelSpec",
    "MissingModelPolicy",
    "ModelSpec",
    "MutationKernel",
    "OERConfig",
    "ParticleState",
    "ProposalResult",
    "RecyclingDiagnostics",
    "SMCConfig",
    "SMCEngine",
    "SMCMethod",
    "TangentConfig",
    "TangentDiagnostics",
    "TransdimensionalModel",
    "UntrustedCorrectionPolicy",
    "WeightedParticleState",
    "evidence_secant_log_inverse_weight",
    "prior_refresh_extension_proposal",
    "resolve_common_support_combine_index",
    "run_continuous_smc",
    "run_faithful_continuous_interacting_smc",
    "run_smc",
    "sigmoid_temperature_schedule",
    "stabilized_log_unnormalized_model_path",
    "systematic_resample",
]
