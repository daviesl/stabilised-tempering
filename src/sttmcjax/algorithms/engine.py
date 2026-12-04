"""Typed fixed-schedule entry point for transdimensional SMC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import jax

from sttmcjax.algorithms.config import SMCConfig
from sttmcjax.algorithms.continuous_smc import run_adaptive_continuous_smc, run_continuous_smc
from sttmcjax.algorithms.kernels import MutationKernel
from sttmcjax.algorithms.protocols import TransdimensionalModel
from sttmcjax.algorithms.results import ContinuousSMCResult
from sttmcjax.algorithms.schedules import AdaptiveSchedule, FixedSchedule


DataT = TypeVar("DataT")
KernelStateT = TypeVar("KernelStateT")


@dataclass(frozen=True)
class SMCEngine(Generic[DataT, KernelStateT]):
    """Bind a model, mutation kernel, and validated algorithm configuration.

    Supply a fixed temperature schedule to :meth:`run`.
    """

    model: TransdimensionalModel[DataT]
    mutation_kernel: MutationKernel[KernelStateT]
    config: SMCConfig

    def run(
        self,
        key: jax.Array,
        schedule: FixedSchedule,
    ) -> tuple[ContinuousSMCResult, jax.Array]:
        """Return the structured SMC result and the validated input temperatures."""

        options = self.config.resolved_options()
        if isinstance(schedule, FixedSchedule):
            result = run_continuous_smc(
                key=key,
                temperatures=schedule.temperatures,
                n_particles=self.config.n_particles,
                model_ids=self.model.model_ids,
                data=self.model.data,
                sample_prior_fn=self.model.sample_initial,
                log_likelihood_fn=self.model.log_likelihood,
                log_prior_fn=self.model.log_prior,
                mutation_kernel=self.mutation_kernel,
                kernel_params=options,
                n_mutations=self.config.n_mutations,
                method=self.config.method_code,
                sample_initial_fn=self.model.sample_initial,
                log_initial_fn=self.model.log_initial,
                final_mutations=self.config.final_mutations,
            )
            return result, schedule.temperatures
        if isinstance(schedule, AdaptiveSchedule):
            run_adaptive_continuous_smc()
        raise TypeError(f"unsupported schedule controller: {type(schedule).__name__}")


def run_smc(
    key: jax.Array,
    model: TransdimensionalModel[DataT],
    mutation_kernel: MutationKernel[KernelStateT],
    config: SMCConfig,
    schedule: FixedSchedule,
) -> tuple[ContinuousSMCResult, jax.Array]:
    """Run SMC through the typed public API.

    This convenience function constructs :class:`SMCEngine`; retain an engine
    instance when running multiple seeds with the same model and configuration.
    """

    return SMCEngine(model, mutation_kernel, config).run(key, schedule)
