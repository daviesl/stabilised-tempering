"""Fixed temperature schedules for SMC."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from sttmcjax.algorithms.config import AdaptiveScheduleConfig


def validate_temperature_schedule(temperatures: jnp.ndarray) -> jnp.ndarray:
    """Validate and return a fixed schedule from zero to one.

    Validation occurs before JAX tracing so malformed schedules fail with clear
    messages rather than shape or control-flow errors inside the sampler.
    """

    values = jnp.asarray(temperatures, dtype=jnp.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("temperatures must be a one-dimensional array with at least two entries")
    if isinstance(values, jax.core.Tracer):
        return values
    if not bool(jnp.all(jnp.isfinite(values))):
        raise ValueError("temperatures must be finite")
    if float(values[0]) != 0.0 or float(values[-1]) != 1.0:
        raise ValueError("temperatures must begin at zero and end at one")
    increments = values[1:] - values[:-1]
    if not bool(jnp.all(increments >= 0.0)):
        raise ValueError("temperatures must be non-decreasing")
    repeated_before_endpoint = (increments == 0.0) & (values[1:] < 1.0)
    if bool(jnp.any(repeated_before_endpoint)):
        raise ValueError("only the terminal temperature may be repeated")
    return values


@dataclass(frozen=True)
class FixedSchedule:
    """Validated deterministic schedule with optional endpoint mutation steps."""

    temperatures: jnp.ndarray

    def __post_init__(self) -> None:
        """Validate endpoint and monotonicity constraints."""

        object.__setattr__(self, "temperatures", validate_temperature_schedule(self.temperatures))

    @property
    def is_adaptive(self) -> bool:
        """Return ``False`` for a deterministic schedule."""

        return False


@dataclass(frozen=True)
class AdaptiveSchedule:
    """Deprecated argument recognised only to report unsupported schedule selection."""

    config: AdaptiveScheduleConfig = AdaptiveScheduleConfig()

    @property
    def is_adaptive(self) -> bool:
        """Return ``True`` for online schedule selection."""

        return True
