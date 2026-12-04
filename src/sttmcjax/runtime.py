"""Explicit process-level JAX runtime configuration."""

from __future__ import annotations

import jax


def configure_jax(*, enable_x64: bool = True) -> None:
    """Configure numerical precision for the current process.

    The package deliberately does not mutate JAX configuration when imported.
    Applications should call this function before creating JAX arrays or
    compiling computations when 64-bit evidence calculations are required.
    """

    jax.config.update("jax_enable_x64", enable_x64)
