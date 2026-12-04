"""Shared numerical configuration for the test suite."""

from sttmcjax.runtime import configure_jax


configure_jax(enable_x64=True)
