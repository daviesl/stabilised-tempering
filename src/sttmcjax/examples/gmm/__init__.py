"""Finite Gaussian-mixture example domain and mutation kernels."""

from sttmcjax.examples.gmm.domain import GMMData
from sttmcjax.examples.gmm.kernels import gmm_componentwise_birth_death_kernel

__all__ = ["GMMData", "gmm_componentwise_birth_death_kernel"]
