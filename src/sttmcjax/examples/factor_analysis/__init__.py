"""Gaussian factor-analysis example domain and mutation kernels."""

from sttmcjax.examples.factor_analysis.domain import FactorAnalysisData, make_factor_analysis_data
from sttmcjax.examples.factor_analysis.kernels import factor_analysis_affine_kernel

__all__ = ["FactorAnalysisData", "factor_analysis_affine_kernel", "make_factor_analysis_data"]
