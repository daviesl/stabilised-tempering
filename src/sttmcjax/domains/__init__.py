"""The four transdimensional domains used by the paper."""

from sttmcjax.examples.factor_analysis.domain import FactorAnalysisData, make_factor_analysis_data
from sttmcjax.examples.gmm.domain import GMMData
from sttmcjax.examples.popgen.domain import PopgenData, load_popgen_data
from sttmcjax.examples.robust_vs.domain import RobustVSData, make_robust_vs_data
from sttmcjax.examples.sparse_normal_means import SparseNormalMeansSpec, make_sparse_normal_means_spec

__all__ = [
    "FactorAnalysisData",
    "GMMData",
    "PopgenData",
    "RobustVSData",
    "SparseNormalMeansSpec",
    "load_popgen_data",
    "make_factor_analysis_data",
    "make_robust_vs_data",
    "make_sparse_normal_means_spec",
]
