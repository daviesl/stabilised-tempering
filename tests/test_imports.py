from __future__ import annotations

import subprocess
import sys

from sttmcjax import configure_jax
from sttmcjax.algorithms import KernelSpec, ProposalResult, run_continuous_smc
from sttmcjax.domains import FactorAnalysisData, GMMData, PopgenData, RobustVSData, SparseNormalMeansSpec
from sttmcjax.experiments.runner import run_config


def test_public_release_imports():
    assert KernelSpec is not None
    assert ProposalResult is not None
    assert run_continuous_smc is not None
    assert FactorAnalysisData is not None
    assert GMMData is not None
    assert PopgenData is not None
    assert RobustVSData is not None
    assert SparseNormalMeansSpec is not None
    assert run_config is not None
    assert configure_jax is not None


def test_package_import_does_not_mutate_jax_configuration():
    code = "import jax; before=jax.config.jax_enable_x64; import sttmcjax; assert jax.config.jax_enable_x64 == before"
    subprocess.run([sys.executable, "-c", code], check=True)
