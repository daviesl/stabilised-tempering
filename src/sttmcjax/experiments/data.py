"""Shared paths for tracked experiment data."""

from __future__ import annotations

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPOSITORY_ROOT / "data"

ROBUST_VS_DATA = DATA_DIR / "robust_vs" / "six_dim_rr.csv"
GMM_DATA = DATA_DIR / "gmm" / "gmm_data_6.csv"
FACTOR_ANALYSIS_DATA = DATA_DIR / "factor_analysis" / "FA_data.npy"


def resolve_data_path(path: str | Path) -> Path:
    """Resolve configured data paths against cwd, package root, then data dir."""

    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repository_candidate = REPOSITORY_ROOT / candidate
    if repository_candidate.exists():
        return repository_candidate
    data_candidate = DATA_DIR / candidate
    if data_candidate.exists():
        return data_candidate
    return candidate
