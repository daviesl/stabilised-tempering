"""Check preparation guards without distributing the exchange-rate observations."""

from hashlib import sha256

import numpy as np
import pytest

from tools import prepare_factor_analysis as fa


def test_fingerprints_verify_series_and_paper_column_order(monkeypatch):
    observations = np.random.default_rng(42).normal(size=(143, 6))
    fingerprints = tuple(sha256(np.rint(col * 1e8).astype("<i8").tobytes()).hexdigest() for col in observations.T)
    monkeypatch.setattr(fa, "COLUMNS", fingerprints)
    np.testing.assert_array_equal(fa.paper_order(observations[:, ::-1]), observations)
    for wrong in (observations[::-1], observations.T, observations + 0.01):
        with pytest.raises(ValueError):
            fa.paper_order(wrong)
