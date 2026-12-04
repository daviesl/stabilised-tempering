"""End-to-end test of the model-building example used in the README."""

import numpy as np

from sttmcjax.examples.normal_mean import fit


def test_normal_mean_model_probabilities():
    """Check against Gaussian convolution rather than another sampler."""
    probabilities, exact = fit()
    np.testing.assert_allclose(probabilities, exact, atol=0.04, rtol=0)
