from __future__ import annotations

from pathlib import Path

import numpy as np

from sttmcjax.plotting.gaussian_two_model import (
    gaussian_two_model_log_odds_derivatives,
    gaussian_two_model_paths,
    write_gaussian_two_model_path_figure,
)


def test_gaussian_two_model_paths_and_figure(tmp_path: Path) -> None:
    temperatures = np.linspace(0.0, 1.0, 101)
    optimised, standard = gaussian_two_model_paths(temperatures)

    assert np.isclose(optimised[0], 0.5)
    assert np.isclose(optimised[-1], 0.75)
    for probabilities in standard.values():
        assert np.isclose(probabilities[0], 0.5)
        assert np.isclose(probabilities[-1], 0.75)
        assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert 0.49 < np.min(standard[1.0]) < 0.50
    assert np.min(standard[0.01]) < np.min(standard[0.1])

    optimised_derivative, standard_derivatives = gaussian_two_model_log_odds_derivatives(temperatures)
    endpoint_displacement = np.log(3.0)
    assert np.allclose(optimised_derivative, endpoint_displacement)
    integration_temperatures = np.concatenate(([0.0], np.geomspace(1e-9, 1.0, 501)))
    _, integration_derivatives = gaussian_two_model_log_odds_derivatives(integration_temperatures)
    for derivatives in integration_derivatives.values():
        assert np.isclose(
            np.trapezoid(derivatives, integration_temperatures),
            endpoint_displacement,
            atol=5e-3,
        )
    assert np.min(standard_derivatives[0.01]) < 0.0
    assert np.max(standard_derivatives[0.01]) > 0.0

    pdf_path = tmp_path / "paths.pdf"
    svg_path = tmp_path / "paths.svg"
    write_gaussian_two_model_path_figure(pdf_path, svg_path, n_temperatures=101)

    assert pdf_path.stat().st_size > 0
    svg = svg_path.read_text(encoding="utf-8")
    assert "Optimised marginal path" in svg
    assert "Standard joint geometric path" in svg
    assert "m=2" in svg
    assert "k=2" not in svg
    assert "varsigma" in svg
    assert "symmetric log scale" in svg
