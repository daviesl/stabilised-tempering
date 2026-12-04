"""Exact path comparison for the manuscript's two-model Gaussian example."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sttmcjax.plotting.paper_style import (
    REFERENCE_COLOUR,
    ZERO_COLOUR,
    paper_style,
    plt,
    save_paper_figure,
    style_axis,
)


DEFAULT_SCALES = (1.0, 0.5, 0.1, 0.01)


def _normalise_log_masses(log_masses: np.ndarray) -> np.ndarray:
    """Normalise model log masses along the model axis and exponentiate them."""
    maximum = np.max(log_masses, axis=0, keepdims=True)
    masses = np.exp(log_masses - maximum)
    return masses / np.sum(masses, axis=0, keepdims=True)


def _gaussian_overlap_log_correction(
    temperatures: np.ndarray,
    target_covariance: np.ndarray,
    target_mean: np.ndarray,
    initial_covariance: np.ndarray,
    initial_mean: np.ndarray,
) -> np.ndarray:
    """Return the closed-form Gaussian geometric-overlap correction."""

    target_sign, target_logdet = np.linalg.slogdet(target_covariance)
    initial_sign, initial_logdet = np.linalg.slogdet(initial_covariance)
    if target_sign <= 0 or initial_sign <= 0:
        raise ValueError("Gaussian covariance matrices must be positive definite")

    mean_difference = target_mean - initial_mean
    corrections = np.empty_like(temperatures)
    for index, temperature in enumerate(temperatures):
        mixed_covariance = (1.0 - temperature) * target_covariance + temperature * initial_covariance
        mixed_sign, mixed_logdet = np.linalg.slogdet(mixed_covariance)
        if mixed_sign <= 0:
            raise ValueError("intermediate Gaussian covariance must be positive definite")
        quadratic = mean_difference @ np.linalg.solve(mixed_covariance, mean_difference)
        corrections[index] = -0.5 * (
            (1.0 - temperature) * target_logdet
            + temperature * initial_logdet
            - mixed_logdet
            - temperature * (1.0 - temperature) * quadratic
        )
    return corrections


def _gaussian_overlap_log_correction_derivative(
    temperatures: np.ndarray,
    target_covariance: np.ndarray,
    target_mean: np.ndarray,
    initial_covariance: np.ndarray,
    initial_mean: np.ndarray,
) -> np.ndarray:
    """Return the exact temperature derivative of the overlap correction."""

    target_sign, target_logdet = np.linalg.slogdet(target_covariance)
    initial_sign, initial_logdet = np.linalg.slogdet(initial_covariance)
    if target_sign <= 0 or initial_sign <= 0:
        raise ValueError("Gaussian covariance matrices must be positive definite")

    covariance_difference = initial_covariance - target_covariance
    mean_difference = target_mean - initial_mean
    derivatives = np.empty_like(temperatures)
    for index, temperature in enumerate(temperatures):
        mixed_covariance = target_covariance + temperature * covariance_difference
        mixed_sign, _ = np.linalg.slogdet(mixed_covariance)
        if mixed_sign <= 0:
            raise ValueError("intermediate Gaussian covariance must be positive definite")
        solved_mean = np.linalg.solve(mixed_covariance, mean_difference)
        quadratic = mean_difference @ solved_mean
        quadratic_derivative = -(solved_mean @ covariance_difference @ solved_mean)
        bracket_derivative = (
            initial_logdet
            - target_logdet
            - np.trace(np.linalg.solve(mixed_covariance, covariance_difference))
            - (1.0 - 2.0 * temperature) * quadratic
            - temperature * (1.0 - temperature) * quadratic_derivative
        )
        derivatives[index] = -0.5 * bracket_derivative
    return derivatives


def gaussian_two_model_paths(
    temperatures: np.ndarray,
    scales: tuple[float, ...] = DEFAULT_SCALES,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Compute optimised and standard model-two probability paths."""

    temperatures = np.asarray(temperatures, dtype=float)
    if temperatures.ndim != 1 or np.any((temperatures < 0.0) | (temperatures > 1.0)):
        raise ValueError("temperatures must be a one-dimensional array in [0, 1]")
    if any(scale <= 0.0 for scale in scales):
        raise ValueError("Gaussian scales must be positive")

    initial_model_mass = np.asarray([0.5, 0.5])
    target_model_mass = np.asarray([0.25, 0.75])
    base_log_masses = (1.0 - temperatures)[None, :] * np.log(initial_model_mass)[:, None] + temperatures[
        None, :
    ] * np.log(target_model_mass)[:, None]
    optimised = _normalise_log_masses(base_log_masses)[1]

    model_one_correction = _gaussian_overlap_log_correction(
        temperatures,
        target_covariance=np.asarray([[1.0]]),
        target_mean=np.asarray([0.0]),
        initial_covariance=np.asarray([[4.0]]),
        initial_mean=np.asarray([0.0]),
    )
    standard: dict[float, np.ndarray] = {}
    base_model_two_covariance = np.eye(2)
    for scale in scales:
        model_two_correction = _gaussian_overlap_log_correction(
            temperatures,
            target_covariance=scale**2 * base_model_two_covariance,
            target_mean=np.asarray([1.0, 1.0]),
            initial_covariance=4.0 * np.eye(2),
            initial_mean=np.asarray([0.0, 0.0]),
        )
        corrections = np.vstack((model_one_correction, model_two_correction))
        standard[scale] = _normalise_log_masses(base_log_masses - corrections)[1]
    return optimised, standard


def gaussian_two_model_log_odds_derivatives(
    temperatures: np.ndarray,
    scales: tuple[float, ...] = DEFAULT_SCALES,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Compute exact derivatives of model-two versus model-one log odds."""

    temperatures = np.asarray(temperatures, dtype=float)
    if temperatures.ndim != 1 or np.any((temperatures < 0.0) | (temperatures > 1.0)):
        raise ValueError("temperatures must be a one-dimensional array in [0, 1]")
    if any(scale <= 0.0 for scale in scales):
        raise ValueError("Gaussian scales must be positive")

    endpoint_log_odds_displacement = np.log(0.75 / 0.25) - np.log(0.5 / 0.5)
    optimised = np.full_like(temperatures, endpoint_log_odds_displacement)
    model_one_derivative = _gaussian_overlap_log_correction_derivative(
        temperatures,
        target_covariance=np.asarray([[1.0]]),
        target_mean=np.asarray([0.0]),
        initial_covariance=np.asarray([[4.0]]),
        initial_mean=np.asarray([0.0]),
    )
    standard: dict[float, np.ndarray] = {}
    base_model_two_covariance = np.eye(2)
    for scale in scales:
        model_two_derivative = _gaussian_overlap_log_correction_derivative(
            temperatures,
            target_covariance=scale**2 * base_model_two_covariance,
            target_mean=np.asarray([1.0, 1.0]),
            initial_covariance=4.0 * np.eye(2),
            initial_mean=np.asarray([0.0, 0.0]),
        )
        standard[scale] = endpoint_log_odds_displacement + model_one_derivative - model_two_derivative
    return optimised, standard


def write_gaussian_two_model_path_figure(
    pdf_path: Path,
    svg_path: Path,
    *,
    n_temperatures: int = 1001,
) -> None:
    """Write the exact two-model Gaussian path comparison as PDF and SVG."""

    if n_temperatures < 2:
        raise ValueError("n_temperatures must be at least two")
    temperatures = np.linspace(0.0, 1.0, n_temperatures)
    optimised, standard = gaussian_two_model_paths(temperatures)
    optimised_derivative, standard_derivatives = gaussian_two_model_log_odds_derivatives(temperatures)

    line_styles = ("--", "-.", ":", (0, (1, 5)))
    with paper_style():
        figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
        probability_axis, derivative_axis = axes
        probability_axis.plot(
            temperatures,
            optimised,
            color=REFERENCE_COLOUR,
            linewidth=1.1,
            label="Optimised marginal path",
        )
        for (scale, probabilities), line_style in zip(standard.items(), line_styles, strict=True):
            probability_axis.plot(
                temperatures,
                probabilities,
                color="#111111",
                linestyle=line_style,
                linewidth=0.75,
                label=rf"Standard joint geometric path, $\varsigma={scale:g}$",
            )

        derivative_axis.plot(
            temperatures,
            optimised_derivative,
            color=REFERENCE_COLOUR,
            linewidth=1.1,
        )
        for (scale, derivatives), line_style in zip(standard_derivatives.items(), line_styles, strict=True):
            derivative_axis.plot(
                temperatures,
                derivatives,
                color="#111111",
                linestyle=line_style,
                linewidth=0.75,
            )

        probability_axis.set_title("Marginal model probability")
        probability_axis.set_ylabel(r"$\pi_\beta(m=2)$")
        probability_axis.set_ylim(-0.02, 0.82)

        derivative_axis.set_title("Marginal log-odds velocity")
        derivative_axis.set_ylabel(
            r"$\frac{\mathrm{d}}{\mathrm{d}\beta}"
            r"\log\!\left\{\frac{\pi_\beta(m=2)}{\pi_\beta(m=1)}\right\}$"
        )
        symlog_base = 10.0
        smooth_linscale = (1.0 - symlog_base**-1) / np.log(symlog_base)
        derivative_axis.set_yscale(
            "symlog",
            linthresh=1.0,
            linscale=smooth_linscale,
            base=symlog_base,
        )
        derivative_axis.axhline(0.0, color=ZERO_COLOUR, linewidth=0.45, zorder=0)
        derivative_axis.text(
            0.03,
            0.04,
            "symmetric log scale",
            transform=derivative_axis.transAxes,
            color="#4b5563",
            fontsize=6.25,
        )

        for axis in axes:
            axis.set_xlabel(r"Inverse temperature, $\beta$")
            axis.set_xlim(0.0, 1.0)
            style_axis(axis)

        handles, labels = probability_axis.get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=2,
        )
        figure.tight_layout(rect=(0.0, 0.22, 1.0, 1.0))
        save_paper_figure(figure, svg_path, pdf_path)
        plt.close(figure)
