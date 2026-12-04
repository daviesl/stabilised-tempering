"""Gaussian mixture model paper figures from saved artifacts."""

from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sttmcjax.plotting.paper_style import (
    METHOD_COLOURS,
    METHOD_LABELS,
    REFERENCE_COLOUR,
    deterministic_jitter,
    paper_style,
    plt,
    save_paper_figure,
    style_axis,
)
from sttmcjax.plotting.robust_vs import ideal_model_path

DEFAULT_METHODS = (
    "standard",
    "tangent",
    "oer_tangent",
)
MODEL_IDS = tuple(range(2, 21))
TRUE_WEIGHTS = np.asarray(
    [
        0.23309520109835222,
        0.09750808008555807,
        0.05086249070869523,
        0.29926440158877277,
        0.14797761450138355,
        0.17129221201723815,
    ]
)
TRUE_MEANS = np.asarray(
    [
        -15.210453527673495,
        2.7974970119804587,
        6.351945585370158,
        7.204902961097776,
        8.370282720999706,
        10.533147137595467,
    ]
)
TRUE_SDS = np.asarray(
    [4.069460008771191, 1.0016797272107334, 7.106655720200684, 6.503095089279876, 6.246198061257728, 17.572883741655385]
)


@dataclass(frozen=True)
class GMMPathRun:
    """One GMM probability-path run with its method label, seed, temperatures, and model probabilities."""

    method: str
    seed: int
    temperatures: np.ndarray
    model_probabilities: dict[int, np.ndarray]
    final_probabilities: dict[int, float]


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of string-valued row mappings."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_reference_probabilities(path_dir: Path) -> dict[int, float]:
    """Read GMM reference model probabilities from a result directory.

    Return a mapping from model identifier to probability."""
    if path_dir.is_file():
        rows = _read_rows(path_dir)
        return {model: float(np.mean([float(row[f"final_prob_{model}"]) for row in rows])) for model in MODEL_IDS}
    runs = []
    for path in sorted(path_dir.glob("gmm_standard_N50000_seed*_path.csv")):
        rows = _read_rows(path)
        if not rows:
            raise ValueError(f"reference path artifact is empty: {path}")
        runs.append(rows[-1])
    if not runs:
        raise ValueError(f"no GMM reference paths found in {path_dir}")
    return {model: float(np.mean([float(row[f"model_prob_{model}"]) for row in runs])) for model in MODEL_IDS}


def read_path_runs(
    path_dir: Path | list[Path], n_particles: int, methods: tuple[str, ...] = DEFAULT_METHODS
) -> list[GMMPathRun]:
    """Read and validate GMM probability paths for selected methods and particle count.

    Return one structured run per method and seed."""
    if isinstance(path_dir, Path) and path_dir.is_file():
        rows = _read_rows(path_dir)
        summaries = _read_rows(path_dir.parent / "runs.csv")
        summary_by_run = {(row["method"], int(row["sampler_seed"])): row for row in summaries}
        grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
        for row in rows:
            key = (row["method"], int(row["sampler_seed"]))
            if key[0] in methods:
                grouped.setdefault(key, []).append(row)
        runs = []
        for (method, seed), group in sorted(grouped.items()):
            summary = summary_by_run[(method, seed)]
            runs.append(
                GMMPathRun(
                    method,
                    seed,
                    np.asarray([float(row["temperature"]) for row in group]),
                    {model: np.asarray([float(row[f"model_prob_{model}"]) for row in group]) for model in MODEL_IDS},
                    {model: float(summary[f"final_count_prob_{model}"]) for model in MODEL_IDS},
                )
            )
        return runs
    runs = []
    path_dirs = [path_dir] if isinstance(path_dir, Path) else path_dir
    seen: set[tuple[str, int]] = set()
    for method in methods:
        for directory in path_dirs:
            for path in sorted(directory.glob(f"gmm_{method}_N{n_particles}_seed*_path.csv")):
                seed = int(path.stem.rsplit("seed", maxsplit=1)[1].removesuffix("_path"))
                key = (method, seed)
                if key in seen:
                    continue
                seen.add(key)
                rows = _read_rows(path)
                if not rows:
                    raise ValueError(f"path artifact is empty: {path}")
                temperatures = np.asarray([float(row["temperature"]) for row in rows])
                model_probabilities = {
                    model: np.asarray([float(row[f"model_prob_{model}"]) for row in rows]) for model in MODEL_IDS
                }
                final = rows[-1]
                final_probabilities = {model: float(final[f"model_count_{model}"]) / n_particles for model in MODEL_IDS}
                runs.append(GMMPathRun(method, seed, temperatures, model_probabilities, final_probabilities))
    return runs


def final_probability_values(runs: list[GMMPathRun]) -> dict[str, dict[int, np.ndarray]]:
    """Collect endpoint model probabilities by method and model.

    The nested mapping is suitable for grouped box plots."""
    values: dict[str, dict[int, list[float]]] = {}
    for run in runs:
        for model, value in run.final_probabilities.items():
            values.setdefault(run.method, {}).setdefault(model, []).append(value)
    return {
        method: {model: np.asarray(v) for model, v in model_values.items()} for method, model_values in values.items()
    }


def write_selected_path_figure(
    svg_path: Path,
    pdf_path: Path,
    runs: list[GMMPathRun],
    reference: dict[int, float],
    selected_models: tuple[int, ...] = (6, 9, 20),
) -> None:
    """Write selected GMM intermediate probability paths as matching SVG and PDF files.

    Run-level curves retain method colours and reference values are shown at the endpoint."""
    methods = tuple(method for method in DEFAULT_METHODS if any(run.method == method for run in runs))
    if not methods:
        methods = tuple(sorted({run.method for run in runs}))
    ideal_temps = np.concatenate([np.asarray([0.0]), np.geomspace(1.0e-4, 1.0, 256)])
    grouped = {method: [run for run in runs if run.method == method] for method in methods}
    with paper_style():
        figure, axes = plt.subplots(
            len(selected_models),
            len(methods),
            figsize=(6.5, 5.0),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for row, model in enumerate(selected_models):
            ideal = ideal_model_path(ideal_temps, reference, model)
            for column, method in enumerate(methods):
                axis = axes[row, column]
                colour = METHOD_COLOURS[method]
                for run in grouped[method]:
                    axis.plot(
                        run.temperatures,
                        run.model_probabilities[model],
                        color=colour,
                        linewidth=0.4,
                        alpha=0.18,
                    )
                axis.plot(ideal_temps, ideal, color=REFERENCE_COLOUR, linewidth=0.85)
                axis.set_xscale("symlog", linthresh=1.0e-2)
                axis.set_yscale("symlog", linthresh=1.0e-2)
                axis.set_xlim(0.0, 1.0)
                axis.set_ylim(0.0, 1.0)
                if row == 0:
                    axis.set_title(METHOD_LABELS[method])
                if row == len(selected_models) - 1:
                    axis.set_xlabel(r"Inverse temperature, $\beta$")
                if column == 0:
                    axis.set_ylabel(rf"Model probability, $\pi_\beta(m={model})$")
                style_axis(axis)
        handles = [
            Line2D([0], [0], color="#4b5563", linewidth=0.55, alpha=0.7, label="Individual runs"),
            Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.85, label="Optimised mass-stabilised path"),
        ]
        figure.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
        figure.subplots_adjust(left=0.10, right=0.995, top=0.94, bottom=0.15, hspace=0.36, wspace=0.18)
        save_paper_figure(figure, svg_path, pdf_path)
        plt.close(figure)


def write_final_box_figure(
    svg_path: Path, pdf_path: Path, values: dict[str, dict[int, np.ndarray]], reference: dict[int, float]
) -> None:
    """Write grouped endpoint GMM box plots with run-level points and reference lines.

    The figure uses the shared journal style."""
    methods = tuple(method for method in DEFAULT_METHODS if method in values)
    if not methods:
        methods = tuple(sorted(values))
    ymax = max(max(reference.values()), *(float(np.max(values[m][k])) for m in methods for k in MODEL_IDS)) * 1.18
    ymax = max(0.12, ymax)
    with paper_style():
        figure, axis = plt.subplots(figsize=(6.5, 3.0))
        centres = np.arange(len(MODEL_IDS), dtype=float)
        group_width = 0.78
        box_width = group_width / max(len(methods), 1) * 0.78
        for method_index, method in enumerate(methods):
            offset = (method_index - (len(methods) - 1) / 2) * group_width / len(methods)
            positions = centres + offset
            samples = [values[method][model] for model in MODEL_IDS]
            boxes = axis.boxplot(
                samples,
                positions=positions,
                widths=box_width,
                whis=(5, 95),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            colour = METHOD_COLOURS[method]
            for box in boxes["boxes"]:
                box.set(facecolor="white", edgecolor=colour, linewidth=0.5)
            for artist in (*boxes["whiskers"], *boxes["caps"], *boxes["medians"]):
                artist.set(color=colour, linewidth=0.5)
            for position, sample in zip(positions, samples, strict=True):
                axis.scatter(
                    position + deterministic_jitter(sample.size, box_width * 0.55),
                    sample,
                    s=4,
                    color=colour,
                    alpha=0.20,
                    linewidths=0,
                    zorder=2,
                )
        axis.hlines(
            [reference[model] for model in MODEL_IDS],
            centres - group_width / 2,
            centres + group_width / 2,
            color=REFERENCE_COLOUR,
            linewidth=0.7,
            zorder=4,
        )
        axis.set_xticks(centres, [str(model) for model in MODEL_IDS])
        axis.tick_params(axis="x", labelsize=6.0)
        axis.set_xlabel(r"Number of mixture components, $m$")
        axis.set_ylabel("Final model probability")
        axis.set_xlim(-0.55, len(MODEL_IDS) - 0.45)
        axis.set_ylim(0.0, ymax)
        style_axis(axis, grid_axis="y")
        handles = [
            Patch(facecolor="white", edgecolor=METHOD_COLOURS[method], label=METHOD_LABELS[method])
            for method in methods
        ]
        handles.append(Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.7, label="Reference"))
        figure.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
        figure.subplots_adjust(left=0.10, right=0.995, top=0.97, bottom=0.31)
        save_paper_figure(figure, svg_path, pdf_path)
        plt.close(figure)


def write_data_histogram_figure(svg_path: Path, pdf_path: Path, data_path: Path) -> None:
    """Write the observed GMM-data histogram as matching SVG and PDF files.

    The packaged NumPy dataset is loaded from ``data_path``."""
    y = np.loadtxt(data_path)
    grid = np.linspace(float(y.min()) - 5.0, float(y.max()) + 5.0, 420)
    bins = np.linspace(float(y.min()) - 2.0, float(y.max()) + 2.0, 42)
    normal = np.exp(-0.5 * ((grid[:, None] - TRUE_MEANS[None, :]) / TRUE_SDS[None, :]) ** 2) / (
        TRUE_SDS[None, :] * np.sqrt(2.0 * np.pi)
    )
    components = TRUE_WEIGHTS[None, :] * normal
    total = components.sum(axis=1)
    with paper_style():
        figure, axis = plt.subplots(figsize=(6.5, 3.2))
        axis.hist(
            y,
            bins=bins,
            density=True,
            color="#d1d5db",
            edgecolor="white",
            linewidth=0.25,
        )
        for component in components.T:
            axis.plot(grid, component, color="#9ca3af", linewidth=0.5, alpha=0.85)
        axis.plot(grid, total, color=METHOD_COLOURS["tangent"], linewidth=1.0)
        axis.set_xlabel("Observation")
        axis.set_ylabel("Density")
        axis.set_xlim(float(bins[0]), float(bins[-1]))
        style_axis(axis)
        figure.subplots_adjust(left=0.11, right=0.99, top=0.98, bottom=0.18)
        save_paper_figure(figure, svg_path, pdf_path)
        plt.close(figure)
