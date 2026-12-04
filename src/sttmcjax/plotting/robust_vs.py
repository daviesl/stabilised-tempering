"""Robust variable-selection paper figures from saved artifacts."""

from __future__ import annotations

import csv
import gzip
from collections.abc import Mapping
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

DEFAULT_METHODS = (
    "standard",
    "tangent",
    "oer_tangent",
)
MODEL_LABELS = {
    0: "(1,0,0,0)",
    1: "(1,1,0,0)",
    2: "(1,0,1,0)",
    3: "(1,1,1,0)",
    4: "(1,0,0,1)",
    5: "(1,1,0,1)",
    6: "(1,0,1,1)",
    7: "(1,1,1,1)",
}


@dataclass(frozen=True)
class PathRun:
    """One robust-variable-selection probability-path run and its identifying metadata."""

    method: str
    seed: int
    temperatures: np.ndarray
    model_probability: np.ndarray
    final_probabilities: dict[int, float]


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of string-valued row mappings."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_gold_probabilities(summary_path: Path) -> dict[int, float]:
    """Read robust-VS reference probabilities from a summary CSV.

    Return probabilities keyed by integer model identifier."""
    rows = _read_rows(summary_path)
    if not rows:
        raise ValueError(f"gold summary is empty: {summary_path}")
    if "model" in rows[0]:
        probability_column = "mean_probability" if "mean_probability" in rows[0] else "gold_model_probability"
        return {int(row["model"]): float(row[probability_column]) for row in rows}
    models = sorted(int(key.removeprefix("final_prob_")) for key in rows[0] if key.startswith("final_prob_"))
    return {model: float(np.mean([float(row[f"final_prob_{model}"]) for row in rows])) for model in models}


def read_path_runs(
    path_dir: Path | list[Path], model: int, n_particles: int, methods: tuple[str, ...] = DEFAULT_METHODS
) -> list[PathRun]:
    """Read robust-VS probability paths for one model and particle count.

    Only requested methods are retained and each run is validated for a complete schedule."""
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
            final_probabilities = {model_id: float(summary[f"final_count_prob_{model_id}"]) for model_id in range(8)}
            runs.append(
                PathRun(
                    method,
                    seed,
                    np.asarray([float(row["temperature"]) for row in group]),
                    np.asarray([float(row[f"model_prob_{model}"]) for row in group]),
                    final_probabilities,
                )
            )
        return runs
    runs = []
    path_dirs = [path_dir] if isinstance(path_dir, Path) else path_dir
    seen: set[tuple[str, int]] = set()
    for method in methods:
        for directory in path_dirs:
            for path in sorted(directory.glob(f"robust_vs_{method}_N{n_particles}_seed*_path.csv")):
                seed = int(path.stem.rsplit("seed", maxsplit=1)[1].removesuffix("_path"))
                key = (method, seed)
                if key in seen:
                    continue
                seen.add(key)
                rows = _read_rows(path)
                if not rows:
                    raise ValueError(f"path artifact is empty: {path}")
                temperatures = np.asarray([float(row["temperature"]) for row in rows])
                model_probability = np.asarray([float(row[f"model_prob_{model}"]) for row in rows])
                final = rows[-1]
                final_probabilities = {
                    int(key.removeprefix("model_count_")): float(value) / n_particles
                    for key, value in final.items()
                    if key.startswith("model_count_")
                }
                runs.append(PathRun(method, seed, temperatures, model_probability, final_probabilities))
    return runs


def ideal_model_path(
    temperatures: np.ndarray,
    endpoint_probabilities: Mapping[int, float],
    model: int,
    initial_probabilities: Mapping[int, float] | None = None,
) -> np.ndarray:
    """Return the normalised geometric path over the complete model set."""

    models = tuple(sorted(endpoint_probabilities))
    if model not in endpoint_probabilities:
        raise ValueError(f"model {model} is absent from the endpoint probabilities")
    endpoint = np.asarray([endpoint_probabilities[item] for item in models], dtype=float)
    if initial_probabilities is None:
        initial = np.full(len(models), 1.0 / len(models))
    else:
        if set(initial_probabilities) != set(models):
            raise ValueError("initial and endpoint probabilities must use the same model set")
        initial = np.asarray([initial_probabilities[item] for item in models], dtype=float)
    if np.any(initial < 0.0) or np.any(endpoint < 0.0):
        raise ValueError("model probabilities must be nonnegative")
    if initial.sum() <= 0.0 or endpoint.sum() <= 0.0:
        raise ValueError("model probabilities must have positive total mass")

    initial /= initial.sum()
    endpoint /= endpoint.sum()
    temperatures = np.asarray(temperatures, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_initial = np.log(initial)
        log_endpoint = np.log(endpoint)
        log_masses = (1.0 - temperatures)[None, :] * log_initial[:, None] + temperatures[None, :] * log_endpoint[
            :, None
        ]
    if np.any(temperatures == 0.0):
        log_masses[:, temperatures == 0.0] = log_initial[:, None]
    if np.any(temperatures == 1.0):
        log_masses[:, temperatures == 1.0] = log_endpoint[:, None]
    maximum = np.max(log_masses, axis=0, keepdims=True)
    masses = np.exp(log_masses - maximum)
    probabilities = masses / masses.sum(axis=0, keepdims=True)
    return probabilities[models.index(model)]


def final_probability_values(runs: list[PathRun]) -> dict[str, dict[int, np.ndarray]]:
    """Collect robust-VS endpoint probabilities by method and model.

    The result is arranged for grouped endpoint plotting."""
    values: dict[str, dict[int, list[float]]] = {}
    for run in runs:
        for model, value in run.final_probabilities.items():
            values.setdefault(run.method, {}).setdefault(model, []).append(value)
    return {
        method: {model: np.asarray(v) for model, v in model_values.items()} for method, model_values in values.items()
    }


def write_model_path_figure(
    svg_path: Path,
    pdf_path: Path,
    runs: list[PathRun],
    model: int,
    gold: Mapping[int, float],
) -> None:
    """Write one robust-VS model probability-path comparison as SVG and PDF.

    The reference endpoint is included using the shared method styling."""
    methods = tuple(method for method in DEFAULT_METHODS if any(run.method == method for run in runs))
    if not methods:
        methods = tuple(sorted({run.method for run in runs}))
    ideal_temps = np.concatenate([np.asarray([0.0]), np.geomspace(1.0e-4, 1.0, 256)])
    ideal_probs = ideal_model_path(ideal_temps, gold, model)
    grouped = {method: [run for run in runs if run.method == method] for method in methods}
    with paper_style():
        figure, axes = plt.subplots(1, len(methods), figsize=(6.5, 2.8), squeeze=False)
        for axis, method in zip(axes[0], methods, strict=True):
            colour = METHOD_COLOURS[method]
            for run in grouped[method]:
                axis.plot(run.temperatures, run.model_probability, color=colour, linewidth=0.4, alpha=0.18)
            axis.plot(ideal_temps, ideal_probs, color=REFERENCE_COLOUR, linewidth=0.85)
            axis.set_title(METHOD_LABELS[method])
            axis.set_xscale("symlog", linthresh=1.0e-2)
            axis.set_yscale("symlog", linthresh=1.0e-2)
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            axis.set_xlabel(r"Inverse temperature, $\beta$")
            style_axis(axis)
        axes[0, 0].set_ylabel(r"Model probability, $\pi_\beta(m)$")
        handles = [
            Line2D([0], [0], color="#4b5563", linewidth=0.55, alpha=0.7, label="Individual runs"),
            Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.85, label="Optimised mass-stabilised path"),
        ]
        figure.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
        figure.text(0.5, 0.12, rf"Model $m={MODEL_LABELS[model]}$", ha="center")
        figure.subplots_adjust(left=0.09, right=0.995, top=0.85, bottom=0.32, wspace=0.18)
        save_paper_figure(figure, svg_path, pdf_path)
        plt.close(figure)


def write_final_box_figure(
    svg_path: Path,
    pdf_path: Path,
    values: dict[str, dict[int, np.ndarray]],
    gold: dict[int, float],
) -> None:
    """Write robust-VS endpoint box plots with transparent boxes and run-level points.

    Reference probabilities are drawn independently in each panel."""
    methods = tuple(method for method in DEFAULT_METHODS if method in values)
    row_ymax = (0.7, 0.3)
    with paper_style():
        figure, axes = plt.subplots(2, 4, figsize=(6.5, 4.1), squeeze=False)
        for model, axis in enumerate(axes.flat):
            row = model // 4
            positions = np.arange(1, len(methods) + 1, dtype=float)
            samples = [values[method][model] for method in methods]
            boxes = axis.boxplot(
                samples,
                positions=positions,
                widths=0.48,
                whis=(5, 95),
                showfliers=False,
                patch_artist=True,
            )
            for index, (method, sample) in enumerate(zip(methods, samples, strict=True)):
                colour = METHOD_COLOURS[method]
                boxes["boxes"][index].set(facecolor="white", edgecolor=colour, linewidth=0.55)
                boxes["medians"][index].set(color=colour, linewidth=0.7)
                for key in ("whiskers", "caps"):
                    for artist in boxes[key][2 * index : 2 * index + 2]:
                        artist.set(color=colour, linewidth=0.5)
                axis.scatter(
                    positions[index] + deterministic_jitter(sample.size, 0.10),
                    sample,
                    color=colour,
                    s=6,
                    alpha=0.22,
                    linewidths=0,
                    zorder=2,
                )
            axis.axhline(gold[model], color=REFERENCE_COLOUR, linewidth=0.7, zorder=1)
            axis.set_title(rf"$m={MODEL_LABELS[model]}$")
            axis.set_xlim(0.5, len(methods) + 0.5)
            axis.set_ylim(0.0, row_ymax[row])
            axis.set_xticks([])
            style_axis(axis, grid_axis="y")
            if model % 4 == 0:
                axis.set_ylabel("Final model probability")
        handles = [
            Patch(facecolor="white", edgecolor=METHOD_COLOURS[method], label=METHOD_LABELS[method])
            for method in methods
        ]
        handles.append(Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.7, label="Fixed-model SMC reference"))
        figure.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
        figure.subplots_adjust(left=0.10, right=0.995, top=0.92, bottom=0.22, hspace=0.38, wspace=0.38)
        save_paper_figure(figure, svg_path, pdf_path)
        plt.close(figure)
