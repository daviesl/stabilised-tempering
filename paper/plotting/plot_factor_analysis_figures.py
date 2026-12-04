"""Generate the four-model factor-analysis paper figures."""

from __future__ import annotations

import argparse
import csv
import gzip
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-sttmcjax")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sttmcjax.plotting.paper_style import (
    METHOD_COLOURS,
    METHOD_LABELS,
    REFERENCE_COLOUR,
    paper_style,
    save_paper_figure,
    style_axis,
)
from sttmcjax.plotting.robust_vs import ideal_model_path


METHODS = ("standard", "tangent", "oer_tangent")


@dataclass(frozen=True)
class Run:
    method: str
    seed: int
    temperatures: np.ndarray
    model_two_probabilities: np.ndarray
    final_probabilities: np.ndarray


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV artifact as string-valued row mappings."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_runs(root: Path) -> list[Run]:
    """Join compact path and endpoint tables into factor-analysis runs."""
    with gzip.open(root / "paths.csv.gz", "rt", newline="", encoding="utf-8") as handle:
        path_rows = list(csv.DictReader(handle))
    summary_rows = read_rows(root / "runs.csv")
    summary_by_run = {(row["method"], int(row["sampler_seed"])): row for row in summary_rows}
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in path_rows:
        grouped.setdefault((row["method"], int(row["sampler_seed"])), []).append(row)
    runs = []
    for (method, seed), rows in sorted(grouped.items()):
        summary = summary_by_run[(method, seed)]
        runs.append(
            Run(
                method=method,
                seed=seed,
                temperatures=np.asarray([float(row["temperature"]) for row in rows]),
                model_two_probabilities=np.asarray([float(row["model_prob_2"]) for row in rows]),
                final_probabilities=np.asarray([float(summary[f"final_prob_{model}"]) for model in range(1, 5)]),
            )
        )
    missing = [method for method in METHODS if not any(run.method == method for run in runs)]
    if missing:
        raise ValueError(f"missing factor-analysis runs for methods: {missing}")
    return runs


def read_gold(path: Path) -> dict[int, float]:
    """Load fixed-model reference probabilities indexed by factor count."""
    return {int(row["model"]): float(row["gold_model_probability"]) for row in read_rows(path)}


def _write_path_figure(path: Path, runs: list[Run], gold: dict[int, float]) -> None:
    """Plot the two-factor intermediate probability path for all methods."""
    figure, axes = plt.subplots(1, 3, figsize=(6.5, 2.8), sharex=True, sharey=True)
    ideal_temperatures = np.concatenate(([0.0], np.geomspace(1.0e-5, 1.0, 500)))
    ideal_probabilities = ideal_model_path(ideal_temperatures, gold, 2)
    for axis, method in zip(axes, METHODS, strict=True):
        colour = METHOD_COLOURS[method]
        for run in (item for item in runs if item.method == method):
            axis.plot(
                run.temperatures,
                run.model_two_probabilities,
                color=colour,
                linewidth=0.4,
                alpha=0.18,
            )
        axis.plot(ideal_temperatures, ideal_probabilities, color=REFERENCE_COLOUR, linewidth=0.85)
        axis.set_title(METHOD_LABELS[method])
        axis.set_xscale("symlog", linthresh=1.0e-2, linscale=1.0)
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel(r"Inverse temperature, $\beta$")
        style_axis(axis)
    axes[0].set_ylabel("Model probability")
    handles = [
        Line2D([0], [0], color=METHOD_COLOURS["standard"], linewidth=0.7, label="Individual runs"),
        Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.85, label="Optimised mass-stabilised path"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.85, bottom=0.27, wspace=0.16)
    save_paper_figure(figure, path.with_suffix(".svg"), path.with_suffix(".pdf"))
    plt.close(figure)


def write_path_figure(path: Path, runs: list[Run], gold: dict[int, float]) -> None:
    """Write factor-analysis paths using the shared paper style."""

    with paper_style():
        _write_path_figure(path, runs, gold)


def _write_endpoint_figure(path: Path, runs: list[Run], gold: dict[int, float]) -> None:
    """Plot run-level endpoint probabilities against fixed-model references."""
    figure, axes = plt.subplots(1, 4, figsize=(6.5, 2.8))
    limits = {
        1: (-5.0e-5, 1.0e-3),
        2: (0.84, 0.99),
        3: (0.0, 0.12),
        4: (0.0, 0.025),
    }
    for model, axis in enumerate(axes, start=1):
        samples = [
            np.asarray([run.final_probabilities[model - 1] for run in runs if run.method == method])
            for method in METHODS
        ]
        nondegenerate = not all(np.all(sample == sample[0]) for sample in samples)
        boxes = None
        if nondegenerate:
            boxes = axis.boxplot(
                samples,
                positions=np.arange(1, 4),
                widths=0.48,
                whis=(5, 95),
                showfliers=False,
                patch_artist=True,
            )
        for method_index, (method, sample) in enumerate(zip(METHODS, samples, strict=True), start=1):
            colour = METHOD_COLOURS[method]
            if boxes is None:
                axis.hlines(sample[0], method_index - 0.24, method_index + 0.24, color=colour, linewidth=0.7)
            else:
                boxes["boxes"][method_index - 1].set(facecolor="white", edgecolor=colour)
                for group in ("whiskers", "caps"):
                    for artist in boxes[group][2 * (method_index - 1) : 2 * method_index]:
                        artist.set(color=colour, linewidth=0.55)
                boxes["medians"][method_index - 1].set(color=colour, linewidth=0.7)
            jitter = ((np.arange(sample.size) * 37) % 17 - 8) * 0.006
            axis.scatter(
                method_index + jitter,
                sample,
                color=colour,
                s=7,
                alpha=0.25,
                linewidths=0,
                zorder=2,
            )
        axis.axhline(gold[model], color=REFERENCE_COLOUR, linewidth=0.75, zorder=1)
        axis.set_title(f"Model $m={model}$")
        axis.set_xlim(0.5, 3.5)
        axis.set_ylim(*limits[model])
        if model == 1:
            axis.set_yticks([0.0, 5.0e-4, 1.0e-3])
        axis.set_xticks([])
        style_axis(axis, grid_axis="y")
    axes[0].set_ylabel("Final model probability")
    handles = [
        Patch(facecolor="white", edgecolor=METHOD_COLOURS[method], label=METHOD_LABELS[method]) for method in METHODS
    ]
    handles.append(Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.75, label="Fixed-model SMC reference"))
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.85, bottom=0.28, wspace=0.38)
    save_paper_figure(figure, path.with_suffix(".svg"), path.with_suffix(".pdf"))
    plt.close(figure)


def write_endpoint_figure(path: Path, runs: list[Run], gold: dict[int, float]) -> None:
    """Write factor-analysis endpoints using the shared paper style."""

    with paper_style():
        _write_endpoint_figure(path, runs, gold)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("paper/results/factor_analysis"),
    )
    parser.add_argument(
        "--gold-summary",
        type=Path,
        default=Path("paper/results/factor_analysis/reference/fixed_model_probability_summary.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/generated/figures"),
    )
    args = parser.parse_args(argv)
    runs = read_runs(args.results_root)
    gold = read_gold(args.gold_summary)
    write_path_figure(args.output_dir / "factor_analysis_model2_paths", runs, gold)
    write_endpoint_figure(args.output_dir / "factor_analysis_final_probabilities", runs, gold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
