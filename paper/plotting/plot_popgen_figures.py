"""Generate population-genetics paper figures from saved diagnostics."""

from __future__ import annotations

import argparse
import csv
import gzip
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-sttmcjax")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sttmcjax.plotting.endpoint_probabilities import (
    EndpointPanel,
    read_wide_endpoint_values,
    write_grouped_endpoint_figure,
)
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
ENDPOINT_METHODS = ("standard", "tangent", "oer_tangent", "interacting")


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of string-valued row mappings."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _reference_probabilities(reference_root: Path, data_seed: int) -> dict[int, float]:
    """Load fixed-model reference probabilities for one generated dataset."""
    summary_path = reference_root / f"data_seed_{data_seed}" / "fixed_model_probability_summary.csv"
    rows = _read_rows(summary_path)
    return {int(row["model"]): float(row["mean_probability"]) for row in rows}


def _read_model_path(path: Path, model: int) -> tuple[np.ndarray, np.ndarray]:
    """Read temperatures and one model's probabilities from diagnostics."""
    rows = _read_rows(path)
    if not rows:
        raise ValueError(f"empty diagnostics artifact: {path}")
    temperatures = np.asarray([float(row["temperature"]) for row in rows])
    probabilities = np.asarray([float(row[f"model_prob_{model}"]) for row in rows])
    return temperatures, probabilities


def _write_popgen_seed2012_path_figure(
    paths_path: Path,
    reference_root: Path,
    svg_path: Path,
    pdf_path: Path,
    data_seed: int = 2012,
    models: tuple[int, ...] = (6, 7),
) -> None:
    """Plot the data-seed-2012 intermediate model-probability comparison."""
    reference = _reference_probabilities(reference_root, data_seed)
    with gzip.open(paths_path, "rt", newline="", encoding="utf-8") as handle:
        path_rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(
        nrows=len(models),
        ncols=len(METHODS),
        figsize=(6.5, 4.4),
        sharex=True,
        sharey=True,
    )
    if len(models) == 1:
        axes = np.asarray([axes])

    ideal_temps = np.concatenate([np.asarray([0.0]), np.geomspace(1.0e-4, 1.0, 256)])
    for row_idx, model in enumerate(models):
        ideal_probs = ideal_model_path(ideal_temps, reference, model)
        for col_idx, method in enumerate(METHODS):
            ax = axes[row_idx, col_idx]
            selected = [row for row in path_rows if row["method"] == method and int(row["data_seed"]) == data_seed]
            seeds = sorted({int(row["sampler_seed"]) for row in selected})
            if not seeds:
                raise ValueError(f"no compact paths found for {method}, data seed {data_seed}")
            for seed in seeds:
                rows = [row for row in selected if int(row["sampler_seed"]) == seed]
                temperatures = np.asarray([float(row["temperature"]) for row in rows])
                probabilities = np.asarray([float(row[f"model_prob_{model}"]) for row in rows])
                ax.plot(
                    temperatures,
                    probabilities,
                    color=METHOD_COLOURS[method],
                    alpha=0.18,
                    linewidth=0.45,
                )
            ax.plot(ideal_temps, ideal_probs, color=REFERENCE_COLOUR, linewidth=0.85)
            ax.set_xscale("symlog", linthresh=1.0e-2)
            ax.set_yscale("symlog", linthresh=1.0e-3)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(5.0e-5, 1.0)
            style_axis(ax)
            if row_idx == 0:
                ax.set_title(METHOD_LABELS[method])
            if col_idx == 0:
                ax.set_ylabel(rf"Model $m={model}$ probability")
            if row_idx == len(models) - 1:
                ax.set_xlabel(r"Inverse temperature, $\beta$")
    fig.text(
        0.5,
        0.02,
        "Blue curves show optimised mass-stabilised paths determined by the fixed-model reference endpoints.",
        fontsize=6.25,
        ha="center",
    )
    fig.subplots_adjust(left=0.10, right=0.99, top=0.91, bottom=0.18, hspace=0.10, wspace=0.14)
    save_paper_figure(fig, svg_path, pdf_path)
    plt.close(fig)


def write_popgen_seed2012_path_figure(
    paths_path: Path,
    reference_root: Path,
    svg_path: Path,
    pdf_path: Path,
    data_seed: int = 2012,
    models: tuple[int, ...] = (6, 7),
) -> None:
    """Write the population-genetics path figure using the shared paper style."""

    with paper_style():
        _write_popgen_seed2012_path_figure(
            paths_path,
            reference_root,
            svg_path,
            pdf_path,
            data_seed=data_seed,
            models=models,
        )


def write_popgen_endpoint_figure(
    runs_path: Path,
    reference_root: Path,
    svg_path: Path,
    pdf_path: Path,
    data_seeds: tuple[int, ...] = (2011, 2012),
    tangent_only: bool = False,
) -> None:
    """Plot endpoint probability distributions for both Popgen datasets."""
    model_ids = tuple(range(1, 8))
    panels = []
    for data_seed in data_seeds:
        method_aliases = {method: method for method in ENDPOINT_METHODS}
        values = read_wide_endpoint_values(
            runs_path,
            model_ids=model_ids,
            method_aliases=method_aliases,
            probability_prefix="final_prob_",
            seed_column="sampler_seed",
            filters={"data_seed": data_seed},
        )
        panels.append(
            EndpointPanel(
                title=f"Data seed {data_seed}",
                values=values,
                reference=_reference_probabilities(reference_root, data_seed),
                model_ids=model_ids,
            )
        )
    write_grouped_endpoint_figure(svg_path, pdf_path, panels, methods=ENDPOINT_METHODS)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths",
        type=Path,
        default=Path("paper/results/popgen/paths.csv.gz"),
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("paper/results/popgen/runs.csv"),
    )
    parser.add_argument("--reference-root", type=Path, default=Path("paper/results/popgen/reference"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/generated/figures"),
    )
    parser.add_argument("--data-seed", type=int, default=2012)
    args = parser.parse_args(argv)

    write_popgen_seed2012_path_figure(
        args.paths,
        args.reference_root,
        args.output_dir / "popgen_seed2012_dropout_paths.svg",
        args.output_dir / "popgen_seed2012_dropout_paths.pdf",
        data_seed=args.data_seed,
    )
    write_popgen_endpoint_figure(
        args.runs,
        args.reference_root,
        args.output_dir / "popgen_final_probabilities.svg",
        args.output_dir / "popgen_final_probabilities.pdf",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
