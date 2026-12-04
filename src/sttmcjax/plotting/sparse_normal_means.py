"""Paper figures for sparse-normal-means exact model paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from sttmcjax.plotting.paper_style import (
    METHOD_COLOURS,
    REFERENCE_COLOUR,
    paper_style,
    plt,
    style_axis,
)


PATH_STYLES = {
    "standard": ("Standard joint geometric path", METHOD_COLOURS["standard"], "-"),
    "ideal": ("Optimised mass-stabilised path", REFERENCE_COLOUR, "-"),
    "dense": ("Dense-step tangent path", METHOD_COLOURS["tangent"], "--"),
}


def _write_sparse_normal_means(
    path: Path,
    temperatures,
    paths: dict[str, np.ndarray],
    labels: list[str],
) -> None:
    """Render and save one sparse-normal-means path figure in the requested format."""
    temperatures = np.asarray(temperatures, dtype=float)
    missing = set(PATH_STYLES).difference(paths)
    if missing:
        raise ValueError(f"missing sparse-normal-means paths: {sorted(missing)}")

    with paper_style():
        figure, axes = plt.subplots(2, 2, figsize=(6.5, 4.3), sharex=True, squeeze=False)
        for model_index, (axis, label) in enumerate(zip(axes.flat, labels, strict=True)):
            ymax = max(
                0.05,
                max(float(np.max(np.asarray(values)[:, model_index])) for values in paths.values()) * 1.08,
            )
            for name, values in paths.items():
                _, colour, linestyle = PATH_STYLES[name]
                axis.plot(
                    temperatures,
                    np.asarray(values)[:, model_index],
                    color=colour,
                    linestyle=linestyle,
                    linewidth=0.75,
                )
            math_label = label if label.startswith("$") else rf"${label}$"
            axis.set_title(math_label)
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, ymax)
            axis.set_xlabel(r"Inverse temperature, $\beta$")
            axis.set_ylabel(r"Model probability, $\pi_\beta(m)$")
            style_axis(axis)
        handles = [
            Line2D([0], [0], color=colour, linestyle=linestyle, linewidth=0.75, label=label)
            for label, colour, linestyle in PATH_STYLES.values()
        ]
        figure.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
        figure.subplots_adjust(left=0.10, right=0.99, top=0.94, bottom=0.20, hspace=0.34, wspace=0.28)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight", pad_inches=0.03)
        if path.suffix.lower() == ".svg":
            svg = path.read_text(encoding="utf-8")
            path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
        plt.close(figure)


def write_sparse_normal_means_svg(
    path: Path,
    temperatures,
    paths: dict[str, np.ndarray],
    labels: list[str],
) -> None:
    """Write the sparse-normal-means path figure as SVG."""

    _write_sparse_normal_means(path, temperatures, paths, labels)


def write_sparse_normal_means_pdf(
    path: Path,
    temperatures,
    paths: dict[str, np.ndarray],
    labels: list[str],
) -> None:
    """Write the sparse-normal-means path figure as PDF."""

    _write_sparse_normal_means(path, temperatures, paths, labels)
