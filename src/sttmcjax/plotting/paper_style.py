"""Shared JRSSB-oriented styling for paper figures."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-sttmcjax")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


REFERENCE_COLOUR = "#2563eb"
GRID_COLOUR = "#d6d6d6"
ZERO_COLOUR = "#6b7280"

METHOD_LABELS = {
    "standard": "Standard SMC",
    "tangent": "Tangent mass-stabilised SMC",
    "oer_tangent": "OER tangent mass-stabilised SMC",
    "interacting": "Interacting SMC",
}

METHOD_COLOURS = {
    "standard": "#4b5563",
    "tangent": "#0f766e",
    "oer_tangent": "#b45309",
    "interacting": "#4d7c0f",
}


@contextmanager
def paper_style() -> Iterator[None]:
    """Apply deterministic journal typography and vector-output settings."""

    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 7.0,
            "axes.titlesize": 7.25,
            "axes.labelsize": 7.0,
            "axes.linewidth": 0.4,
            "axes.edgecolor": "#333333",
            "xtick.labelsize": 6.25,
            "ytick.labelsize": 6.25,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.35,
            "ytick.major.width": 0.35,
            "xtick.minor.width": 0.25,
            "ytick.minor.width": 0.25,
            "legend.fontsize": 6.25,
            "legend.frameon": False,
            "lines.linewidth": 0.55,
            "text.usetex": False,
            "mathtext.fontset": "stix",
            "mathtext.default": "it",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    ):
        yield


def style_axis(axis, *, grid_axis: str = "both") -> None:
    """Apply the common restrained axis treatment."""

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(
        axis=grid_axis,
        which="both",
        color=GRID_COLOUR,
        linestyle="--",
        linewidth=0.25,
        alpha=0.85,
    )
    axis.set_axisbelow(True)


def deterministic_jitter(size: int, width: float) -> np.ndarray:
    """Return reproducible, centred offsets for plotting run-level points."""

    return ((np.arange(size) * 37) % 17 - 8) * width / 16.0


def save_paper_figure(figure: Figure, svg_path: Path, pdf_path: Path) -> None:
    """Write matching PDF and SVG figures and normalise SVG whitespace."""

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    svg = svg_path.read_text(encoding="utf-8")
    svg_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
