"""Shared readers and plots for empirical endpoint model probabilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sttmcjax.plotting.paper_style import (
    METHOD_COLOURS,
    METHOD_LABELS,
    REFERENCE_COLOUR,
    paper_style,
    plt,
    save_paper_figure,
    style_axis,
)


EndpointValues = dict[str, dict[int, np.ndarray]]


@dataclass(frozen=True)
class EndpointPanel:
    """One panel of endpoint probability distributions."""

    title: str
    values: EndpointValues
    reference: Mapping[int, float]
    model_ids: tuple[int, ...]


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of string-valued row mappings."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _matches(row: Mapping[str, str], filters: Mapping[str, object] | None) -> bool:
    """Return whether a result row satisfies every requested column filter."""
    return filters is None or all(row.get(column) == str(value) for column, value in filters.items())


def _arrays(values: dict[str, dict[int, list[float]]]) -> EndpointValues:
    """Convert endpoint-value lists to finite NumPy arrays."""
    return {
        method: {model: np.asarray(model_values, dtype=float) for model, model_values in by_model.items()}
        for method, by_model in values.items()
    }


def read_wide_endpoint_values(
    path: Path,
    *,
    model_ids: Sequence[int],
    method_aliases: Mapping[str, str],
    probability_prefix: str,
    seed_column: str,
    filters: Mapping[str, object] | None = None,
) -> EndpointValues:
    """Read one-probability-column-per-model endpoint summaries."""

    selected: dict[tuple[str, str], dict[str, str]] = {}
    for row in _read_rows(path):
        source_method = row.get("method", "")
        if source_method not in method_aliases or not _matches(row, filters):
            continue
        method = method_aliases[source_method]
        selected[(method, row[seed_column])] = row
    values: dict[str, dict[int, list[float]]] = {}
    for (method, _seed), row in selected.items():
        for model in model_ids:
            value = float(row[f"{probability_prefix}{model}"])
            values.setdefault(method, {}).setdefault(model, []).append(value)
    if not values:
        raise ValueError(f"no matching endpoint rows found in {path}")
    return _arrays(values)


def read_packed_endpoint_values(
    path: Path,
    *,
    model_ids: Sequence[int],
    method_aliases: Mapping[str, str],
    seed_column: str = "seed",
    filters: Mapping[str, object] | None = None,
) -> EndpointValues:
    """Read semicolon-delimited endpoint vectors from driver summaries."""

    selected: dict[tuple[str, str], dict[str, str]] = {}
    for row in _read_rows(path):
        source_method = row.get("method", "")
        if source_method not in method_aliases or not _matches(row, filters):
            continue
        method = method_aliases[source_method]
        selected[(method, row[seed_column])] = row
    values: dict[str, dict[int, list[float]]] = {}
    for (method, _seed), row in selected.items():
        probabilities = [float(value) for value in row["final_model_probs"].split(";")]
        if len(probabilities) != len(model_ids):
            raise ValueError(
                f"endpoint vector for {method} has {len(probabilities)} entries; expected {len(model_ids)} in {path}"
            )
        for model, value in zip(model_ids, probabilities, strict=True):
            values.setdefault(method, {}).setdefault(model, []).append(value)
    if not values:
        raise ValueError(f"no matching packed endpoint rows found in {path}")
    return _arrays(values)


def merge_endpoint_values(*collections: EndpointValues) -> EndpointValues:
    """Merge disjoint method collections, rejecting ambiguous duplicates."""

    merged: EndpointValues = {}
    for collection in collections:
        overlap = set(merged).intersection(collection)
        if overlap:
            raise ValueError(f"duplicate endpoint methods: {sorted(overlap)}")
        merged.update(collection)
    return merged


def _write_grouped_endpoint_figure(
    svg_path: Path,
    pdf_path: Path,
    panels: Sequence[EndpointPanel],
    *,
    methods: Sequence[str],
    yscale: str = "linear",
    symlog_linthresh: float = 1.0e-3,
    reference_label: str = "Fixed-model SMC reference",
) -> None:
    """Plot grouped run distributions and reference markers."""

    if not panels:
        raise ValueError("at least one endpoint panel is required")
    figure_height = 3.0 if len(panels) > 1 else 2.8
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5, figure_height), squeeze=False)
    axes_row = axes[0]
    group_width = 0.78
    box_width = group_width / max(len(methods), 1) * 0.78
    for panel_index, (ax, panel) in enumerate(zip(axes_row, panels, strict=True)):
        centres = np.arange(len(panel.model_ids), dtype=float)
        for centre, model in zip(centres, panel.model_ids, strict=True):
            ax.hlines(
                panel.reference[model],
                centre - group_width / 2,
                centre + group_width / 2,
                color=REFERENCE_COLOUR,
                linewidth=0.75,
                zorder=2,
            )
        for method_index, method in enumerate(methods):
            if method not in panel.values:
                raise ValueError(f"missing endpoint method {method!r} in panel {panel.title!r}")
            offset = (method_index - (len(methods) - 1) / 2) * group_width / len(methods)
            positions = centres + offset
            samples = [panel.values[method][model] for model in panel.model_ids]
            boxes = ax.boxplot(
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
                box.set(facecolor="white", edgecolor=colour, linewidth=0.55)
            for artist in (*boxes["whiskers"], *boxes["caps"], *boxes["medians"]):
                artist.set(color=colour, linewidth=0.55)
            for position, sample in zip(positions, samples, strict=True):
                jitter = ((np.arange(sample.size) * 37) % 17 - 8) * box_width / 32
                ax.scatter(
                    position + jitter,
                    sample,
                    s=5,
                    color=colour,
                    alpha=0.22,
                    linewidths=0,
                    zorder=2,
                )
        ax.set_title(panel.title)
        ax.set_xticks(centres, [str(model) for model in panel.model_ids])
        ax.set_xlabel("Model")
        ax.set_xlim(-0.55, len(panel.model_ids) - 0.45)
        ax.set_ylim(0.0, 1.0)
        if yscale == "symlog":
            ax.set_yscale("symlog", linthresh=symlog_linthresh)
        elif yscale != "linear":
            raise ValueError(f"unsupported endpoint y scale: {yscale}")
        style_axis(ax, grid_axis="y")
        if panel_index == 0:
            ax.set_ylabel("Final model probability")
    handles = [
        Patch(facecolor="white", edgecolor=METHOD_COLOURS[method], label=METHOD_LABELS[method]) for method in methods
    ]
    handles.append(Line2D([0], [0], color=REFERENCE_COLOUR, linewidth=0.75, label=reference_label))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.10, right=0.99, top=0.88, bottom=0.32, wspace=0.24)
    save_paper_figure(fig, svg_path, pdf_path)
    plt.close(fig)


def write_grouped_endpoint_figure(
    svg_path: Path,
    pdf_path: Path,
    panels: Sequence[EndpointPanel],
    *,
    methods: Sequence[str],
    yscale: str = "linear",
    symlog_linthresh: float = 1.0e-3,
    reference_label: str = "Fixed-model SMC reference",
) -> None:
    """Plot grouped endpoint distributions using the shared paper style."""

    with paper_style():
        _write_grouped_endpoint_figure(
            svg_path,
            pdf_path,
            panels,
            methods=methods,
            yscale=yscale,
            symlog_linthresh=symlog_linthresh,
            reference_label=reference_label,
        )
