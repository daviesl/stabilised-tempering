#!/usr/bin/env python3
"""Recompute the aggregate error and ESS table from compact paper results."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.experiment_manifest import load_paper_manifest, model_ids  # noqa: E402


def _summary_specs() -> dict[str, dict]:
    """Derive summary model sets and endpoint conventions from the manifest."""
    manifest = load_paper_manifest()
    return {
        experiment: {
            "models": tuple(model_ids(spec)),
            "probability_prefix": (
                "final_count_prob_" if spec["endpoint_probability"] == "empirical_count" else "final_prob_"
            ),
            "data_seeds": tuple(spec.get("data_seeds", (None,))),
        }
        for experiment, spec in manifest["experiments"].items()
    }


EXPERIMENTS = _summary_specs()


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV artifact as string-valued row mappings."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reference_probabilities(root: Path, experiment: str, models: tuple[int, ...], data_seed: int | None) -> np.ndarray:
    """Load reference model probabilities in the experiment's model order."""
    reference = root / experiment / "reference"
    if experiment == "robust_vs":
        rows = read_rows(reference / "fixed_model_probability_summary.csv")
        values = {int(row["model"]): float(row["mean_probability"]) for row in rows}
    elif experiment == "gmm":
        rows = read_rows(reference / "runs.csv")
        values = {model: float(np.mean([float(row[f"final_prob_{model}"]) for row in rows])) for model in models}
    elif experiment == "factor_analysis":
        rows = read_rows(reference / "fixed_model_probability_summary.csv")
        values = {int(row["model"]): float(row["gold_model_probability"]) for row in rows}
    else:
        rows = read_rows(reference / f"data_seed_{data_seed}" / "fixed_model_probability_summary.csv")
        values = {int(row["model"]): float(row["mean_probability"]) for row in rows}
    return np.asarray([values[model] for model in models])


def summarise(root: Path) -> list[dict]:
    """Aggregate run-level MSE, L1 error, and minimum-ESS summaries."""
    output = []
    for experiment, spec in EXPERIMENTS.items():
        rows = read_rows(root / experiment / "runs.csv")
        for data_seed in spec["data_seeds"]:
            selected = rows if data_seed is None else [row for row in rows if int(row["data_seed"]) == data_seed]
            reference = reference_probabilities(root, experiment, spec["models"], data_seed)
            for method in sorted({row["method"] for row in selected}):
                method_rows = [row for row in selected if row["method"] == method]
                estimates = np.asarray(
                    [
                        [float(row[f"{spec['probability_prefix']}{model}"]) for model in spec["models"]]
                        for row in method_rows
                    ]
                )
                output.append(
                    {
                        "experiment": experiment,
                        "data_seed": "" if data_seed is None else data_seed,
                        "method": method,
                        "runs": len(method_rows),
                        "n_particles": int(method_rows[0]["n_particles"]),
                        "ess_denominator": int(method_rows[0]["ess_denominator"]),
                        "mse": float(np.mean((estimates - reference[None, :]) ** 2)),
                        "l1": float(np.mean(np.sum(np.abs(estimates - reference[None, :]), axis=1))),
                        "mean_min_ess": float(np.mean([float(row["min_ess"]) for row in method_rows])),
                        "endpoint_probability": spec["probability_prefix"].removesuffix("_"),
                    }
                )
    return output


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("paper/results"))
    parser.add_argument("--output", type=Path, default=Path("paper/generated/summary_metrics.csv"))
    args = parser.parse_args(argv)
    rows = summarise(args.results_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        label = row["experiment"] + (f"[{row['data_seed']}]" if row["data_seed"] != "" else "")
        print(
            f"{label:24s} {row['method']:12s} "
            f"MSE={row['mse']:.8g} L1={row['l1']:.8g} mean-min-ESS={row['mean_min_ess']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
