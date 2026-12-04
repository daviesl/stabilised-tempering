"""Generate robust variable-selection paper figures from path artifacts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-sttmcjax")

from sttmcjax.plotting.robust_vs import (
    final_probability_values,
    read_gold_probabilities,
    read_path_runs,
    write_final_box_figure,
    write_model_path_figure,
)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths",
        type=Path,
        default=Path("paper/results/robust_vs/paths.csv.gz"),
    )
    parser.add_argument(
        "--gold-summary",
        type=Path,
        default=Path("paper/results/robust_vs/reference/fixed_model_probability_summary.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("paper/generated/figures"))
    parser.add_argument("--n-particles", type=int, default=4000)
    parser.add_argument("--model", type=int, default=6)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_gold_probabilities(args.gold_summary)
    runs = read_path_runs(args.paths, args.model, args.n_particles)
    write_model_path_figure(
        args.output_dir / "robust_vs_model6_paths.svg",
        args.output_dir / "robust_vs_model6_paths.pdf",
        runs,
        args.model,
        gold,
    )
    write_final_box_figure(
        args.output_dir / "robust_vs_final_probabilities.svg",
        args.output_dir / "robust_vs_final_probabilities.pdf",
        final_probability_values(runs),
        gold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
