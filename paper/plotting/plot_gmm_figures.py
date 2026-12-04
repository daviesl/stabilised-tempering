"""Generate Gaussian mixture model paper figures from saved artifacts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-sttmcjax")

from sttmcjax.experiments.data import GMM_DATA
from sttmcjax.plotting.gmm import (
    final_probability_values,
    read_path_runs,
    read_reference_probabilities,
    write_data_histogram_figure,
    write_final_box_figure,
    write_selected_path_figure,
)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths",
        type=Path,
        default=Path("paper/results/gmm/paths.csv.gz"),
    )
    parser.add_argument(
        "--reference-runs",
        type=Path,
        default=Path("paper/results/gmm/reference/runs.csv"),
    )
    parser.add_argument("--data-path", type=Path, default=GMM_DATA)
    parser.add_argument("--output-dir", type=Path, default=Path("paper/generated/figures"))
    parser.add_argument("--n-particles", type=int, default=8000)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = read_reference_probabilities(args.reference_runs)
    runs = read_path_runs(args.paths, args.n_particles)
    write_data_histogram_figure(
        args.output_dir / "gmm_data_hist_true.svg",
        args.output_dir / "gmm_data_hist_true.pdf",
        args.data_path,
    )
    write_selected_path_figure(
        args.output_dir / "gmm_selected_model_paths.svg",
        args.output_dir / "gmm_selected_model_paths.pdf",
        runs,
        reference,
    )
    write_final_box_figure(
        args.output_dir / "gmm_final_probabilities.svg",
        args.output_dir / "gmm_final_probabilities.pdf",
        final_probability_values(runs),
        reference,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
