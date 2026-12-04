"""Generate the exact two-model Gaussian path comparison figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from sttmcjax.plotting.gaussian_two_model import write_gaussian_two_model_path_figure


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/generated/figures"),
    )
    parser.add_argument("--basename", default="gaussian_two_model_path_comparison")
    args = parser.parse_args(argv)

    write_gaussian_two_model_path_figure(
        args.output_dir / f"{args.basename}.pdf",
        args.output_dir / f"{args.basename}.svg",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
