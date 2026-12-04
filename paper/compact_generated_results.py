#!/usr/bin/env python3
"""Compact one generated variant artifact into the paper plotting schema."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.result_compaction import EXPERIMENTS, compact_experiment  # noqa: E402


def compact_generated_results(
    raw_root: Path,
    output_root: Path,
    reference_root: Path,
    *,
    replace: bool = False,
) -> dict[str, int]:
    """Create compact paths and summaries, using an explicit reference source."""

    raw_root = raw_root.resolve()
    output_root = output_root.resolve()
    reference_root = reference_root.resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    if not reference_root.is_dir():
        raise FileNotFoundError(reference_root)
    if output_root.exists():
        if not replace:
            raise FileExistsError(f"output exists; pass --replace to rebuild it: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    path_counts = {
        experiment: compact_experiment(raw_root, output_root, experiment, spec)
        for experiment, spec in EXPERIMENTS.items()
    }
    for experiment in EXPERIMENTS:
        source = reference_root / experiment / "reference"
        destination = output_root / experiment / "reference"
        if not source.is_dir():
            raise FileNotFoundError(source)
        shutil.copytree(source, destination)

    lines = [
        "# Generated plotting results",
        "",
        "Variant paths and endpoint summaries were compacted from this artifact's `raw/` directory.",
        "Reference summaries were copied from the packaged `paper/results` selected by the runner.",
        "",
        "Path row counts:",
        "",
        *(f"- `{experiment}`: {count}" for experiment, count in path_counts.items()),
        "",
    ]
    (output_root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return path_counts


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=ROOT / "paper" / "results",
    )
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)

    counts = compact_generated_results(
        args.raw_root,
        args.output_root,
        args.reference_root,
        replace=args.replace,
    )
    print(f"Wrote compact plotting results to {args.output_root}")
    for experiment, count in counts.items():
        print(f"  {experiment}: {count} path rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
