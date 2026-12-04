#!/usr/bin/env python3
"""Generate all manuscript figures from packaged or generated results."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PAPER_RESULTS = ROOT / "paper" / "results"
DEFAULT_ARTIFACT_ROOT = ROOT / "runs" / "paper_artifacts"


def discover_artifacts(artifact_root: Path) -> list[Path]:
    """Return timestamped artifacts in newest-first order."""

    if not artifact_root.is_dir():
        return []
    return sorted(
        (path for path in artifact_root.iterdir() if path.is_dir() and (path / "artifact.yaml").is_file()),
        key=lambda path: path.name,
        reverse=True,
    )


def artifact_metadata(path: Path) -> dict:
    """Load an artifact manifest, returning an empty mapping when absent."""
    manifest = path / "artifact.yaml"
    if not manifest.is_file():
        return {}
    loaded = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def resolve_artifact(value: str, artifact_root: Path) -> Path:
    """Resolve an artifact from either an explicit path or timestamp identifier."""
    direct = Path(value).expanduser()
    candidates = (direct, artifact_root / value)
    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / "artifact.yaml").is_file():
            return resolved
    raise FileNotFoundError(f"artifact not found by path or identifier: {value}")


def print_sources(artifact_root: Path) -> list[Path]:
    """Print selectable packaged and generated plotting sources."""
    artifacts = discover_artifacts(artifact_root)
    print("Available plotting sources:")
    print("  [0] paper/results (packaged manuscript results)")
    for index, artifact in enumerate(artifacts, start=1):
        metadata = artifact_metadata(artifact)
        status = metadata.get("status", "unknown")
        reference = metadata.get("reference_source", "unknown reference")
        print(f"  [{index}] {artifact.name} ({status}; reference: {reference})")
    return artifacts


def select_source(artifact_root: Path) -> tuple[Path, Path | None]:
    """Interactively select packaged results or one generated artifact."""
    artifacts = print_sources(artifact_root)
    try:
        raw = input("Select source [0]: ").strip()
    except EOFError as error:
        raise RuntimeError("no interactive input; pass --paper-results or --artifact") from error
    selection = 0 if raw == "" else int(raw)
    if selection == 0:
        return PAPER_RESULTS, None
    if not 1 <= selection <= len(artifacts):
        raise ValueError(f"selection must be between 0 and {len(artifacts)}")
    artifact = artifacts[selection - 1]
    results = artifact / "results"
    if not results.is_dir():
        raise FileNotFoundError(f"artifact has no compact plotting results: {results}")
    return results, artifact


def run_script(script: str, *arguments: object) -> None:
    """Execute one plotting module in an isolated Python process."""
    command = [sys.executable, str(ROOT / "paper" / "plotting" / script)]
    command.extend(str(argument) for argument in arguments)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def plot_all(results_root: Path, output_dir: Path) -> None:
    """Generate every paper figure from one compact result root."""

    output_dir.mkdir(parents=True, exist_ok=True)
    run_script(
        "plot_robust_vs_figures.py",
        "--paths",
        results_root / "robust_vs" / "paths.csv.gz",
        "--gold-summary",
        results_root / "robust_vs" / "reference" / "fixed_model_probability_summary.csv",
        "--output-dir",
        output_dir,
    )
    run_script(
        "plot_gmm_figures.py",
        "--paths",
        results_root / "gmm" / "paths.csv.gz",
        "--reference-runs",
        results_root / "gmm" / "reference" / "runs.csv",
        "--output-dir",
        output_dir,
    )
    run_script(
        "plot_factor_analysis_figures.py",
        "--results-root",
        results_root / "factor_analysis",
        "--gold-summary",
        results_root / "factor_analysis" / "reference" / "fixed_model_probability_summary.csv",
        "--output-dir",
        output_dir,
    )
    run_script(
        "plot_popgen_figures.py",
        "--paths",
        results_root / "popgen" / "paths.csv.gz",
        "--runs",
        results_root / "popgen" / "runs.csv",
        "--reference-root",
        results_root / "popgen" / "reference",
        "--output-dir",
        output_dir,
    )
    run_script("plot_gaussian_two_model_paths.py", "--output-dir", output_dir)
    run_script("plot_sparse_normal_means_figures.py", "--output-dir", output_dir)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--paper-results", action="store_true")
    source.add_argument("--artifact", help="Timestamp identifier or path to an artifact.")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args(argv)

    artifact_root = args.artifact_root.resolve()
    if args.list_sources:
        print_sources(artifact_root)
        return 0
    if args.paper_results:
        results_root, artifact = PAPER_RESULTS, None
    elif args.artifact:
        artifact = resolve_artifact(args.artifact, artifact_root)
        results_root = artifact / "results"
        if not results_root.is_dir():
            raise FileNotFoundError(f"artifact has no compact plotting results: {results_root}")
    else:
        results_root, artifact = select_source(artifact_root)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = ROOT / "paper" / "generated" / "figures" if artifact is None else artifact / "figures"
    plot_all(results_root.resolve(), output_dir.resolve())

    if artifact is not None:
        metadata = artifact_metadata(artifact)
        metadata["last_plotted_at"] = datetime.now(timezone.utc).isoformat()
        try:
            figure_output = output_dir.resolve().relative_to(artifact)
        except ValueError:
            figure_output = output_dir.resolve()
        metadata["figure_output"] = str(figure_output)
        (artifact / "artifact.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    print(f"Figures: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
