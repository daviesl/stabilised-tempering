#!/usr/bin/env python3
"""Run every paper-facing SMC variant into one timestamped artifact."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "runs" / "paper_artifacts"


def utc_artifact_id() -> str:
    """Return a sortable UTC timestamp identifier for a result artifact."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def git_value(*args: str) -> str:
    """Run a read-only Git query against the current repository."""
    completed = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def write_manifest(path: Path, manifest: dict) -> None:
    """Serialise artifact state as human-readable YAML."""
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


def seed_argument(spec: dict, *, smoke: bool) -> str:
    """Convert manifest seed bounds to the reproduction CLI syntax."""
    if smoke:
        return "0:1"
    seeds = spec["sampler_seeds"]
    return f"{int(seeds['start'])}:{int(seeds['stop'])}"


def run_all_variants(
    artifact_dir: Path,
    *,
    smoke: bool = False,
    dry_run: bool = False,
    resume: bool = False,
) -> None:
    """Run all paper variants and compact them into one restartable artifact."""
    paper_manifest = yaml.safe_load((ROOT / "paper" / "manifest.yaml").read_text(encoding="utf-8"))
    raw_root = artifact_dir / "raw"
    compact_root = artifact_dir / "results"
    created_at = datetime.now(timezone.utc).isoformat()
    manifest_path = artifact_dir / "artifact.yaml"
    if resume:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"cannot resume artifact without manifest: {manifest_path}")
        loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"invalid artifact manifest: {manifest_path}")
        manifest = loaded
        if manifest.get("smoke") != smoke:
            raise ValueError("cannot resume an artifact with a different run mode")
        manifest["status"] = "dry-run" if dry_run else "running"
        manifest["resumed_at"] = created_at
    else:
        manifest = {
            "schema_version": 1,
            "artifact_id": artifact_dir.name,
            "created_at": created_at,
            "status": "dry-run" if dry_run else "running",
            "repository_commit": git_value("rev-parse", "HEAD"),
            "repository_dirty": bool(git_value("status", "--porcelain")),
            "smoke": smoke,
            "raw_results": "raw",
            "compact_results": "results",
            "reference_source": "paper/results",
            "experiments": {},
        }
    if not dry_run:
        for spec in paper_manifest["experiments"].values():
            if spec.get("prepare_data") and not (ROOT / spec["run_config"]["data_path"]).is_file():
                raise FileNotFoundError(f"Prepare experiment data first: python {spec['prepare_data']}")
    if not resume:
        artifact_dir.mkdir(parents=True, exist_ok=False)
    write_manifest(manifest_path, manifest)

    try:
        for experiment, spec in paper_manifest["experiments"].items():
            methods = tuple(str(method) for method in spec["methods"])
            seeds = seed_argument(spec, smoke=smoke)
            data_seeds = tuple(int(seed) for seed in spec.get("data_seeds", ()))
            manifest["experiments"][experiment] = {
                "methods": list(methods),
                "sampler_seeds": seeds,
                "data_seeds": list(data_seeds),
            }
            write_manifest(manifest_path, manifest)

            command = [
                sys.executable,
                str(ROOT / "paper" / "reproduce.py"),
                "--experiment",
                experiment,
                "--methods",
                ",".join(methods),
                "--seeds",
                seeds,
                "--output-root",
                str(raw_root),
            ]
            if data_seeds:
                command.extend(("--data-seeds", ",".join(str(seed) for seed in data_seeds)))
            if smoke:
                command.append("--smoke")
            if dry_run:
                command.append("--dry-run")
            print(" ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)

        if not dry_run:
            compact_command = [
                sys.executable,
                str(ROOT / "paper" / "compact_generated_results.py"),
                "--raw-root",
                str(raw_root),
                "--output-root",
                str(compact_root),
                "--reference-root",
                str(ROOT / "paper" / "results"),
            ]
            if compact_root.exists():
                compact_command.append("--replace")
            print(" ".join(compact_command), flush=True)
            subprocess.run(compact_command, cwd=ROOT, check=True)
            manifest["status"] = "completed"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_manifest(manifest_path, manifest)
    except BaseException:
        manifest["status"] = "failed"
        manifest["failed_at"] = datetime.now(timezone.utc).isoformat()
        write_manifest(manifest_path, manifest)
        raise


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    artifact_selection = parser.add_mutually_exclusive_group()
    artifact_selection.add_argument("--artifact-id", default=None, help="Override the generated UTC timestamp.")
    artifact_selection.add_argument(
        "--resume-artifact",
        help="Resume an existing artifact by timestamp identifier or path.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    artifact_root = args.artifact_root.resolve()
    if args.resume_artifact:
        direct = Path(args.resume_artifact).expanduser()
        artifact_dir = direct.resolve() if direct.is_dir() else (artifact_root / args.resume_artifact).resolve()
    else:
        artifact_id = args.artifact_id or utc_artifact_id()
        artifact_dir = artifact_root / artifact_id
    run_all_variants(
        artifact_dir,
        smoke=args.smoke,
        dry_run=args.dry_run,
        resume=bool(args.resume_artifact),
    )
    print(f"Artifact: {artifact_dir}")
    if not args.dry_run:
        print(f"Plot with: {sys.executable} paper/plot_figures.py --artifact {artifact_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
