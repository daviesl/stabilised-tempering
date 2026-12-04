#!/usr/bin/env python3
"""Validate packaged paper results, references, and citation metadata."""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.experiment_manifest import (  # noqa: E402
    integer_range,
    load_paper_manifest,
    model_ids,
    variant_config,
)


def seed_values(spec: dict) -> list[int]:
    """Expand a manifest's half-open sampler-seed interval."""
    return integer_range(spec)


def require(condition: bool, message: str) -> None:
    """Raise a validation error when a release invariant is false."""
    if not condition:
        raise ValueError(message)


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read plain or gzip-compressed CSV rows."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def expected_run_keys(experiment: str, spec: dict) -> set[tuple[str, str, str]]:
    """Construct the complete expected method, data-seed, and run-seed keys."""
    data_seeds = spec.get("data_seeds", [""])
    return {
        (method, str(data_seed), str(seed))
        for method in spec["methods"]
        for data_seed in data_seeds
        for seed in seed_values(spec["sampler_seeds"])
    }


def temperature_count(config: dict) -> int:
    """Return the number of temperatures produced by one configured schedule."""
    schedule = config["temperature_schedule"]
    length = int(schedule["length"])
    refinement = int(schedule.get("linear_refinement", 1))
    return (length - 1) * refinement + 1


def validate_compact_experiment(root: Path, manifest: dict, experiment: str, spec: dict) -> tuple[int, int]:
    """Validate run coverage, probabilities, ESS, and path rows."""
    result_root = root / "paper" / "results" / experiment
    runs = read_rows(result_root / "runs.csv")
    paths = read_rows(result_root / "paths.csv.gz")
    actual_keys = {(row["method"], row["data_seed"], row["sampler_seed"]) for row in runs}
    expected_keys = expected_run_keys(experiment, spec)
    require(actual_keys == expected_keys, f"unexpected compact runs for {experiment}")
    models = model_ids(spec)
    for row in runs:
        data_seed = int(row["data_seed"]) if row["data_seed"] else None
        config = variant_config(
            manifest,
            experiment,
            row["method"],
            int(row["sampler_seed"]),
            data_seed,
        )
        expected_particles = (
            int(config["n_particles"])
            if "n_particles" in config
            else int(config["n_particles_per_sampler"]) * len(models)
        )
        require(int(row["n_particles"]) == expected_particles, f"unexpected particle count in {experiment}")
        require(
            int(row["n_temperatures"]) == temperature_count(config),
            f"unexpected temperature count in {experiment}",
        )
        probabilities = [float(row[f"final_prob_{model}"]) for model in models]
        require(
            all(math.isfinite(value) and value >= 0.0 for value in probabilities), f"bad probabilities in {experiment}"
        )
        require(abs(sum(probabilities) - 1.0) < 1.0e-8, f"probabilities do not sum to one in {experiment}")
        require(math.isfinite(float(row["min_ess"])) and float(row["min_ess"]) > 0.0, f"bad ESS in {experiment}")
        ess_denominator = int(row["ess_denominator"])
        require(ess_denominator > 0, f"bad ESS denominator in {experiment}")
        expected_denominator = int(config.get("n_particles_per_sampler", expected_particles))
        require(
            ess_denominator == expected_denominator,
            f"unexpected ESS denominator in {experiment}/{row['method']}: {ess_denominator} != {expected_denominator}",
        )
    path_methods = set(spec["methods"]) - {"interacting"}
    expected_path_rows = sum(int(row["n_temperatures"]) for row in runs if row["method"] in path_methods)
    require(len(paths) == expected_path_rows, f"unexpected probability path length for {experiment}")
    require({row["method"] for row in paths} == path_methods, f"unexpected path methods for {experiment}")
    return len(runs), len(paths)


def validate_references(root: Path, manifest: dict) -> None:
    """Validate reference files, run counts, and fixed-model coverage."""
    for experiment, spec in manifest["experiments"].items():
        reference = spec["reference"]
        paths = list(reference.get("paths", {}).values())
        if "path" in reference:
            paths.append(reference["path"])
        expected_runs = len(seed_values(reference["sampler_seeds"]))
        expected_models = set(model_ids(spec))
        for relative in paths:
            path = root / relative
            require(path.is_file(), f"missing reference summary for {experiment}: {path}")
            rows = read_rows(path)
            if reference["kind"] == "high_particle_standard_smc":
                require(len(rows) == expected_runs, f"unexpected reference run count for {experiment}")
                continue
            require({int(row["model"]) for row in rows} == expected_models, f"bad reference models for {experiment}")
            require(
                all(int(row["n_runs"]) == expected_runs for row in rows),
                f"unexpected reference run count for {experiment}",
            )


def validate_manifest_files(root: Path, manifest: dict) -> None:
    """Require all executable scripts and input datasets declared by the manifest."""
    for figure in manifest["analytic_figures"].values():
        require((root / figure["script"]).is_file(), f"missing analytic figure script: {figure['script']}")
    for key, relative in manifest["workflows"].items():
        if key.endswith("source") or key.endswith("root"):
            continue
        require((root / relative).is_file(), f"missing workflow script: {relative}")
    for experiment, spec in manifest["experiments"].items():
        run_config = spec["run_config"]
        data_paths = list(spec.get("data_paths", {}).values())
        if "data_path" in run_config:
            data_paths.append(run_config["data_path"])
        reference_data = spec["reference"]["run_config"].get("data_path")
        if reference_data is not None:
            data_paths.append(reference_data)
        for relative in dict.fromkeys(data_paths):
            if spec.get("prepare_data") and not (root / relative).exists():
                require((root / spec["prepare_data"]).is_file(), f"missing data preparation tool for {experiment}")
                print(f"External input not installed: {relative} (not needed for archived results)")
                continue
            require((root / relative).is_file(), f"missing data for {experiment}: {relative}")
        for method in spec["methods"]:
            variant_config(
                manifest,
                experiment,
                method,
                seed_values(spec["sampler_seeds"])[0],
                int(spec["data_seeds"][0]) if spec.get("data_seeds") else None,
            )


def main() -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    require((root / "LICENSE").is_file(), "missing software license")
    citation = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    require(citation.get("license") == "BSD-3-Clause", "unexpected citation license")
    require(len(citation.get("authors", [])) == 3, "unexpected citation author count")
    manifest = load_paper_manifest(root / "paper" / "manifest.yaml")

    run_count = 0
    path_count = 0
    for experiment, spec in manifest["experiments"].items():
        experiment_runs, experiment_paths = validate_compact_experiment(root, manifest, experiment, spec)
        run_count += experiment_runs
        path_count += experiment_paths
    validate_references(root, manifest)
    validate_manifest_files(root, manifest)
    print(f"Validated {run_count} paper runs, {path_count} probability-path rows, and all reference summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
