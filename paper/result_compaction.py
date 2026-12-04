"""Compact complete experiment runs into plotting and summary tables."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import yaml

from paper.experiment_manifest import load_paper_manifest, model_ids


def _experiment_compaction_specs() -> dict[str, dict]:
    """Derive result-compaction schemas from the paper manifest."""
    manifest = load_paper_manifest()
    output = {}
    for experiment, experiment_spec in manifest["experiments"].items():
        methods = tuple(str(method) for method in experiment_spec["methods"])
        output[experiment] = {
            "models": tuple(model_ids(experiment_spec)),
            "path_methods": tuple(method for method in methods if method != "interacting"),
            "all_methods": methods,
            "run_glob": "data*_seed_*" if experiment_spec.get("data_seeds") else "seed_*",
        }
    return output


EXPERIMENTS = _experiment_compaction_specs()


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV artifact as string-valued row mappings."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_finite(rows: list[dict[str, str]], key: str) -> str:
    """Return the mean of finite values in one CSV column, or an empty string."""
    values = []
    for row in rows:
        raw = row.get(key, "")
        if raw in {"", "nan", "inf", "-inf"}:
            continue
        values.append(float(raw))
    return "" if not values else repr(sum(values) / len(values))


def parse_run_name(experiment: str, name: str) -> tuple[str, str]:
    """Extract sampler and optional data seeds from an artifact directory name."""
    if experiment == "popgen":
        data_part, seed_part = name.split("_seed_", maxsplit=1)
        return seed_part, data_part.removeprefix("data")
    return name.removeprefix("seed_"), ""


def load_manifest(path: Path) -> dict:
    """Load a run manifest from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def compact_experiment(raw_root: Path, output_root: Path, experiment: str, spec: dict) -> int:
    """Compact one experiment's run diagnostics into wide and path tables."""
    models = spec["models"]
    run_rows: list[dict[str, str]] = []
    path_count = 0
    experiment_output = output_root / experiment
    experiment_output.mkdir(parents=True, exist_ok=True)
    paths_file = experiment_output / "paths.csv.gz"
    path_fields = (
        "method",
        "data_seed",
        "sampler_seed",
        "temperature_index",
        "temperature",
        "ess",
        *(f"model_prob_{model}" for model in models),
    )

    with gzip.open(paths_file, "wt", encoding="utf-8", newline="", compresslevel=9) as handle:
        path_writer = csv.DictWriter(handle, fieldnames=path_fields)
        path_writer.writeheader()
        for method in spec["all_methods"]:
            method_root = raw_root / experiment / method
            for run_dir in sorted(method_root.glob(spec["run_glob"])):
                diagnostics_path = run_dir / "smc_diagnostics.csv"
                config_path = run_dir / "resolved_config.yaml"
                manifest_path = run_dir / "manifest.json"
                diagnostics = read_rows(diagnostics_path)
                if not diagnostics:
                    raise ValueError(f"empty diagnostics: {diagnostics_path}")
                final = diagnostics[-1]
                manifest = load_manifest(manifest_path)
                if manifest.get("exit_code") != 0:
                    raise ValueError(f"incomplete source run: {run_dir}")
                config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                sampler_seed, data_seed = parse_run_name(experiment, run_dir.name)
                if "n_particles" in config:
                    n_particles = int(config["n_particles"])
                    ess_denominator = n_particles
                else:
                    ess_denominator = int(config["n_particles_per_sampler"])
                    n_particles = ess_denominator * int(config["max_components"])
                row = {
                    "method": method,
                    "data_seed": data_seed,
                    "sampler_seed": sampler_seed,
                    "n_particles": str(n_particles),
                    "ess_denominator": str(ess_denominator),
                    "n_temperatures": str(len(diagnostics)),
                    "min_ess": repr(min(float(item["ess"]) for item in diagnostics)),
                    "final_ess": final["ess"],
                    "log_z_path": final.get("log_z_path", ""),
                    "mean_accept_rate": mean_finite(diagnostics, "accept_rate"),
                    "mean_within_model_accept_rate": mean_finite(diagnostics, "within_model_accept_rate"),
                    "mean_rj_accept_rate": mean_finite(diagnostics, "rj_accept_rate"),
                    "runtime_seconds": repr(float(manifest["runtime_seconds"])),
                }
                for model in models:
                    row[f"final_prob_{model}"] = final[f"model_prob_{model}"]
                    count = final.get(f"model_count_{model}", "")
                    row[f"final_count_prob_{model}"] = "" if count == "" else repr(float(count) / n_particles)
                run_rows.append(row)

                if method in spec["path_methods"]:
                    for diagnostic in diagnostics:
                        path_writer.writerow(
                            {
                                "method": method,
                                "data_seed": data_seed,
                                "sampler_seed": sampler_seed,
                                "temperature_index": diagnostic["temperature_index"],
                                "temperature": diagnostic["temperature"],
                                "ess": diagnostic["ess"],
                                **{f"model_prob_{model}": diagnostic[f"model_prob_{model}"] for model in models},
                            }
                        )
                        path_count += 1

    run_fields = (
        "method",
        "data_seed",
        "sampler_seed",
        "n_particles",
        "ess_denominator",
        "n_temperatures",
        "min_ess",
        "final_ess",
        "log_z_path",
        "mean_accept_rate",
        "mean_within_model_accept_rate",
        "mean_rj_accept_rate",
        "runtime_seconds",
        *(f"final_prob_{model}" for model in models),
        *(f"final_count_prob_{model}" for model in models),
    )
    with (experiment_output / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields)
        writer.writeheader()
        writer.writerows(run_rows)
    return path_count
