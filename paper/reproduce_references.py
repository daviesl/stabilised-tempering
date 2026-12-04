#!/usr/bin/env python3
"""Reproduce the reference calculations used by the paper."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.experiment_manifest import (  # noqa: E402
    integer_range,
    load_paper_manifest,
    model_ids,
    reference_config,
)
from sttmcjax.experiments.popgen_latent_gold import write_fixed_model_gold as write_popgen_gold  # noqa: E402
from sttmcjax.experiments.robust_vs_gold import write_fixed_model_gold as write_robust_gold  # noqa: E402
from sttmcjax.runtime import configure_jax  # noqa: E402


def parse_ints(value: str) -> list[int]:
    """Parse a comma list or half-open ``start:stop`` integer range."""
    if ":" in value:
        start, stop = value.split(":", maxsplit=1)
        return list(range(int(start), int(stop)))
    return [int(item) for item in value.split(",") if item]


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV artifact as string-valued row mappings."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write homogeneous row mappings to a CSV artifact."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def logmeanexp(values: np.ndarray) -> float:
    """Compute the logarithm of the arithmetic mean in stable log space."""
    maximum = float(np.max(values))
    return maximum + math.log(float(np.mean(np.exp(values - maximum))))


def run_config(config: dict, path: Path, *, dry_run: bool) -> None:
    """Persist and execute one fixed-model reference configuration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    if dry_run:
        print(path)
        return
    subprocess.run([sys.executable, "-m", "sttmcjax.experiments.runner", str(path)], check=True)


def factor_analysis_reference(manifest: dict, root: Path, seeds: list[int], *, smoke: bool, dry_run: bool) -> None:
    """Generate and aggregate fixed-model factor-analysis evidence estimates."""
    experiment_spec = manifest["experiments"]["factor_analysis"]
    models = model_ids(experiment_spec)
    for model in models:
        for seed in seeds:
            output = root / f"model_{model}" / f"seed_{seed}"
            config = reference_config(manifest, "factor_analysis", seed, model=model)
            if smoke:
                config["n_particles"] = 64
                config["n_mutations"] = 1
                config["temperature_schedule"] = {"kind": "sigmoid", "length": 5}
            config["output_dir"] = str(output)
            run_config(config, root / "configs" / f"model_{model}_seed_{seed}.yaml", dry_run=dry_run)
    if dry_run:
        return

    evidence_rows = []
    by_model: dict[int, list[float]] = {model: [] for model in models}
    for model in models:
        for seed in seeds:
            rows = read_rows(root / f"model_{model}" / f"seed_{seed}" / "smc_diagnostics.csv")
            value = float(rows[-1]["log_z_path"])
            by_model[model].append(value)
            evidence_rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "min_ess": min(float(row["ess"]) for row in rows),
                    "final_ess": float(rows[-1]["ess"]),
                    "log_evidence": value,
                }
            )
    write_rows(root / "fixed_model_evidence.csv", evidence_rows)
    log_means = np.asarray([logmeanexp(np.asarray(by_model[model])) for model in models])
    log_unnormalised = log_means - math.log(float(len(models)))
    maximum = float(np.max(log_unnormalised))
    probabilities = np.exp(log_unnormalised - maximum)
    probabilities /= probabilities.sum()
    summary = []
    for model, log_mean, probability in zip(models, log_means, probabilities, strict=True):
        values = np.asarray(by_model[model])
        evidence_scaled = np.exp(values - np.max(values))
        relative_sd = float(np.std(evidence_scaled, ddof=1) / np.mean(evidence_scaled)) if len(values) > 1 else 0.0
        summary.append(
            {
                "model": model,
                "n_runs": len(values),
                "log_mean_evidence": float(log_mean),
                "relative_sd_evidence": relative_sd,
                "gold_model_probability": float(probability),
            }
        )
    write_rows(root / "fixed_model_probability_summary.csv", summary)


def gmm_reference(manifest: dict, root: Path, seeds: list[int], *, smoke: bool, dry_run: bool) -> None:
    """Generate full-model high-particle GMM reference runs."""
    models = model_ids(manifest["experiments"]["gmm"])
    for seed in seeds:
        config = reference_config(manifest, "gmm", seed)
        if smoke:
            config["n_particles"] = 64
            config["n_mutations"] = 1
            config["temperature_schedule"] = {"kind": "sigmoid", "length": 5}
        config["output_dir"] = str(root / f"seed_{seed}")
        run_config(config, root / "configs" / f"seed_{seed}.yaml", dry_run=dry_run)
    if dry_run:
        return

    summary = []
    for seed in seeds:
        rows = read_rows(root / f"seed_{seed}" / "smc_diagnostics.csv")
        final = rows[-1]
        row = {
            "sampler_seed": seed,
            "min_ess": min(float(item["ess"]) for item in rows),
            "final_ess": float(final["ess"]),
        }
        row.update({f"final_prob_{model}": float(final[f"model_prob_{model}"]) for model in models})
        summary.append(row)
    write_rows(root / "runs.csv", summary)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    configure_jax(enable_x64=True)
    manifest = load_paper_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=tuple(manifest["experiments"]), required=True)
    parser.add_argument("--seeds")
    parser.add_argument("--data-seeds", help="Comma list; defaults to the manifest data seeds.")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.output_root is None:
        args.output_root = Path("runs/references_smoke" if args.smoke else "runs/references")
    experiment_spec = manifest["experiments"][args.experiment]
    seeds = parse_ints(args.seeds) if args.seeds else integer_range(experiment_spec["reference"]["sampler_seeds"])
    root = args.output_root / args.experiment
    root.mkdir(parents=True, exist_ok=True)

    if args.experiment == "robust_vs":
        reference = experiment_spec["reference"]
        config = reference["run_config"]
        schedule = config["temperature_schedule"]
        if args.dry_run:
            print(root)
        else:
            write_robust_gold(
                root,
                Path(config["data_path"]),
                model_ids(experiment_spec),
                seeds,
                64 if args.smoke else int(config["n_particles"]),
                1 if args.smoke else int(config["n_mutations"]),
                5 if args.smoke else int(schedule["length"]),
                float(schedule.get("lower_logit", -6.9)),
                float(schedule.get("upper_logit", 4.6)),
                float(config["proposal"]["rw_scale"]),
                float(config["proposal"]["resample_threshold_fraction"]),
                int(reference["seed_multiplier"]),
            )
    elif args.experiment == "gmm":
        gmm_reference(manifest, root, seeds, smoke=args.smoke, dry_run=args.dry_run)
    elif args.experiment == "factor_analysis":
        factor_analysis_reference(manifest, root, seeds, smoke=args.smoke, dry_run=args.dry_run)
    else:
        data_seeds = (
            parse_ints(args.data_seeds) if args.data_seeds else [int(seed) for seed in experiment_spec["data_seeds"]]
        )
        for data_seed in data_seeds:
            destination = root / f"data_seed_{data_seed}"
            if args.dry_run:
                print(destination)
                continue
            reference = experiment_spec["reference"]
            config = reference_config(manifest, "popgen", seeds[0], data_seed=data_seed)
            schedule = config["temperature_schedule"]
            write_popgen_gold(
                destination,
                Path(config["data_path"]),
                model_ids(experiment_spec),
                seeds,
                64 if args.smoke else int(config["n_particles"]),
                1 if args.smoke else int(config["n_mutations"]),
                5 if args.smoke else int(schedule["length"]),
                4 if args.smoke else int(schedule["target_index"]),
                int(config["max_components"]),
                float(config["proposal"]["resample_threshold_fraction"]),
                int(reference["seed_multiplier"]),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
