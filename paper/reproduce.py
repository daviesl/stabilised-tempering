#!/usr/bin/env python3
"""Generate and run the paper-facing SMC variant configurations."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.experiment_manifest import integer_range, load_paper_manifest, variant_config  # noqa: E402

PAPER_MANIFEST = load_paper_manifest()
EXPERIMENTS = tuple(PAPER_MANIFEST["experiments"])


def parse_ints(value: str) -> list[int]:
    """Parse a comma list or half-open ``start:stop`` integer range."""
    if ":" in value:
        start, stop = value.split(":", maxsplit=1)
        return list(range(int(start), int(stop)))
    return [int(item) for item in value.split(",") if item]


def smoke_scale(config: dict) -> dict:
    """Reduce a full configuration to a fast structural smoke test."""
    config = deepcopy(config)
    config["n_mutations"] = 1
    config["final_mutations"] = 0
    if config.get("interacting"):
        config["n_particles_per_sampler"] = 8
        config["expand_index"] = 2
        config["combine_index"] = 4
    else:
        config["n_particles"] = 32
    if config["experiment"] == "popgen":
        config["temperature_schedule"] = {"kind": "jasra_popgen", "length": 5, "target_index": 4}
    else:
        config["temperature_schedule"] = {"kind": "sigmoid", "length": 5}
    return config


def completed(output_dir: Path) -> bool:
    """Return whether an artifact contains diagnostics from a successful run."""
    manifest = output_dir / "manifest.json"
    if not manifest.exists() or not (output_dir / "smc_diagnostics.csv").exists():
        return False
    return json.loads(manifest.read_text(encoding="utf-8")).get("exit_code") == 0


def run_one(config: dict, config_path: Path, *, dry_run: bool) -> None:
    """Persist and execute one run configuration unless already complete."""
    output_dir = Path(config["output_dir"])
    resolved = output_dir / "resolved_config.yaml"
    if resolved.exists():
        if yaml.safe_load(resolved.read_text(encoding="utf-8")) != config:
            raise ValueError(f"run configuration differs from {resolved}; choose a new output root")
    elif completed(output_dir):
        raise ValueError(f"cannot verify completed run without {resolved}")
    if completed(output_dir):
        print(f"skip completed: {output_dir}")
        return
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    if dry_run:
        print(config_path)
        return
    subprocess.run(
        [sys.executable, "-m", "sttmcjax.experiments.runner", str(config_path)],
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="all")
    parser.add_argument("--methods", help="Comma list; defaults to the methods declared for each experiment.")
    parser.add_argument("--seeds", help="Comma list or half-open range; defaults to the manifest range.")
    parser.add_argument("--data-seeds", help="Comma list; defaults to the manifest data seeds.")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.output_root is None:
        args.output_root = Path("runs/paper_smoke" if args.smoke else "runs/paper")

    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    requested_methods = tuple(item for item in args.methods.split(",") if item) if args.methods else None
    requested_seeds = parse_ints(args.seeds) if args.seeds else None
    requested_data_seeds = parse_ints(args.data_seeds) if args.data_seeds else None
    config_root = args.output_root / "configs"

    for experiment in experiments:
        experiment_spec = PAPER_MANIFEST["experiments"][experiment]
        seeds = requested_seeds or ([0] if args.smoke else integer_range(experiment_spec["sampler_seeds"]))
        experiment_methods = requested_methods or tuple(str(method) for method in experiment_spec["methods"])
        experiment_data_seeds: list[int | None] = (
            requested_data_seeds or [int(seed) for seed in experiment_spec.get("data_seeds", ())]
            if experiment_spec.get("data_seeds")
            else [None]
        )
        for data_seed in experiment_data_seeds:
            for method in experiment_methods:
                for seed in seeds:
                    config = variant_config(PAPER_MANIFEST, experiment, method, seed, data_seed)
                    if args.smoke:
                        config = smoke_scale(config)
                    data_label = "" if data_seed is None else f"data{data_seed}_"
                    output_dir = args.output_root / experiment / method / f"{data_label}seed_{seed}"
                    config["output_dir"] = str(output_dir)
                    config_path = config_root / experiment / method / f"{data_label}seed_{seed}.yaml"
                    run_one(config, config_path, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
