"""Run one paper experiment from a YAML configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from sttmcjax.experiments.artifacts import finalize_manifest, monotonic_seconds, utc_now_iso
from sttmcjax.experiments.executors import execute
from sttmcjax.runtime import configure_jax


def load_config(path: Path) -> dict:
    """Load a YAML experiment configuration and require a mapping at the root.

    The returned dictionary is passed unchanged to the executor layer."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    required = {"experiment", "output_dir", "seed", "n_mutations", "temperature_schedule"}
    if not config.get("interacting", False):
        required.add("n_particles")
    missing = required - config.keys()
    if missing:
        raise ValueError(f"configuration is missing fields: {sorted(missing)}")
    return config


def run_config(path: Path) -> int:
    """Execute one YAML configuration with artifact manifest handling.

    Failures are recorded in the manifest before the exception is propagated."""
    config = load_config(path)
    started_at = utc_now_iso()
    started = monotonic_seconds()
    exit_code = 1
    try:
        exit_code = execute(config)
        return exit_code
    finally:
        finalize_manifest(Path(config["output_dir"]), path, started_at, started, exit_code)


def main(argv: list[str] | None = None) -> int:
    """Run the ``sttmc-run`` command-line entry point.

    The function parses one configuration path and returns a conventional process exit code."""
    configure_jax(enable_x64=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    return run_config(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
