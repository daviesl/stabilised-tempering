"""Artifact writing helpers."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import yaml


def prepare_artifact_dir(path: Path, config: Mapping) -> Path:
    """Create an artifact directory and persist its resolved experiment configuration.

    Existing output files are not silently removed."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=True)
    with (path / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump({"artifact_schema": 1}, handle, indent=2)
    return path


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string.

    The timestamp is used in reproducibility manifests."""
    return datetime.now(timezone.utc).isoformat()


def monotonic_seconds() -> float:
    """Return a monotonic high-resolution clock value in seconds.

    Use differences of these values for elapsed runtime measurements."""
    return time.monotonic()


def _git_value(args: list[str]) -> str | None:
    """Run a read-only Git query and return stripped output when available."""
    try:
        completed = subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    value = completed.stdout.strip()
    return value or None


def experiment_metadata(config_path: Path | None = None) -> dict:
    """Collect package, platform, JAX, and Git metadata for an experiment.

    The supplied configuration path is recorded in resolved absolute form."""
    devices = jax.devices()
    return {
        "config_path": str(config_path.resolve()) if config_path is not None else None,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in devices],
        "git_commit": _git_value(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git_value(["status", "--porcelain"])),
    }


def finalize_manifest(
    artifact_dir: Path,
    config_path: Path | None,
    started_at: str,
    start_monotonic: float,
    exit_code: int,
) -> None:
    """Write the final reproducibility manifest for an experiment run.

    The manifest records timing, exit status, configuration, environment, and generated files."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = artifact_dir / "manifest.json"
    manifest = {"artifact_schema": 1}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            manifest.update(loaded)
    finished_at = utc_now_iso()
    manifest.update(
        {
            "artifact_schema": 1,
            "started_at": started_at,
            "finished_at": finished_at,
            "runtime_seconds": time.monotonic() - start_monotonic,
            "exit_code": exit_code,
            **experiment_metadata(config_path),
        }
    )
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


def write_rows_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping]) -> None:
    """Write dictionaries to CSV with an explicit stable column order.

    Parent directories are created automatically."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def path_rows(temperatures: jnp.ndarray, probs: jnp.ndarray, prefix: str) -> list[dict]:
    """Convert temperature and probability arrays into long-form path records.

    Each row contains a temperature plus prefixed model-probability columns."""
    rows = []
    for t_idx, temperature in enumerate(jnp.asarray(temperatures).tolist()):
        row = {"temperature_index": t_idx, "temperature": float(temperature)}
        for model_idx, prob in enumerate(jnp.asarray(probs[t_idx]).tolist()):
            row[f"{prefix}_model_{model_idx}"] = float(prob)
        rows.append(row)
    return rows
