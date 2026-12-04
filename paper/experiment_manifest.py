"""Load paper experiment settings and resolve executable run configurations."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, cast

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "paper" / "manifest.yaml"


def load_paper_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load and minimally validate the public paper experiment manifest."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"paper manifest must contain a mapping: {path}")
    if int(loaded.get("schema_version", 0)) != 2:
        raise ValueError("unsupported paper manifest schema")
    if not isinstance(loaded.get("experiments"), dict):
        raise ValueError("paper manifest has no experiment mapping")
    if not isinstance(loaded.get("method_configs"), dict):
        raise ValueError("paper manifest has no method configuration mapping")
    return loaded


def integer_range(spec: Mapping[str, Any]) -> list[int]:
    """Expand a half-open integer interval with ``start`` and ``stop`` keys."""
    return list(range(int(spec["start"]), int(spec["stop"])))


def model_ids(experiment_spec: Mapping[str, Any]) -> list[int]:
    """Return the model identifiers declared for one experiment."""
    models = experiment_spec["models"]
    if isinstance(models, list):
        return [int(model) for model in models]
    if isinstance(models, dict):
        return integer_range(models)
    raise TypeError("models must be a list or a half-open integer interval")


def _merge_nested(target: dict[str, Any], additions: Mapping[str, Any]) -> None:
    """Recursively merge configuration mappings into ``target`` in place."""
    for key, value in additions.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _merge_nested(target[key], value)
        else:
            target[key] = deepcopy(value)


def data_path(experiment_spec: Mapping[str, Any], data_seed: int | None) -> str | None:
    """Resolve an experiment data path, including data-seed-specific paths."""
    paths = experiment_spec.get("data_paths")
    if paths is None:
        return None
    if data_seed is None:
        raise ValueError("this experiment requires a data seed")
    try:
        return str(paths[data_seed])
    except KeyError:
        try:
            return str(paths[str(data_seed)])
        except KeyError as error:
            raise ValueError(f"unknown data seed: {data_seed}") from error


def variant_config(
    manifest: Mapping[str, Any],
    experiment: str,
    method: str,
    seed: int,
    data_seed: int | None = None,
) -> dict[str, Any]:
    """Resolve one complete paper-variant configuration from the manifest."""
    try:
        experiment_spec = manifest["experiments"][experiment]
    except KeyError as error:
        raise ValueError(f"unknown experiment: {experiment}") from error
    if method not in experiment_spec["methods"]:
        raise ValueError(f"method {method!r} is not configured for {experiment}")
    try:
        method_spec = manifest["method_configs"][method]
    except KeyError as error:
        raise ValueError(f"method has no executable configuration: {method}") from error

    config = cast(dict[str, Any], deepcopy(experiment_spec["run_config"]))
    for key in method_spec.get("remove", ()):
        config.pop(str(key), None)
    _merge_nested(config, method_spec.get("config", {}))
    _merge_nested(config, experiment_spec.get("method_config_overrides", {}).get(method, {}))
    resolved_data_path = data_path(experiment_spec, data_seed)
    if resolved_data_path is not None:
        config["data_path"] = resolved_data_path
    config["seed"] = int(seed)
    return config


def reference_config(
    manifest: Mapping[str, Any],
    experiment: str,
    seed: int,
    *,
    model: int | None = None,
    data_seed: int | None = None,
) -> dict[str, Any]:
    """Resolve one complete fixed- or full-model reference run configuration."""
    try:
        experiment_spec = manifest["experiments"][experiment]
    except KeyError as error:
        raise ValueError(f"unknown experiment: {experiment}") from error
    reference = experiment_spec["reference"]
    config = cast(dict[str, Any], deepcopy(reference["run_config"]))
    resolved_data_path = data_path(experiment_spec, data_seed)
    if resolved_data_path is not None:
        config["data_path"] = resolved_data_path
    if model is not None:
        config["fixed_model"] = int(model)
        multiplier = int(reference.get("seed_multiplier", 1))
        config["seed"] = int(seed) * multiplier + int(model)
    else:
        config["seed"] = int(seed)
    return config
