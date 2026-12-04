"""Fixed-model evidence estimates for the latent-allocation popgen target."""

from __future__ import annotations

from math import lgamma
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from sttmcjax.algorithms import FixedSchedule, ModelSpec, SMCConfig, SMCMethod, run_smc
from sttmcjax.examples.popgen.kernels import popgen_latent_jasra_move_a_kernel
from sttmcjax.examples.popgen.domain import load_popgen_data
from sttmcjax.examples.popgen.latent import (
    popgen_latent_log_likelihood,
    popgen_latent_log_prior,
    popgen_latent_sample_prior,
)
from sttmcjax.experiments.artifacts import write_rows_csv


def jasra_popgen_temperature_schedule(length: int = 601, target_index: int = 300) -> jnp.ndarray:
    """Construct the Popgen fixed-model reference temperature schedule.

    A linear ramp reaches one at ``target_index`` and remains at the endpoint thereafter."""
    if length <= target_index:
        raise ValueError("length must exceed target_index")
    leading = jnp.linspace(0.0, 1.0, target_index + 1, dtype=jnp.float64)
    plateau = jnp.ones((length - target_index - 1,), dtype=leading.dtype)
    return jnp.concatenate([leading, plateau])


def fixed_model_sample_prior(model: int):
    """Create a prior-sampling callback conditional on one Popgen model.

    The closure conforms to the continuous-SMC initial-sampler protocol."""

    def sample_prior(key: jax.Array, n_particles: int, data):
        """Draw latent Popgen parameters conditional on the selected model."""
        return popgen_latent_sample_prior(key, n_particles, data, model, model)

    return sample_prior


def run_fixed_model_evidence(
    key: jax.Array,
    data,
    model: int,
    n_particles: int,
    n_mutations: int,
    temperatures: jnp.ndarray,
    resample_threshold_fraction: float,
):
    """Estimate one Popgen model evidence with fixed-model SMC.

    Return the log evidence and diagnostics required by the reference aggregator."""
    sample_initial = fixed_model_sample_prior(model)
    model_spec = ModelSpec(
        model_ids=jnp.asarray([model], dtype=jnp.int32),
        data=data,
        sample_initial=sample_initial,
        log_initial=popgen_latent_log_prior,
        log_likelihood=popgen_latent_log_likelihood,
        log_prior=popgen_latent_log_prior,
    )
    result, _ = run_smc(
        key,
        model_spec,
        popgen_latent_jasra_move_a_kernel(),
        SMCConfig(
            n_particles=n_particles,
            n_mutations=n_mutations,
            method=SMCMethod.STANDARD,
            resample_threshold_fraction=resample_threshold_fraction,
            mutation_options={"min_model": model, "max_model": model},
        ),
        FixedSchedule(temperatures),
    )
    return result


def posterior_probs_from_conditional_log_evidence(
    models: list[int], max_components: int, log_evidence: np.ndarray
) -> np.ndarray:
    """Combine conditional log evidences with the model prior.

    A log-sum-exp normalisation yields posterior probabilities in model order."""
    log_model_prior = -np.log(float(max_components))
    adjusted = np.asarray(
        [value + log_model_prior + lgamma(model + 1.0) for model, value in zip(models, log_evidence, strict=True)]
    )
    log_probs = adjusted - np.asarray(logsumexp(jnp.asarray(adjusted)))
    return np.exp(log_probs)


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of string-valued row mappings."""
    if not path.exists():
        return []
    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _completed_seed_models(output_dir: Path) -> set[tuple[int, int]]:
    """Return fixed-model seed pairs already present in an output directory."""
    return {
        (int(row["seed"]), int(row["model"]))
        for row in _read_rows(output_dir / "fixed_model_evidence.csv")
        if row.get("seed") not in {None, ""} and row.get("model") not in {None, ""}
    }


def _write_summary_artifacts(output_dir: Path, models: list[int], max_components: int) -> None:
    """Aggregate per-run evidences and write numerically stable Popgen reference summaries."""
    evidence_rows = _read_rows(output_dir / "fixed_model_evidence.csv")
    evidence_path_rows = _read_rows(output_dir / "fixed_model_evidence_path.csv")
    del evidence_path_rows
    by_seed: dict[int, dict[int, float]] = {}
    for row in evidence_rows:
        by_seed.setdefault(int(row["seed"]), {})[int(row["model"])] = float(row["conditional_log_evidence"])

    probability_rows: list[dict[str, Any]] = []
    for seed in sorted(by_seed):
        if any(model not in by_seed[seed] for model in models):
            continue
        log_evidence = np.asarray([by_seed[seed][model] for model in models])
        probs = posterior_probs_from_conditional_log_evidence(models, max_components, log_evidence)
        row: dict[str, Any] = {"seed": seed}
        first = next(item for item in evidence_rows if int(item["seed"]) == seed)
        row["n_particles"] = int(first["n_particles"])
        row["n_mutations"] = int(first["n_mutations"])
        row.update({f"model_prob_{model}": float(prob) for model, prob in zip(models, probs, strict=True)})
        probability_rows.append(row)

    if not probability_rows:
        return
    write_rows_csv(output_dir / "fixed_model_probabilities.csv", list(probability_rows[0]), probability_rows)
    summary_rows = []
    for row in probability_rows:
        summary_row = {
            "seed": row["seed"],
            "n_particles": row["n_particles"],
            "n_mutations": row["n_mutations"],
        }
        summary_row.update({f"final_prob_{model}": row[f"model_prob_{model}"] for model in models})
        summary_rows.append(summary_row)
    write_rows_csv(output_dir / "summary.csv", list(summary_rows[0]), summary_rows)

    summary = []
    for model in models:
        values = [row[f"model_prob_{model}"] for row in probability_rows]
        sd_probability = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(
            {
                "model": model,
                "n_runs": len(values),
                "mean_probability": float(np.mean(values)),
                "sd_probability": sd_probability,
                "mcse_probability": sd_probability / np.sqrt(len(values)),
            }
        )
    write_rows_csv(output_dir / "fixed_model_probability_summary.csv", list(summary[0]), summary)


def write_fixed_model_gold(
    output_dir: Path,
    data_path: Path,
    models: list[int],
    seeds: list[int],
    n_particles: int,
    n_mutations: int,
    schedule_length: int,
    target_index: int,
    max_components: int,
    resample_threshold_fraction: float,
    seed_multiplier: int = 1009,
    skip_existing: bool = True,
) -> None:
    """Run and aggregate Popgen fixed-model reference calculations.

    Per-seed evidence files and numerically stable posterior summaries are written under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_popgen_data(data_path, max_components)
    temperatures = jasra_popgen_temperature_schedule(schedule_length, target_index)

    evidence_rows: list[dict[str, Any]] = (
        [dict(row) for row in _read_rows(output_dir / "fixed_model_evidence.csv")] if skip_existing else []
    )
    evidence_path_rows: list[dict[str, Any]] = (
        [dict(row) for row in _read_rows(output_dir / "fixed_model_evidence_path.csv")] if skip_existing else []
    )
    completed = _completed_seed_models(output_dir) if skip_existing else set()
    for seed in seeds:
        for model in models:
            if (seed, model) in completed:
                continue
            result = run_fixed_model_evidence(
                jax.random.PRNGKey(seed * seed_multiplier + model),
                data,
                model,
                n_particles,
                n_mutations,
                temperatures,
                resample_threshold_fraction,
            )
            log_z = float(result.log_z)
            ess_values = np.asarray(result.ess)
            evidence_rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "n_particles": n_particles,
                    "n_mutations": n_mutations,
                    "conditional_log_evidence": log_z,
                    "log_model_prior": -float(np.log(max_components)),
                    "log_label_symmetry": lgamma(model + 1.0),
                    "unnormalized_log_model_evidence": log_z - float(np.log(max_components)) + lgamma(model + 1.0),
                    "min_ess": float(np.min(ess_values)),
                    "min_ess_fraction": float(np.min(ess_values)) / n_particles,
                    "final_ess": float(result.ess[-1]),
                    "mean_accept_rate": float(jnp.mean(result.accept_rate[1:])),
                    "final_model_count": int(result.model_counts[-1, 0]),
                }
            )
            path_values = np.asarray(result.log_z_path)
            for t_idx, (temperature, path_log_z) in enumerate(zip(np.asarray(temperatures), path_values, strict=True)):
                evidence_path_rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "temperature_index": t_idx,
                        "temperature": float(temperature),
                        "conditional_log_evidence_path": float(path_log_z),
                        "conditional_log_evidence_final": log_z,
                        "ideal_conditional_correction": float(temperature * log_z - path_log_z),
                    }
                )
            write_rows_csv(output_dir / "fixed_model_evidence.csv", list(evidence_rows[0]), evidence_rows)
            write_rows_csv(
                output_dir / "fixed_model_evidence_path.csv", list(evidence_path_rows[0]), evidence_path_rows
            )
            _write_summary_artifacts(output_dir, models, max_components)
    _write_summary_artifacts(output_dir, models, max_components)
