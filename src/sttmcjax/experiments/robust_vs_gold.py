"""Fixed-model robust variable-selection evidence estimates."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from sttmcjax.algorithms import (
    FixedSchedule,
    ModelSpec,
    SMCConfig,
    SMCMethod,
    run_smc,
    sigmoid_temperature_schedule,
)
from sttmcjax.examples.robust_vs.kernels import robust_vs_random_walk_kernel
from sttmcjax.examples.robust_vs.domain import (
    RobustVSData,
    make_robust_vs_data,
    robust_vs_log_likelihood,
    robust_vs_log_prior,
)
from sttmcjax.experiments.artifacts import write_rows_csv


def load_robust_vs_data(path: Path) -> RobustVSData:
    """Load packaged robust-VS arrays and construct the domain object.

    The archive must contain predictor matrix ``X`` and response vector ``y``."""
    raw = np.loadtxt(path, delimiter=",", skiprows=1, usecols=[1, 2, 3, 4, 5, 6, 7])
    return make_robust_vs_data(jnp.asarray(raw[:, 1:]), jnp.asarray(raw[:, 0]))


def fixed_model_sample_prior(model_id: int):
    """Create a robust-VS prior sampler conditional on one model identifier.

    The closure returns a constant model array and padded coefficient draws."""

    def sample_prior(key: jax.Array, n_particles: int, data: RobustVSData):
        """Draw coefficients from the prior with the selected model fixed."""
        model = jnp.full((n_particles,), model_id, dtype=jnp.int32)
        theta = 10.0 * jax.random.normal(key, (n_particles, data.x.shape[1]))
        return model, theta * data.active_masks[model]

    return sample_prior


def run_fixed_model_evidence(
    key: jax.Array,
    data: RobustVSData,
    model_id: int,
    n_particles: int,
    n_mutations: int,
    temperatures: jnp.ndarray,
    rw_scale: float,
    resample_threshold_fraction: float,
):
    """Estimate one robust-VS model evidence by fixed-model SMC.

    The final accumulated log normalising constant is returned."""
    sample_initial = fixed_model_sample_prior(model_id)
    model = ModelSpec(
        model_ids=jnp.asarray([model_id], dtype=jnp.int32),
        data=data,
        sample_initial=sample_initial,
        log_initial=robust_vs_log_prior,
        log_likelihood=robust_vs_log_likelihood,
        log_prior=robust_vs_log_prior,
    )
    result, _ = run_smc(
        key,
        model,
        robust_vs_random_walk_kernel(),
        SMCConfig(
            n_particles=n_particles,
            n_mutations=n_mutations,
            method=SMCMethod.STANDARD,
            resample_threshold_fraction=resample_threshold_fraction,
            mutation_options={"toggle_prob": 0.0, "rw_scale": rw_scale},
        ),
        FixedSchedule(temperatures),
    )
    return result


def posterior_probs_from_log_evidence(log_evidence: np.ndarray) -> np.ndarray:
    """Normalise robust-VS log evidences under the uniform model prior.

    The calculation uses log-sum-exp arithmetic."""
    log_probs = log_evidence - np.asarray(logsumexp(jnp.asarray(log_evidence)))
    return np.exp(log_probs)


def write_fixed_model_gold(
    output_dir: Path,
    data_path: Path,
    models: list[int],
    seeds: list[int],
    n_particles: int,
    n_mutations: int,
    schedule_length: int,
    schedule_lower: float,
    schedule_upper: float,
    rw_scale: float,
    resample_threshold_fraction: float,
    seed_multiplier: int = 1009,
) -> None:
    """Run and aggregate robust-VS fixed-model reference calculations.

    Evidence draws, posterior probabilities, ESS diagnostics, and summaries are written to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_robust_vs_data(data_path)
    temperatures = sigmoid_temperature_schedule(schedule_length, schedule_lower, schedule_upper)

    evidence_rows = []
    ess_rows = []
    probability_rows = []
    for seed in seeds:
        log_evidence = []
        for model in models:
            result = run_fixed_model_evidence(
                jax.random.PRNGKey(seed * seed_multiplier + model),
                data,
                model,
                n_particles,
                n_mutations,
                temperatures,
                rw_scale,
                resample_threshold_fraction,
            )
            log_z = float(result.log_z)
            ess_values = np.asarray(result.ess)
            min_ess = float(np.min(ess_values))
            log_evidence.append(log_z)
            evidence_rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "n_particles": n_particles,
                    "n_mutations": n_mutations,
                    "log_evidence": log_z,
                    "min_ess": min_ess,
                    "min_ess_fraction": min_ess / n_particles,
                    "final_ess": float(result.ess[-1]),
                    "mean_accept_rate": float(jnp.mean(result.accept_rate[1:])),
                    "final_model_count": int(result.model_counts[-1, 0]),
                }
            )
            ess_rows.extend(
                {
                    "seed": seed,
                    "model": model,
                    "temperature_index": temperature_index,
                    "temperature": float(temperature),
                    "ess": float(ess),
                    "ess_fraction": float(ess) / n_particles,
                }
                for temperature_index, (temperature, ess) in enumerate(
                    zip(np.asarray(temperatures), ess_values, strict=True)
                )
            )
        probs = posterior_probs_from_log_evidence(np.asarray(log_evidence))
        row = {"seed": seed, "n_particles": n_particles, "n_mutations": n_mutations}
        row.update({f"model_prob_{model}": float(prob) for model, prob in zip(models, probs, strict=True)})
        probability_rows.append(row)

    write_rows_csv(output_dir / "fixed_model_evidence.csv", list(evidence_rows[0]), evidence_rows)
    write_rows_csv(output_dir / "fixed_model_ess.csv", list(ess_rows[0]), ess_rows)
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
