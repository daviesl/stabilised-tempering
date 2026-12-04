"""Executors for the four numerical experiments in the paper."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from sttmcjax.algorithms.config import OERConfig, SMCConfig, SMCMethod, TangentConfig
from sttmcjax.algorithms.engine import run_smc as run_smc_engine
from sttmcjax.examples.factor_analysis.kernels import (
    factor_analysis_affine_kernel,
    factor_analysis_affine_within_kernel,
)
from sttmcjax.examples.gmm.kernels import gmm_componentwise_birth_death_kernel
from sttmcjax.algorithms.jasra_interacting_smc import (
    prior_refresh_extension_proposal,
    resolve_common_support_combine_index,
    run_faithful_continuous_interacting_smc,
)
from sttmcjax.algorithms.protocols import ModelSpec
from sttmcjax.algorithms.schedules import FixedSchedule
from sttmcjax.examples.popgen.kernels import popgen_latent_transport_kernel
from sttmcjax.examples.robust_vs.kernels import robust_vs_adaptive_transport_kernel
from sttmcjax.algorithms.tempering import sigmoid_temperature_schedule
from sttmcjax.examples.factor_analysis.domain import (
    factor_analysis_log_likelihood,
    factor_analysis_log_prior,
    factor_analysis_sample_fixed_model_prior,
    factor_analysis_sample_prior,
    make_factor_analysis_data,
)
from sttmcjax.examples.gmm.domain import GMMData, gmm_log_likelihood, gmm_log_prior, gmm_sample_prior
from sttmcjax.examples.popgen.domain import load_popgen_data
from sttmcjax.examples.popgen.latent import (
    popgen_latent_log_likelihood,
    popgen_latent_log_parameter_prior,
    popgen_latent_log_prior,
    popgen_latent_log_uniform_model_initial,
    popgen_latent_sample_prior,
    popgen_latent_sample_prior_for_model_ids,
)
from sttmcjax.examples.robust_vs.domain import (
    make_robust_vs_data,
    robust_vs_log_likelihood,
    robust_vs_log_prior,
    robust_vs_sample_prior,
)
from sttmcjax.experiments.artifacts import prepare_artifact_dir
from sttmcjax.experiments.data import FACTOR_ANALYSIS_DATA, GMM_DATA, ROBUST_VS_DATA, resolve_data_path


Executor = Callable[[dict], int]


def temperatures_from_config(config: dict) -> jnp.ndarray:
    """Construct one of the two fixed schedules used by the paper."""

    schedule = config["temperature_schedule"]
    kind = str(schedule.get("kind", "sigmoid")).lower()
    length = int(schedule["length"])
    if kind == "jasra_popgen":
        target_index = int(schedule["target_index"])
        if length <= target_index:
            raise ValueError("jasra_popgen length must exceed target_index")
        leading = jnp.linspace(0.0, 1.0, target_index + 1, dtype=jnp.float64)
        return jnp.concatenate([leading, jnp.ones(length - target_index - 1, dtype=jnp.float64)])
    if kind != "sigmoid":
        raise ValueError(f"unsupported paper temperature schedule: {kind}")
    temperatures = sigmoid_temperature_schedule(
        length,
        float(schedule.get("lower_logit", -6.9)),
        float(schedule.get("upper_logit", 4.6)),
    )
    refinement = int(schedule.get("linear_refinement", 1))
    if refinement == 1:
        return temperatures
    if refinement < 1:
        raise ValueError("linear_refinement must be positive")
    source = jnp.arange(temperatures.shape[0], dtype=jnp.float64)
    target = jnp.linspace(
        0.0,
        float(temperatures.shape[0] - 1),
        (temperatures.shape[0] - 1) * refinement + 1,
        dtype=jnp.float64,
    )
    return jnp.interp(target, source, temperatures)


def smc_method(config: dict) -> SMCMethod:
    """Translate a configured method name into the typed SMC method.

    OER is an estimator option on the tangent method rather than a separate
    marginal path construction.
    """
    method = str(config.get("method", "standard")).lower()
    if method == "standard":
        return SMCMethod.STANDARD
    if method == "tangent":
        return SMCMethod.TANGENT
    raise ValueError("method must be 'standard' or 'tangent'")


def typed_smc_config(config: dict) -> SMCConfig:
    """Convert a paper YAML mapping into validated reusable SMC configuration.

    Paper configurations use one flat ``proposal`` mapping for concise YAML.
    This function is the sole adapter
    from that flat representation to the public typed API.
    """

    options = dict(config.get("proposal", {}))
    resample_threshold = float(options.get("resample_threshold_fraction", 1.0))
    oer = OERConfig(
        enabled=bool(options.get("tangent_recycling", False)),
        ratio_estimator=str(options.get("tangent_recycling_ratio_estimator", "ratio_of_estimators")),
        policy=str(options.get("tangent_recycling_policy", "low_count")),
        max_archive_components=int(options.get("tangent_recycling_max_archive_components", 0)),
        min_current_count=int(options.get("tangent_recycling_min_current_count", 1)),
        min_recycled_ess=float(options.get("tangent_recycling_min_recycled_ess", 0.0)),
        cache_denominator=bool(options.get("tangent_recycling_cache", True)),
    )
    tangent = TangentConfig(oer=oer, extra_options=options)
    return SMCConfig(
        n_particles=int(config["n_particles"]),
        n_mutations=int(config["n_mutations"]),
        method=smc_method(config),
        final_mutations=int(config.get("final_mutations", 0)),
        resample_threshold_fraction=resample_threshold,
        tangent=tangent,
        mutation_options=options,
    )


def write_smc_diagnostics(out: Path, temperatures: jnp.ndarray, result, model_ids: jnp.ndarray) -> None:
    """Write only diagnostics required by the paper and result compactor."""

    values = np.asarray(temperatures)
    with (out / "temperature_schedule.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("temperature_index", "temperature"))
        writer.writeheader()
        writer.writerows(
            {"temperature_index": index, "temperature": float(value)} for index, value in enumerate(values)
        )
    (out / "temperature_schedule_values.yaml").write_text(
        yaml.safe_dump({"values": [float(value) for value in values]}, sort_keys=False),
        encoding="utf-8",
    )

    model_values = [int(model) for model in np.asarray(model_ids)]
    fieldnames = [
        "temperature_index",
        "temperature",
        "ess",
        "log_z_path",
        "accept_rate",
        "within_model_accept_rate",
        "rj_accept_rate",
        *(f"model_prob_{model}" for model in model_values),
        *(f"model_count_{model}" for model in model_values),
    ]
    proposal_accept = getattr(result, "proposal_accept_rate", None)
    rows = []
    for index, temperature in enumerate(values):
        row = {
            "temperature_index": index,
            "temperature": float(temperature),
            "ess": float(result.ess[index]),
            "log_z_path": (float(result.log_z_path[index]) if hasattr(result, "log_z_path") else ""),
            "accept_rate": float(result.accept_rate[index]),
            "within_model_accept_rate": "",
            "rj_accept_rate": "",
        }
        if proposal_accept is not None:
            rates = np.asarray(proposal_accept[index])
            row["within_model_accept_rate"] = float(rates[0])
            row["rj_accept_rate"] = float(rates[1])
        row.update(
            {
                f"model_prob_{model}": float(probability)
                for model, probability in zip(model_values, np.asarray(result.model_probs[index]), strict=True)
            }
        )
        row.update(
            {
                f"model_count_{model}": int(count)
                for model, count in zip(model_values, np.asarray(result.model_counts[index]), strict=True)
            }
        )
        rows.append(row)
    with (out / "smc_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_smc(
    config: dict,
    model_ids: jnp.ndarray,
    data,
    sample_prior,
    log_likelihood,
    log_prior,
    mutation_kernel,
    *,
    sample_initial=None,
    log_initial=None,
):
    """Execute one configured ordinary SMC experiment and write its diagnostics.

    Domain callbacks and the mutation kernel are supplied by the experiment-specific executor."""
    temperatures = temperatures_from_config(config)
    initial_sampler = sample_prior if sample_initial is None else sample_initial
    initial_density = log_prior if log_initial is None else log_initial
    model = ModelSpec(
        model_ids=model_ids,
        data=data,
        sample_initial=initial_sampler,
        log_initial=initial_density,
        log_likelihood=log_likelihood,
        log_prior=log_prior,
    )
    result, realised_temperatures = run_smc_engine(
        jax.random.PRNGKey(int(config["seed"])),
        model,
        mutation_kernel,
        typed_smc_config(config),
        FixedSchedule(temperatures),
    )
    return realised_temperatures, result


def robust_vs_executor(config: dict) -> int:
    """Configure and run one robust variable-selection experiment.

    The executor loads packaged data, constructs the adaptive transport kernel, and dispatches ordinary SMC."""
    raw = np.loadtxt(
        resolve_data_path(config.get("data_path", ROBUST_VS_DATA)),
        delimiter=",",
        skiprows=1,
        usecols=[1, 2, 3, 4, 5, 6, 7],
    )
    data = make_robust_vs_data(jnp.asarray(raw[:, 1:], dtype=jnp.float64), jnp.asarray(raw[:, 0], dtype=jnp.float64))
    model_ids = jnp.arange(8, dtype=jnp.int32)
    out = prepare_artifact_dir(Path(config["output_dir"]), config)
    temperatures, result = run_smc(
        config,
        model_ids,
        data,
        robust_vs_sample_prior,
        robust_vs_log_likelihood,
        robust_vs_log_prior,
        robust_vs_adaptive_transport_kernel(),
    )
    write_smc_diagnostics(out, temperatures, result, model_ids)
    return 0


def gmm_executor(config: dict) -> int:
    """Configure and run one Gaussian-mixture experiment.

    The executor constructs the componentwise birth--death kernel and writes standard artifacts."""
    maximum = int(config.get("max_components", 20))
    data = GMMData(
        y=jnp.asarray(np.loadtxt(resolve_data_path(config.get("data_path", GMM_DATA))), dtype=jnp.float64),
        max_components=maximum,
    )
    model_ids = jnp.arange(2, maximum + 1, dtype=jnp.int32)
    out = prepare_artifact_dir(Path(config["output_dir"]), config)
    temperatures, result = run_smc(
        config,
        model_ids,
        data,
        gmm_sample_prior,
        gmm_log_likelihood,
        gmm_log_prior,
        gmm_componentwise_birth_death_kernel(),
    )
    write_smc_diagnostics(out, temperatures, result, model_ids)
    return 0


def factor_analysis_executor(config: dict) -> int:
    """Configure and run one Gaussian factor-analysis experiment.

    The executor loads packaged observations and uses adaptive affine transports."""
    configured_models = jnp.asarray(config.get("model_ids", [1, 2, 3, 4]), dtype=jnp.int32)
    data_path = resolve_data_path(config.get("data_path", FACTOR_ANALYSIS_DATA))
    if not data_path.is_file():
        raise FileNotFoundError(f"{data_path}: run python tools/prepare_factor_analysis.py before fitting")
    data = make_factor_analysis_data(
        jnp.asarray(np.load(data_path, allow_pickle=False), dtype=jnp.float64),
        configured_models,
    )
    fixed_model = config.get("fixed_model")
    if fixed_model is None:
        model_ids = configured_models
        sample_prior = factor_analysis_sample_prior
        kernel = factor_analysis_affine_kernel()
    else:
        fixed_model = int(fixed_model)
        model_ids = jnp.asarray([fixed_model], dtype=jnp.int32)

        def sample_prior(key, count, domain):
            """Draw factor-analysis parameters conditional on the fixed model."""
            return factor_analysis_sample_fixed_model_prior(key, count, domain, fixed_model)

        kernel = factor_analysis_affine_within_kernel()
    out = prepare_artifact_dir(Path(config["output_dir"]), config)
    temperatures, result = run_smc(
        config,
        model_ids,
        data,
        sample_prior,
        factor_analysis_log_likelihood,
        factor_analysis_log_prior,
        kernel,
    )
    write_smc_diagnostics(out, temperatures, result, model_ids)
    return 0


def _popgen_restricted_schedules(max_components: int = 7, expand_index: int = 250):
    """Construct model-support expansion indices for the restricted Popgen samplers."""
    return [[(expand_index, (model, model)), (10**9, (1, max_components))] for model in range(1, max_components + 1)]


def _restricted_masks_from_schedules(
    model_ids: jnp.ndarray,
    schedules: list[list[tuple[int, tuple[int, int]]]],
    n_temperatures: int,
) -> jnp.ndarray:
    """Convert support-expansion schedules into Boolean model masks over temperature."""
    ids = np.asarray(model_ids)
    masks = []
    for index in range(n_temperatures):
        step = max(1, index)
        step_masks = []
        for schedule in schedules:
            bounds = schedule[-1][1]
            for end_index, candidate in schedule:
                if step <= end_index:
                    bounds = candidate
                    break
            step_masks.append((ids >= bounds[0]) & (ids <= bounds[1]))
        masks.append(step_masks)
    return jnp.asarray(masks, dtype=bool)


def restricted_masks(model_ids: jnp.ndarray, n_temperatures: int, expand_index: int) -> jnp.ndarray:
    """Construct the paper Popgen restricted-support schedule.

    Rows index restricted samplers and columns index temperatures and model identifiers."""
    return _restricted_masks_from_schedules(
        model_ids,
        _popgen_restricted_schedules(len(model_ids), expand_index),
        n_temperatures,
    )


def popgen_executor(config: dict) -> int:
    """Configure and run an ordinary or interacting Popgen experiment.

    The executor selects the appropriate latent mutation and support-expansion machinery."""
    maximum = int(config.get("max_components", 7))
    data = load_popgen_data(resolve_data_path(config["data_path"]), maximum)
    model_ids = jnp.arange(1, maximum + 1, dtype=jnp.int32)
    temperatures = temperatures_from_config(config)
    out = prepare_artifact_dir(Path(config["output_dir"]), config)
    kernel = popgen_latent_transport_kernel()
    if config.get("interacting", False):
        masks = restricted_masks(model_ids, len(temperatures), int(config["expand_index"]))
        combine_index = resolve_common_support_combine_index(masks, config.get("combine_index", "auto"))
        result = run_faithful_continuous_interacting_smc(
            jax.random.PRNGKey(int(config["seed"])),
            temperatures,
            int(config["n_particles_per_sampler"]),
            model_ids,
            masks,
            combine_index,
            data,
            popgen_latent_sample_prior,
            popgen_latent_log_likelihood,
            popgen_latent_log_prior,
            kernel,
            config.get("proposal", {}),
            int(config["n_mutations"]),
            prior_refresh_extension_proposal(
                popgen_latent_sample_prior_for_model_ids,
                popgen_latent_log_parameter_prior,
            ),
            {"extension_stay_probability": float(config.get("extension_stay_probability", 0.95))},
            popgen_latent_sample_prior,
            popgen_latent_log_uniform_model_initial,
            final_mutations=int(config.get("final_mutations", 0)),
        )
    else:
        temperatures, result = run_smc(
            config,
            model_ids,
            data,
            popgen_latent_sample_prior,
            popgen_latent_log_likelihood,
            popgen_latent_log_prior,
            kernel,
            sample_initial=popgen_latent_sample_prior,
            log_initial=popgen_latent_log_uniform_model_initial,
        )
    write_smc_diagnostics(out, temperatures, result, model_ids)
    return 0


EXECUTORS: dict[str, Executor] = {
    "robust_vs": robust_vs_executor,
    "gmm": gmm_executor,
    "factor_analysis": factor_analysis_executor,
    "popgen": popgen_executor,
}


def execute(config: dict) -> int:
    """Dispatch a validated experiment configuration to its named domain executor.

    Return the executor process status and reject unknown experiment names."""
    try:
        executor = EXECUTORS[str(config["experiment"])]
    except KeyError as exc:
        raise ValueError(f"unknown release experiment: {config.get('experiment')!r}") from exc
    return executor(config)
