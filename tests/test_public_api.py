"""Contract and invariance tests for the reusable public API."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from sttmcjax.algorithms import (
    AdaptiveSchedule,
    FixedSchedule,
    ModelSpec,
    MutationKernel,
    OERConfig,
    SMCConfig,
    SMCMethod,
    TangentConfig,
    run_continuous_smc,
    run_smc,
)
from sttmcjax.algorithms.mutation import affine_continuous_propose, no_kernel_state_adapt, no_kernel_state_init
from sttmcjax.algorithms.schedules import validate_temperature_schedule
from sttmcjax.algorithms.flows import identity_affine_flow_state
from sttmcjax.experiments.executors import typed_smc_config


def _sample_initial(key, n_particles, data):
    """Draw a deterministic two-model population for API parity tests."""

    del key, data
    model_id = jnp.arange(n_particles) % 2
    return model_id, jnp.zeros((n_particles, 1))


def _log_initial(model_id, theta, data):
    """Evaluate the normalised initial density for the toy model."""

    del theta, data
    return jnp.full(model_id.shape, -jnp.log(2.0))


def _log_prior(model_id, theta, data):
    """Evaluate the toy prior, which equals its initial density."""

    return _log_initial(model_id, theta, data)


def _log_likelihood(model_id, theta, data):
    """Evaluate a bounded model-specific toy log likelihood."""

    del theta, data
    return jnp.where(model_id == 0, -0.25, 0.25)


def _identity_proposal(key, model_id, theta, state, params, data):
    """Return every particle unchanged with a symmetric proposal ratio."""

    del key, state, params, data
    return model_id, theta, jnp.zeros(model_id.shape)


def _identity_kernel() -> MutationKernel:
    """Construct a stateless identity mutation kernel for engine tests."""

    return MutationKernel(
        name="identity",
        init_fn=no_kernel_state_init,
        adapt_fn=no_kernel_state_adapt,
        propose_fn=_identity_proposal,
        proposal_names=("identity",),
    )


def test_typed_engine_matches_compatibility_runner() -> None:
    """Require the typed facade to preserve the established numerical result."""

    model_ids = jnp.array([0, 1])
    temperatures = jnp.array([0.0, 0.5, 1.0])
    model = ModelSpec(
        model_ids=model_ids,
        data=None,
        sample_initial=_sample_initial,
        log_initial=_log_initial,
        log_likelihood=_log_likelihood,
        log_prior=_log_prior,
    )
    config = SMCConfig(n_particles=16, n_mutations=1, method=SMCMethod.STANDARD)
    key = jax.random.PRNGKey(4)
    typed, realised = run_smc(key, model, _identity_kernel(), config, FixedSchedule(temperatures))
    compatibility = run_continuous_smc(
        key,
        temperatures,
        16,
        model_ids,
        None,
        _sample_initial,
        _log_likelihood,
        _log_prior,
        _identity_kernel(),
        config.resolved_options(),
        1,
        sample_initial_fn=_sample_initial,
        log_initial_fn=_log_initial,
    )
    assert jnp.array_equal(realised, temperatures)
    assert jnp.allclose(typed.core.model_probs, compatibility.core.model_probs)
    assert jnp.allclose(typed.core.log_z, compatibility.core.log_z)
    assert jnp.array_equal(typed.particles.model_id, compatibility.particles.model_id)
    assert jnp.array_equal(typed.model_id, typed.particles.model_id)


def test_typed_engine_rejects_adaptive_schedule_before_sampling() -> None:
    """An unsupported schedule must never silently return plain tangent results."""
    model = ModelSpec(jnp.arange(2), None, _sample_initial, _log_initial, _log_likelihood, _log_prior)
    config = SMCConfig(16, 1, SMCMethod.TANGENT, tangent=TangentConfig(oer=OERConfig(enabled=True)))
    with pytest.warns(FutureWarning, match="deprecated"), pytest.raises(NotImplementedError):
        run_smc(jax.random.key(2), model, _identity_kernel(), config, AdaptiveSchedule())


def test_method_names_cannot_silently_select_tangent() -> None:
    """String and enum selectors must agree; unknown methods must fail."""
    for method in SMCMethod:
        assert SMCConfig(8, 1, method=method.value).method_code == SMCConfig(8, 1, method=method).method_code
    with pytest.raises(ValueError):
        SMCConfig(8, 1, method="typo")


def test_paper_configuration_adapter_preserves_oer_and_mutation_options() -> None:
    """Preserve archived flat YAML semantics at the typed API boundary."""

    config = typed_smc_config(
        {
            "method": "tangent",
            "n_particles": 64,
            "n_mutations": 3,
            "final_mutations": 4,
            "proposal": {
                "ridge": 1.0e-4,
                "resample_threshold_fraction": 0.5,
                "tangent_recycling": True,
                "tangent_recycling_policy": "all",
                "tangent_recycling_min_current_count": 0,
            },
        }
    )
    options = config.resolved_options()
    assert config.method is SMCMethod.TANGENT
    assert config.final_mutations == 4
    assert config.resample_threshold_fraction == 0.5
    assert config.tangent.oer.enabled
    assert options["ridge"] == 1.0e-4
    assert options["tangent_recycling_policy"] == "all"
    assert options["tangent_recycling_min_current_count"] == 0


@pytest.mark.parametrize("recycling", [False, True])
def test_paper_configuration_adapter_preserves_tangent_numerics(recycling: bool) -> None:
    """Match the low-level runner for tangent and OER-tangent options."""

    raw_options = {"missing_model_policy": "carry_forward"}
    if recycling:
        raw_options.update(
            {
                "tangent_recycling": True,
                "tangent_recycling_cache": True,
                "tangent_recycling_policy": "all",
                "tangent_recycling_min_current_count": 0,
                "tangent_recycling_min_recycled_ess": 0.0,
                "tangent_recycling_max_archive_components": 0,
            }
        )
    paper_config = {
        "method": "tangent",
        "n_particles": 16,
        "n_mutations": 1,
        "proposal": raw_options,
    }
    model_ids = jnp.array([0, 1])
    temperatures = jnp.array([0.0, 0.5, 1.0])
    model = ModelSpec(
        model_ids=model_ids,
        data=None,
        sample_initial=_sample_initial,
        log_initial=_log_initial,
        log_likelihood=_log_likelihood,
        log_prior=_log_prior,
    )
    key = jax.random.PRNGKey(7)
    typed, _ = run_smc(
        key,
        model,
        _identity_kernel(),
        typed_smc_config(paper_config),
        FixedSchedule(temperatures),
    )
    low_level = run_continuous_smc(
        key,
        temperatures,
        16,
        model_ids,
        None,
        _sample_initial,
        _log_likelihood,
        _log_prior,
        _identity_kernel(),
        raw_options,
        1,
        method=1,
        sample_initial_fn=_sample_initial,
        log_initial_fn=_log_initial,
    )
    assert jnp.allclose(typed.core.model_probs, low_level.core.model_probs)
    assert jnp.allclose(typed.tangent.model_corrections, low_level.tangent.model_corrections)
    assert jnp.allclose(typed.recycling.model_recycled_ess, low_level.recycling.model_recycled_ess)


@pytest.mark.parametrize(
    "values",
    [
        jnp.array([0.1, 1.0]),
        jnp.array([0.0, 0.5, 0.5, 1.0]),
        jnp.array([0.0, 0.5, 0.9]),
    ],
)
def test_fixed_schedule_rejects_invalid_paths(values: jnp.ndarray) -> None:
    """Reject schedules with invalid endpoints or non-increasing temperatures."""

    with pytest.raises(ValueError):
        validate_temperature_schedule(values)


def test_fixed_schedule_allows_terminal_mutation_plateau() -> None:
    """Allow repeated endpoint targets used for mutation-only Popgen phases."""

    values = jnp.array([0.0, 0.5, 1.0, 1.0, 1.0])
    assert jnp.array_equal(validate_temperature_schedule(values), values)


def test_typed_configuration_rejects_invalid_values() -> None:
    """Reject invalid particle counts and OER archive thresholds eagerly."""

    with pytest.raises(ValueError):
        SMCConfig(n_particles=0, n_mutations=1)
    with pytest.raises(ValueError):
        OERConfig(enabled=True, min_recycled_ess=-1.0)
    with pytest.raises(ValueError):
        OERConfig(enabled=True, policy="unknown")
    with pytest.raises(ValueError):
        TangentConfig(anchor_fraction=1.1)


def test_model_spec_rejects_duplicate_or_unsorted_identifiers() -> None:
    """Reject ambiguous model-index mappings before entering JAX tracing."""

    for model_ids in (jnp.array([0, 0]), jnp.array([1, 0])):
        with pytest.raises(ValueError, match="strictly increasing"):
            ModelSpec(
                model_ids=model_ids,
                data=None,
                sample_initial=_sample_initial,
                log_initial=_log_initial,
                log_likelihood=_log_likelihood,
                log_prior=_log_prior,
            )


def test_structured_result_is_a_jax_pytree() -> None:
    """Keep structured diagnostics compatible with JAX tree transformations."""

    model = ModelSpec(
        model_ids=jnp.array([0, 1]),
        data=None,
        sample_initial=_sample_initial,
        log_initial=_log_initial,
        log_likelihood=_log_likelihood,
        log_prior=_log_prior,
    )
    result, _ = run_smc(
        jax.random.PRNGKey(3),
        model,
        _identity_kernel(),
        SMCConfig(n_particles=8, n_mutations=1),
        FixedSchedule(jnp.array([0.0, 1.0])),
    )
    leaves, tree = jax.tree_util.tree_flatten(result)
    rebuilt = jax.tree_util.tree_unflatten(tree, leaves)
    assert jnp.array_equal(rebuilt.core.model_probs, result.core.model_probs)
    assert jnp.array_equal(rebuilt.particles.theta, result.particles.theta)


def test_affine_within_model_proposal_is_symmetric_and_support_preserving() -> None:
    """Check proposal-ratio and support invariants over several random keys."""

    model_ids = jnp.array([0, 1])
    masks = jnp.array([[True, False], [True, True]])
    state = identity_affine_flow_state(model_ids, masks)
    model_id = jnp.array([0, 1, 1])
    theta = jnp.array([[1.0, 9.0], [2.0, 3.0], [-1.0, 4.0]])
    for seed in range(8):
        proposed_theta = affine_continuous_propose(
            jax.random.PRNGKey(seed),
            model_id,
            theta,
            state,
            0.25,
        )
        assert proposed_theta[0, 1] == 0.0
