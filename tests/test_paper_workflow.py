from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from paper.experiment_manifest import load_paper_manifest, reference_config, variant_config
from paper.plot_figures import discover_artifacts, resolve_artifact
from paper.reproduce import run_one
from paper.run_all_variants import run_all_variants


def test_completed_run_requires_matching_config(tmp_path):
    """Refuse a smoke/full collision even on dry run, without overwriting provenance."""
    config_file = tmp_path / "requested.yaml"
    small = {"output_dir": str(tmp_path), "n_particles": 32}
    config_file.write_text(yaml.safe_dump(small))
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump(small))
    (tmp_path / "manifest.json").write_text('{"exit_code": 0}')
    (tmp_path / "smc_diagnostics.csv").touch()
    run_one(small, config_file, dry_run=False)
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="differs"):
            run_one({**small, "n_particles": 4000}, config_file, dry_run=dry_run)
    assert yaml.safe_load(config_file.read_text()) == small


def test_artifact_resume_rejects_different_mode(tmp_path):
    """Do not relabel an existing smoke artifact as a paper run."""
    path = tmp_path / "artifact.yaml"
    path.write_text("smoke: true\nstatus: completed\n")
    with pytest.raises(ValueError, match="different run mode"):
        run_all_variants(tmp_path, resume=True)
    assert yaml.safe_load(path.read_text())["status"] == "completed"


def test_artifact_discovery_and_resolution(tmp_path: Path) -> None:
    older = tmp_path / "20261101T010101Z"
    newer = tmp_path / "20261102T010101Z"
    ignored = tmp_path / "not_an_artifact"
    for path in (older, newer, ignored):
        path.mkdir()
    for path in (older, newer):
        (path / "artifact.yaml").write_text("status: completed\n", encoding="utf-8")

    assert discover_artifacts(tmp_path) == [newer, older]
    assert resolve_artifact(older.name, tmp_path) == older
    assert resolve_artifact(str(newer), tmp_path) == newer


def test_manifest_resolves_complete_variant_configurations() -> None:
    """Use the manifest as the sole source for ordinary and interacting runs."""
    manifest = load_paper_manifest()

    robust = variant_config(manifest, "robust_vs", "tangent", 7)
    assert robust["n_particles"] == 4000
    assert robust["temperature_schedule"]["lower_logit"] == -6.9
    assert robust["proposal"]["within_scale"] == 0.4
    assert robust["proposal"]["missing_model_policy"] == "carry_forward"

    recycled = variant_config(manifest, "popgen", "oer_tangent", 3, 2012)
    assert recycled["data_path"].endswith("seed_2012/popgen_surrogate_reduced_50x10.npz")
    assert recycled["proposal"]["tangent_recycling"] is True
    assert recycled["proposal"]["tangent_recycling_ratio_estimator"] == "ratio_of_estimators"

    interacting = variant_config(manifest, "popgen", "interacting", 4, 2011)
    assert "n_particles" not in interacting
    assert interacting["n_particles_per_sampler"] == 1500
    assert interacting["expand_index"] == 1000
    assert interacting["combine_index"] == 1200


def test_manifest_resolves_reference_configurations() -> None:
    """Resolve reference settings and deterministic fixed-model seed mapping."""
    manifest = load_paper_manifest()
    factor = reference_config(manifest, "factor_analysis", 2, model=3)
    assert factor["seed"] == 2 * 1009 + 3
    assert factor["fixed_model"] == 3
    assert factor["n_particles"] == 50000
    assert factor["temperature_schedule"]["linear_refinement"] == 4

    popgen = reference_config(manifest, "popgen", 0, model=7, data_seed=2011)
    assert popgen["seed"] == 7
    assert popgen["temperature_schedule"]["target_index"] == 1100
    assert popgen["proposal"]["resample_threshold_fraction"] == 0.5
