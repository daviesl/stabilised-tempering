from __future__ import annotations

from pathlib import Path

import numpy as np

from sttmcjax.plotting.robust_vs import (
    final_probability_values,
    ideal_model_path,
    read_gold_probabilities,
    read_path_runs,
    write_final_box_figure,
    write_model_path_figure,
)


def _write_path(path: Path, method: str, seed: int) -> None:
    fields = [
        "temperature_index",
        "temperature",
        "ess",
        *[f"model_prob_{model}" for model in range(8)],
        *[f"model_count_{model}" for model in range(8)],
    ]
    rows = []
    for idx, temperature in enumerate((0.0, 0.5, 1.0)):
        probs = [0.1] * 8
        probs[6] = 0.12 + 0.03 * idx + 0.005 * seed + (0.02 if method == "tangent" else 0.0)
        probs[3] = 1.0 - sum(probs[model] for model in range(8) if model != 3)
        counts = [int(round(prob * 100)) for prob in probs]
        counts[3] += 100 - sum(counts)
        rows.append(
            {
                "temperature_index": idx,
                "temperature": temperature,
                "ess": 99.0,
                **{f"model_prob_{model}": probs[model] for model in range(8)},
                **{f"model_count_{model}": counts[model] for model in range(8)},
            }
        )
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(fields) + "\n")
        for row in rows:
            handle.write(",".join(str(row[field]) for field in fields) + "\n")


def test_robust_vs_plotting_script_writes_pdf_and_svg(tmp_path):
    path_dir = tmp_path / "paths"
    path_dir.mkdir()
    for method in ("standard", "tangent"):
        for seed in range(3):
            _write_path(path_dir / f"robust_vs_{method}_N100_seed{seed}_path.csv", method, seed)
    gold = tmp_path / "gold.csv"
    gold.write_text(
        "seed,n_particles,n_mutations,"
        + ",".join(f"final_prob_{model}" for model in range(8))
        + "\n0,100,1,0.1,0.1,0.1,0.3,0.05,0.05,0.2,0.1\n",
        encoding="utf-8",
    )
    out = tmp_path / "figures"
    gold_values = read_gold_probabilities(gold)
    runs = read_path_runs(path_dir, model=6, n_particles=100)
    write_model_path_figure(
        out / "robust_vs_model6_paths.svg",
        out / "robust_vs_model6_paths.pdf",
        runs,
        model=6,
        gold=gold_values,
    )
    write_final_box_figure(
        out / "robust_vs_final_probabilities.svg",
        out / "robust_vs_final_probabilities.pdf",
        final_probability_values(runs),
        gold_values,
    )
    assert (out / "robust_vs_model6_paths.pdf").exists()
    assert (out / "robust_vs_model6_paths.svg").exists()
    assert (out / "robust_vs_final_probabilities.pdf").exists()
    assert (out / "robust_vs_final_probabilities.svg").exists()
    path_svg = (out / "robust_vs_model6_paths.svg").read_text(encoding="utf-8")
    assert "Model $m=(1,0,1,1)$" in path_svg
    assert "Model k=" not in path_svg
    assert "#4b5563" in path_svg
    assert "#0f766e" in path_svg
    final_svg = (out / "robust_vs_final_probabilities.svg").read_text(encoding="utf-8")
    assert final_svg.count("<!-- $m=(1,") == 8
    assert "$k=(1," not in final_svg
    assert "#4b5563" in final_svg
    assert "#0f766e" in final_svg


def test_ideal_model_path_normalises_over_all_models():
    endpoint = {1: 0.6, 2: 0.3, 3: 0.1}
    temperatures = np.asarray([0.0, 0.5, 1.0])

    actual = ideal_model_path(temperatures, endpoint, model=2)
    midpoint = np.sqrt(np.asarray(list(endpoint.values())))
    midpoint /= midpoint.sum()

    np.testing.assert_allclose(actual, [1.0 / 3.0, midpoint[1], 0.3])
