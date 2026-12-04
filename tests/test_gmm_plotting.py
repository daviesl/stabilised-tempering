from __future__ import annotations

from pathlib import Path

from sttmcjax.plotting.gmm import (
    final_probability_values,
    read_path_runs,
    read_reference_probabilities,
    write_data_histogram_figure,
    write_final_box_figure,
    write_selected_path_figure,
)


def _write_path(path: Path, method: str, seed: int, n_particles: int) -> None:
    models = range(2, 21)
    fields = [
        "temperature_index",
        "temperature",
        "ess",
        *[f"model_prob_{model}" for model in models],
        *[f"model_count_{model}" for model in models],
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(fields) + "\n")
        for idx, temperature in enumerate((0.0, 0.5, 1.0)):
            probs = {model: 0.005 for model in models}
            probs[6] = 0.05 + 0.01 * idx + 0.002 * seed + (0.004 if method == "tangent" else 0.0)
            probs[9] = 0.07 + 0.005 * idx
            probs[20] = 0.015 + 0.002 * idx
            probs[10] = 1.0 - sum(value for model, value in probs.items() if model != 10)
            counts = {model: int(round(probs[model] * n_particles)) for model in models}
            counts[10] += n_particles - sum(counts.values())
            row = {
                "temperature_index": idx,
                "temperature": temperature,
                "ess": n_particles - 1,
                **{f"model_prob_{model}": probs[model] for model in models},
                **{f"model_count_{model}": counts[model] for model in models},
            }
            handle.write(",".join(str(row[field]) for field in fields) + "\n")


def test_gmm_plotting_writes_pdf_and_svg(tmp_path):
    path_dir = tmp_path / "paths"
    ref_dir = tmp_path / "reference"
    out = tmp_path / "figures"
    path_dir.mkdir()
    ref_dir.mkdir()
    for method in ("standard", "tangent"):
        for seed in range(3):
            _write_path(path_dir / f"gmm_{method}_N100_seed{seed}_path.csv", method, seed, 100)
    for seed in range(2):
        _write_path(ref_dir / f"gmm_standard_N50000_seed{seed}_path.csv", "standard", seed, 50000)
    data_path = tmp_path / "gmm.csv"
    data_path.write_text("-1\n0\n1\n2\n", encoding="utf-8")

    reference = read_reference_probabilities(ref_dir)
    runs = read_path_runs(path_dir, 100)
    write_data_histogram_figure(out / "gmm_data_hist_true.svg", out / "gmm_data_hist_true.pdf", data_path)
    write_selected_path_figure(
        out / "gmm_selected_model_paths.svg", out / "gmm_selected_model_paths.pdf", runs, reference
    )
    write_final_box_figure(
        out / "gmm_final_probabilities.svg",
        out / "gmm_final_probabilities.pdf",
        final_probability_values(runs),
        reference,
    )

    assert (out / "gmm_data_hist_true.pdf").exists()
    assert (out / "gmm_data_hist_true.svg").exists()
    assert (out / "gmm_selected_model_paths.pdf").exists()
    assert (out / "gmm_selected_model_paths.svg").exists()
    assert (out / "gmm_final_probabilities.pdf").exists()
    assert (out / "gmm_final_probabilities.svg").exists()
    path_svg = (out / "gmm_selected_model_paths.svg").read_text(encoding="utf-8")
    assert "Standard SMC" in path_svg
    assert "m=6" in path_svg
    assert "m=9" in path_svg
    assert "m=20" in path_svg
    assert "$k=" not in path_svg
    assert "#4b5563" in path_svg
    assert "#0f766e" in path_svg
