from __future__ import annotations

from pathlib import Path

import numpy as np

from sttmcjax.plotting.endpoint_probabilities import (
    EndpointPanel,
    merge_endpoint_values,
    read_packed_endpoint_values,
    read_wide_endpoint_values,
    write_grouped_endpoint_figure,
)


def test_endpoint_readers_merge_wide_and_packed_summaries(tmp_path: Path) -> None:
    wide = tmp_path / "wide.csv"
    wide.write_text(
        "method,seed,data_seed,model_prob_1,model_prob_2\n"
        "standard,0,2011,0.25,0.75\n"
        "standard,1,2011,0.50,0.50\n"
        "standard,0,2012,0.10,0.90\n",
        encoding="utf-8",
    )
    packed = tmp_path / "packed.csv"
    packed.write_text(
        "status,experiment,method,seed,final_model_probs\n"
        "completed,toy,tangent,0,0.4;0.6\n"
        "completed,toy,tangent,1,0.3;0.7\n",
        encoding="utf-8",
    )

    wide_values = read_wide_endpoint_values(
        wide,
        model_ids=(1, 2),
        method_aliases={"standard": "standard"},
        probability_prefix="model_prob_",
        seed_column="seed",
        filters={"data_seed": 2011},
    )
    packed_values = read_packed_endpoint_values(
        packed,
        model_ids=(1, 2),
        method_aliases={"tangent": "tangent"},
        filters={"status": "completed", "experiment": "toy"},
    )
    values = merge_endpoint_values(wide_values, packed_values)

    np.testing.assert_allclose(values["standard"][1], [0.25, 0.50])
    np.testing.assert_allclose(values["tangent"][2], [0.6, 0.7])


def test_grouped_endpoint_figure_writes_pdf_and_svg(tmp_path: Path) -> None:
    values = {
        "standard": {1: np.asarray([0.2, 0.3]), 2: np.asarray([0.8, 0.7])},
        "tangent": {1: np.asarray([0.4, 0.5]), 2: np.asarray([0.6, 0.5])},
    }
    svg_path = tmp_path / "endpoint.svg"
    pdf_path = tmp_path / "endpoint.pdf"
    write_grouped_endpoint_figure(
        svg_path,
        pdf_path,
        [EndpointPanel("Toy", values, {1: 0.35, 2: 0.65}, (1, 2))],
        methods=("standard", "tangent"),
    )

    assert svg_path.exists()
    assert pdf_path.exists()
