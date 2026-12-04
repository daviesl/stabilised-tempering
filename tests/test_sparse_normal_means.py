from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from sttmcjax.examples.sparse_normal_means import (
    dense_stabilized_log_model_path,
    ideal_log_model_path,
    make_sparse_normal_means_spec,
    standard_log_model_path,
)
from sttmcjax.plotting.sparse_normal_means import write_sparse_normal_means_svg


def test_sparse_normal_means_paths_and_figure(tmp_path: Path) -> None:
    temperatures = jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0])
    spec = make_sparse_normal_means_spec()
    paths = {
        "standard": np.asarray(jnp.exp(standard_log_model_path(temperatures, spec))),
        "ideal": np.asarray(jnp.exp(ideal_log_model_path(temperatures, spec))),
        "dense": np.asarray(jnp.exp(dense_stabilized_log_model_path(temperatures, spec))),
    }
    for values in paths.values():
        assert values.shape == (5, 4)
        assert np.allclose(values.sum(axis=1), 1.0)
    assert np.allclose(paths["standard"][0], 0.25)
    assert np.allclose(paths["ideal"][0], 0.25)
    assert np.allclose(paths["dense"][0], 0.25)
    assert np.allclose(paths["standard"][-1], paths["ideal"][-1])
    assert np.allclose(paths["dense"][-1], paths["ideal"][-1])

    output = tmp_path / "sparse.svg"
    labels = ["m=(" + ",".join(str(int(bit)) for bit in mask) + ")" for mask in np.asarray(spec.model_mask)]
    write_sparse_normal_means_svg(output, np.asarray(temperatures), paths, labels)
    svg = output.read_text(encoding="utf-8")
    assert "Standard joint geometric path" in svg
    assert "Dense-step tangent path" in svg
    assert "m=(1,1)" in svg
