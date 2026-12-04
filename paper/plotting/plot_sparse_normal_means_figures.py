"""Generate the sparse-normal-means exact path figure used in the paper."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from sttmcjax.examples.sparse_normal_means import (
    dense_stabilized_log_model_path,
    ideal_log_model_path,
    make_sparse_normal_means_spec,
    standard_log_model_path,
)
from sttmcjax.plotting.sparse_normal_means import (
    write_sparse_normal_means_pdf,
    write_sparse_normal_means_svg,
)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line entry point and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/generated/figures"),
    )
    args = parser.parse_args(argv)

    temperatures = jnp.concatenate((jnp.asarray([0.0]), jnp.geomspace(1.0e-6, 1.0, 400)))
    spec = make_sparse_normal_means_spec(
        y=jnp.asarray([3.0, 3.0]),
        slab_sd=30.0,
        inclusion_prob=0.5,
    )
    paths = {
        "standard": np.asarray(jnp.exp(standard_log_model_path(temperatures, spec))),
        "ideal": np.asarray(jnp.exp(ideal_log_model_path(temperatures, spec))),
        "dense": np.asarray(jnp.exp(dense_stabilized_log_model_path(temperatures, spec))),
    }
    labels = ["m=(" + ",".join(str(int(bit)) for bit in mask) + ")" for mask in np.asarray(spec.model_mask)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_sparse_normal_means_pdf(
        args.output_dir / "sparse_normal_means_dense.pdf",
        np.asarray(temperatures),
        paths,
        labels,
    )
    write_sparse_normal_means_svg(
        args.output_dir / "sparse_normal_means_dense.svg",
        np.asarray(temperatures),
        paths,
        labels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
