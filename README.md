# Stabilised Tempering for Transdimensional Monte Carlo (sttmcjax)

This repository contains the JAX implementation, data, compact
results, and reproduction scripts for the tangent mass-stabilised SMC paper.
It includes the four numerical experiments in the manuscript:

- robust variable selection;
- finite Gaussian mixtures;
- Gaussian factor analysis; and
- population genetics.

## Installation

Python 3.11 is the tested version. For a CPU installation:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

JAX accelerator installation is platform-specific. Install the appropriate
JAX build for the local CUDA environment before installing this package if GPU
execution is required. The full paper runs and reference calculations are
intended for a GPU; validation, plotting and the worked example can use a CPU.

Importing `sttmcjax` does not alter process-wide JAX settings. Applications
requiring 64-bit evidence calculations should configure JAX explicitly before
creating arrays:

```python
from sttmcjax import configure_jax

configure_jax(enable_x64=True)
```

## Fit a new model

Start with the complete [normal-mean example](src/sttmcjax/examples/normal_mean.py):

```bash
python -m sttmcjax.examples.normal_mean
```

It fits two models to one observation: a mean fixed at zero, or an unknown
mean with a standard normal prior. It prints both the estimated posterior
model probabilities and the analytic answer. To adapt it:

1. Define the sorted model IDs and a sampler for the **normalised initial
   joint distribution**. Return an integer array of shape `(N,)` and a padded
   parameter array of shape `(N,D)`. Ignore padding when evaluating densities.
2. Provide three vectorised functions of `(model_id, theta, data)`, each
   returning shape `(N,)`: log initial joint density, log likelihood, and log
   joint prior. Both joint densities include the discrete model mass. Include
   all normalising constants that depend on the model. For likelihood annealing
   the initial density and prior are the same function.
3. Supply a proposal with `MutationKernel.stateless`, or implement the
   [kernel callbacks](src/sttmcjax/algorithms/kernels.py) for a fitted proposal.
   Return proposed IDs, padded parameters and **log reverse minus log forward
   proposal density**, including the log absolute Jacobian for a dimension
   change. Do not include the target ratio: the engine adds it. The example
   uses a joint-prior proposal, for which the reverse and forward densities
   can be evaluated directly.
4. Pass the model, kernel, `SMCConfig` and a `FixedSchedule` from zero to one
   to `run_smc`. Choose `SMCMethod.STANDARD` or `SMCMethod.TANGENT`; for
   recycling use tangent with `TangentConfig(oer=OERConfig(enabled=True,
   policy="all"))`. Keep callbacks compatible with JAX tracing and use the
   supplied PRNG keys.
5. Read `result.core.model_probs[-1]` for the endpoint model-probability
   diagnostic, `result.core.ess` for the ESS path, and `result.particles` for
   the final weighted sample. Compare against an analytic case before using
   a new likelihood or reversible-jump proposal on scientific data.

## Validate The Bundle

The compact result archive contains 740 paper runs and 95,760 retained
probability-path rows. Validate its run inventory, probability normalisation,
ESS conventions, reference files, citation metadata, and packaged paths with:

```bash
python tools/validate_release.py
```

Recompute the manuscript MSE, L1 error, and mean minimum ESS summaries with:

```bash
python paper/summarise_results.py
```

The resulting table is written to `paper/generated/summary_metrics.csv`.
Robust variable selection and Gaussian mixture errors use post-resampling
empirical endpoint probabilities, matching the manuscript. Factor analysis and
population genetics use weighted endpoint probabilities. For interacting
population-genetics SMC, minimum ESS is measured within a restricted sampler
and therefore has denominator 1,500, not the aggregate budget of 10,500.

## Reproduce The Sampler Runs

For a complete run of all experiments and methods, see **Run All Variants**
below. Prepare the external [factor-analysis input](data/README.md) before
running either its variants or its references. Archived plots and summaries
need no external download.

For individual experiments, `paper/manifest.yaml` is the
single source for kernels, proposals, schedules, particle counts, methods, and
default seed ranges. For example:

```bash
python paper/reproduce.py \
  --experiment factor_analysis \
  --methods standard,tangent,oer_tangent \
  --seeds 0:20
```

Each run is launched in a separate Python process to release JAX compilation
and device memory between runs. Outputs and resolved YAML configurations are
written below `runs/paper/`. Completed runs are skipped on restart.

## Reproduce The References

Reference calculations are deliberately separate because they are much more
expensive than the comparison runs.

The default seed ranges and full particle counts reproduce the archived setup:

```bash
python paper/reproduce_references.py --experiment robust_vs
python paper/reproduce_references.py --experiment gmm
python paper/reproduce_references.py --experiment factor_analysis
python paper/reproduce_references.py --experiment popgen
```

The Gaussian-mixture reference consists of ten 50,000-particle full-model
standard-SMC runs. Reference configurations and seed ranges are defined in
`paper/manifest.yaml`.

## Generate Figures

Use the single plotting entry point to choose interactively between the
packaged manuscript results and any timestamped generated artifact:

```bash
python paper/plot_figures.py
```

For non-interactive use, select the source explicitly:

```bash
python paper/plot_figures.py --paper-results
python paper/plot_figures.py --artifact 20261117T120000Z
python paper/plot_figures.py --list-sources
```

The individual figure generators remain available:

```bash
python paper/plotting/plot_robust_vs_figures.py
python paper/plotting/plot_gmm_figures.py
python paper/plotting/plot_factor_analysis_figures.py
python paper/plotting/plot_popgen_figures.py
python paper/plotting/plot_gaussian_two_model_paths.py
python paper/plotting/plot_sparse_normal_means_figures.py
```

PDF and SVG outputs are written to `paper/generated/figures/`.
Figures generated from a timestamped artifact are written to that artifact's
`figures/` directory unless `--output-dir` is supplied.

## Run All Variants

Prepare the exchange-rate observations once, then run all paper-facing
sampler variants sequentially on one GPU:

```bash
python -m pip install rdata
python tools/prepare_factor_analysis.py
python paper/run_all_variants.py
```

Each invocation writes raw diagnostics, compact plotting results, configuration
files, and provenance to `runs/paper_artifacts/<UTC timestamp>/`. Generated
variant artifacts use the packaged `paper/results` reference summaries; this is
recorded as `reference_source` in `artifact.yaml`.

On PBS, submit the bundled job from the repository root:

```bash
qsub -V paper/run_all_variants_hpc.pbs
```

Set `PYTHON_BIN` before submission to use a specific existing Python
environment instead of `poetry run python`. To resume an interrupted artifact,
export its timestamp as `RESUME_ARTIFACT` before resubmission; completed runs
are skipped only when the stored configuration matches.

## Test

Run the CPU tests with:

```bash
python -m pytest -q
```

## Citation And License

The preferred manuscript citation and software authors are recorded in
`CITATION.cff`. The code is distributed under the BSD 3-Clause License; see
`LICENSE`.

## Layout

- `src/sttmcjax/`: reusable SMC algorithms, model kernels, domains, and plotting helpers.
- `paper/reproduce.py`: configurations for all paper-facing sampler variants.
- `paper/reproduce_references.py`: reference calculation driver.
- `paper/results/`: compact archived outputs used by tables and figures.
- `paper/plotting/`: standalone manuscript figure scripts.
- `paper/manifest.yaml`: exact experiment inventory and numerical settings.
- [`data/`](data/README.md): input sources, generators and factor-analysis data preparation.

