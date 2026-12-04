# Paper results

These are the compact outputs for the four experiments in the manuscript.
They contain the data required to regenerate the reported summaries and
figures without retaining large particle-level run directories.

For each experiment:

- `runs.csv` contains endpoint probabilities, ESS and acceptance summaries, and
  runtime.
- `paths.csv.gz` contains only temperature, ESS and model-probability paths for the
  three methods plotted in the paper.
- `reference/` contains the evidence estimates and probability summaries needed to
  reconstruct the reported reference probabilities.

Both weighted endpoint probabilities (`final_prob_*`) and post-resampling empirical
count probabilities (`final_count_prob_*`) are retained. Robust variable selection
and Gaussian-mixture summaries use empirical counts, while factor analysis and
population genetics use weighted probabilities. No internal correction diagnostics
are included.

Path row counts:

- `robust_vs`: 9900
- `gmm`: 9900
- `factor_analysis`: 3900
- `popgen`: 72060

The Gaussian-mixture reference consists of ten full-model standard-SMC runs with
50,000 particles.
