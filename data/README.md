# Experiment data

**Robust variable selection.** `robust_vs/six_dim_rr.csv` is the simulated
robust-regression dataset from Davies, Salomone, Sutton and Drovandi (2023),
[Transport Reversible Jump Proposals](https://proceedings.mlr.press/v206/davies23a.html)
([replication code](https://github.com/daviesl/trjp)). The CSV has an R row
index, response and six design columns, including the intercept; 80 rows.
Use the supplied realisation, not a new draw from the fitted likelihood.

**Gaussian mixture.** `gmm/gmm_data_6.csv` is simulated data, not observations
from an external study. The 1,000 scalar observations can be reproduced from
the six generating weights, means and standard deviations in the manuscript
appendix (full precision in `sttmcjax.plotting.gmm`):

```python
import numpy as np
from sttmcjax.plotting.gmm import TRUE_WEIGHTS, TRUE_MEANS, TRUE_SDS

rng = np.random.default_rng(8927)
component = rng.choice(6, size=1000, p=TRUE_WEIGHTS)
y = rng.normal(TRUE_MEANS[component], TRUE_SDS[component])
np.testing.assert_array_equal(y, np.loadtxt("data/gmm/gmm_data_6.csv"))
```

**Gaussian factor analysis.** The exchange-rate data originate from West and
Harrison (1997), *Bayesian Forecasting and Dynamic Models*, and were analysed by
[Lopes and West (2004), Section 6.3](https://hedibert.org/wp-content/uploads/2013/12/lopes-west-2004.pdf).
The 143 standardised monthly changes in six currencies against sterling are
available as `ier` in the [bridgesampling R package](https://cran.r-project.org/package=bridgesampling).
The package is GPL-licensed; no independent dataset-specific redistribution
licence has been identified. We do not redistribute the observations or assign
them a software licence. From the repository root, before **running** this
experiment (not needed for plotting the supplied results):

```bash
python -m pip install rdata
python tools/prepare_factor_analysis.py
```

The script reads the authors' public R data file without installing R, checks
the six series against fingerprints of the paper input, and saves the unrounded
matrix in paper column order at `data/factor_analysis/FA_data.npy`. For offline
use, supply `--rda /path/to/ier.rda`. On HPC prepare the file on a login node
or transfer the prepared matrix before submitting the job.

**Population genetics.** The two genotype matrices are simulated surrogates,
not the original observations from Jasra et al. (2008). The generator, seeds,
model settings and recorded subset indices are provided in [popgen](popgen/README.md).

The analytic Gaussian path and sparse-normal-means figures require no external
dataset; their specifications are in their plotting scripts.
