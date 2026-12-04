# Jasra et al. (2008) POPGEN surrogate data

## Status

These files are **not** the exact numerical data used by Jasra et al. The paper
states that Jonathan Marchini generated an original POPGEN data set of 200
individuals at 100 loci with four classes, and that the experiment used a
reduced data set of 50 individuals at 10 loci. It does not give the POPGEN
function call, parameter values, random seed, or subset indices.

This package supplies a transparent, reproducible surrogate with those
dimensions.

## Generator

The script uses a biallelic Balding–Nichols population model:

- ancestral allele frequencies are Uniform(0.1, 0.9);
- four class-specific frequencies are beta distributed around each ancestral
  frequency;
- the divergence parameter is `c = 0.01`;
- individuals have balanced primary classes;
- 10% of allele-copy ancestry is spread uniformly across all four classes;
- genotypes are diploid and alleles are encoded as 1/2;
- a balanced random subset of 50 individuals and 10 loci is recorded.

From the repository root, regenerate the study inputs into separate directories:

```bash
python data/popgen/generate_popgen_surrogate.py --seed 2011 --output-dir regenerated/seed_2011
python data/popgen/generate_popgen_surrogate.py --seed 2012 --output-dir regenerated/seed_2012
```

Each shipped `seed_*` directory contains the `(50,10,2)` genotype array
(`y` in the NPZ), a reduced CSV including the simulated primary class, and
JSON generation metadata. Only genotypes enter the likelihood. The generator
also emits intermediate full-size tables and simulation truth for inspection.
