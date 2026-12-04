#!/usr/bin/env python3
"""
Generate a reproducible surrogate for the POPGEN data used in Jasra et al. (2008).

This is NOT the authors' exact data. The paper does not report the random seed,
the exact POPGEN/simMD call, its simulation parameters, or the rule used to
reduce 200 individuals x 100 loci to 50 individuals x 10 loci.

Model:
  * Four primary populations.
  * Biallelic, diploid, independent loci.
  * Ancestral allele frequency p_l ~ Uniform(maf_min, 1-maf_min).
  * Population frequencies follow a Balding-Nichols beta model:
        p_kl ~ Beta(p_l*(1-c)/c, (1-p_l)*(1-c)/c).
  * Each individual has a primary population. A proportion `admixture` of each
    allele copy's ancestry is spread uniformly over all four populations.
  * Conditional on its source population, each allele is Bernoulli(p_kl).
  * Alleles are encoded 1/2, matching the notation y_ilj in the paper.

The generated package contains both the original-size 200 x 100 data and a
recorded, balanced random reduction to 50 x 10.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def validate_args(args: argparse.Namespace) -> None:
    if args.individuals < args.classes:
        raise ValueError("--individuals must be at least --classes")
    if not (1 <= args.subset_individuals <= args.individuals):
        raise ValueError("--subset-individuals must be between 1 and --individuals")
    if not (1 <= args.subset_loci <= args.loci):
        raise ValueError("--subset-loci must be between 1 and --loci")
    if not (0.0 < args.c < 1.0):
        raise ValueError("--c must lie strictly between 0 and 1")
    if not (0.0 <= args.admixture <= 1.0):
        raise ValueError("--admixture must lie between 0 and 1")
    if not (0.0 < args.maf_min < 0.5):
        raise ValueError("--maf-min must lie strictly between 0 and 0.5")


def balanced_labels(n: int, k: int) -> np.ndarray:
    counts = np.full(k, n // k, dtype=int)
    counts[: n % k] += 1
    return np.concatenate([np.full(count, idx + 1, dtype=int)
                           for idx, count in enumerate(counts)])


def balanced_subset(
    rng: np.random.Generator,
    labels: np.ndarray,
    n_subset: int,
    k: int,
) -> np.ndarray:
    desired = np.full(k, n_subset // k, dtype=int)
    desired[: n_subset % k] += 1

    chosen = []
    for cls in range(1, k + 1):
        candidates = np.flatnonzero(labels == cls)
        if desired[cls - 1] > len(candidates):
            raise ValueError("A balanced subset is impossible with these dimensions")
        chosen.extend(rng.choice(candidates, size=desired[cls - 1], replace=False))
    return np.sort(np.asarray(chosen, dtype=int))


def to_wide(
    genotypes: np.ndarray,
    individual_ids: np.ndarray,
    primary_class: np.ndarray,
    locus_ids: np.ndarray,
) -> list[dict[str, int]]:
    rows = []
    columns = ["individual_id", "primary_class"]
    for local_locus, original_locus in enumerate(locus_ids):
        columns.extend([f"L{original_locus + 1:03d}_A1", f"L{original_locus + 1:03d}_A2"])
    for individual_index in range(genotypes.shape[0]):
        row = {
            "individual_id": int(individual_ids[individual_index]),
            "primary_class": int(primary_class[individual_index]),
        }
        for local_locus, original_locus in enumerate(locus_ids):
            row[f"L{original_locus + 1:03d}_A1"] = int(genotypes[individual_index, local_locus, 0])
            row[f"L{original_locus + 1:03d}_A2"] = int(genotypes[individual_index, local_locus, 1])
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, int | float | str]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=2008)
    parser.add_argument("--individuals", type=int, default=200)
    parser.add_argument("--loci", type=int, default=100)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--subset-individuals", type=int, default=50)
    parser.add_argument("--subset-loci", type=int, default=10)
    parser.add_argument(
        "--c",
        type=float,
        default=0.01,
        help="Balding-Nichols divergence parameter; larger means stronger separation",
    )
    parser.add_argument(
        "--admixture",
        type=float,
        default=0.10,
        help="Fraction of ancestry spread uniformly across all populations",
    )
    parser.add_argument("--maf-min", type=float, default=0.10)
    args = parser.parse_args()
    validate_args(args)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    primary = balanced_labels(args.individuals, args.classes)
    rng.shuffle(primary)

    ancestral_p = rng.uniform(args.maf_min, 1.0 - args.maf_min, size=args.loci)
    concentration = (1.0 - args.c) / args.c
    alpha = ancestral_p * concentration
    beta = (1.0 - ancestral_p) * concentration
    pop_p = rng.beta(alpha[None, :], beta[None, :],
                     size=(args.classes, args.loci))

    ancestry = np.full(
        (args.individuals, args.classes),
        args.admixture / args.classes,
        dtype=float,
    )
    ancestry[np.arange(args.individuals), primary - 1] += 1.0 - args.admixture

    source = np.empty((args.individuals, args.loci, 2), dtype=np.int16)
    genotypes = np.empty_like(source)

    for i in range(args.individuals):
        for locus in range(args.loci):
            for copy in range(2):
                z = rng.choice(args.classes, p=ancestry[i])
                source[i, locus, copy] = z + 1
                derived = rng.random() < pop_p[z, locus]
                genotypes[i, locus, copy] = 2 if derived else 1

    individual_ids = np.arange(1, args.individuals + 1)
    all_loci = np.arange(args.loci)
    full_wide = to_wide(genotypes, individual_ids, primary, all_loci)
    write_csv(out / "popgen_surrogate_full_200x100.csv", full_wide)

    subset_i = balanced_subset(
        rng, primary, args.subset_individuals, args.classes
    )
    subset_l = np.sort(
        rng.choice(args.loci, size=args.subset_loci, replace=False)
    )

    reduced_genotypes = genotypes[subset_i][:, subset_l, :]
    reduced_source = source[subset_i][:, subset_l, :]
    reduced_ids = individual_ids[subset_i]
    reduced_primary = primary[subset_i]

    reduced_wide = to_wide(
        reduced_genotypes, reduced_ids, reduced_primary, subset_l
    )
    write_csv(out / "popgen_surrogate_reduced_50x10.csv", reduced_wide)
    np.savez(out / "popgen_surrogate_reduced_50x10.npz", y=reduced_genotypes)

    long_rows = []
    for ii, original_i in enumerate(subset_i):
        for ll, original_l in enumerate(subset_l):
            for copy in range(2):
                long_rows.append(
                    {
                        "individual_id": int(individual_ids[original_i]),
                        "primary_class": int(primary[original_i]),
                        "locus": int(original_l + 1),
                        "copy": int(copy + 1),
                        "allele": int(reduced_genotypes[ii, ll, copy]),
                        "latent_source_population": int(
                            reduced_source[ii, ll, copy]
                        ),
                    }
                )
    write_csv(out / "popgen_surrogate_reduced_50x10_long.csv", long_rows)

    freq_rows = []
    for locus in range(args.loci):
        row = {
            "locus": locus + 1,
            "ancestral_allele2_frequency": ancestral_p[locus],
        }
        for cls in range(args.classes):
            row[f"class_{cls + 1}_allele2_frequency"] = pop_p[cls, locus]
        freq_rows.append(row)
    write_csv(out / "popgen_surrogate_allele_frequencies.csv", freq_rows)

    metadata = {
        "status": "statistically motivated surrogate, not the exact Jasra et al. data",
        "seed": args.seed,
        "full_dimensions": {
            "individuals": args.individuals,
            "loci": args.loci,
            "ploidy": 2,
        },
        "reduced_dimensions": {
            "individuals": args.subset_individuals,
            "loci": args.subset_loci,
            "ploidy": 2,
        },
        "classes": args.classes,
        "balding_nichols_c": args.c,
        "admixture_fraction": args.admixture,
        "ancestral_frequency_range": [
            args.maf_min,
            1.0 - args.maf_min,
        ],
        "allele_encoding": {
            "1": "ancestral/reference allele",
            "2": "derived/alternate allele",
        },
        "selected_individual_ids": reduced_ids.tolist(),
        "selected_loci_1_based": (subset_l + 1).tolist(),
        "notes": [
            "The subset is balanced as closely as possible across the four primary classes.",
            "latent_source_population is supplied only for validation and should be omitted from inference.",
            "Increase c for stronger population separation; increase admixture for more mixed ancestry.",
        ],
    }
    (out / "generation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
