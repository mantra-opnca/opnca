#!/usr/bin/env python3
"""Regenerates the docs/assets/data/ fixtures used by the `cqt`,
`dose-proportionality`, and `metabolite` CLI subcommands' guide examples and
VHS tapes (docs/guide/15_regulatory_research_modules.md,
docs/assets/tapes/{cqt,dose_proportionality,metabolite}.tape).

This is a *documentation* fixture generator, not a scientific validation
fixture -- it is not read by any crate test, `opnca validate`, or
`opnca-validation` differential test. Those use their own independently
written, deterministic (no-RNG) synthetic generators (see
`crates/opnca-ml/examples/generate_{cqt,dose_proportionality,metabolite}_
validation_artifact.rs` and `validation/comparators/`). Its only job is to
produce a plausible, reproducible, non-degenerate example for the guide and
the VHS tapes, following the same fixed-seed precedent as
`generate_be_2x2_sample.py` (issue #28).

Run: python3 scripts/generate_regulatory_research_samples.py
"""

import csv
import math

import numpy as np

SEED = 20260829
OUT_DIR = "docs/assets/data"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def generate_cqt_sample(rng):
    # 8 subjects, 4 nominal timepoints (0, 1, 2, 4h), a Bateman-shaped
    # concentration profile, and a true concentration-QTc slope of 0.08
    # ms/unit plus a small positive population intercept -- comfortably below
    # the ICH E14 10ms threshold at a therapeutic Cmax of 100, the standard
    # "clean" regulatory teaching case. Each subject also gets its own random
    # intercept offset (true between-subject SD ~0.5ms, independent of the
    # ~0.4ms per-point residual noise) -- without this, the true between-
    # subject intercept variance is exactly zero by construction, and the
    # random-intercept model correctly (but confusingly, for a first example)
    # reports a boundary sigma_between = 0.0000 instead of demonstrating what
    # the random-intercept term is actually for.
    times = [0.0, 1.0, 2.0, 4.0]
    ka, ke, cmax_scale = 1.8, 0.35, 130.0
    true_intercept, true_slope = 1.2, 0.08
    true_sigma_between = 0.5
    rows = []
    for s in range(8):
        subj = f"SUBJ-{s + 1:02d}"
        subj_scale = 1.0 + 0.05 * math.sin(s * 1.7 + 1.0)
        subj_intercept = true_intercept + rng.normal(scale=true_sigma_between)
        for t in times:
            conc = cmax_scale * subj_scale * (math.exp(-ke * t) - math.exp(-ka * t))
            conc = max(conc, 0.0)
            dqtc = subj_intercept + true_slope * conc + rng.normal(scale=0.4)
            rows.append((subj, round(conc, 4), round(dqtc, 4), t))
    write_csv(
        f"{OUT_DIR}/cqt_sample.csv",
        ["SUBJECT_ID", "CONCENTRATION", "DELTA_QTC", "TIME"],
        rows,
    )


def generate_dose_proportionality_sample(rng):
    # 5 dose tiers (5-100mg, a 20-fold range) x 5 subjects each, true beta =
    # 0.85 -- genuinely sub-proportional (Hummel's strict dose-ratio-dependent
    # critical lower bound at a 20-fold range is ~0.9255, so this cohort
    # correctly FAILs strict criteria while still passing the liberal
    # 0.5-2.0 exploratory bounds), a realistic and pedagogically useful case
    # rather than a trivially-passing example.
    doses = [5.0, 10.0, 25.0, 50.0, 100.0]
    true_beta = 0.85
    scale = 15.0
    rows = []
    subj = 0
    for dose in doses:
        mean = scale * dose**true_beta
        for i in range(5):
            jitter = 1.0 + 0.05 * math.sin(subj * 2.3 + dose * 0.1)
            value = mean * jitter * math.exp(rng.normal(scale=0.03))
            rows.append((f"SUBJ-{subj + 1:02d}", dose, round(value, 4)))
            subj += 1
    write_csv(
        f"{OUT_DIR}/dose_proportionality_sample.csv",
        ["SUBJECT_ID", "DOSE", "METRIC_VALUE"],
        rows,
    )


def generate_metabolite_ratio_sample(rng):
    # 10 subjects; metabolite fraction of total exposure lands just above
    # the ICH M3(R2)/FDA-MIST 10% threshold (~20%), so the guide's MIST
    # screen example shows a genuine "disproportionate" flag rather than a
    # vacuous pass.
    rows = []
    for s in range(10):
        jitter = 1.0 + 0.06 * math.sin(s * 1.3 + 0.5)
        parent_auc = 168.0 * jitter * math.exp(rng.normal(scale=0.02))
        metabolite_auc = 45.5 * jitter * math.exp(rng.normal(scale=0.02))
        parent_cmax = 22.4 * jitter * math.exp(rng.normal(scale=0.02))
        metabolite_cmax = 6.1 * jitter * math.exp(rng.normal(scale=0.02))
        rows.append(
            (
                f"SUBJ-{s + 1:02d}",
                round(parent_auc, 3),
                round(metabolite_auc, 3),
                round(parent_cmax, 3),
                round(metabolite_cmax, 3),
                300.0,
                316.0,
                500.0,
            )
        )
    write_csv(
        f"{OUT_DIR}/metabolite_pairs_sample.csv",
        [
            "SUBJECT_ID",
            "PARENT_AUC",
            "METABOLITE_AUC",
            "PARENT_CMAX",
            "METABOLITE_CMAX",
            "PARENT_MW",
            "METABOLITE_MW",
            "PARENT_DOSE",
        ],
        rows,
    )


def generate_metabolite_kinetics_sample():
    # Small, hand-picked, deterministic (no RNG needed) illustrative pair:
    # one true-metabolite (elimination-rate-limited) subject and one
    # flip-flop (formation-rate-limited) subject, mirroring
    # crates/opnca-ml/src/metabolite/kinetics.rs's own unit test values.
    rows = [
        ("SUBJ-01", 0.20, 0.05),
        ("SUBJ-02", 0.19, 0.048),
        ("SUBJ-03", 0.21, 0.052),
        ("SUBJ-04", 0.20, 0.195),
        ("SUBJ-05", 0.18, 0.176),
    ]
    write_csv(
        f"{OUT_DIR}/metabolite_kinetics_sample.csv",
        ["SUBJECT_ID", "LAMBDA_Z_PARENT", "LAMBDA_Z_METABOLITE"],
        rows,
    )


def generate_metabolite_unbound_linear_sample():
    rows = [
        ("SUBJ-01", 200.0, 20.0, 0.05, 10.0, 6),
        ("SUBJ-02", 210.0, 21.0, 0.05, 10.0, 6),
        ("SUBJ-03", 195.0, 19.4, 0.05, 12.0, 4),
    ]
    write_csv(
        f"{OUT_DIR}/metabolite_unbound_linear_sample.csv",
        ["SUBJECT_ID", "TOTAL_AUC", "TOTAL_CMAX", "FU", "FU_CV_PERCENT", "FU_N_REPLICATES"],
        rows,
    )


def generate_metabolite_unbound_saturable_sample():
    # A single representative profile reaching a total concentration (80)
    # well above Bmax (50), so the Langmuir saturable-binding bias vs. a
    # constant-fu linear approximation is clearly visible.
    times = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0]
    concs = [0.0, 80.0, 60.0, 30.0, 10.0, 2.0]
    rows = [("SUBJ-01", t, c) for t, c in zip(times, concs)]
    write_csv(
        f"{OUT_DIR}/metabolite_unbound_saturable_sample.csv",
        ["SUBJECT_ID", "TIME", "TOTAL_CONCENTRATION"],
        rows,
    )


def main():
    # Independent per-fixture RNG streams (spawned from the same fixed base
    # seed via SeedSequence.spawn) rather than one shared sequential `rng` --
    # editing one generator's draw count must never silently perturb an
    # unrelated fixture's values.
    seeds = np.random.SeedSequence(SEED).spawn(3)
    generate_cqt_sample(np.random.default_rng(seeds[0]))
    generate_dose_proportionality_sample(np.random.default_rng(seeds[1]))
    generate_metabolite_ratio_sample(np.random.default_rng(seeds[2]))
    generate_metabolite_kinetics_sample()
    generate_metabolite_unbound_linear_sample()
    generate_metabolite_unbound_saturable_sample()


if __name__ == "__main__":
    main()
