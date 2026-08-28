#!/usr/bin/env python3
"""Regenerates docs/assets/data/be_partial_replicate_sample.csv, the doc/tape fixture
for `opnca bioequivalence --design-file`.

Issue #30 asked for bioequivalence support beyond the four hardcoded designs
(2x2, 2x4 replicate, parallel, Williams 4x4), described the way the sibling
`miepower` project describes study designs (treatments/sequences YAML), and
for opnca's own analytical machinery to drive it -- not a separately
maintained formula. This fixture demonstrates a 3-sequence partial-replicate
design (TRR/RTR/RRT -- each subject gets the reference twice and the test
once, in a different period each sequence), which none of the four built-in
`CrossoverDesignType` variants can represent at all.

This is a *documentation* fixture, not a scientific validation fixture (see
scripts/generate_be_2x2_sample.py's own note; the same applies here): it is
not read by any crate test or opnca-validation differential test, which use
their own independently written synthetic generators
(crates/opnca-validation/tests/bioequivalence_custom_differential.rs).

Design:
  - 9 subjects, 3 per sequence (TRR, RTR, RRT).
  - 6 nominal times per period: 0, 0.5, 1, 2, 4, 8, 12 h.
  - Single-dose extravascular, dose = 75.
  - Reference (R) mean curve: one-compartment oral (Bateman) shape. Test (T)
    mean curve = R mean curve * TRUE_GMR.
  - Per-subject random effect (log-scale, shared across all 3 of a subject's
    periods) plus a per-occasion random effect (log-scale, independent per
    subject/period) plus small per-timepoint measurement noise -- same
    structure as scripts/generate_be_2x2_sample.py, generalized to 3 periods.

Run: python3 scripts/generate_be_custom_partial_replicate_sample.py
"""

import numpy as np

SEED = 20260828
SEQUENCES = {
    "TRR": ["T", "R", "R"],
    "RTR": ["R", "T", "R"],
    "RRT": ["R", "R", "T"],
}
N_SUBJECTS_PER_SEQUENCE = 3
TIMES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
DOSE = 75.0
ROUTE = "extravascular"

KA = 1.1  # 1/h
KE = 0.15  # 1/h
TARGET_CMAX_REF = 4.2  # ng/mL, illustrative

TRUE_GMR = 0.94  # comfortably inside 80-125%

SIGMA_SUBJECT = 0.10
SIGMA_OCCASION = 0.11
SIGMA_POINT = 0.03

CSV_OUTPUT_PATH = "docs/assets/data/be_partial_replicate_sample.csv"
DESIGN_OUTPUT_PATH = "docs/assets/data/be_partial_replicate_design.yaml"


def bateman_shape(t: float) -> float:
    if t <= 0.0:
        return 0.0
    return np.exp(-KE * t) - np.exp(-KA * t)


def mean_curve(scale: float) -> dict:
    shape_max = max(bateman_shape(t) for t in TIMES)
    coefficient = scale / shape_max
    return {t: coefficient * bateman_shape(t) for t in TIMES}


def main() -> None:
    rng = np.random.default_rng(SEED)

    ref_curve = mean_curve(TARGET_CMAX_REF)
    test_curve = mean_curve(TARGET_CMAX_REF * TRUE_GMR)

    rows = []
    subject_num = 1
    for seq_name, treatments in SEQUENCES.items():
        for _ in range(N_SUBJECTS_PER_SEQUENCE):
            subject_id = f"prc-{subject_num:02d}"
            subj_effect = rng.normal(0.0, SIGMA_SUBJECT)

            for period, treatment in enumerate(treatments, start=1):
                mean = ref_curve if treatment == "R" else test_curve
                occasion_effect = rng.normal(0.0, SIGMA_OCCASION)

                for t in TIMES:
                    if t == 0.0:
                        conc = 0.0
                    else:
                        point_effect = rng.normal(0.0, SIGMA_POINT)
                        conc = mean[t] * np.exp(subj_effect + occasion_effect + point_effect)
                    rows.append(
                        (subject_id, t, max(conc, 0.0), DOSE, ROUTE, period, treatment)
                    )
            subject_num += 1

    with open(CSV_OUTPUT_PATH, "w") as f:
        f.write("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,PERIOD,TREATMENT\n")
        for subject_id, t, conc, dose, route, period, treatment in rows:
            f.write(
                f"{subject_id},{t:.2f},{conc:.3f},{dose:.1f},{route},{period},{treatment}\n"
            )
    print(f"wrote {len(rows)} rows to {CSV_OUTPUT_PATH}")

    with open(DESIGN_OUTPUT_PATH, "w") as f:
        f.write(
            "schema_version: \"1\"\n"
            "name: partial_replicate_3seq\n"
            "treatments: [R, T]\n"
            "reference_treatment: R\n"
            "sequences:\n"
        )
        for seq_name, treatments in SEQUENCES.items():
            treatments_yaml = ", ".join(treatments)
            f.write(f"  - name: {seq_name}\n")
            f.write(f"    treatments: [{treatments_yaml}]\n")
    print(f"wrote design to {DESIGN_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
