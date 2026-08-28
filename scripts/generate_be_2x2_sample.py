#!/usr/bin/env python3
"""Regenerates docs/assets/data/be_2x2_sample.csv.

The doc/tape fixture for `opnca bioequivalence` (see
docs/assets/tapes/bioequivalence.tape and
docs/guide/12_bioequivalence_and_statistical_engine.md) needs to look like a
real, noisy crossover study rather than two hand-typed curves duplicated
across subjects with <1% jitter -- see issue #28 (a degenerate ~0-width 90%
CI is not representative of a real analysis).

This is a *documentation* fixture, not a scientific validation fixture: it is
not read by any crate test or opnca-validation differential test (those use
their own independently-written synthetic generators, e.g.
crates/opnca-validation/tests/bioequivalence_differential.rs). Its only job
is to produce a plausible, reproducible, non-degenerate example for the
guide and the VHS tape.

Design (matches the CSV the tape/guide already document):
  - 6 subjects, standard 2x2 crossover (sequences RT/TR alternating).
  - 8 nominal times per period: 0, 0.5, 1, 2, 4, 8, 12, 24 h.
  - Single-dose extravascular, dose = 50.
  - Reference (R) mean curve: one-compartment oral (Bateman) shape, scaled to
    a target Cmax. Test (T) mean curve = R mean curve * TRUE_GMR (a flat
    formulation effect on the whole exposure profile).
  - Per-subject random effect (log-scale): shared by both periods for a given
    subject, so it cancels exactly in the paired within-subject TOST contrast
    (matches the crossover model) -- included only for between-subject
    realism, not because it affects the reported CI width.
  - Per-occasion random effect (log-scale): drawn independently per
    (subject, period). This is what actually drives the reported
    intra-subject variability (s_w) and CI width.
  - Small per-timepoint measurement noise (log-scale) so the curve isn't a
    perfectly smooth rescaled copy.

Run: python3 scripts/generate_be_2x2_sample.py
"""

import numpy as np

SEED = 20260828
N_SUBJECTS = 6
TIMES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
DOSE = 50.0
ROUTE = "extravascular"

# One-compartment oral (Bateman) shape parameters.
KA = 1.0  # 1/h
KE = 0.12  # 1/h
TARGET_CMAX_REF = 3.8  # ng/mL, illustrative

# Formulation effect: test is realistically, but clearly bioequivalent,
# below reference (comfortably inside the 80-125% regulatory window).
TRUE_GMR = 0.92

# Log-scale noise standard deviations.
SIGMA_SUBJECT = 0.10  # between-subject effect (cancels in the TOST contrast)
SIGMA_OCCASION = 0.12  # within-subject, per-period effect (drives s_w / CI width)
SIGMA_POINT = 0.03  # per-timepoint measurement noise

OUTPUT_PATH = "docs/assets/data/be_2x2_sample.csv"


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
    for s in range(1, N_SUBJECTS + 1):
        subject_id = f"be-{s:02d}"
        # Odd subjects: period 1 = R, period 2 = T. Even subjects: reversed.
        sequence = ["R", "T"] if s % 2 == 1 else ["T", "R"]
        subj_effect = rng.normal(0.0, SIGMA_SUBJECT)

        for period, treatment in enumerate(sequence, start=1):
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

    with open(OUTPUT_PATH, "w") as f:
        f.write("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,PERIOD,TREATMENT\n")
        for subject_id, t, conc, dose, route, period, treatment in rows:
            f.write(
                f"{subject_id},{t:.2f},{conc:.3f},{dose:.1f},{route},{period},{treatment}\n"
            )

    print(f"wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
