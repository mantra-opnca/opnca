#!/usr/bin/env python3
"""Write the eval input files in evals/mcp/data/ (deterministic; run from the repo root).

Copies the documentation samples and derives four scenario files:

* theoph_units.csv: theoph_sample in minutes, ug/mL and ug (a units task).
* messy.csv: three profiles with planted problems (duplicate time, a dose that changes
  within a profile, a zero without a BLQ flag, and a clock-time string).
* rising.csv: two ordinary profiles and one that is still rising at the last sample.
* be_fail.csv: be_2x2_sample with be-02's test period scaled by 1.8, so ABE fails
  with every subject and passes if be-02 is dropped.
* iv_bolus.csv: three monoexponential IV bolus profiles with no sample at dose time.
"""

import csv
import math
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "evals", "mcp", "data")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in ["cohort_sample.csv", "theoph_sample.csv", "be_2x2_sample.csv"]:
        shutil.copyfile(os.path.join(ROOT, "docs/assets/data", name), os.path.join(OUT, name))
    shutil.copyfile(os.path.join(ROOT, "validation/censoring/terminal_blq.csv"), os.path.join(OUT, "terminal_blq.csv"))

    rows = list(csv.DictReader(open(os.path.join(ROOT, "docs/assets/data/theoph_sample.csv"))))
    with open(os.path.join(OUT, "theoph_units.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["ID", "TIME_MIN", "CONC_UG_ML", "DOSE_UG", "ROUTE"])
        for r in rows:
            w.writerow([r["USUBJID"], round(float(r["ACTUAL_TIME"]) * 60, 6), float(r["CONC"]) / 1000,
                        float(r["DOSE"]) * 1000, r["ROUTE"]])

    # Data rows are numbered from 1 after the header: duplicate time at rows 4-5, dose
    # 200 at row 9, an unflagged zero at row 12 and "08:30" at row 15.
    open(os.path.join(OUT, "messy.csv"), "w").write("""SUBJ,PERIOD,TIME,CONC,DOSE,ROUTE,BLQ
S1,1,0,0,100,oral,1
S1,1,1,12.1,100,oral,0
S1,1,2,9.8,100,oral,0
S1,1,4,6.1,100,oral,0
S1,1,4,6.4,100,oral,0
S1,1,8,2.9,100,oral,0
S2,1,0,0,100,oral,1
S2,1,1,10.4,100,oral,0
S2,1,2,8.9,200,oral,0
S2,1,4,5.6,100,oral,0
S2,1,8,2.4,100,oral,0
S2,1,12,0,100,oral,0
S3,1,0,0,100,oral,1
S3,1,1,11.7,100,oral,0
S3,1,08:30,9.1,100,oral,0
S3,1,4,5.9,100,oral,0
S3,1,8,2.7,100,oral,0
""")

    rising = {
        "R1": [0, 4.1, 6.8, 7.9, 6.2, 3.6, 2.1, 0.45],
        "R2": [0, 3.2, 5.9, 7.4, 6.6, 4.1, 2.5, 0.61],
        "R3": [0, 0.4, 0.9, 1.6, 2.4, 3.1, 3.5, 3.9],
    }
    times = [0, 0.5, 1, 2, 4, 8, 12, 24]
    with open(os.path.join(OUT, "rising.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE"])
        for pid, conc in rising.items():
            for t, c in zip(times, conc):
                w.writerow([pid, t, c, 50, "extravascular"])

    be = list(csv.DictReader(open(os.path.join(ROOT, "docs/assets/data/be_2x2_sample.csv"))))
    factor = {"be-02": 1.8}
    with open(os.path.join(OUT, "be_fail.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=be[0].keys(), lineterminator="\n")
        w.writeheader()
        for r in be:
            if r["TREATMENT"] == "T" and r["USUBJID"] in factor:
                r = dict(r)
                r["CONC"] = f"{float(r['CONC']) * factor[r['USUBJID']]:.3f}"
            w.writerow(r)

    profiles = [("P1", 100, 5.0, 0.25), ("P2", 200, 8.0, 0.15), ("P3", 50, 2.5, 0.35)]
    with open(os.path.join(OUT, "iv_bolus.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE"])
        for pid, dose, c0, lam in profiles:
            for t in [0.25, 0.5, 1, 2, 4, 6, 8, 12, 24]:
                w.writerow([pid, t, f"{c0 * math.exp(-lam * t):.10g}", dose, "iv-bolus"])


if __name__ == "__main__":
    main()
