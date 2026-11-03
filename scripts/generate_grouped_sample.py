#!/usr/bin/env python3
"""Generate docs/assets/data/grouped_sample.csv (issue #68).

Twelve extravascular profiles with profile metadata columns COHORT, ARM and DOSE,
for the grouping examples and tests. Concentrations follow a one-compartment oral
model with per-subject rate constants; the data are synthetic and deterministic
(no random numbers), so re-running this script reproduces the file byte for byte.
"""

import math
from pathlib import Path

TIMES = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "data" / "grouped_sample.csv"


def main() -> None:
    rows = ["USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,COHORT,ARM"]
    for i in range(12):
        subject = f"S{i + 1:02d}"
        cohort = "1" if i < 6 else "2"
        arm = "A" if i % 2 == 0 else "B"
        dose = 10 if i < 6 else (20 if i < 9 else 40)
        ka = 1.2 + 0.15 * (i % 4) + (0.3 if arm == "B" else 0.0)
        ke = 0.12 + 0.02 * (i % 3) + (0.03 if cohort == "2" else 0.0)
        volume = 20.0 + 2.0 * (i % 5)
        for t in TIMES:
            conc = dose * 1000.0 * ka / (volume * (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))
            rows.append(f"{subject},{t:.2f},{conc:.3f},{dose},extravascular,{cohort},{arm}")
    OUT.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
