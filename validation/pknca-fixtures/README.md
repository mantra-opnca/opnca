# validation/pknca-fixtures/

Versioned PKNCA comparison fixtures (spec §14.5, §14.1 Layer 3) — the external
scientific-correctness comparator, **not** a performance baseline (spec §12.7). Pin the
PKNCA version in fixture metadata. PKNCA is AGPL-3: do not vendor or redistribute its
source here — fixtures are independently generated comparison data plus independently
implemented `opnca` formulas, kept clearly separate from PKNCA's own code.

Scenario matrix from spec §14.5: complete single-dose IV, complete extravascular,
unequal actual times, multiple partial intervals, predose/terminal BLQ, missing internal
samples, multiple-dose steady state, sparse composite design.

Implemented comparator fixture:

- `conventional_blq_missing.json`: generated with PKNCA 0.12.1 using predose BLQ
  kept as zero, terminal BLQ dropped, an internal `NA` bridged, and
  linear-up/log-down integration. Regenerate with
  `R_LIBS=/path/to/pknca/library Rscript validation/pknca-fixtures/generate_conventional_blq_missing.R`.
  The JSON records the comparator version and is accepted by `opnca validate
  --fixtures validation/pknca-fixtures`.

The rest of the scenario matrix remains to be added as the corresponding opnca input
and metric surfaces become available; this directory must never be used for timing.
