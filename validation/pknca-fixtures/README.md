# validation/pknca-fixtures/

Versioned PKNCA comparison fixtures (spec §14.5, §14.1 Layer 3) — the external
scientific-correctness comparator, **not** a performance baseline (spec §12.7). Pin the
PKNCA version in fixture metadata. PKNCA is AGPL-3: do not vendor or redistribute its
source here — fixtures are independently generated comparison data plus independently
implemented `opnca` formulas, kept clearly separate from PKNCA's own code.

Scenario matrix from spec §14.5: complete single-dose IV, complete extravascular,
unequal actual times, multiple partial intervals, predose/terminal BLQ, missing internal
samples, multiple-dose steady state, sparse composite design.
