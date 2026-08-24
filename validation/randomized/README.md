# validation/randomized/

Randomized differential testing between the `tensor` engine and the independently
implemented `reference` engine (spec §14.1 Layer 2, §11.5). This is the internal
oracle: same input, same policy, both engines, results must agree within documented
floating-point tolerance regardless of what analytical fixtures happen to cover.

**The actual `proptest` harness lives in `crates/opnca-validation`** (Phase 2), not as
files in this directory — Cargo only discovers and runs tests inside a workspace
member's `tests/` directory, so the property tests (`opnca-validation/tests/
tensor_vs_reference.rs`) and the random-batch generators they use
(`opnca-validation/src/strategies.rs`) had to live there. This directory is reserved
for versioned fixture *artifacts* a future phase might want to freeze and replay (a
saved counterexample, a regression corpus), not for the test code itself — currently
empty because nothing has needed that yet.

Phase 2 currently covers Cmax/Tmax/linear-AUC-last (200 random cases per run, batches
with randomized internal missingness). Terminal-slope cross-engine agreement isn't
tested here yet — the tensor engine doesn't compute a terminal slope until Phase 4;
until then, terminal correctness is validated by `opnca-reference-engine`'s own
`reference:refit` vs `reference:rolling` internal agreement test.
