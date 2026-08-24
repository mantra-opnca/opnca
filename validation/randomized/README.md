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

Phase 2 covered Cmax/Tmax/linear-AUC-last (200 random cases per run, batches with
randomized internal missingness) in `tests/tensor_vs_reference.rs`. Phase 3 added
`tests/exposure_vs_reference.rs` (Cmin/Tmin/Clast/Tlast plus both linear and
linear-up/log-down AUC/AUMC, 200 cases; and `partial_auc_reuse`/`partial_auc_naive`
agreeing with each other and with the reference engine's own naive partial-AUC scan,
200 cases), `tests/analytical_exposure.rs` (closed-form constant/linear-ramp/
monoexponential fixtures, spec §14.2), and `tests/exposure_properties.rs` (spec §14.3's
algebraic properties: linear-AUC homogeneity and time-translation invariance, the AUMC
translation identity, direct-vs-cumulative-difference agreement, masked-log safety
under the hybrid branch, and the exact actual-time timing-deviation identity of spec
§5.3).

Phase 4 added `tests/terminal_vs_reference.rs` (200 random cases: agreement on
selected-candidate existence, `lambda_z`, point count, adjusted R², half-life,
terminal span, AUC∞,obs, and percent-AUC-extrapolated whenever both engines select a
candidate — and agreement that *neither* selects one when a batch has no eligible
decaying suffix, which is common under this generator's uniform-random
concentrations) and `tests/analytical_terminal.rs` (a monoexponential-decline
fixture checking `lambda_z`, half-life, and the exact `AUC_last + Clast/lambda_z =
C0/lambda_z` identity on both engines). `opnca-reference-engine`'s own internal
`reference:refit` vs `reference:rolling` agreement test continues to cover the two
reference-engine modes against each other independently of this cross-engine check.
