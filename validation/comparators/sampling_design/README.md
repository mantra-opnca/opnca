# Sampling-design proposal implementation-equivalence validation

Unlike [`../../ml/sampling_design/`](../../ml/sampling_design/) (a self-simulation
calibration study), this directory is a convergence-quality cross-check: a fixed,
literal, non-random scenario is optimized independently by
`scipy.optimize.minimize` (`generate_sampling_design_comparator.py`) and the result
is compared against `opnca_ml::optimize_sampling_design_gradient`
(`crates/opnca-ml/tests/sampling_design_comparator_equivalence.rs`).

**What this checks, and what it explicitly does not.** No standard optimal-sampling-
design package (PFIM, PopED) is installed or trivial to add in this environment,
unlike, say, R's `nlme`/`lm()`/`numDeriv` used elsewhere in `validation/comparators/`.
So instead of comparing against a named external package, the Python script
independently re-derives — from the pharmacokinetic math itself, not by reading
`crates/opnca-ml/src/optimization/design.rs` — the same explicit closed-form
objective opnca's optimizer minimizes: squared error between trapezoidal AUC at the
candidate sample times and the scenario's true AUC, plus a collision-avoidance
spacing penalty. It then solves that objective with `scipy.optimize.minimize`
(L-BFGS-B), a general-purpose quasi-Newton solver with no relation to opnca's
Adam-based analytical-gradient approach. Agreement between the two therefore checks
"does opnca's optimizer reach a comparably good optimum of the stated objective,"
not "does opnca's objective agree with established optimal-design theory" — see
`docs/guide/17_optimal_sampling_design.md`'s "Comparison to other approaches"
section, and the prior-art audit it draws from
(`publication/opnca_prior_art_audit_2026-08-28.md` §7), for that broader literature
(D'Argenio & Katz 1983; Hughes et al. 2019) and for PFIM/PopED as established,
unreproduced comparators.

**Fixture.** A fixed 1-compartment oral scenario (dose=100, CL=5, V=20, ka=1.5,
true AUC=20 — the same scenario the Rust unit test
`gradient_design_optimizer_reduces_loss_and_matches_fd_direction` uses) with 5
sample points, endpoints pinned at `min_time=0`/`max_time=24` (matching opnca's own
endpoint-pinning behavior — only the 3 interior points are free variables on both
sides). `spacing_penalty_weight=0.01`.

**Result.** scipy's L-BFGS-B (`maxiter=2000`, tight `ftol`/`gtol`) reduced the loss
from an initial `0.7145` to a converged `0.01048`, with optimal times
`[0, 1.009, 6.995, 12.919, 24]`. opnca's `optimize_sampling_design_gradient`, run
with a generous 500-iteration budget (independent of the plain unit test's
deliberately small 40-iteration setting, which only checks that loss decreases, not
full convergence), reaches a final loss within the test's documented `3x` tolerance
of scipy's result. The `3x` bound was chosen a priori, before running either
optimizer, on the reasoning that this is a simple, low-dimensional (3 free
variables), well-conditioned, near-convex-near-optimum problem where two different
optimizers (Adam-with-moment-estimates vs. L-BFGS-B-with-Hessian-approximation)
are expected to land within a small constant factor of the same near-global
optimum, not necessarily an identical value.

**Regenerating.** `python3 generate_sampling_design_comparator.py` (requires numpy
and scipy) rewrites `sampling_design_comparator.json`; the schema includes
`comparator.package`/`version`/`role` provenance fields. The Rust test reads that
JSON directly (`concat!(CARGO_MANIFEST_DIR, "/../../validation/comparators/...")`),
so no manual value-copying is needed after regeneration.
