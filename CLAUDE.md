# opnca

`opnca` implements pharmacokinetic Noncompartmental Analysis (NCA) as a composition of
whole-batch tensor operators — scans, masked selections, reductions, gathers, small
batched optimizations — over named axes (study, subject, period, analyte, sampling
time, imputation replicate), instead of as an outer loop over individual
concentration-time profiles. Proposed method name: **Tensor-Native Operator
Noncompartmental Analysis (TNO-NCA)**.

## What opnca is (and isn't claiming)

Central thesis (spec §1.1): a broad, practically important class of NCA estimands can be
written as one batch computation `F_θ: (C, A, M, D, Q) → (Y, G)` — concentration tensor,
actual-time tensor, observation-state masks, dose/route/interval metadata, and
quantification-limit metadata in; estimates plus status/quality/provenance out — using a
modest, reusable vocabulary of tensor operators, with no outer scientific loop over
individual profiles.

The strong, defensible claim this project should actually make (spec §18), quoted
because it's easy to overstate if paraphrased loosely:

> A broad class of NCA calculations can be expressed as an explicit tensor-operator
> graph over actual sampling times, concentration values, and observation-state masks.
> For ordinary terminal-phase suffix selection, batch-wide reverse sufficient-statistic
> scans evaluate all eligible regression candidates in linear rather than naïvely
> quadratic work. Performance claims can be separated into mathematical reuse and
> tensor-execution effects by comparison with both naïve and rolling-sufficient-statistic
> profile-wise Rust reference implementations.

Claims to actively avoid (spec §18) — if a PR description, doc, or benchmark writeup
drifts toward any of these, stop and rephrase:

- "All NCA metrics are linear matrix multiplications." (Only linear AUC is; AUMC is
  generally quadratic in time, log-AUC is nonlinear in concentration — see spec §4.1.)
- "A tensor backend guarantees faster execution."
- "Subject-level parallelism is the methodological novelty." (It explicitly isn't —
  spec §Executive summary.)
- "A Rust-versus-R speed comparison proves an algorithmic advantage."
- "Censored all-candidate likelihood optimization has the same linear complexity as
  ordinary least-squares suffix scanning." (It doesn't in general — spec §7.7.)
- "Missing values can be recovered without identifying assumptions."
- "Actual-time handling requires reconstructing concentrations at nominal times." (It
  never does — spec §3.2, §5.3.)
- "Every GPU backend supports scientifically appropriate double precision."

## Source of truth

`docs/opnca_tensor_native_specification.md` (2,325 lines) is authoritative for anything
this file doesn't cover. This file is a map and a set of standing rules, not a
substitute. Section pointers for what comes up most often:

| Need | Spec section |
|---|---|
| Named tensor axes, mask taxonomy, layout choices | §3 |
| Tensor-operator vocabulary, the linear/bilinear/nonlinear operator algebra | §4 |
| Exposure integration (AUC/AUMC, partial intervals, threshold duration) | §5 |
| Metric-to-tensor-expression mapping (Cmax, CL, Vss, steady-state, urine) | §6 |
| Terminal-slope reverse-scan algebra, candidate selection, censored regression | §7 |
| Missingness/BLQ taxonomy, censored likelihood, multiple imputation | §8 |
| Sparse/destructive-sampling composite variance | §9 |
| Tensor-native execution definition, complexity table, where tensor loses | §10 |
| Rust workspace layout, backend/engine trait contracts, numerical policy | §11 |
| Reference-engine fairness invariants, benchmark matrix, PKNCA's role | §12 |
| CLI/config/R interface shapes | §13 |
| Validation layers, fixture design, reproducibility artifacts | §14 |
| Phased development plan and gates | §15 |
| Risk register | §17 |
| Exact claim wording | §18 |

## Non-negotiable constraints

These are load-bearing, not aspirational — pulled directly from the spec because
violating any of them quietly invalidates the project's actual scientific claim, even if
the code still "works":

- **The production tensor engine must never dispatch a per-profile loop as its execution
  unit** (spec §10.1). `for profile in batch.profiles() { calculate_one(profile) }`,
  parallelized or not, is explicitly *not* the tensor-native architecture — it's what
  the separate `reference` engine exists to be.
- **The `reference` engine must be independently implemented**, not sharing algorithm
  code with the tensor engine (shared low-level numerical helpers like a stable log-CDF
  are fine; the actual computations are not), and must support **both**
  `RefitEachSuffix` and `RollingSufficientStatistics` terminal modes (spec §7.5, §11.5,
  §12.3). Losing either mode breaks the three-condition benchmark story
  (`reference:refit` / `reference:rolling` / `tensor`) that separates "mathematical
  reformulation" from "tensor execution benefit" — the whole point of building a sister
  engine at all.
- **Benchmark fairness invariants** (spec §12.2): identical toolchain, release flags,
  hardware, `f64` semantics, policy config, and thread count — primarily **one thread**
  — for both engines in primary comparisons. **PKNCA is a scientific correctness
  comparator, never the speed baseline** (spec §12.7) — a Rust-vs-R timing comparison
  conflates language runtime with algorithmic improvement and must not be reported as
  evidence of the tensor claim.
- **Model-assisted estimates must always be distinguishable from observed-only
  estimates** in output (spec §8.3, §11.11 — `ModelAssistedEstimate` /
  `MultipleImputationEstimate` quality flags). Censored-likelihood or imputed values
  are a *different estimand*; never blend them into a plain result silently.
- **`f64` CPU (`ndarray` backend) is the default and only assumed-correct backend**
  (spec §11.7, §11.9). No claim of universal GPU/accelerator viability or double-precision
  support — any alternative backend must prove masked-scan/gather/reduction correctness
  and a measured (not assumed) advantage including transfer/compile/tensorization cost.
- **PKNCA is AGPL-3.** Don't vendor or redistribute its source in this repo; keep
  independently-generated comparison fixtures and independently-implemented `opnca`
  formulas clearly separated from it (spec §12.7).
- **No GitHub Actions until September 2026.** Don't create `.github/workflows/` files,
  don't check CI/Actions run status, and don't propose "add CI" as a blocker for
  anything in this window. Revisit after 2026-09-01 — this is a temporary account/tooling
  limitation, not a decision about the project.

## Current stage

**Phase 3 closed 2026-08-24 — Phase 4 (tensor terminal scans and extrapolation) is
next** (issue #5, spec §15).

**Phase 0** (issue #1): independent-reviewer sign-off against the existing spec text
(no spec edits needed) confirmed every performance/correctness claim is either a
closed-form proof, an explicit architectural contract, or hedged as requiring
measurement. Carried-forward note: spec §1.2 hypothesis 2 (actual-time irregularity
needs no tensor-native departure) is really an implementation-verification claim,
worth remembering during actual-time-handling code review.

**Phase 1** (issue #2) built the Cargo workspace and its first four crates —
`opnca-types`, `opnca-policy`, `opnca-backend-api`, `opnca-backend-ndarray` — with
`NdarrayBackend` implementing `TensorNcaBackend` (spec §11.3) over dense
`[profile, time]` arrays.

**Phase 2** (issue #3) added `opnca-reference-engine` and `opnca-tensor-engine`
(Cmax/Tmax/linear-AUC-last on both, plus real terminal-slope candidate selection —
spec §7.1-§7.4 — on the reference engine in both `RefitEachSuffix` and
`RollingSufficientStatistics` modes), `opnca-validation` (differential-testing
harness), and the `opnca-benches` Criterion package (`auc.rs`, `terminal.rs`). See
`crates/README.md` for current per-crate status and issues #2/#3's closing comments
for the full write-ups.

**Phase 3** (issue #4) is real: Phase 3's own exposure/moments/extrema/intervals
deliverables landed in the existing crates rather than new ones.

- `opnca-backend-api`/`opnca-backend-ndarray` gained `searchsorted_right_time` (spec
  §5.6) and `FusedNcaKernels::integrate_segments` (spec §11.4) — one fused pass over
  the previous-valid bridging structure producing per-segment linear-or-log exposure
  and first-moment tensors together, plus `opnca-backend-ndarray::numerics`'s stable
  `phi1`/`phi2` log-mean/log-moment helpers (spec §5.4-§5.5, `expm1`-based away from
  `q=0`, the spec's own truncated series near it).
- `opnca-tensor-engine::exposure` and `opnca-reference-engine::exposure` both gained
  Cmin/Tmin/Clast/Tlast, linear and linear-up/log-down AUC-last/AUMC-last, and `L=0`
  partial-interval AUC (`AUC_[0,U]`, i.e. `AUC_tau`-shaped queries) — independently
  written per CLAUDE.md's constraint (the tensor side composes `integrate_segments`
  plus `searchsorted_right_time`/gather; the reference side is a plain per-profile
  loop with direct `ln`/`exp`, not the tensor side's stable `expm1` formulas). The
  tensor engine exposes both `partial_auc_reuse` (one `integrate_segments` call, reused
  across every query column) and `partial_auc_naive` (a fresh `integrate_segments` call
  per query column, spec §5.6's `O(NKT)` baseline) so the reuse benefit is directly
  benchmarkable.
- Gate ("Analytical and reference-engine exposure results agree; partial-interval
  reuse is measurable") is met by: `opnca-validation/tests/analytical_exposure.rs`
  (closed-form constant/linear-ramp/monoexponential fixtures, spec §14.2, both engines
  exact to `1e-9`); `opnca-validation/tests/exposure_vs_reference.rs` (200-case
  proptest, tensor vs reference agreement on every Phase 3 metric, plus
  `partial_auc_reuse`/`partial_auc_naive`/reference-naive three-way agreement);
  `opnca-validation/tests/exposure_properties.rs` (spec §14.3: linear-AUC homogeneity
  and time-translation invariance, the exact AUMC-translates-by-`shift*AUC` identity,
  direct-vs-cumulative-difference agreement, hybrid-branch NaN safety, and the exact
  actual-time timing-deviation identity of spec §5.3); and
  `benches/partial_interval.rs` (`reuse` vs `naive`, K=1/4/16/64 query boundaries,
  N=64 profiles) — a `--quick` run showed reuse and naive roughly tied at K=1 widening
  to reuse ~53µs vs naive ~625µs (~12x) at K=64, growing with K as the analysis
  predicts.
- 44 `cargo test` cases pass across the workspace (several are `proptest` suites at
  200 cases each, so the actual number of checked scenarios is much higher),
  `cargo clippy --workspace --all-targets` is clean, and all three bench targets build
  and run under `cargo bench --bench <name> -- --test`.

Interpretive/scope decisions made during Phase 3, worth knowing before touching this
code:
- Partial-interval support is `L=0` only (`AUC_[0,U]`, not general `AUC_[L,U]`) — the
  common case, and enough to demonstrate measurable reuse; general two-sided intervals
  are deferred, not implemented and silently wrong.
- The boundary fractional-remainder correction (`Γ` in spec §5.6) always uses *linear*
  interpolation between the bracketing samples, even when the segment's full-width
  exposure used the log branch — a documented simplification in both engines, not a
  transcription of a segment-model-matched correction.
- `IntervalPolicy.out_of_support` is not wired up: a partial-AUC boundary past the last
  usable sample silently gets "no additional exposure" rather than either explicit
  rejection or extrapolation.
- `IntegrationMethod::LogDown` (as opposed to `LinearUpLogDown`) isn't separately
  formularized in spec §5.4 — only the linear-up/log-down branch mask is. This
  implementation treats `LogDown` as "log wherever the domain supports it in either
  direction, linear only as a fallback for a degenerate (equal-concentration) segment";
  this is this implementation's own scope decision, documented inline in both engines'
  `integrate_segments`/`segment_exposure_and_moment`, not a spec transcription.
- `benches/auc.rs` was not rewired to the new `compute_exposure_metrics` — it still
  benchmarks Phase 2's original linear-only `compute_simple_metrics`; nothing in the
  Phase 3 gate required changing it, so it was left alone rather than churned.

Known gaps left open on purpose, carried into Phase 4/7:
- The tensor engine does not compute a terminal slope yet — that's the fused
  reverse-sufficient-statistic scan, explicitly Phase 4 (`opnca-tensor-engine`'s
  terminal support and the three-condition `reference:refit`/`reference:rolling`/
  `tensor` benchmark both land there; `benches/terminal.rs` only has the two
  `reference` arms today).
- BLQ handling is still absent from both engines — Phase 7.
- `TerminalSelectionPolicy.min_adjusted_r2`, `.min_half_life_span`, and
  `.max_auc_extrapolated_pct` are defined but not yet applied in
  `opnca-reference-engine`'s selection logic — they need half-life/AUC context this
  crate's simple-metrics scope doesn't have yet; documented inline in `terminal.rs`
  rather than silently ignored.

## Resuming work ("continue work")

Don't guess the next step from memory — re-derive it, since issue state is the source of
truth and this section will lag:

```
gh issue list --repo jprybylski/opnca --state open
gh project item-list <project-number> --owner jprybylski --format json
```

Unlike the sibling `~/postre` workspace (which has three genuinely parallel repos/tracks),
**opnca's phases are sequential**, per spec §15's gates — each phase's gate condition
should hold before the next phase's work starts. So the right next issue is normally just
the lowest-numbered open `Phase N` issue, unless the user names something else
explicitly. If a later phase's work seems to require something an earlier phase's gate
was supposed to guarantee, that's a signal the earlier phase isn't actually done — flag
it rather than working around it.

After finishing work on a phase (or a meaningful slice of one), update the "Current
stage" section above the way `~/postre`'s repos do: what's now real, what interpretive
decisions were made and why, what known gaps were left deliberately open. That narration
is what the next "continue work" session reads first — a stale or missing update here
costs the next session real re-derivation time.

## Repo layout

Single monorepo (spec §11.1's own proposed layout, adopted as-is):

```
opnca/
  CLAUDE.md
  README.md
  docs/opnca_tensor_native_specification.md   # authoritative spec
  crates/            # 4 of 11 planned crates exist (Phase 1); see crates/README.md
  bindings/r/        # not yet created — Phase 6; extendr R package
  benches/           # not yet created — Phase 2+; Criterion harness, 5 targets
  validation/
    analytical/      # Layer 1 — exact closed-form fixtures
    pknca-fixtures/  # Layer 3 — PKNCA comparison fixtures (AGPL-3, not vendored)
    randomized/      # Layer 2 — tensor-vs-reference differential testing
    reports/         # generated output only, nothing hand-written
```

## Setup

Standard Cargo workspace at repo root.

```
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```

`Cargo.lock` is gitignored (pre-existing repo decision, from when this was a
placeholder scaffold) — this is a library workspace with no binary crate yet, so an
uncommitted lockfile isn't a reproducibility problem the way it would be for the future
`opnca-cli` binary. Revisit once `opnca-cli` exists.
