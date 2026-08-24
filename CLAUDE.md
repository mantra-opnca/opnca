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

**Phase 1 closed 2026-08-24 — Phase 2 (sister reference engine and differential
framework) is next** (issue #3, spec §15).

**Phase 0** (issue #1) closed via an independent-reviewer sign-off pass against the
existing spec text, not a from-scratch write-up: every performance/correctness claim in
the doc is either backed by a closed-form proof (§4.1, §5.3, §5.5), scoped to an
explicit architectural contract (§10.1, §11.5, §12.2), or hedged as requiring
measurement (§10.3, §10.4, §12.3) — no unhedged claim found outside the §18 "claims to
avoid" list, no spec edits needed. Full write-up is issue #1's closing comment. One
non-blocking note carried forward: spec §1.2 hypothesis 2 (actual-time irregularity
needs no tensor-native departure) is really an implementation-verification claim, not a
mathematically uncertain one — worth remembering during actual-time-handling code
review.

**Phase 1** (issue #2) is real: a Cargo workspace exists at repo root with four crates
under `crates/` — `opnca-types`, `opnca-policy`, `opnca-backend-api`, and
`opnca-backend-ndarray` (see `crates/README.md` for what's implemented in each). The
`NdarrayBackend` implements `TensorNcaBackend` (spec §11.3) over dense `[profile, time]`
`f64`/`bool`/`i64` arrays: broadcast, `select`, `diff_time`, `cumsum_time`/
`reverse_cumsum_time`, masked sum/argmax reductions, `gather_time`, and the
`previous_valid_index` bridging scan (spec §5.1's exclusive masked prefix-max). 17
tests pass (`cargo test --workspace`), `cargo clippy --workspace --all-targets` is
clean, and `crates/opnca-backend-ndarray/tests/full_batch.rs` is the Phase 1 gate
test — one synthetic 3-profile batch pushed through the primitive chain in whole-batch
calls, with a deliberately poisoned placeholder value at a masked-out position to prove
masking is actually applied rather than accidentally correct.

Interpretive decisions made along the way, documented inline where they land:
- The spec's backend trait pseudocode (§11.3) keeps every primitive at one
  `Self::FloatTensor` type, including reductions. A concrete Rust backend can't do that
  once rank genuinely differs, so reductions (`masked_sum_time`,
  `masked_argmax_time`) return a `[profile, 1]` "keepdims" tensor instead of dropping
  to `[profile]` — same associated type, same rank, just `time_len == 1`. Documented in
  `opnca-backend-api/src/lib.rs`'s module doc.
- `gather_time` emits `NaN` at a sentinel/out-of-range index; callers must combine with
  a validity mask before using the result in a sum, log, or denominator (spec §3.2)
  rather than being protected against that by the primitive itself.
- `FusedNcaKernels` (spec §11.4: `integrate_segments`, `reverse_terminal_statistics`)
  is deliberately **not** implemented yet — it's Phase 3/4 scope per the phase table,
  and Phase 1's own deliverable list only names the primitive trait.
- `opnca-policy`'s types implement only the option values the spec text actually names
  (the §13.5 TOML example, the §8.2 BLQ list, the §7.4 compatibility-mode note) — not
  speculative extra fields. `ExecutionPlan` is `Serialize`/`Deserialize` (ready for
  config files and output provenance) but not yet `Hash`; NaN-safe hashing for the
  `f64` policy fields is deferred until something actually consumes a plan hash
  (spec §11.6 mentions this but no later phase gate needs it yet).

Known gaps left open on purpose: only the minimal dense `[profile, time]`
representation (spec §3.1) is implemented — the richer `S×N×P×J×T×R` axes are a
later, measurement-driven addition per §3.4's own ordering. There is no engine yet
(`opnca-tensor-engine` doesn't exist) — Phase 1 delivers primitives, not an execution
planner or dispatch layer; nothing here is wired to `BatchInput`/`ExecutionPlan` yet.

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
