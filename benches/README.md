# benches/

Criterion harness (`opnca-benches` package, `harness = false` bench targets, spec
§12.6). Spec §11.1 names five bench targets; two exist so far (Phase 2):

- `auc.rs` — **exists.** `reference:refit` vs `tensor` for Cmax/Tmax/linear-AUC-last,
  at N=8/32/128/512 profiles. Not yet linear-up-log-down (that integration branch is
  Phase 3 scope) — linear only.
- `terminal.rs` — **exists, partial.** `reference:refit` vs `reference:rolling` only,
  at T=12/24/48/96 sampling points — the mathematical-reuse half of spec §12.3's
  three-condition comparison. The `tensor` arm (fused reverse sufficient-statistic
  scan, spec §11.4) is Phase 4 scope; adding it there completes the three-condition
  story documented in each bench file's module doc.
- `partial_intervals.rs` — not yet created — Phase 3 ($K$-interval reuse of cumulative
  exposure, spec §5.6).
- `full_panel.rs` — not yet created — later phase, once more of the metric panel
  exists.
- `missingness.rs` — not yet created — Phase 7 (bridged/non-bridged missing-value and
  BLQ scenarios).

`common.rs` (not a bench target itself, included via `#[path = "common.rs"]`) builds a
deterministic synthetic batch shared by both existing benches, so runs are reproducible.

Fairness invariants (spec §12.2): both existing benches run under Criterion's default
single-threaded harness, and neither engine spawns worker threads, so "the same thread
count, primarily one" already holds without extra configuration — revisit this note if
optional parallelism (spec §11.9) is ever added to either engine. Measurement layer is
numerical-kernel-only (spec §12.4 layer 1): the batch is prebuilt before each benchmark
closure runs.

Run with `cargo bench --bench auc` / `cargo bench --bench terminal` from the repo root,
or `cargo bench --bench <name> -- --test` for a fast correctness-only smoke run.
