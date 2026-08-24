# benches/

Criterion harness (`opnca-benches` package, `harness = false` bench targets, spec
§12.6). Spec §11.1 names five bench targets; three exist so far (Phase 2-3):

- `auc.rs` — **exists.** `reference:refit` vs `tensor` for Cmax/Tmax/linear-AUC-last,
  at N=8/32/128/512 profiles. Still linear-only, from Phase 2's simple metrics; Phase
  3 added a richer linear-vs-hybrid comparison via `compute_exposure_metrics`, but this
  bench target itself wasn't rewired to it (no gate required that).
- `terminal.rs` — **exists, partial.** `reference:refit` vs `reference:rolling` only,
  at T=12/24/48/96 sampling points — the mathematical-reuse half of spec §12.3's
  three-condition comparison. The `tensor` arm (fused reverse sufficient-statistic
  scan, spec §11.4) is Phase 4 scope; adding it there completes the three-condition
  story documented in each bench file's module doc.
- `partial_interval.rs` — **exists (Phase 3).** `partial_auc_reuse` (one whole-batch
  `integrate_segments` call, cumulative exposure reused across every query column) vs
  `partial_auc_naive` (full reintegration per query column, spec §5.6's `O(NKT)`
  baseline), at K=1/4/16/64 query boundaries, N=64 profiles, T=24 points. This is the
  Phase 3 gate's "partial-interval reuse is measurable" evidence — a `--quick` run
  showed reuse and naive roughly tied at K=1 (no reuse opportunity yet) widening to
  reuse ~53µs vs naive ~625µs (~12x) at K=64, growing with K as the O(NT) vs O(NKT)
  analysis predicts.
- `full_panel.rs` — not yet created — later phase, once more of the metric panel
  exists.
- `missingness.rs` — not yet created — Phase 7 (bridged/non-bridged missing-value and
  BLQ scenarios).

`common.rs` (not a bench target itself, included via `#[path = "common.rs"]`) builds a
deterministic synthetic batch shared by all three existing benches, so runs are
reproducible.

Fairness invariants (spec §12.2): all three existing benches run under Criterion's
default single-threaded harness, and neither engine spawns worker threads, so "the same
thread count, primarily one" already holds without extra configuration — revisit this
note if optional parallelism (spec §11.9) is ever added to either engine. Measurement
layer is numerical-kernel-only (spec §12.4 layer 1): the batch is prebuilt before each
benchmark closure runs.

Run with `cargo bench --bench auc` / `cargo bench --bench terminal` /
`cargo bench --bench partial_interval` from the repo root, or
`cargo bench --bench <name> -- --test` for a fast correctness-only smoke run.
