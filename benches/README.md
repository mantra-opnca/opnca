# benches/

Criterion harness (`opnca-benches` package, `harness = false` bench targets, spec
§12.6). Spec §11.1 names five bench targets; three exist so far (Phase 2-4):

- `auc.rs` — **exists.** `reference:refit` vs `tensor` for Cmax/Tmax/linear-AUC-last,
  at N=8/32/128/512 profiles. Still linear-only, from Phase 2's simple metrics; Phase
  3 added a richer linear-vs-hybrid comparison via `compute_exposure_metrics`, but this
  bench target itself wasn't rewired to it (no gate required that).
- `terminal.rs` — **exists (Phase 4), all three conditions.** `reference:refit` vs
  `reference:rolling` vs `tensor` (the fused reverse sufficient-statistic scan, spec
  §11.4) for terminal-slope selection, at T=12/24/48/96 sampling points, N=64
  profiles — the full three-condition comparison spec §12.3 asks for.
- `partial_interval.rs` — **exists (Phase 3).** `partial_auc_reuse` (one whole-batch
  `integrate_segments` call, cumulative exposure reused across every query column) vs
  `partial_auc_naive` (full reintegration per query column, spec §5.6's `O(NKT)`
  baseline), at K=1/4/16/64 query boundaries, N=64 profiles, T=24 points.
- `full_panel.rs` — not yet created — later phase, once more of the metric panel
  exists.
- `missingness.rs` — not yet created — Phase 7 (bridged/non-bridged missing-value and
  BLQ scenarios).

## Latest measured results (`--quick`, 2026-08-24)

Single-run `cargo bench --bench <name> -- --quick` numbers on the development
machine — evidence for each phase gate's "measurable," not a formal/reproducibility-
grade report (spec §12.5's fuller methodology, multiple runs, and hardware
provenance are later-phase surface). Update this section whenever a change could
plausibly move these numbers (a kernel rewrite, a new fused-kernel call site, a
backend swap) rather than letting it go stale.

**`auc.rs`** (Cmax/Tmax/linear-AUC-last, `reference:refit` vs `tensor`):

| N | reference | tensor |
|---:|---:|---:|
| 8 | 0.567 µs | 1.075 µs |
| 32 | 2.222 µs | 2.800 µs |
| 128 | 8.914 µs | 10.914 µs |
| 512 | 37.06 µs | 41.72 µs |

At this metric panel's size, the reference engine's per-profile loop has lower
constant-factor overhead than the tensor engine's several whole-batch primitive
calls; both scale linearly with N in this range, as expected since neither AUC-last
nor Cmax/Tmax has the quadratic-vs-linear structure the terminal-scan comparison
below is designed to expose (spec §18's list of claims to avoid: this is not
evidence a tensor backend guarantees faster execution, and is not offered as such).

**`terminal.rs`** (terminal-slope selection, `reference:refit` vs `reference:rolling`
vs `tensor`, N=64):

| T | refit | rolling | tensor |
|---:|---:|---:|---:|
| 12 | 27.48 µs | 26.41 µs | 29.97 µs |
| 24 | 52.49 µs | 46.99 µs | 56.71 µs |
| 48 | 112.9 µs | 80.72 µs | 114.6 µs |
| 96 | 296.2 µs | 152.4 µs | 241.3 µs |

`refit`'s T=12→96 growth (~10.8x over an 8x increase in T) trends toward the
predicted `O(T^2)`; `rolling` and `tensor` both grow closer to linearly (~5.8x and
~8.0x respectively) — the phase gate's "measured scaling distinguishes quadratic
naïve behavior from linear sufficient-statistic behavior" holds. `tensor` has a
higher constant-factor overhead than `rolling` at every T in this range (more
intermediate array allocations for the batch-wide candidate/diagnostic tensors) and
is not shown to be faster than the profile-wise rolling reference at N=64 — reported
as measured, not assumed, per spec §18's ban on claiming a tensor backend
guarantees faster execution.

**`partial_interval.rs`** (partial-AUC boundary queries, `reuse` vs `naive`, N=64,
T=24):

| K | reuse | naive | ratio |
|---:|---:|---:|---:|
| 1 | 9.52 µs | 9.87 µs | ~1.0x |
| 4 | 11.76 µs | 38.97 µs | ~3.3x |
| 16 | 19.96 µs | 161.8 µs | ~8.1x |
| 64 | 54.92 µs | 650.2 µs | ~11.8x |

Reuse and naive start tied at K=1 (no reuse opportunity yet) and diverge as K grows,
matching the `O(NT)` vs `O(NKT)` analysis (spec §5.6) — the Phase 3 gate's
"partial-interval reuse is measurable" evidence.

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
