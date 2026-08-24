# benches/

Criterion harness (`opnca-benches` package, `harness = false` bench targets, spec
§12.6). Spec §11.1 names five bench targets; three exist so far (Phase 2-4):

- `auc.rs` — **exists, two groups.** `simple_metrics` (Cmax/Tmax/linear-AUC-last,
  Phase 2's original panel) and `exposure_metrics` (Cmax/Tmax/Cmin/Tmin/Clast/Tlast
  plus linear- and linear-up/log-down AUC/AUMC-last, via Phase 3's richer
  `compute_exposure_metrics`), both `reference:refit` vs `tensor`, at N=8/32/128/512
  profiles. The `exposure_metrics` group closes a gap carried since Phase 3 (noted
  again at Phase 4 close): this target only ever exercised the older, narrower
  `simple_metrics` panel until now.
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

Phase 5 (dose/route/steady-state/urine, spec §6.4-§6.7) deliberately added no new
bench target or group: every Phase 5 metric is an `O(N)` elementwise division or a
single masked reduction over a small side axis (route, urine intervals), with no
naive-vs-reused or quadratic-vs-linear structure to demonstrate the way
`partial_interval.rs` and `terminal.rs` do — benchmarking it would only produce a raw
constant-factor timing number, which spec §18 explicitly warns against treating as
evidence of an algorithmic or tensor-execution advantage. Revisit if a later phase's
metric panel makes a `dose`-focused bench genuinely informative.

## Latest measured results (`--quick`, 2026-08-24)

Single-run `cargo bench --bench <name> -- --quick` numbers on the development
machine — evidence for each phase gate's "measurable," not a formal/reproducibility-
grade report (spec §12.5's fuller methodology, multiple runs, and hardware
provenance are later-phase surface). Update this section whenever a change could
plausibly move these numbers (a kernel rewrite, a new fused-kernel call site, a
backend swap) rather than letting it go stale.

**`auc.rs`**, `simple_metrics` group (Cmax/Tmax/linear-AUC-last, `reference:refit` vs
`tensor`):

| N | reference | tensor |
|---:|---:|---:|
| 8 | 0.569 µs | 1.191 µs |
| 32 | 2.301 µs | 2.906 µs |
| 128 | 9.260 µs | 11.251 µs |
| 512 | 38.73 µs | 43.16 µs |

**`auc.rs`**, `exposure_metrics` group (Cmax/Tmax/Cmin/Tmin/Clast/Tlast plus linear
and linear-up/log-down AUC/AUMC-last, `reference:refit` vs `tensor` — new this
refresh, see the target list above):

| N | reference | tensor |
|---:|---:|---:|
| 8 | 1.736 µs | 4.653 µs |
| 32 | 6.877 µs | 15.22 µs |
| 128 | 27.61 µs | 60.74 µs |
| 512 | 111.3 µs | 235.5 µs |

At both panel sizes, the reference engine's per-profile loop has lower
constant-factor overhead than the tensor engine's several whole-batch primitive
calls; both scale linearly with N in this range, as expected since none of these
metrics has the quadratic-vs-linear structure the terminal-scan comparison below is
designed to expose (spec §18's list of claims to avoid: this is not evidence a
tensor backend guarantees faster execution, and is not offered as such). The richer
`exposure_metrics` panel costs roughly 3-5x `simple_metrics` on both engines — it
computes strictly more outputs (extrema in both directions, last-observed values, and
both AUC/AUMC integration methods at once) — not a regression, just a wider panel.

**`terminal.rs`** (terminal-slope selection, `reference:refit` vs `reference:rolling`
vs `tensor`, N=64):

| T | refit | rolling | tensor |
|---:|---:|---:|---:|
| 12 | 28.56 µs | 27.01 µs | 31.03 µs |
| 24 | 54.14 µs | 47.95 µs | 59.39 µs |
| 48 | 118.9 µs | 85.34 µs | 119.9 µs |
| 96 | 305.9 µs | 162.7 µs | 258.6 µs |

`refit`'s T=12→96 growth (~10.7x over an 8x increase in T) trends toward the
predicted `O(T^2)`; `rolling` and `tensor` both grow closer to linearly (~6.0x and
~8.3x respectively) — the phase gate's "measured scaling distinguishes quadratic
naïve behavior from linear sufficient-statistic behavior" holds. `tensor` has a
higher constant-factor overhead than `rolling` at every T in this range (more
intermediate array allocations for the batch-wide candidate/diagnostic tensors) and
is not shown to be faster than the profile-wise rolling reference at N=64 — reported
as measured, not assumed, per spec §18's ban on claiming a tensor backend
guarantees faster execution.

Refreshed 2026-08-24 after `rolling` and `tensor` switched their terminal-regression
state from raw sufficient-statistic sums to numerically stable centered-moment
pairwise merges (associative-operators companion doc §14; see CLAUDE.md). Numbers are
within normal run-to-run noise of the pre-change table (a few extra flops per
accumulated point for online mean-tracking, not a complexity change) — no
qualitatively different scaling story, as expected for a representation swap rather
than an algorithmic one.

**`partial_interval.rs`** (partial-AUC boundary queries, `reuse` vs `naive`, N=64,
T=24):

| K | reuse | naive | ratio |
|---:|---:|---:|---:|
| 1 | 10.07 µs | 10.17 µs | ~1.0x |
| 4 | 12.44 µs | 41.37 µs | ~3.3x |
| 16 | 21.43 µs | 170.3 µs | ~7.9x |
| 64 | 58.19 µs | 673.6 µs | ~11.6x |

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
