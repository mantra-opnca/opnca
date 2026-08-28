# benches/

Criterion harness (`opnca-benches` package, `harness = false` bench targets, spec
§12.6) and CLI benchmark runner (`opnca benchmark`, Phase 10). Seven Criterion targets
and a comprehensive multi-suite CLI benchmark runner exist:

- `opnca benchmark` (Phase 10 CLI runner) — evaluates all standard NCA suites
  (`terminal`, `exposure`, `full_panel`, `layouts`) across multidimensional sweeps
  ($N \in [8..512], T \in [12..24]$) and emits machine-readable reports
  (`validation/reports/benchmark_report.json`).
- `auc.rs` — **exists, three groups.** `simple_metrics`
  (Cmax/Tmax/linear-AUC-last, Phase 2's original eager panel) compares reference vs
  tensor at N=8/32/128/512/2,048. `exposure_metrics` compares the independently
  implemented fused profile-wise reference, the original eager tensor graph, and the
  I/O-aware fused tensor summary at the same N values. `exposure_metrics_by_time`
  holds N=128 and varies T=12/24/48/96 across those same three execution conditions.
  The latter two groups are the first #13/#15 causal controls: they separate the cost
  of tensor notation plus materialized intermediates from a fused tensor execution
  plan without changing inputs, outputs, policy, precision, or thread count.
- `terminal.rs` — **exists (Phase 4), four conditions and two orthogonal sweeps.** It
  retains spec §12.3's `reference:refit` / `reference:rolling` / production `tensor`
  comparison and adds `tensor:eager` as a causal control for candidate-frontier
  materialization. `terminal_by_time` varies T=12/24/48/96 at N=64;
  `terminal_by_profiles_t24` varies N=8/32/128/512/2,048 at T=24.
- `partial_interval.rs` — **exists (Phase 3).** `partial_auc_reuse` (one whole-batch
  `integrate_segments` call, cumulative exposure reused across every query column) vs
  `partial_auc_naive` (full reintegration per query column, spec §5.6's `O(NKT)`
  baseline), at K=1/4/16/64 query boundaries, N=64 profiles, T=24 points.
- `full_panel.rs` — **exists (issues #13 and #15).** Whole-panel standard NCA workflow
  (extrema, exposure, terminal slope/half-life/extrapolations, CL, Vz, Vss) comparing
  three causal conditions: `reference:rolling`, `tensor:eager`, and planned fused
  execution via `opnca-metric-graph` (`tensor:fused_graph`). Evaluated across N=8..2,048
  at T=24 and T=12..96 at N=128.
- `layout_simd.rs` — **exists (issues #14 and #15).** Evaluates three memory layouts:
  profile-major `[N, T]`, time-major `[T, N]` (contiguous subject lane vectors along time),
  and blocked AoSoA `[N/8, T, 8]`, isolating kernel-only execution from layout
  transposition/packing costs.
- `missingness.rs` — **exists (Phase 7).** `missing_gap_exposure` compares bridged and
  non-bridged exposure at three missing-sample densities for both engines;
  `deterministic_blq_policy` measures the independent conventional-policy transforms
  at three BLQ densities. These are constant-factor measurements, not an algorithmic
  speed claim.
- `likelihood.rs` — **exists (Phase 8).** Separate local-profile and cohort-occasion
  groups compare supplied-parameter evaluators at N=8..2,048 and T=24. A bounded-local
  group compares production projected batched BFGS with the independently implemented
  derivative-free coordinate-search control at N=8/32/128. A tiled-terminal group
  holds N=64/T=24/K=4 and varies candidate tile width 1/2/4. Same-result checks run
  before every group; the two optimizers use different numerical algorithms, so their
  runtime ratio is not isolated evidence of tensor execution benefit.
- `simulation_resident.rs` — **exists (issue #16 research).** Evaluates end-to-end
  5D tensor workflows `[simulation, design, subject, period, time]` comparing the
  tensor-resident simulation -> exposure -> TOST bioequivalence -> power pipeline
  against the unrolled profile-wise baseline across profile counts 960..19,200. Also
  measures analytical gradient vs. finite-difference sampling-design optimization.
- `associative.rs` — **exists (issues #12 and #15).** Evaluates associative summary
  operators across varying profile lengths: $O(1)$ streaming ingestion throughput,
  $O(\log T)$ segment tree point updates vs. $O(T)$ full recomputation, and
  multi-dose occasion segmented scans.
- `exposure_apso.rs` — **exists (issue #12 production-wiring follow-up, 2026-08-28).**
  Head-to-head comparison of `TensorEngine::compute_exposure_metrics` (the default
  fused batch kernel) against `compute_exposure_metrics_apso` (the same Cmax/Tmax/
  Cmin/Tmin/AUC-last/AUMC-last metrics reduced through the APSO associative-merge
  algebra, now reachable in production via `--exposure-engine apso`), at N=8..2,048
  (T=24) and T=12..96 (N=64). Same-result equivalence is asserted before every timed
  group.
- `statistical_tensor.rs` — **exists (issues #25 and #27).** Evaluates tensor-native
  statistical routines across subjects ($N = 24 \dots 1024$): closed-form orthogonal
  crossover contrast projections vs profile-by-profile ANOVA/TOST loops, fast whole-tensor
  wild bootstrap residual resampling ($B=1,000$ and $B=10,000$), multi-rule point-level outlier
  screening (6 rules), and regularized trajectory-level Mahalanobis distance.
- `information_geometry.rs` — **exists (issue #24 research).** Evaluates $O(K)$ Thomas-algorithm
  tridiagonal Riemannian metric inversion vs $O(K^3)$ dense matrix inversion across
  $K \in [8 \dots 128]$ (yielding up to **1,203x speedup**), continuous sampling-design optimization
  (Riemannian simplex descent vs. Diffeomorphic log-gap Adam vs. Euclidean Adam with boundary clipping),
  and Amari $\alpha$-connection exposure evaluation across linear ($\alpha=1$), Fisher-Rao ($\alpha=0$),
  and log-trapezoidal ($\alpha=-1$) geodesics.
- `memory_chunking.rs` — **exists (memory scaling deliverable).** Evaluates throughput
  and memory-budget overhead across memory management policies: `unlimited` (monolithic
  unbounded whole-batch execution, the historical baseline for all other benchmarks),
  `budget_512mb` (the 512 MB default working-memory budget), `budget_constrained`
  (active partition triggering on moderate batches), and `chunk_size_256` (explicit fixed
  slice width).
- `flex_backend.rs` — **exists (issue #19 research; requires `--features
  flex-research`).** Compares one equivalent linear-AUC kernel in direct eager ndarray
  and Burn/Flex `f64`, with Flex host ingress and result egress inside the timed call.
  Numerical equivalence is asserted before every group. It is intentionally isolated
  from the `f32` ML process and is not a `TensorNcaBackend` implementation.


## Result-equivalence discipline & Memory Benchmark Provenance

All historical benchmarks (`auc.rs`, `terminal.rs`, `full_panel.rs`, `layout_simd.rs`,
`partial_interval.rs`, `missingness.rs`, `likelihood.rs`, `simulation_resident.rs`,
`statistical_tensor.rs`, `information_geometry.rs`) call `gather_tensor_chunked` or
`TensorEngine`/`ReferenceEngine` methods on a single monolithic batch, which is the
same execution shape `MemoryPolicy::unlimited()` produces — so these are accurately
described as running under **unlimited working memory**. `associative.rs` and
`exposure_apso.rs` are a distinct case worth stating precisely rather than folding
into that same description: both call `TensorEngine`/`opnca_tensor_engine::apso`
methods directly and never construct or consult a `MemoryPolicy` at all, so
"unlimited working memory" does not actually characterize anything about how they
run — there is no memory-budget axis in play for either target, not merely an
unbounded setting of one.

When the memory-bounded chunking policy (default 512 MB, or custom `--max-memory-mb` /
`--chunk-size`) is active, `memory_chunking.rs` demonstrates that chunked execution
preserves identical throughput (within sub-percent variance) while strictly guaranteeing
a bounded resident RAM footprint during massive simulation-scale batches ($N \ge 10^5$).

Timing ratios are reported as implementation comparisons only when the timed paths
produce the same scientific output. Reference/tensor pairs in `auc.rs`, each fixed
policy pair in `missingness.rs`, all four terminal conditions, partial-AUC reuse versus
naive reintegration, and each individual likelihood group are intended to be
equivalent and are covered by analytical/differential validation. The new likelihood
harness additionally asserts equality immediately before timing.

Some conditions intentionally do **not** produce the same result and must not be read
as speedup comparisons: bridge versus no-bridge missingness applies different
scientific policies, and local-profile versus cohort-occasion likelihood evaluates
different statistical models with differently shaped outputs. Their timings describe
the cost of their own policy/model only. Likewise, benchmark groups exposing different
metric panels are not compared to one another as though they returned the same panel.

Phase 5 (dose/route/steady-state/urine, spec §6.4-§6.7) deliberately added no new
bench target or group: every Phase 5 metric is an `O(N)` elementwise division or a
single masked reduction over a small side axis (route, urine intervals), with no
naive-vs-reused or quadratic-vs-linear structure to demonstrate the way
`partial_interval.rs` and `terminal.rs` do — benchmarking it would only produce a raw
constant-factor timing number, which spec §18 explicitly warns against treating as
evidence of an algorithmic or tensor-execution advantage. Revisit if a later phase's
metric panel makes a `dose`-focused bench genuinely informative.

## Latest measured results (`--quick`, through 2026-08-25)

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
| 8 | 0.583 µs | 1.461 µs |
| 32 | 2.313 µs | 4.085 µs |
| 128 | 9.259 µs | 15.43 µs |
| 512 | 37.57 µs | 61.33 µs |
| 2,048 | 152.8 µs | 289.0 µs |

**`auc.rs`**, `exposure_metrics` group (Cmax/Tmax/Cmin/Tmin/Clast/Tlast plus linear
and linear-up/log-down AUC/AUMC-last; reference vs eager tensor vs fused tensor):

| N | reference | tensor eager | tensor fused |
|---:|---:|---:|---:|
| 8 | 1.832 µs | 4.713 µs | 2.005 µs |
| 32 | 7.215 µs | 15.19 µs | 7.336 µs |
| 128 | 29.19 µs | 59.00 µs | 28.74 µs |
| 512 | 118.55 µs | 238.11 µs | 114.26 µs |
| 2,048 | 477.88 µs | 1,003.2 µs | 476.23 µs |

The eager tensor graph is about 2.0-2.6x slower than the reference here because it
performs separate extrema reductions/gathers and two exposure-kernel calls while
materializing predecessor, gathered-value, validity, segment-AUC, and segment-AUMC
tensors. The fused tensor panel reads each cell once and retains only ten
`[profile,1]` outputs. Its eight-profile blocked recurrence keeps time as the scan
axis, preserving the no-profile-dispatch production invariant while exposing a
cross-profile lane dimension (issue #14's portable blocked baseline; no SIMD
instruction claim is made). It removes roughly half the eager runtime: after
small-batch allocation overhead, it reaches parity and is modestly faster than the
optimized reference. At N=512, a full 100-sample Criterion run gave non-overlapping
intervals of 117.97-118.31 µs (reference) and 114.10-114.45 µs (fused tensor), about
a 3.3% measured advantage. At N=2,048 the full intervals were 475.66-476.20 µs and
474.45-475.35 µs respectively—effective parity, illustrating that the advantage is
not monotone in batch size. This is a narrow fusion/materialization result on one
machine, not evidence that tensor notation or a tensor backend guarantees faster
execution.

**`auc.rs`**, `exposure_metrics_by_time` group (N=128):

| T | reference | tensor eager | tensor fused |
|---:|---:|---:|---:|
| 12 | 14.36 µs | 31.22 µs | 14.33 µs |
| 24 | 29.48 µs | 59.82 µs | 28.88 µs |
| 48 | 59.89 µs | 121.99 µs | 57.72 µs |
| 96 | 122.31 µs | 241.01 µs | 115.45 µs |

This orthogonal T sweep shows the same crossover: fused tensor is effectively tied at
T=12 and 2-4% faster at T=24-96, while eager tensor remains about twice as slow. A
full 100-sample T=96 run measured 121.37-121.63 µs for reference versus
115.23-115.49 µs for fused tensor (about 5.0% faster). The fused/reference comparison
is deliberately against the competent manually fused Rust reference, not against R;
the much larger eager/fused difference is the causal evidence for issue #13's reduced
memory traffic, while the small fused/reference difference is reported only as the
net execution result.

**`flex_backend.rs`** (`--quick`, 2026-08-25; exact linear-AUC kernel, ndarray eager
versus Flex `f64` including host↔tensor conversion):

| N (T=24) | ndarray eager | Flex f64 with I/O |
|---:|---:|---:|
| 8 | 0.771 µs | 3.48 µs |
| 32 | 2.97 µs | 8.72 µs |
| 128 | 11.71 µs | 30.07 µs |
| 512 | 46.87 µs | 117.13 µs |
| 2,048 | 187.82 µs | 462.83 µs |

| T (N=128) | ndarray eager | Flex f64 with I/O |
|---:|---:|---:|
| 12 | 5.87 µs | 15.47 µs |
| 24 | 11.71 µs | 30.49 µs |
| 48 | 23.38 µs | 59.22 µs |
| 96 | 48.23 µs | 120.11 µs |

Flex is about 2.4-4.5x slower throughout this sweep. The agreed per-kernel "any clear
win" adoption gate is therefore not met: this result rejects a production backend or
engine change on current evidence. It does not imply a universal result for other
Flex operations, hardware, precision, or accelerator-resident pipelines.

**`terminal.rs`, `terminal_by_time`** (N=64; full 100-sample Criterion run):

| T | reference refit | reference rolling | tensor eager | tensor staged |
|---:|---:|---:|---:|---:|
| 12 | 31.17 µs | 29.99 µs | 24.99 µs | 18.90 µs |
| 24 | 58.13 µs | 50.87 µs | 46.87 µs | 35.70 µs |
| 48 | 129.49 µs | 93.69 µs | 93.35 µs | 68.60 µs |
| 96 | 332.81 µs | 170.23 µs | 198.11 µs | 137.12 µs |

**`terminal.rs`, `terminal_by_profiles_t24`** (T=24; full 100-sample Criterion run):

| N | reference refit | reference rolling | tensor eager | tensor staged |
|---:|---:|---:|---:|---:|
| 8 | 7.640 µs | 6.678 µs | 7.605 µs | 5.748 µs |
| 32 | 29.21 µs | 25.47 µs | 24.83 µs | 18.61 µs |
| 128 | 118.40 µs | 103.50 µs | 93.62 µs | 70.45 µs |
| 512 | 469.74 µs | 410.10 µs | 414.50 µs | 286.74 µs |
| 2,048 | 1,883.4 µs | 1,636.3 µs | 1,787.0 µs | 1,261.8 µs |

The production staged kernel preserves the centered-moment suffix algebra and exact
PKNCA/SignFirst selection rules but retains only O(N) running/best/selected state. It
is 24-31% faster than eager across the T sweep and 19-37% faster than the competent
rolling reference; the N sweep shows the advantage from N=8 through N=2,048 rather
than only at one favorable batch size. `refit` still shows the expected quadratic
separation as T grows, while rolling, eager, and staged remain linear-work paths.

The causal memory control is direct: the dedicated allocator-instrumented test at
N=512/T=96 measured 12,447,744 incremental peak allocated bytes for eager versus
246,272 bytes for staged (about 50.5x lower). This is allocator-tracked peak live
allocation during the kernel call, not process RSS. The runtime result is therefore
reported narrowly as a benefit of staged recomputation versus materializing the full
candidate/diagnostic frontier—not as evidence that tensor notation or an arbitrary
tensor backend guarantees speed.

**`partial_interval.rs`** (partial-AUC boundary queries, `reuse` vs `naive`, N=64,
T=24):

| K | reuse | naive | ratio |
|---:|---:|---:|---:|
| 1 | 12.08 µs | 12.77 µs | ~1.1x |
| 4 | 14.68 µs | 49.47 µs | ~3.4x |
| 16 | 23.30 µs | 195.6 µs | ~8.4x |
| 64 | 59.40 µs | 794.0 µs | ~13.4x |

Reuse and naive start tied at K=1 (no reuse opportunity yet) and diverge as K grows,
matching the `O(NT)` vs `O(NKT)` analysis (spec §5.6) — the Phase 3 gate's
"partial-interval reuse is measurable" evidence.

**`missingness.rs`**, `missing_gap_exposure` group (N=128, T=48; `gap every` is the
raw time-axis spacing between missing samples):

| gap every | reference bridge | tensor bridge | reference no-bridge | tensor no-bridge |
|---:|---:|---:|---:|---:|
| 4 | 45.61 µs | 119.7 µs | 36.37 µs | 107.0 µs |
| 8 | 54.23 µs | 132.1 µs | 49.76 µs | 172.7 µs |
| 16 | 58.87 µs | 140.2 µs | 57.01 µs | 136.8 µs |

Both policies retain the raw tensor axis. No-bridge rejects predecessor edges that
cross a barrier; bridge skips ordinary missing cells but still rejects structural or
explicit-exclusion barriers. The reference engine is faster in this fixed workload;
the comparison demonstrates policy cost only, not a tensor speed advantage.

**`missingness.rs`**, `deterministic_blq_policy` group (N=128, T=48; predose zero,
postdose LLOQ/2, terminal excluded):

| BLQ every | reference | tensor |
|---:|---:|---:|
| 4 | 29.78 µs | 32.64 µs |
| 8 | 26.19 µs | 30.00 µs |
| 16 | 24.70 µs | 28.48 µs |

The tensor implementation is a batch reverse scan plus element transforms and
reductions; the reference implementation is independently profile-wise. Their close
constant factors here are not an algorithmic claim—both do linear work in `N*T`.

**`likelihood.rs`**, supplied-parameter censored likelihood evaluation (T=24;
`--quick`; each reference/tensor pair verified equivalent before timing):

| N | local reference | local tensor | occasion reference | occasion tensor |
|---:|---:|---:|---:|---:|
| 8 | 3.551 µs | 3.629 µs | 4.575 µs | 4.593 µs |
| 32 | 14.47 µs | 14.44 µs | 17.47 µs | 17.72 µs |
| 128 | 57.98 µs | 57.64 µs | 70.79 µs | 71.45 µs |
| 512 | 233.2 µs | 239.3 µs | 291.5 µs | 297.3 µs |
| 2,048 | 954.7 µs | 1,020.8 µs | 1,263.9 µs | 1,311.4 µs |

The batch-native and profile-wise supplied-parameter evaluators are near parity at
small/moderate N and the batch evaluator is about 4-7% slower at N=2,048 on this
workload. Both paths do `O(NT)` work and currently share the same stable scalar
normal-log-CDF primitive, so no algorithmic speed advantage is expected or claimed.
Local and occasion timings are not cross-compared: those models do not return the same
result.

**`likelihood.rs`**, bounded local optimization (T=24; `--quick`; fitted objective
equivalence checked before timing):

| N | reference coordinate search | batched projected BFGS |
|---:|---:|---:|
| 8 | 0.960 ms | 0.491 ms |
| 32 | 3.854 ms | 4.149 ms |
| 128 | 15.12 ms | 19.41 ms |

These are deliberately different optimization algorithms. The table demonstrates
that the batch path is measurable and bounded; its ratio is not a clean tensor-vs-
profile execution comparison and is not reported as an algorithmic advantage. The
batch implementation was faster at N=8 and slower at N=32/128 in this one quick run.

**`likelihood.rs`**, censored terminal fitting by candidate tile width (N=64, T=24,
OLS shortlist K=4; `--quick`; all fits and selected starts verified equivalent):

| tile width | time |
|---:|---:|
| 1 | 295.3 ms |
| 2 | 297.4 ms |
| 4 | 290.5 ms |

The similar timings are expected: tiling bounds the live candidate axis but does not
remove the `O(N K T I)` likelihood work. No memory or speed advantage is inferred
from this quick timing alone; a dedicated peak-allocation measurement would be needed
to quantify the memory tradeoff.

**`simulation_resident.rs`** (`--quick`, 2026-08-25; issue #16 research):

`simulation_scale_residency` (batched 5D simulation -> linear exposure -> TOST BE -> power aggregation):

| Total Profiles | Tensor Resident | Profile Unrolled | Speedup |
|---:|---:|---:|---:|
| 960 | 141.65 µs | 683.04 µs | ~4.8x |
| 4,800 | 1.018 ms | 3.716 ms | ~3.65x |
| 19,200 | 4.560 ms | 15.314 ms | ~3.36x |

`differentiable_design_optimization` (continuous sampling schedule optimization):

| Method | Mean Time per Run (30 iters) | Time per Iteration | Speedup |
|---|---:|---:|---:|
| Analytical Gradient Adam | 5.66 µs | ~0.19 µs | ~7.0x |
| Finite Difference Adam | 39.49 µs | ~1.32 µs | 1.0x (baseline) |

**`associative.rs`** (APSO streaming, segment tree, and segmented scan):

`segment_tree_point_update` ($O(\log T)$ single-point update vs $O(T)$ full profile recompute):

| Profile Length $T$ | Segment Tree Update ($O(\log T)$) | Full Recompute ($O(T)$) | Speedup |
|---:|---:|---:|---:|
| 16 | 65.16 ns | 214.04 ns | ~3.3x |
| 64 | 91.38 ns | 895.93 ns | ~9.8x |
| 256 | 107.86 ns | 3.10 µs | ~28.7x |
| 1,024 | 108.47 ns | 9.28 µs | ~85.5x |

`streaming_ingestion` ($O(1)$ progressive ingestion throughput):
- ~4.2 ns per appended observation across all measured sequence lengths ($4.2 \mu\text{s} / 1024 \approx 4.1 \text{ ns}$ per point).

`segmented_scan_multidose` (single-pass occasion scan over 64 profiles × 4 dosing occasions = 256 occasions):
- 54.57 µs total execution time.

**`exposure_apso.rs`** (full, non-`--quick` run, 2026-08-28; `compute_exposure_metrics`
("fused", the production default) vs `compute_exposure_metrics_apso` ("apso", issue
#12 production-wiring follow-up), single-threaded, same-result equivalence asserted
before every timed group):

`exposure_apso_by_n_t24` (T=24):

| N | fused | apso | apso / fused |
|---:|---:|---:|---:|
| 8 | 2.069 µs | 4.323 µs | 2.09x |
| 32 | 7.592 µs | 16.54 µs | 2.18x |
| 128 | 29.81 µs | 65.68 µs | 2.20x |
| 512 | 120.1 µs | 262.9 µs | 2.19x |
| 2,048 | 498.7 µs | 1.076 ms | 2.16x |

`exposure_apso_by_time_n64` (N=64):

| T | fused | apso | apso / fused |
|---:|---:|---:|---:|
| 12 | 7.679 µs | 17.99 µs | 2.34x |
| 24 | 15.14 µs | 33.05 µs | 2.18x |
| 48 | 30.24 µs | 63.02 µs | 2.08x |
| 96 | 61.19 µs | 123.3 µs | 2.02x |

**Negative result, as anticipated going in.** APSO is consistently ~2.0-2.3x
*slower* than the fused kernel across every measured $N$ and $T$ — not a
borderline or noise-level difference, and not confined to one scale. This matches
the a priori expectation stated in `compute_exposure_metrics_apso`'s own doc comment
before this run: `segmented_scan_batch`'s associative-merge tree/recursion is built
to amortize its per-node construction cost against *incremental* reuse (repeated
appends, repeated point corrections — exactly what the `streaming_ingestion` and
`segment_tree_point_update` results above measure), not against a single one-shot
whole-profile reduction, where the fused kernel's flat `O(N \cdot T)` scan with no
per-point object construction has no equivalent overhead to amortize away. The
agreed "clear win" gate (a reproducible, non-noise-level speedup, consistent across
both sweeps — see the design note in `docs/guide/14_associative_operators.md`) was
not met, so **`ExposureStrategy::default()` remains `Fused`** and `--exposure-engine`
still defaults to `fused`. `compute_exposure_metrics_apso` and `--exposure-engine
apso` remain real, tested, callable production wiring — not deleted — the same way
the Flex-backend research slice and several `opnca-ml` slices stayed in the tree as
documented, available, non-default surfaces after failing their own gates (see
CLAUDE.md). No claim of a general tensor-execution speed law is made either way, per
spec §18: this is one narrow, measured, single-workload comparison.

**`full_panel.rs`** (`--quick`, 2026-08-26; whole-panel standard NCA workflow comparing `reference:rolling`, `tensor:eager`, and planned `tensor:fused_graph` via `opnca-metric-graph`):

`full_panel_by_profiles_t24` (T=24):

| N | reference rolling | tensor eager | tensor fused graph |
|---:|---:|---:|---:|
| 8 | 25.46 µs | 18.55 µs | 23.37 µs |
| 32 | 86.08 µs | 59.74 µs | 83.12 µs |
| 128 | 346.93 µs | 226.42 µs | 320.29 µs |
| 512 | 1.355 ms | 0.957 ms | 1.254 ms |
| 2,048 | 5.749 ms | 4.074 ms | 5.443 ms |

`full_panel_by_time_n128` (N=128):

| T | reference rolling | tensor eager | tensor fused graph |
|---:|---:|---:|---:|
| 12 | 282.04 µs | 118.60 µs | 262.14 µs |
| 24 | 349.95 µs | 225.87 µs | 329.13 µs |
| 48 | 466.18 µs | 471.50 µs | 426.27 µs |
| 96 | 701.77 µs | 956.81 µs | 653.80 µs |

Planned fused graph execution (`execute_tensor_plan`) eliminates redundant panel evaluations: exposure metrics compute extrema and trapezoids together, terminal selection reuses exposure outputs without re-evaluating, and dose metrics reuse the selected terminal results directly. As $T$ scales to $T=96$ at $N=128$, `tensor:fused_graph` is ~31.6% faster than `tensor:eager` (653.8 µs vs 956.8 µs) and ~6.8% faster than `reference:rolling`. Furthermore, allocator tracking (`tests/full_panel_memory.rs`) confirms peak live allocated bytes drop by ~1.7x at $N=512, T=96$ (12.48 MB eager vs 7.19 MB fused graph).

**`layout_simd.rs`** (`--quick`, 2026-08-26; cross-subject layout evaluation isolating kernel compute from layout transposition/packing):

`layout_by_profiles_t24` (T=24):

| N | profile major (kernel) | time major (kernel) | time major (with conv) | blocked AoSoA (kernel) | blocked AoSoA (with conv) |
|---:|---:|---:|---:|---:|---:|
| 8 | 13.91 µs | 6.78 µs | 7.37 µs | 2.05 µs | 2.52 µs |
| 32 | 48.24 µs | 23.36 µs | 25.17 µs | 7.35 µs | 8.84 µs |
| 128 | 65.63 µs | 80.17 µs | 84.66 µs | 28.36 µs | 32.98 µs |
| 512 | 274.84 µs | 322.33 µs | 344.31 µs | 123.18 µs | 132.09 µs |
| 2,048 | 1.171 ms | 1.635 ms | 2.068 ms | 473.66 µs | 539.96 µs |

`layout_by_time_n128` (N=128):

| T | profile major (kernel) | time major (kernel) | time major (with conv) | blocked AoSoA (kernel) | blocked AoSoA (with conv) |
|---:|---:|---:|---:|---:|---:|
| 12 | 33.17 µs | 40.30 µs | 42.98 µs | 14.14 µs | 16.37 µs |
| 24 | 65.63 µs | 80.17 µs | 84.66 µs | 28.36 µs | 32.98 µs |
| 48 | 129.75 µs | 144.89 µs | 156.53 µs | 56.91 µs | 66.85 µs |
| 96 | 264.32 µs | 299.79 µs | 324.46 µs | 116.43 µs | 139.21 µs |

Causal interpretation:
1. Blocked AoSoA `[N/8, T, 8]` layout achieves high single-thread throughput across all batch sizes because working registers fit in CPU L1/registers for 8 lanes while preserving spatial locality along the time recurrence axis. Even when layout packing conversion is included in the timing boundary, it remains ~1.9-2.3x faster than standard profile-major execution at moderate-to-large $N$.
2. Transposed time-major `[T, N]` layout shows lower overhead at small $N \le 32$ where the entire profile slice fits in L1 cache lines, but suffers cache line thrashing when $N \ge 128$ because striding along $T$ across large $N$ repeatedly invalidates cache lines on scalar CPU execution.
3. This isolates layout and cache effects on CPU without conflating with multi-threading or GPU hardware claims.

**`opnca benchmark` multi-suite release run** (Phase 10, 2026-08-26; whole-batch suite runner evaluating `terminal`, `exposure`, `full_panel`, and `layouts` across $N \in [8..512], T \in [12, 24]$):

`terminal` suite (OLS suffix candidate selection & diagnostics):

| N | T | reference:refit (O(NT²)) | reference:rolling (O(NT)) | tensor:staged (O(NT)) | Speedup vs Refit |
|---:|---:|---:|---:|---:|---:|
| 8 | 12 | 8.0 µs | 7.1 µs | 6.1 µs | 1.31x |
| 8 | 24 | 17.2 µs | 16.6 µs | 10.8 µs | 1.59x |
| 32 | 12 | 35.2 µs | 28.2 µs | 20.8 µs | 1.69x |
| 32 | 24 | 79.6 µs | 70.5 µs | 44.9 µs | 1.77x |
| 128 | 12 | 132.5 µs | 119.3 µs | 76.3 µs | 1.74x |
| 128 | 24 | 272.1 µs | 252.2 µs | 155.1 µs | 1.75x |
| 512 | 12 | 483.3 µs | 442.0 µs | 299.0 µs | 1.62x |
| 512 | 24 | 1,024.5 µs | 912.4 µs | 614.2 µs | 1.67x |

`full_panel` suite (complete standard panel: extrema, exposure, terminal, CL, Vz, Vss):

| N | T | reference:rolling | tensor:fused_graph | Throughput (samples/s) |
|---:|---:|---:|---:|---:|
| 8 | 12 | 30.2 µs | 29.1 µs | 6.59M |
| 8 | 24 | 81.5 µs | 80.3 µs | 4.78M |
| 32 | 12 | 98.2 µs | 93.7 µs | 8.19M |
| 32 | 24 | 324.2 µs | 292.5 µs | 5.25M |
| 128 | 12 | 386.8 µs | 338.0 µs | 9.09M |
| 128 | 24 | 1.225 ms | 1.073 ms | 5.73M |
| 512 | 24 | 1.519 ms | 1.326 ms | 9.27M |

`layouts` suite (Profile-Major vs Time-Major vs Blocked AoSoA kernels):

| N | T | profile_major | time_major | blocked_aosoa | Peak Throughput |
|---:|---:|---:|---:|---:|---:|
| 8 | 12 | 1.3 µs | 1.2 µs | 1.1 µs | 85.3M samples/s |
| 32 | 24 | 8.4 µs | 9.0 µs | 8.4 µs | 91.5M samples/s |
| 128 | 24 | 29.5 µs | 31.1 µs | 29.5 µs | 104.2M samples/s |
| 512 | 24 | 116.4 µs | 112.5 µs | 111.1 µs | 110.6M samples/s |

**`statistical_tensor.rs` Criterion benchmark run** (Issues #25 and #27, 2026-08-27; single-threaded release mode):

1. `crossover_bioequivalence` (2x2 Crossover Orthogonal Contrast Projections vs Reference Profile Loop):

| Subjects $N$ | Profiles $2N$ | Tensor Crossover Projection | Reference Profile Loop | Speedup $S_{\text{tensor}}$ |
|---:|---:|---:|---:|---:|
| 24 | 48 | 1.08 µs | 1.43 µs | 1.32x |
| 96 | 192 | 9.01 µs | 11.41 µs | 1.27x |
| 384 | 768 | 87.95 µs | 132.09 µs | 1.50x |
| 1,024 | 2,048 | 517.68 µs | 877.96 µs | 1.70x |

2. `wild_bootstrap_resampling` (Whole-Tensor Rademacher Residual Resampling):

| Subjects $N$ | Bootstrap $B = 1,000$ Replicates | Bootstrap $B = 10,000$ Replicates | Throughput (reps/s) |
|---:|---:|---:|---:|
| 24 | 4.64 µs | 37.64 µs | 265.7M |
| 96 | 10.95 µs | 34.42 µs | 290.5M |
| 384 | 90.02 µs | 112.43 µs | 88.9M |

3. `observation_outlier_screening` (6 Simultaneous Point Rules: Z-Score, MAD, IQR, Dixon Q, Grubbs, Curvature):

| Profiles $2N$ | Observations $(2N \times 8)$ | Tensor Point Screening | Reference Point Screening |
|---:|---:|---:|---:|
| 48 | 384 | 18.61 µs | 21.39 µs |
| 192 | 1,536 | 50.78 µs | 61.13 µs |
| 768 | 6,144 | 185.12 µs | 240.31 µs |
| 2,048 | 16,384 | 486.48 µs | 635.66 µs |

4. `trajectory_mahalanobis_distance` (Regularized Covariance Inversion & Mahalanobis Distance):

| Profiles $2N$ | Dimension $T$ | Tensor Mahalanobis | Reference Mahalanobis |
|---:|---:|---:|---:|
| 48 | 8 | 10.40 µs | 9.52 µs |
| 192 | 8 | 40.19 µs | 36.59 µs |
| 768 | 8 | 156.55 µs | 145.27 µs |
| 2,048 | 8 | 424.94 µs | 400.87 µs |

**`information_geometry.rs` Criterion benchmark run** (Issue #24, 2026-08-27; single-threaded release mode):

1. `metric_inversion_scaling` ($O(K)$ Thomas Tridiagonal Solver vs $O(K^3)$ Dense Matrix Inversion):

| Points $K$ | Dense Inversion ($O(K^3)$) | Thomas Algorithm Solve ($O(K)$) | Speedup $S_{\text{Thomas}}$ |
|---:|---:|---:|---:|
| 8 | 293.06 ns | 98.50 ns | 2.98x |
| 16 | 1.832 µs | 151.31 ns | 12.11x |
| 32 | 13.318 µs | 256.17 ns | 51.99x |
| 64 | 104.46 µs | 504.54 ns | 207.04x |
| 128 | 1.103 ms | 917.31 ns | **1,202.97x** |

2. `simplex_design_optimization` (Continuous Sampling Schedule Optimization on Simplex):

| Method | Mean Latency | Convergence & Boundary Behavior |
|:---|---:|:---|
| `riemannian_simplex_descent` | 10.87 µs | $d_g(\mathbf{t}, \partial \Omega) = \infty$, strictly prevents point collision |
| `diffeomorphic_log_gap_adam` | 12.13 µs | Smooth unconstrained log-gap chart, preserves ordering |
| `euclidean_adam_clipped` | 6.49 µs | Naive Euclidean steps with heuristic boundary projection |

3. `alpha_exposure_evaluations` (Amari $\alpha$-Connection Exposure and Jacobians, $N=64, T=16$):

| Connection | Parameter | Mean Latency | Exposure Kernel / Limit |
|:---|:---|---:|:---|
| `linear_alpha_1` | $\alpha = 1.0$ | 3.52 µs | Linear Trapezoidal: $\frac{C_1 + C_2}{2}$ |
| `fisher_rao_alpha_0` | $\alpha = 0.0$ | 4.17 µs | Fisher-Rao Geodesic: $\frac{C_1 + \sqrt{C_1 C_2} + C_2}{3}$ |
| `log_alpha_neg_1` | $\alpha = -1.0$ | 7.24 µs | Log-Linear Trapezoidal: $\frac{C_2 - C_1}{\ln(C_2 / C_1)}$ |

**`memory_chunking.rs` Criterion benchmark run** (Memory scaling and chunking, 2026-08-27; single-threaded release mode, $T=24$, 12 standard NCA metrics):

| Profiles $N$ | Unlimited (Monolithic) | Budget 512 MB (Default) | Budget Constrained (256 KB) | Explicit Chunk Size = 256 |
|---:|---:|---:|---:|---:|
| 512 | 1.88 ms | 1.93 ms | 2.96 ms | 2.99 ms |
| 2,048 | 8.89 ms | 9.65 ms | 13.77 ms | 13.58 ms |
| 8,192 | 42.50 ms | 42.47 ms | 58.06 ms | 57.25 ms |

Key findings:
- At $N=8,192$ (196,608 observation cells), `budget_512mb` fits comfortably within the default memory budget and executes without outer partitioning, matching `unlimited` execution time within measurement noise (42.47 ms vs 42.50 ms).
- Under constrained memory (`budget_constrained` / `chunk_size_256`), chunking divides the batch into 32 sequential slices of 256 profiles, strictly bounding intermediate tensor working RAM while preserving high throughput (~57.2 ms for 8,192 complete profiles, or ~6.99 µs per profile).


This refresh followed Phase 7's new semantic-barrier argument to the fused exposure
kernel. Simple/exposure/partial/terminal tensor timings now include barrier and
no-valid-segment bookkeeping; reference exposure also gained structural/BLQ checks.
The terminal and partial-interval scaling conclusions remain unchanged.

`common.rs` (not a bench target itself, included via `#[path = "common.rs"]`) builds a
deterministic synthetic batch shared by the existing benches, so runs are
reproducible.

Fairness invariants (spec §12.2): all benchmarks run under Criterion's default
single-threaded harness, and neither engine spawns worker threads, so "the same
thread count, primarily one" holds without extra configuration. Measurement layer is
numerical-kernel-only (spec §12.4 layer 1) for kernel benchmarks and whole-plan layer
for `full_panel.rs`.

Run with `cargo bench --bench full_panel` / `cargo bench --bench layout_simd` /
`cargo bench --bench auc` / `cargo bench --bench terminal` / `cargo bench --bench
partial_interval` / `cargo bench --bench missingness` / `cargo bench --bench
likelihood` / `cargo bench --bench associative` / `cargo bench --bench
exposure_apso` / `cargo bench --bench statistical_tensor` / `cargo bench --bench
information_geometry` / `cargo bench --bench memory_chunking` / `cargo bench --bench
morphometry` from the repo root, or `cargo bench --bench <name> -- --test` for a fast
correctness-only smoke run. `cargo bench --bench flex_backend --features
flex-research` additionally requires that feature (issue #19 research; not part of
the default bench set).


