# Benchmarks

This package contains Criterion benchmarks for the Rust implementations and a
multi-suite benchmark exposed through `opnca benchmark`.

## Comparison rules

Primary comparisons use the same toolchain, release settings, hardware, `f64`
semantics, scientific policy, input, and thread count. Single-threaded measurements
are the default comparison because they separate algorithm and execution effects from
parallel scheduling.

The profile-wise Rust reference engine is the performance baseline. PKNCA is used as
an external scientific comparator, never as a speed baseline. Every timed comparison
that claims equivalent work checks result agreement before measurement; the `auc`
(exposure groups), `terminal`, `layout_simd`, `exposure_apso`, and `associative`
(segment-tree update) harnesses do so through the helpers in `common.rs` and print one
`AGREEMENT` line per batch. The `simple_metrics` group of `auc`, `missingness`,
`likelihood`, `full_panel`, `partial_interval`, and `flex_backend` do not yet check
agreement and still use the noiseless `synthetic_batch`. Benchmarks with different
numerical algorithms are labeled as such and do not isolate a tensor execution effect.

The harnesses above run on `realistic_batch` (noisy oral-dose profiles over 24 h with
missing and below-quantification samples), not on `synthetic_batch` (noiseless
monoexponential declines, every segment logarithmic).

## Harnesses

| Target | Workload |
|---|---|
| `auc` | Simple and fused exposure panels across profile and time dimensions. |
| `terminal` | Reference refit, reference rolling, eager tensor, and staged tensor terminal selection. |
| `partial_interval` | Cumulative partial-AUC reuse versus repeated integration. |
| `full_panel` | End-to-end standard NCA metric panels. |
| `layout_simd` | Profile-major, time-major, and blocked AoSoA layouts of the exposure kernel (`*:exposure_only`, the same work in every layout); the layouts that have a terminal-slope kernel are also timed with it (`*:exposure_terminal`). |
| `missingness` | Missing-gap and deterministic BLQ policy costs. |
| `likelihood` | Censored likelihood evaluation, optimization, and candidate tiling. |
| `simulation_resident` | Three simulation-to-TOST pipelines that make the same exposures (scalar loops, one engine call per design, one `BatchInput` per profile; the last is construction overhead, not a comparison of execution styles) and analytical versus finite-difference design gradients (an algorithm effect). |
| `associative` | Streaming summaries, segment-tree updates, and segmented scans. |
| `exposure_apso` | One-shot fused exposure versus APSO reduction. |
| `sampling_design` | Analytical-gradient versus finite-difference composite sampling-design optimization. |
| `statistical_tensor` | Bioequivalence, bootstrap, and outlier routines. |
| `information_geometry` | Tridiagonal solve versus dense solve and dense inversion of the same metric (an algorithm effect). |
| `morphometry` | Cohort morphometry workloads. |
| `memory_chunking` | Memory-budgeted execution and explicit chunk sizes. |
| `flex_backend` | Optional `flex-research` backend experiments. |

## Running benchmarks

Run an individual Criterion target in release mode:

```bash
cargo bench -p opnca-benches --bench terminal
cargo bench -p opnca-benches --bench exposure_apso
```

The optional backend experiment requires its feature:

```bash
cargo bench -p opnca-benches --bench flex_backend --features flex-research
```

Run the reproducibility-oriented CLI suite:

```bash
cargo run --release --bin opnca -- benchmark \
  --suite all \
  --profiles 8,32,128,512 \
  --samples 12,24 \
  --iterations 30 \
  --report validation/reports/benchmark_report.json
```

Criterion stores raw run data under `target/criterion/`. Checked-in summary evidence,
including workload-specific caveats and dated development-machine measurements, lives
in [the benchmark report](../validation/reports/benchmarks.md). Treat those numbers as
measurements of the stated workloads and machine, not general performance laws.
