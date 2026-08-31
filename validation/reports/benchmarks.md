# Benchmark evidence

These are development-machine measurements retained from the benchmark runs described
below. They support workload-specific observations, not a general claim that tensor
execution, a backend, or an associative formulation is always faster.

All primary comparisons used release builds, `f64`, one thread, matched inputs and
policies, and result-equivalence checks. PKNCA was not used as a timing baseline.
Rerun the current harnesses before using any number in a publication or capacity
estimate.

## Main observations

- The original eager exposure graph was roughly 2.0–2.6 times slower than both the
  profile-wise reference and the fused tensor kernel. The fused kernel was near parity
  with the reference across the measured profile and time sweeps.
- Staged terminal selection outperformed repeated suffix refitting in the measured
  sweeps, with the advantage increasing as the number of time points grew.
- Reusing cumulative exposure work for many partial-AUC intervals scaled materially
  better than reintegrating once per interval.
- Layout results depended on profile count, time count, and conversion cost. Blocked
  AoSoA was strongest in the measured kernel, but this is not evidence for every
  backend or end-to-end workload.
- Supplied-parameter censored likelihood evaluation was near parity between the batch
  and profile-wise implementations. Optimizer comparisons use different algorithms
  and therefore do not isolate tensor execution.
- APSO was beneficial for repeated point updates but slower for a one-shot exposure
  reduction, which is why the fused exposure engine remains the default.

## Representative measurements

### Exposure panel, 24 samples per profile

| Profiles | Reference | Eager tensor | Fused tensor |
|---:|---:|---:|---:|
| 8 | 1.832 µs | 4.713 µs | 2.005 µs |
| 128 | 29.19 µs | 59.00 µs | 28.74 µs |
| 2,048 | 477.88 µs | 1,003.2 µs | 476.23 µs |

### Terminal selection, 64 profiles

| Samples | Reference refit | Reference rolling | Eager tensor | Staged tensor |
|---:|---:|---:|---:|---:|
| 12 | 31.17 µs | 29.99 µs | 24.99 µs | 18.90 µs |
| 48 | 129.49 µs | 93.69 µs | 93.35 µs | 68.60 µs |
| 96 | 332.81 µs | 170.23 µs | 198.11 µs | 137.12 µs |

### Partial-AUC queries, 64 profiles and 24 samples

| Query intervals | Cumulative reuse | Reintegrate per query | Ratio |
|---:|---:|---:|---:|
| 1 | 12.08 µs | 12.77 µs | 1.1× |
| 16 | 23.30 µs | 195.6 µs | 8.4× |
| 64 | 59.40 µs | 794.0 µs | 13.4× |

### APSO one-shot exposure reduction

This full Criterion run was performed on 2026-08-28. The same-result assertion ran
before each group.

| Profiles, 24 samples | Fused | APSO | APSO / fused |
|---:|---:|---:|---:|
| 8 | 2.069 µs | 4.323 µs | 2.09× |
| 128 | 29.81 µs | 65.68 µs | 2.20× |
| 2,048 | 498.7 µs | 1.076 ms | 2.16× |

| Samples, 64 profiles | Fused | APSO | APSO / fused |
|---:|---:|---:|---:|
| 12 | 7.679 µs | 17.99 µs | 2.34× |
| 48 | 30.24 µs | 63.02 µs | 2.08× |
| 96 | 61.19 µs | 123.3 µs | 2.02× |

The associative structure amortizes its construction cost when observations are
appended or corrected repeatedly. A flat fused pass is better suited to this one-shot
workload.

### Additional scoped results

- Segment-tree point updates versus full reconstruction ranged from about 3.3× at
  16 samples to 85.5× at 1,024 samples.
- The optional Flex `f64` linear-AUC experiment, including tensor conversion and
  materialization, was about 2.5–4.5 times slower than direct eager `ndarray` in the
  measured sweep.
- Tensor crossover projection was 1.27–1.70 times faster than the matched profile loop
  over 24–1,024 subjects. Tensor trajectory Mahalanobis calculations were slightly
  slower than the reference implementation in the same run.
- Tridiagonal information-metric inversion scaled linearly in the measured dimension
  and ranged from 2.98× faster than dense inversion at 8 points to 1,203× at 128
  points. This comparison concerns that structured linear solve only.
- Memory-budgeted chunking reduced peak working memory at a throughput cost; it did
  not change scientific results or arithmetic complexity.

## Reproduce

Use the Criterion targets described in [`benches/README.md`](../../benches/README.md),
or generate the current CLI report:

```bash
cargo run --release --bin opnca -- benchmark \
  --suite all \
  --profiles 8,32,128,512 \
  --samples 12,24 \
  --iterations 30 \
  --report validation/reports/benchmark_report.json
```

Hardware, toolchain, configuration, and raw-run provenance must accompany any newly
reported timing.
