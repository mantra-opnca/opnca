# Benchmark evidence

These are development-machine measurements retained from the benchmark runs described
below. They support workload-specific observations, not a general claim that tensor
execution, a backend, or an associative formulation is always faster.

All primary comparisons used release builds, `f64`, one thread, matched inputs and
policies, and result-equivalence checks. PKNCA was not used as a timing baseline.
Rerun the current harnesses before using any number in a publication or capacity
estimate.

**Audit note (issue #65).** Several figures below compare an algorithm with a cruder
algorithm, or used a baseline that did unequal work. They are labelled where they appear;
none of them is evidence that tensor execution is faster. In summary: the analytical
versus finite-difference gradient ratios and the tridiagonal-versus-dense ratios are
algorithm effects that a loop over profiles obtains as well; the simulation-pipeline
comparison that was quoted as 3.4–4.8× was between a scalar loop and a per-profile
`BatchInput` construction and is withdrawn (the benchmark now has three matched arms);
the crossover comparison was made before the reference engine's subject lookup was made
constant-time. Figures marked "earlier run" have not been re-measured.

### Audit re-run (2026-10-21, c3-standard-4, one thread, `f64`)

The benchmarks changed by the audit were re-run on a quiet cloud virtual machine (raw Criterion
output in the opnca-pub repository, `OUTPUTS/validation/raw-audit/`); the same-result assertions
ran before timing.

| Comparison | Result | Label |
|---|---|---|
| Simulation to TOST, 19,200 profiles: scalar loops with an inline trapezoid; one tensor-engine call per design; one `BatchInput` and engine call per profile | 11.3 ms; 21.0 ms (1.9× the scalar loops); 48.3 ms (4.3×) | The 3.4–4.8× once quoted for "tensor-resident" was the first versus the third row, i.e. input-object construction. The matched comparison (first two rows) favours the scalar loop; the simulation itself, shared by all, is a scalar loop. |
| Crossover bioequivalence, 1,024 subjects: tensor projection vs profile loop | 1.96 ms vs 0.87 ms (tensor 2.2× slower) | Matched (d), after the reference's quadratic subject lookup was fixed; the earlier "1.27–1.70× faster" was an artifact of that lookup. |
| Observation outlier screening, 2,048 profiles: tensor vs profile-wise | 1.12 ms vs 1.39 ms (1.24×); 1.13–1.25× over 48–2,048 profiles | Matched (d). |
| Trajectory Mahalanobis distance | not reported | The reference recomputes leave-one-time-point-out AUC by brute force and clones the batch per profile, so it is a correctness oracle, not a timing baseline; only the tensor implementation is timed. |
| Design-optimisation gradient, 12 sample points: analytical vs central finite differences | 0.49 ms vs 10.0 ms (20×) | Algorithm effect (a), and the finite-difference arm obtains each loss together with the gradient it discards; no tensor claim. |
| Tridiagonal metric solve at K = 128: Thomas vs dense elimination solve vs dense inversion | 2.3 µs; 503 µs (218×); 1.99 ms (865×) | Algorithm effect (a); at K = 8 the Thomas solve is 1.2× faster than the dense solve. |

## Main observations

- The original eager exposure graph was roughly 2.0–2.6 times slower than both the
  profile-wise reference and the fused tensor kernel. The fused kernel was near parity
  with the reference across the measured profile and time sweeps.
- Staged terminal selection outperformed repeated suffix refitting in the measured
  sweeps, with the advantage increasing as the number of time points grew.
- Reusing cumulative exposure work for many partial-AUC intervals scaled materially
  better than reintegrating once per interval.
- Layout results depended on profile count, time count, and conversion cost. An earlier
  version of this benchmark compared layouts that did unequal work; with equal work
  (issue #64) the blocked AoSoA layout is no faster than profile-major (guide chapter 14).
- Supplied-parameter censored likelihood evaluation was near parity between the batch
  and profile-wise implementations. Optimizer comparisons use different algorithms
  and therefore do not isolate tensor execution.
- APSO was beneficial for repeated point updates but slower for a one-shot exposure
  reduction, which is why the fused exposure engine remains the default.
- The exact analytical gradient for the sampling-design composite objective (issue
  #36) was faster than central finite differences, with the advantage growing with
  sample count (earlier run; a lower bound on the finite-difference cost is not claimed,
  because that arm obtains the loss from the function that also computes the gradient it
  discards). This is an algorithm effect: it does not distinguish tensor from profile-wise
  execution, and no figure is quoted.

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

### Sampling-design proposal, composite objective (issue #36)

This `--quick` Criterion run was performed on 2026-09-04. Scenarios are 1-compartment
oral priors; the composite objective weights AUC, Cmax-proximity, and terminal-spread
terms unless noted. The same-result assertion (both optimizers reduce loss, and
`propose_sampling_design` returns a valid bounded design) ran before each group.

Earlier run; the finite-difference arm computes each loss together with the analytical
gradient it discards, so the ratios overstate the algorithm effect and are not a tensor
result.

| Sample points (3 scenarios) | Analytical gradient | Finite difference | Analytical / FD |
|---:|---:|---:|---:|
| 3 | 113.9 µs | 327.6 µs | 0.35x (2.9x faster) |
| 5 | 129.5 µs | 881.2 µs | 0.15x (6.8x faster) |
| 8 | 123.8 µs | 1.842 ms | 0.067x (14.9x faster) |
| 12 | 190.0 µs | 3.800 ms | 0.050x (20.0x faster) |

| Prior scenarios (6 sample points, analytical gradient) | Time |
|---:|---:|
| 1 | 56.6 µs |
| 3 | 135.5 µs |
| 5 | 217.4 µs |
| 10 | 415.8 µs |

Cost grows roughly linearly in scenario count, as expected: each scenario contributes
its own independent AUC/Cmax term evaluation, averaged (not reduced) across scenarios.

| Weight preset (6 sample points, 2 scenarios, analytical gradient) | Time |
|---|---:|
| AUC only (default) | 49.1 µs |
| AUC + Cmax + terminal-spread | 96.9 µs |

Adding the Cmax-proximity and terminal-spread terms roughly doubles per-iteration
cost, consistent with evaluating two additional smooth objective terms per scenario
(the terminal-spread term is scenario-independent and evaluated once, not per
scenario). This is a narrow, measured cost comparison for one workload, not a general
claim about analytical-vs-finite-difference gradients or about tensor execution.

### Additional scoped results

- Segment-tree point updates versus full reconstruction ranged from about 3.3× at
  16 samples to 85.5× at 1,024 samples.
- The optional Flex `f64` linear-AUC experiment, including tensor conversion and
  materialization, was about 2.5–4.5 times slower than direct eager `ndarray` in the
  measured sweep.
- Tensor crossover projection was 1.27–1.70 times faster than the matched profile loop
  over 24–1,024 subjects in an earlier run. That ratio is withdrawn: the reference engine's
  subject-to-profile lookup was quadratic in subjects; with it constant-time the tensor
  projection is slower (see the audit re-run above). The trajectory Mahalanobis comparison is withdrawn (the reference
  is a brute-force oracle; see the audit re-run).
- A tridiagonal (Thomas) solve of the information metric scaled linearly in the measured
  dimension and was faster than a dense inversion of the same matrix, by 2.98× at 8 points
  to 1,203× at 128 points (earlier run; on the audit re-run 865× at 128 points, and 218×
  against a dense elimination solve). This is an algorithm effect, and a full inverse is the
  weakest dense baseline. It concerns that structured linear solve only.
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
