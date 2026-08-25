# opnca

**Tensor-Native Operator Noncompartmental Analysis (TNO-NCA)** — a Rust engine that
implements pharmacokinetic noncompartmental analysis (NCA) as a composition of
whole-batch tensor operators (scans, masked selections, reductions, gathers) over named
axes (subject, period, analyte, sampling time, imputation replicate), rather than as a
loop over individual concentration-time profiles.

The full design, scientific theory, execution architecture, and validation/benchmark
protocol live in [`docs/opnca_tensor_native_specification.md`](docs/opnca_tensor_native_specification.md).
[`CLAUDE.md`](CLAUDE.md) has the condensed working rules and current project status.

Status: Phase 9 is implemented. The workspace contains independent tensor and
profile-wise reference engines plus conventional BLQ/missingness, censored terminal
likelihood, and explicitly labeled occasion-lognormal multiple imputation with
retained replicate/sensitivity axes. The CLI and R package use the same batch I/O and
result-gathering boundary. See [`AGENTS.md`](AGENTS.md) for the exact current surface,
validation gates, honest benchmark/simulation results, and Phase 10 scope.
