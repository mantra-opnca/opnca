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
result-gathering boundary. An optional, Rust-only [`opnca-ml`](crates/opnca-ml/README.md)
research crate now targets robust clean-curve reconstruction strictly within each
profile's observed support, while keeping raw-point diagnostics and all NCA readout in
the validated `f64` ndarray engine. V4's apparent success was an identity-like
raw-observation bypass, not a smooth latent curve, and V5 also failed. The current
empirical, route-conditioned one-state neural ODE also failed: v1 excessively smooths
sharp Theoph peaks, while its peak-aware temporal successor failed 49/51 locked
synthetic route/mechanism strata. Its later Theoph development diagnostic is also
worse than interpolation and severely miscalibrated. No ML cleaner
is accepted, production-integrated, or recommended for automatic cleaning. A narrow Flex `f64`
experiment also did not meet its backend-adoption gate. See
[`AGENTS.md`](AGENTS.md) for the exact current
surface, validation gates, honest benchmark/simulation results, and Phase 10 scope.
