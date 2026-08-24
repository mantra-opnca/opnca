# opnca

**Tensor-Native Operator Noncompartmental Analysis (TNO-NCA)** — a Rust engine that
implements pharmacokinetic noncompartmental analysis (NCA) as a composition of
whole-batch tensor operators (scans, masked selections, reductions, gathers) over named
axes (subject, period, analyte, sampling time, imputation replicate), rather than as a
loop over individual concentration-time profiles.

The full design, scientific theory, execution architecture, and validation/benchmark
protocol live in [`docs/opnca_tensor_native_specification.md`](docs/opnca_tensor_native_specification.md).
[`CLAUDE.md`](CLAUDE.md) has the condensed working rules and current project status.

Status: pre-implementation scaffold. Nothing beyond this directory layout exists yet —
see the GitHub issues (`Phase 0`-`Phase 10`) and project board for the roadmap.
