# crates/

Not yet created. Creating the actual Cargo workspace and these crates is Phase 1's
deliverable (`docs/opnca_tensor_native_specification.md` §15) — Phase 0 is
documentation/contract only. This file is a map for when that phase starts.

Per spec §11.1 and §11.5, the workspace will hold:

| Crate | Role |
|---|---|
| `opnca-types` | Shared tensor/policy-independent types: `BatchInput`, `BatchMetadata`, result and quality-flag types (§11.2, §11.11). |
| `opnca-policy` | Scientific handling policies: integration method, terminal-selection rules, BLQ/missingness policy, `ExecutionPlan` (§11.6). |
| `opnca-backend-api` | The `TensorNcaBackend` / `FusedNcaKernels` trait contracts — backend-agnostic (§11.3, §11.4). |
| `opnca-backend-ndarray` | Phase-1 CPU backend implementation using `ndarray`, `f64` (§11.7). |
| `opnca-tensor-engine` | The production `TensorEngine<B>` — whole-batch operator graph, no per-profile production loop (§10.1, §11.5). |
| `opnca-reference-engine` | Independently implemented profile-wise `ReferenceEngine`, with `RefitEachSuffix` and `RollingSufficientStatistics` terminal modes (§7.5, §11.5, §12). |
| `opnca-metric-graph` | Execution planner: dependency graph over requested metrics, shared-node evaluation (§6.1, §11.6). |
| `opnca-likelihood` | Censored terminal regression and multiple-imputation machinery (§7.7, §8). |
| `opnca-io` | CSV/Arrow/Parquet/JSON input-output, schema versions (§13.8). |
| `opnca-validation` | Analytical-truth and differential-testing harness support (§14). |
| `opnca-cli` | The `opnca` CLI binary: `calculate`, `validate`, `benchmark`, `explain` (§13.2-13.4). |

`bindings/r/` and `benches/` are separate top-level directories (see their own READMEs),
not crates under this one.
