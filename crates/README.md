# crates/

Per spec §11.1 and §11.5, the workspace holds:

| Crate | Role | Status |
|---|---|---|
| `opnca-types` | Shared tensor/policy-independent types: `BatchInput`, `BatchMetadata`, result and quality-flag types (§11.2, §11.11). | **Phase 1: exists.** |
| `opnca-policy` | Scientific handling policies: integration method, terminal-selection rules, BLQ/missingness policy, `ExecutionPlan` (§11.6). | **Phase 1: exists.** |
| `opnca-backend-api` | The `TensorNcaBackend` trait contract — backend-agnostic (§11.3). `FusedNcaKernels` (§11.4) is Phase 3/4 scope, not added yet. | **Phase 1: exists.** |
| `opnca-backend-ndarray` | Phase-1 CPU backend implementation using `ndarray`, `f64` (§11.7): broadcast, mask selection, time-axis difference, prefix/reverse scan, masked reduction/argmax, gather, and the previous-valid-index bridging scan, plus peak-memory instrumentation (`memory` module). | **Phase 1: exists.** |
| `opnca-tensor-engine` | The production `TensorEngine<B>` — whole-batch operator graph, no per-profile production loop (§10.1, §11.5). Phase 2 scope so far: Cmax/Tmax/linear-AUC-last only, composed from Phase 1 primitives, not yet the fused kernel §11.4 describes. | **Phase 2: exists, partial.** |
| `opnca-reference-engine` | Independently implemented profile-wise `ReferenceEngine`, with `RefitEachSuffix` and `RollingSufficientStatistics` terminal modes (§7.5, §11.5, §12). Computes the same simple metrics as the tensor engine plus real terminal-slope selection (§7.1-§7.4) in both modes. | **Phase 2: exists.** |
| `opnca-validation` | Differential-testing harness support (§14.1 Layer 2): `proptest` random-batch generators (`strategies.rs`) and the tensor-vs-reference property test. | **Phase 2: exists.** |
| `opnca-metric-graph` | Execution planner: dependency graph over requested metrics, shared-node evaluation (§6.1, §11.6). | Not yet created. |
| `opnca-likelihood` | Censored terminal regression and multiple-imputation machinery (§7.7, §8). | Not yet created — Phase 8/9. |
| `opnca-io` | CSV/Arrow/Parquet/JSON input-output, schema versions (§13.8). | Not yet created — Phase 6. |
| `opnca-cli` | The `opnca` CLI binary: `calculate`, `validate`, `benchmark`, `explain` (§13.2-13.4). | Not yet created — Phase 6. |

`bindings/r/` and `benches/` are separate top-level directories (see their own READMEs),
not crates under this one.
