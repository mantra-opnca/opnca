# crates/

Per spec §11.1 and §11.5, the workspace holds:

| Crate | Role | Status |
|---|---|---|
| `opnca-types` | Shared tensor/policy-independent types: `BatchInput`, `BatchMetadata`, result and quality-flag types (§11.2, §11.11). | **Phase 1: exists.** |
| `opnca-policy` | Scientific handling policies: integration method, terminal-selection rules, BLQ/missingness policy, `ExecutionPlan` (§11.6). | **Phase 1: exists.** |
| `opnca-backend-api` | The `TensorNcaBackend` trait contract — backend-agnostic (§11.3), now also `searchsorted_right_time` (§5.6) and the `FusedNcaKernels::integrate_segments` fused exposure kernel contract (§11.4). `reverse_terminal_statistics` (§11.4's other fused kernel) is still Phase 4 scope. | **Phase 1-3: exists.** |
| `opnca-backend-ndarray` | CPU backend implementation using `ndarray`, `f64` (§11.7): broadcast, mask selection, time-axis difference, prefix/reverse scan, masked reduction/argmax, gather, previous-valid-index bridging scan, `searchsorted_right_time`, plus peak-memory instrumentation (`memory` module). Phase 3 added the `FusedNcaKernels` impl (linear and linear-up/log-down segment exposure and moment) and `numerics` (stable `phi1`/`phi2` log-mean/log-moment helpers, spec §5.4-§5.5). | **Phase 1-3: exists.** |
| `opnca-tensor-engine` | The production `TensorEngine<B>` — whole-batch operator graph, no per-profile production loop (§10.1, §11.5). Phase 2: Cmax/Tmax/linear-AUC-last. Phase 3 (`exposure` module) added Cmin/Tmin/Clast/Tlast, linear and linear-up/log-down AUC/AUMC via the fused kernel, and `L=0` partial-interval AUC in both a cumulative-reuse and a naive-reintegration form. Still not the terminal-slope reverse scan (§11.4's other fused kernel) — Phase 4. | **Phase 2-3: exists, partial.** |
| `opnca-reference-engine` | Independently implemented profile-wise `ReferenceEngine`, with `RefitEachSuffix` and `RollingSufficientStatistics` terminal modes (§7.5, §11.5, §12). Phase 2: simple metrics plus terminal-slope selection (§7.1-§7.4). Phase 3 (`exposure` module) added the same Cmin/Tmin/Clast/Tlast/AUC/AUMC/partial-AUC surface as the tensor engine, independently written (direct `ln`/`exp`, not the tensor engine's stable `expm1` helpers; a plain linear scan, not searchsorted-plus-gather). | **Phase 2-3: exists.** |
| `opnca-validation` | Differential-testing harness support (§14.1 Layer 2): `proptest` random-batch generators (`strategies.rs`) and the tensor-vs-reference property tests, now including Phase 3's exposure/extrema/partial-interval agreement test, analytical fixtures (§14.2), and algebraic property tests (§14.3). | **Phase 2-3: exists.** |
| `opnca-metric-graph` | Execution planner: dependency graph over requested metrics, shared-node evaluation (§6.1, §11.6). | Not yet created. |
| `opnca-likelihood` | Censored terminal regression and multiple-imputation machinery (§7.7, §8). | Not yet created — Phase 8/9. |
| `opnca-io` | CSV/Arrow/Parquet/JSON input-output, schema versions (§13.8). | Not yet created — Phase 6. |
| `opnca-cli` | The `opnca` CLI binary: `calculate`, `validate`, `benchmark`, `explain` (§13.2-13.4). | Not yet created — Phase 6. |

`bindings/r/` and `benches/` are separate top-level directories (see their own READMEs),
not crates under this one.
