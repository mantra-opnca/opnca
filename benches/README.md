# benches/

No Criterion harness exists yet — it needs real crates to benchmark (Phase 1+,
`docs/opnca_tensor_native_specification.md` §15). Spec §11.1 names five bench targets to
create here:

- `auc.rs` — linear / linear-up-log-down exposure integration.
- `terminal.rs` — the three-condition terminal-slope comparison (`reference:refit` vs
  `reference:rolling` vs `tensor`, spec §12.3).
- `partial_intervals.rs` — $K$-interval reuse of cumulative exposure (spec §5.6).
- `full_panel.rs` — full requested-metric panel, end to end.
- `missingness.rs` — bridged/non-bridged missing-value and BLQ scenarios.

When these are real, every benchmark must honor the fairness invariants in spec §12.2
(same toolchain/flags/hardware/thread-count — primarily **one thread** — for both
engines) and report the measurement layers separately per spec §12.4 (numerical kernel
only; preparation + numerical; full pipeline; R interface pipeline). Use Criterion
(spec §12.6), and verify output agreement between compared engines before reporting any
speedup (spec §14.7).
