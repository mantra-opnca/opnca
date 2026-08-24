//! The three-condition terminal-slope benchmark spec §12.3 calls for:
//! `reference:refit` (naive `O(NT^2)` per-suffix refitting), `reference:rolling` (the
//! same mathematics, `O(NT)` via one profile-wise backward pass), and `tensor` (the
//! fused whole-batch reverse sufficient-statistic scan, spec §11.4, also `O(NT)`).
//! `refit` vs `rolling` isolates the mathematical-reformulation benefit; `rolling` vs
//! `tensor` isolates whatever additional value tensor-wide execution provides on top
//! of the same `O(NT)` mathematics (spec §7.5's own framing of why the reference
//! engine needs both modes).

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
    }
}

fn policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

fn bench_terminal(c: &mut Criterion) {
    let mut group = c.benchmark_group("terminal_slope");
    // Larger T range than auc.rs: this is exactly the workload where naive refit's
    // O(NT^2) should diverge from rolling's/tensor's O(NT) (spec §7.5, §10.2).
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = synthetic_batch(64, n_time);
        let integration = integration_policy();
        let plan = policy();

        let refit = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(BenchmarkId::new("refit", n_time), &batch, |b, batch| {
            b.iter(|| refit.compute_terminal(batch, &integration, &plan))
        });

        let rolling = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        group.bench_with_input(BenchmarkId::new("rolling", n_time), &batch, |b, batch| {
            b.iter(|| rolling.compute_terminal(batch, &integration, &plan))
        });

        let tensor = TensorEngine::new(NdarrayBackend);
        group.bench_with_input(BenchmarkId::new("tensor", n_time), &batch, |b, batch| {
            b.iter(|| tensor.compute_terminal_metrics(batch, &integration, &plan))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_terminal);
criterion_main!(benches);
