//! `reference:refit` vs `reference:rolling` for terminal-slope selection (spec §7.5,
//! §12.3's first two benchmark conditions). The `tensor` arm of this three-condition
//! comparison is Phase 4 scope (the fused reverse sufficient-statistic scan,
//! spec §11.4) — not added yet, so this bench only measures the mathematical-reuse
//! half of the story (`reference:refit` vs `reference:rolling`), not the tensor
//! contribution on top of it.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_policy::{CompatibilityMode, TerminalEstimator, TerminalSelectionPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};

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
    // O(NT^2) should diverge from rolling's O(NT) (spec §7.5, §10.2).
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = synthetic_batch(64, n_time);
        let plan = policy();

        let refit = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(BenchmarkId::new("refit", n_time), &batch, |b, batch| {
            b.iter(|| refit.compute_terminal(batch, &plan))
        });

        let rolling = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        group.bench_with_input(BenchmarkId::new("rolling", n_time), &batch, |b, batch| {
            b.iter(|| rolling.compute_terminal(batch, &plan))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_terminal);
criterion_main!(benches);
