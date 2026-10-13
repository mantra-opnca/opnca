//! The terminal-slope benchmark retains spec §12.3's three required conditions and
//! adds an eager tensor control:
//! `reference:refit` (naive `O(NT^2)` per-suffix refitting), `reference:rolling` (the
//! same mathematics, `O(NT)` via one profile-wise backward pass), `tensor:eager` (the
//! original full candidate-frontier tensor expression), and `tensor:staged` (two
//! whole-batch reverse scans retaining only per-profile selected state). `refit` vs
//! `rolling` isolates mathematical reuse; `rolling` vs staged reports the net tensor
//! execution result; eager vs staged isolates candidate-frontier memory traffic.

#[path = "common.rs"]
mod common;

use common::{
    realistic_batch, report_agreement, terminal_rows_diff, terminal_rows_reference,
    terminal_rows_tensor, BENCH_SEED,
};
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
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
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

/// Before a batch is timed, the four conditions must select the same windows and agree
/// on the fitted values.
fn check_terminal_agreement(group: &str, n: usize, t: usize, batch: &opnca_types::BatchInput) {
    let integration = integration_policy();
    let plan = policy();
    let refit = terminal_rows_reference(
        &ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix).compute_terminal(
            batch,
            &integration,
            &plan,
        ),
    );
    let rolling =
        terminal_rows_reference(
            &ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
                .compute_terminal(batch, &integration, &plan),
        );
    let tensor = TensorEngine::new(NdarrayBackend);
    let eager = terminal_rows_tensor(
        &tensor
            .compute_terminal_metrics_eager(batch, &integration, &plan)
            .unwrap(),
    );
    let staged = terminal_rows_tensor(
        &tensor
            .compute_terminal_metrics(batch, &integration, &plan)
            .unwrap(),
    );
    report_agreement(
        group,
        n,
        t,
        "rolling_vs_refit",
        terminal_rows_diff(&rolling, &refit),
    );
    report_agreement(
        group,
        n,
        t,
        "eager_vs_refit",
        terminal_rows_diff(&eager, &refit),
    );
    report_agreement(
        group,
        n,
        t,
        "staged_vs_refit",
        terminal_rows_diff(&staged, &refit),
    );
}

fn add_conditions(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    parameter: usize,
    batch: &opnca_types::BatchInput,
    include_refit: bool,
) {
    let integration = integration_policy();
    let plan = policy();

    if include_refit {
        let refit = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(
            BenchmarkId::new("reference:refit", parameter),
            batch,
            |b, batch| b.iter(|| refit.compute_terminal(batch, &integration, &plan)),
        );
    }

    let rolling = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    group.bench_with_input(
        BenchmarkId::new("reference:rolling", parameter),
        batch,
        |b, batch| b.iter(|| rolling.compute_terminal(batch, &integration, &plan)),
    );

    let tensor = TensorEngine::new(NdarrayBackend);
    group.bench_with_input(
        BenchmarkId::new("tensor:eager", parameter),
        batch,
        |b, batch| b.iter(|| tensor.compute_terminal_metrics_eager(batch, &integration, &plan)),
    );
    group.bench_with_input(
        BenchmarkId::new("tensor:staged", parameter),
        batch,
        |b, batch| b.iter(|| tensor.compute_terminal_metrics(batch, &integration, &plan)),
    );
}

fn bench_terminal(c: &mut Criterion) {
    let mut by_time = c.benchmark_group("terminal_by_time");
    // Larger T range than auc.rs: this is exactly the workload where naive refit's
    // O(NT^2) should diverge from rolling's/tensor's O(NT) (spec §7.5, §10.2).
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = realistic_batch(64, n_time, BENCH_SEED);
        check_terminal_agreement("terminal_by_time", 64, n_time, &batch);
        add_conditions(&mut by_time, n_time, &batch, true);
    }
    by_time.finish();

    // Orthogonal profile-count sweep at a typical 24-sample profile. Refit remains
    // included so both groups retain the same four-condition causal comparison.
    let mut by_profiles = c.benchmark_group("terminal_by_profiles_t24");
    for &n_profiles in &[8usize, 32, 128, 512, 2048] {
        let batch = realistic_batch(n_profiles, 24, BENCH_SEED);
        check_terminal_agreement("terminal_by_profiles_t24", n_profiles, 24, &batch);
        add_conditions(&mut by_profiles, n_profiles, &batch, true);
    }
    by_profiles.finish();
}

criterion_group!(benches, bench_terminal);
criterion_main!(benches);
