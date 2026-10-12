//! `reference:refit` vs `tensor` for two metric panels (spec §12.3's first and third
//! benchmark conditions — `reference:rolling` doesn't apply to either workload here
//! since there's no terminal-suffix enumeration; see `terminal.rs` for that
//! comparison). Numerical-kernel-only layer (spec §12.4 layer 1): batch already
//! constructed, both calls measured from prebuilt input.
//!
//! Three groups: `simple_metrics` (Cmax/Tmax/linear-AUC-last, Phase 2's original
//! panel), `exposure_metrics` (Cmax/Tmax/Cmin/Tmin/Clast/Tlast plus linear- and
//! linear-up/log-down AUC/AUMC-last). The exposure group has three causally distinct
//! controls: independently implemented profile-wise reference, the original eager
//! tensor operator graph, and the I/O-aware fused tensor panel. That comparison
//! isolates fusion/materialization cost without changing formulas, input preparation,
//! policies, toolchain, or thread count (issues #13 and #15).
//! `exposure_metrics_by_time` repeats those controls while varying T.

#[path = "common.rs"]
mod common;

use common::{
    exposure_diff_batches, exposure_diff_reference, realistic_batch, report_agreement,
    synthetic_batch, BENCH_SEED,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::BatchInput;

/// Before a batch is timed, the three implementations must produce the same panel.
fn check_exposure_agreement(
    group: &str,
    n: usize,
    t: usize,
    batch: &BatchInput,
    policy: &IntegrationPolicy,
) {
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix)
        .compute_exposure_metrics(batch);
    let tensor = TensorEngine::new(NdarrayBackend);
    let eager = tensor
        .compute_exposure_metrics_eager(batch, policy)
        .unwrap();
    let fused = tensor.compute_exposure_metrics(batch, policy).unwrap();
    report_agreement(
        group,
        n,
        t,
        "fused_vs_reference",
        exposure_diff_reference(&reference, &fused),
    );
    report_agreement(
        group,
        n,
        t,
        "eager_vs_reference",
        exposure_diff_reference(&reference, &eager),
    );
    report_agreement(
        group,
        n,
        t,
        "fused_vs_eager",
        exposure_diff_batches(&fused, &eager),
    );
}

fn bench_auc(c: &mut Criterion) {
    let mut group = c.benchmark_group("simple_metrics");
    for &n_profiles in &[8usize, 32, 128, 512, 2_048] {
        let batch = synthetic_batch(n_profiles, 24);

        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(
            BenchmarkId::new("reference", n_profiles),
            &batch,
            |b, batch| b.iter(|| reference.compute_simple_metrics(batch)),
        );

        let tensor = TensorEngine::new(NdarrayBackend);
        group.bench_with_input(
            BenchmarkId::new("tensor", n_profiles),
            &batch,
            |b, batch| b.iter(|| tensor.compute_simple_metrics(batch).unwrap()),
        );
    }
    group.finish();
}

fn bench_exposure(c: &mut Criterion) {
    let mut group = c.benchmark_group("exposure_metrics");
    let policy = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    for &n_profiles in &[8usize, 32, 128, 512, 2_048] {
        let batch = realistic_batch(n_profiles, 24, BENCH_SEED);
        check_exposure_agreement("exposure_metrics", n_profiles, 24, &batch, &policy);

        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(
            BenchmarkId::new("reference", n_profiles),
            &batch,
            |b, batch| b.iter(|| reference.compute_exposure_metrics(batch)),
        );

        let tensor = TensorEngine::new(NdarrayBackend);
        group.bench_with_input(
            BenchmarkId::new("tensor:eager", n_profiles),
            &batch,
            |b, batch| {
                b.iter(|| {
                    tensor
                        .compute_exposure_metrics_eager(batch, &policy)
                        .unwrap()
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("tensor:fused", n_profiles),
            &batch,
            |b, batch| b.iter(|| tensor.compute_exposure_metrics(batch, &policy).unwrap()),
        );
    }
    group.finish();
}

fn bench_exposure_by_time(c: &mut Criterion) {
    let mut group = c.benchmark_group("exposure_metrics_by_time");
    let policy = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    // Hold N fixed while varying T so the crossover, if any, cannot be mistaken for
    // merely amortizing per-result allocation across more profiles.
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = realistic_batch(128, n_time, BENCH_SEED);
        check_exposure_agreement("exposure_metrics_by_time", 128, n_time, &batch, &policy);
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(BenchmarkId::new("reference", n_time), &batch, |b, batch| {
            b.iter(|| reference.compute_exposure_metrics(batch))
        });

        let tensor = TensorEngine::new(NdarrayBackend);
        group.bench_with_input(
            BenchmarkId::new("tensor:eager", n_time),
            &batch,
            |b, batch| {
                b.iter(|| {
                    tensor
                        .compute_exposure_metrics_eager(batch, &policy)
                        .unwrap()
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("tensor:fused", n_time),
            &batch,
            |b, batch| b.iter(|| tensor.compute_exposure_metrics(batch, &policy).unwrap()),
        );
    }
    group.finish();
}

criterion_group!(benches, bench_auc, bench_exposure, bench_exposure_by_time);
criterion_main!(benches);
