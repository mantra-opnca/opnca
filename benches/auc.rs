//! `reference:refit` vs `tensor` for two metric panels (spec §12.3's first and third
//! benchmark conditions — `reference:rolling` doesn't apply to either workload here
//! since there's no terminal-suffix enumeration; see `terminal.rs` for that
//! comparison). Numerical-kernel-only layer (spec §12.4 layer 1): batch already
//! constructed, both calls measured from prebuilt input.
//!
//! Two groups: `simple_metrics` (Cmax/Tmax/linear-AUC-last, Phase 2's original panel)
//! and `exposure_metrics` (Cmax/Tmax/Cmin/Tmin/Clast/Tlast plus linear- and
//! linear-up/log-down AUC/AUMC-last, Phase 3's richer `compute_exposure_metrics`
//! panel). Both are kept: `simple_metrics` is the smallest possible apples-to-apples
//! comparison, `exposure_metrics` reflects what either engine actually computes for a
//! real request today — a documented gap from Phase 3 through Phase 4 (this bench
//! target only exercised `simple_metrics`) closed here now that the user has asked
//! for the benches to be brought current alongside Phase 5.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;

fn bench_auc(c: &mut Criterion) {
    let mut group = c.benchmark_group("simple_metrics");
    for &n_profiles in &[8usize, 32, 128, 512] {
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
    };
    for &n_profiles in &[8usize, 32, 128, 512] {
        let batch = synthetic_batch(n_profiles, 24);

        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        group.bench_with_input(
            BenchmarkId::new("reference", n_profiles),
            &batch,
            |b, batch| b.iter(|| reference.compute_exposure_metrics(batch)),
        );

        let tensor = TensorEngine::new(NdarrayBackend);
        group.bench_with_input(
            BenchmarkId::new("tensor", n_profiles),
            &batch,
            |b, batch| b.iter(|| tensor.compute_exposure_metrics(batch, &policy).unwrap()),
        );
    }
    group.finish();
}

criterion_group!(benches, bench_auc, bench_exposure);
criterion_main!(benches);
