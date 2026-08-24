//! `reference:refit` vs `tensor` for linear AUC-last/Cmax/Tmax (spec §12.3's first and
//! third benchmark conditions — `reference:rolling` doesn't apply to this workload
//! since there's no terminal-suffix enumeration here; see `terminal.rs` for that
//! comparison). Numerical-kernel-only layer (spec §12.4 layer 1): batch already
//! constructed, both calls measured from prebuilt input.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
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

criterion_group!(benches, bench_auc);
criterion_main!(benches);
