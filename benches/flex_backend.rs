//! Narrow issue-19 research harness. This is not a backend adoption benchmark:
//! it compares one equivalent `f64` linear-AUC kernel and includes Flex ingress and
//! egress in every iteration. Run single-threaded unless explicitly studying Rayon.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_ml_research::flex_experiments::{flex_linear_auc, ndarray_eager_linear_auc};

fn usable(batch: &opnca_types::BatchInput) -> Array2<bool> {
    Array2::from_shape_fn(batch.concentration.dim(), |index| {
        !batch.structural[index]
            && batch.observed[index]
            && !batch.blq[index]
            && !batch.missing[index]
            && !batch.excluded[index]
    })
}

fn assert_equivalent(batch: &opnca_types::BatchInput, mask: &Array2<bool>) {
    let eager = ndarray_eager_linear_auc(&batch.actual_time, &batch.concentration, mask).unwrap();
    let flex = flex_linear_auc(&batch.actual_time, &batch.concentration, mask).unwrap();
    for (&left, &right) in eager.iter().zip(flex.iter()) {
        assert!((left - right).abs() <= 1e-12 * left.abs().max(right.abs()).max(1.0));
    }
}

fn bench_by_profiles(c: &mut Criterion) {
    let mut group = c.benchmark_group("flex_linear_auc_by_profiles_t24");
    for &profiles in &[8usize, 32, 128, 512, 2_048] {
        let batch = synthetic_batch(profiles, 24);
        let mask = usable(&batch);
        assert_equivalent(&batch, &mask);
        group.bench_function(BenchmarkId::new("ndarray:eager", profiles), |b| {
            b.iter(|| {
                ndarray_eager_linear_auc(&batch.actual_time, &batch.concentration, &mask).unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("flex:f64_with_io", profiles), |b| {
            b.iter(|| flex_linear_auc(&batch.actual_time, &batch.concentration, &mask).unwrap())
        });
    }
    group.finish();
}

fn bench_by_time(c: &mut Criterion) {
    let mut group = c.benchmark_group("flex_linear_auc_by_time_n128");
    for &times in &[12usize, 24, 48, 96] {
        let batch = synthetic_batch(128, times);
        let mask = usable(&batch);
        assert_equivalent(&batch, &mask);
        group.bench_function(BenchmarkId::new("ndarray:eager", times), |b| {
            b.iter(|| {
                ndarray_eager_linear_auc(&batch.actual_time, &batch.concentration, &mask).unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("flex:f64_with_io", times), |b| {
            b.iter(|| flex_linear_auc(&batch.actual_time, &batch.concentration, &mask).unwrap())
        });
    }
    group.finish();
}

criterion_group!(benches, bench_by_profiles, bench_by_time);
criterion_main!(benches);
