//! `partial_auc_reuse` vs `partial_auc_naive` (spec §5.6, Phase 3 gate:
//! "partial-interval reuse is measurable"). Both compute identical numbers (checked in
//! `opnca-validation/tests/exposure_vs_reference.rs`); the reuse variant integrates the
//! whole batch once and reuses the cumulative-exposure tensor for every query column,
//! while the naive variant reintegrates from scratch for each of `K` query columns
//! (spec §5.6's `O(NKT)` baseline). Growing `K` should widen the gap between them.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::TensorEngine;

fn linear_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn bench_partial_interval(c: &mut Criterion) {
    let mut group = c.benchmark_group("partial_interval");
    let n_profiles = 64;
    let n_time = 24;
    let batch = synthetic_batch(n_profiles, n_time);
    let max_time = batch.actual_time[[0, n_time - 1]];
    let tensor = TensorEngine::new(NdarrayBackend);

    for &k in &[1usize, 4, 16, 64] {
        let mut bounds = Array2::<f64>::zeros((n_profiles, k));
        for kk in 0..k {
            let frac = (kk + 1) as f64 / (k + 1) as f64;
            for i in 0..n_profiles {
                bounds[[i, kk]] = max_time * frac;
            }
        }

        group.bench_with_input(BenchmarkId::new("reuse", k), &bounds, |b, bounds| {
            b.iter(|| {
                tensor
                    .partial_auc_reuse(&batch, bounds, &linear_policy())
                    .unwrap()
            })
        });
        group.bench_with_input(BenchmarkId::new("naive", k), &bounds, |b, bounds| {
            b.iter(|| {
                tensor
                    .partial_auc_naive(&batch, bounds, &linear_policy())
                    .unwrap()
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_partial_interval);
criterion_main!(benches);
