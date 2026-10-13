//! Phase 7 conventional-policy measurements. These are constant-factor comparisons,
//! not evidence that tensor execution is inherently faster: both missingness modes
//! retain the raw time axis, and both BLQ paths perform the same deterministic lift.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, IntegrationMethod, IntegrationPolicy, MissingnessPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;

fn integration(bridge_missing: bool) -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn batch_with_missing(gap_every: usize) -> opnca_types::BatchInput {
    let mut batch = synthetic_batch(128, 48);
    for t in (gap_every..47).step_by(gap_every) {
        batch.missing.column_mut(t).fill(true);
        batch.observed.column_mut(t).fill(false);
    }
    batch
}

fn batch_with_blq(blq_every: usize) -> opnca_types::BatchInput {
    let mut batch = synthetic_batch(128, 48);
    batch.lloq = Some(Array2::from_elem((128, 48), 1.0));
    for t in (blq_every..48).step_by(blq_every) {
        batch.blq.column_mut(t).fill(true);
        batch.observed.column_mut(t).fill(false);
    }
    batch
}

fn bench_missing_gaps(c: &mut Criterion) {
    let mut group = c.benchmark_group("missing_gap_exposure");
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let tensor = TensorEngine::new(NdarrayBackend);
    for gap_every in [4usize, 8, 16] {
        let batch = batch_with_missing(gap_every);
        for (name, bridge) in [("bridge", true), ("no_bridge", false)] {
            let policy = integration(bridge);
            group.bench_with_input(
                BenchmarkId::new(format!("reference:{name}"), gap_every),
                &batch,
                |b, batch| {
                    b.iter(|| reference.compute_exposure_metrics_with_policy(batch, &policy))
                },
            );
            group.bench_with_input(
                BenchmarkId::new(format!("tensor:{name}"), gap_every),
                &batch,
                |b, batch| b.iter(|| tensor.compute_exposure_metrics(batch, &policy).unwrap()),
            );
        }
    }
    group.finish();
}

fn bench_blq_policy(c: &mut Criterion) {
    let mut group = c.benchmark_group("deterministic_blq_policy");
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let tensor = TensorEngine::new(NdarrayBackend);
    let policy = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::HalfLloq,
        terminal: BlqSubstitution::Exclude,
    };
    for blq_every in [4usize, 8, 16] {
        let batch = batch_with_blq(blq_every);
        group.bench_with_input(
            BenchmarkId::new("reference", blq_every),
            &batch,
            |b, batch| {
                b.iter(|| {
                    reference
                        .apply_conventional_policies(
                            batch,
                            &policy,
                            MissingnessPolicy::ExcludeAndBridge,
                        )
                        .unwrap()
                })
            },
        );
        group.bench_with_input(BenchmarkId::new("tensor", blq_every), &batch, |b, batch| {
            b.iter(|| {
                tensor
                    .apply_conventional_policies(
                        batch,
                        &policy,
                        MissingnessPolicy::ExcludeAndBridge,
                    )
                    .unwrap()
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_missing_gaps, bench_blq_policy);
criterion_main!(benches);
