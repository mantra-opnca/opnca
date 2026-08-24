//! Censored likelihood evaluation with supplied parameters (Phase 8, spec §7.7 and
//! §8.4-§8.5). Each group compares independently implemented batch-native and
//! profile-wise/reference evaluations of the same model and asserts output agreement
//! before timing. The local-profile and cohort-occasion groups are distinct models
//! with differently shaped outputs; their timings must not be treated as a speedup of
//! one approach over the other.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_likelihood::{
    local_log_likelihood, occasion_log_likelihood, LocalModelParameters, OccasionModelParameters,
};
use opnca_reference_engine::likelihood::{
    local_log_likelihood_reference, occasion_log_likelihood_reference,
};
use opnca_types::BatchInput;

fn workload(
    n_profiles: usize,
    n_time: usize,
) -> (BatchInput, LocalModelParameters, OccasionModelParameters) {
    let mut batch = synthetic_batch(n_profiles, n_time);
    batch.nominal_time = Some(Array2::from_shape_fn((n_profiles, n_time), |(_, time)| {
        time as f64 * 0.5
    }));
    batch.lloq = Some(Array2::from_elem((n_profiles, n_time), 30.0));
    for profile in 0..n_profiles {
        for time in 0..n_time {
            if batch.concentration[[profile, time]] < 30.0 {
                batch.concentration[[profile, time]] = 0.0;
                batch.observed[[profile, time]] = false;
                batch.blq[[profile, time]] = true;
            }
        }
    }
    let local = LocalModelParameters {
        intercept: Array2::from_elem((n_profiles, 1), 100.0_f64.ln()),
        slope: Array2::from_shape_fn((n_profiles, 1), |(profile, _)| {
            -(0.15 + 0.01 * (profile % 7) as f64)
        }),
        sigma: Array2::from_elem((n_profiles, 1), 0.2),
    };
    let occasion = OccasionModelParameters {
        mean: Array2::from_shape_fn((1, n_time), |(_, time)| {
            100.0_f64.ln() - 0.18 * time as f64 * 0.5
        }),
        sigma: Array2::from_elem((1, n_time), 0.2),
    };
    (batch, local, occasion)
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-12 * left.abs().max(right.abs()).max(1.0)
}

fn assert_local_equivalent(batch: &BatchInput, parameters: &LocalModelParameters) {
    let tensor = local_log_likelihood(batch, parameters).unwrap();
    let reference = local_log_likelihood_reference(batch, parameters).unwrap();
    assert_eq!(tensor.log_likelihood.dim().0, reference.len());
    for (profile, expected) in reference.iter().enumerate() {
        assert!(close(
            tensor.log_likelihood[[profile, 0]],
            expected.log_likelihood
        ));
        assert_eq!(tensor.observed_count[[profile, 0]], expected.observed_count);
        assert_eq!(tensor.blq_count[[profile, 0]], expected.blq_count);
        assert_eq!(
            tensor.structurally_identifiable[[profile, 0]],
            expected.structurally_identifiable
        );
        assert_eq!(tensor.finite[[profile, 0]], expected.finite);
    }
}

fn assert_occasion_equivalent(batch: &BatchInput, parameters: &OccasionModelParameters) {
    let tensor = occasion_log_likelihood(batch, parameters).unwrap();
    let reference = occasion_log_likelihood_reference(batch, parameters).unwrap();
    assert_eq!(tensor.log_likelihood.dim().1, reference.len());
    for (time, expected) in reference.iter().enumerate() {
        assert!(close(
            tensor.log_likelihood[[0, time]],
            expected.log_likelihood
        ));
        assert_eq!(tensor.observed_count[[0, time]], expected.observed_count);
        assert_eq!(tensor.blq_count[[0, time]], expected.blq_count);
        assert_eq!(
            tensor.structurally_identifiable[[0, time]],
            expected.structurally_identifiable
        );
        assert_eq!(tensor.finite[[0, time]], expected.finite);
    }
}

fn bench_likelihood(c: &mut Criterion) {
    let mut local_group = c.benchmark_group("censored_local_likelihood_t24");
    for &n_profiles in &[8usize, 32, 128, 512, 2_048] {
        let (batch, local, _) = workload(n_profiles, 24);
        assert_local_equivalent(&batch, &local);
        local_group.bench_with_input(
            BenchmarkId::new("reference", n_profiles),
            &batch,
            |b, batch| b.iter(|| local_log_likelihood_reference(batch, &local).unwrap()),
        );
        local_group.bench_with_input(
            BenchmarkId::new("tensor", n_profiles),
            &batch,
            |b, batch| b.iter(|| local_log_likelihood(batch, &local).unwrap()),
        );
    }
    local_group.finish();

    let mut occasion_group = c.benchmark_group("censored_occasion_likelihood_t24");
    for &n_profiles in &[8usize, 32, 128, 512, 2_048] {
        let (batch, _, occasion) = workload(n_profiles, 24);
        assert_occasion_equivalent(&batch, &occasion);
        occasion_group.bench_with_input(
            BenchmarkId::new("reference", n_profiles),
            &batch,
            |b, batch| b.iter(|| occasion_log_likelihood_reference(batch, &occasion).unwrap()),
        );
        occasion_group.bench_with_input(
            BenchmarkId::new("tensor", n_profiles),
            &batch,
            |b, batch| b.iter(|| occasion_log_likelihood(batch, &occasion).unwrap()),
        );
    }
    occasion_group.finish();
}

criterion_group!(benches, bench_likelihood);
criterion_main!(benches);
