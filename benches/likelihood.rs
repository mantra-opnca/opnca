//! Censored likelihood evaluation and fitting (Phase 8, spec §7.7 and §8.4-§8.5).
//! Same-model reference/tensor groups assert equivalent results before timing. The
//! candidate-tile group compares only production configurations that produce the same
//! fitted shortlist; tiling changes peak working memory and execution shape, not the
//! likelihood estimand or its `O(N K T I)` arithmetic complexity.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_likelihood::{
    fit_censored_terminal_candidates, fit_local_censored, local_log_likelihood,
    occasion_log_likelihood, BoundedOptimizerConfig, CensoredTerminalConfig, LikelihoodCriterion,
    LocalModelParameters, OccasionModelParameters,
};
use opnca_reference_engine::likelihood::{
    fit_local_censored_reference, local_log_likelihood_reference, occasion_log_likelihood_reference,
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
            let residual = (((profile * 11 + time * 7) % 9) as f64 - 4.0) * 0.015;
            batch.concentration[[profile, time]] *= residual.exp();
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

fn assert_local_fit_equivalent(batch: &BatchInput, config: &BoundedOptimizerConfig) {
    let tensor = fit_local_censored(batch, config).unwrap();
    let reference = fit_local_censored_reference(batch, config).unwrap();
    for (profile, expected) in reference.iter().enumerate() {
        assert_eq!(
            tensor.diagnostics.converged[[profile, 0]],
            expected.converged,
            "profile {profile}: tensor gradient={}, iterations={}, boundary={}, separation={}",
            tensor.diagnostics.projected_gradient_norm[[profile, 0]],
            tensor.diagnostics.iterations[[profile, 0]],
            tensor.diagnostics.boundary_limited[[profile, 0]],
            tensor.diagnostics.separation[[profile, 0]],
        );
        let actual = tensor.likelihood.log_likelihood[[profile, 0]];
        assert!(
            (actual - expected.log_likelihood).abs()
                <= 2e-5 * actual.abs().max(expected.log_likelihood.abs()).max(1.0)
        );
    }
}

fn assert_terminal_tiles_equivalent(batch: &BatchInput, config: CensoredTerminalConfig) {
    let narrow = fit_censored_terminal_candidates(
        batch,
        &CensoredTerminalConfig {
            tile_size: 1,
            ..config
        },
    )
    .unwrap();
    let wide = fit_censored_terminal_candidates(
        batch,
        &CensoredTerminalConfig {
            tile_size: config.shortlist_size,
            ..config
        },
    )
    .unwrap();
    assert_eq!(narrow.prescreen.start_index, wide.prescreen.start_index);
    assert_eq!(narrow.selected_start_index, wide.selected_start_index);
    for (left, right) in narrow.log_likelihood.iter().zip(wide.log_likelihood.iter()) {
        assert!(
            (left.is_nan() && right.is_nan())
                || (left - right).abs() <= 1e-9 * left.abs().max(right.abs()).max(1.0)
        );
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

    let optimizer_config = BoundedOptimizerConfig::default();
    let mut optimizer_group = c.benchmark_group("bounded_local_optimization_t24");
    for &n_profiles in &[8usize, 32, 128] {
        let (batch, _, _) = workload(n_profiles, 24);
        assert_local_fit_equivalent(&batch, &optimizer_config);
        optimizer_group.bench_with_input(
            BenchmarkId::new("reference:coordinate", n_profiles),
            &batch,
            |b, batch| b.iter(|| fit_local_censored_reference(batch, &optimizer_config).unwrap()),
        );
        optimizer_group.bench_with_input(
            BenchmarkId::new("tensor:batched-bfgs", n_profiles),
            &batch,
            |b, batch| b.iter(|| fit_local_censored(batch, &optimizer_config).unwrap()),
        );
    }
    optimizer_group.finish();

    let (terminal_batch, _, _) = workload(64, 24);
    let terminal_config = CensoredTerminalConfig {
        shortlist_size: 4,
        criterion: LikelihoodCriterion::Bic,
        ..CensoredTerminalConfig::default()
    };
    assert_terminal_tiles_equivalent(&terminal_batch, terminal_config);
    let mut tile_group = c.benchmark_group("censored_terminal_candidate_tiles_n64_t24_k4");
    for &tile_size in &[1usize, 2, 4] {
        let config = CensoredTerminalConfig {
            tile_size,
            ..terminal_config
        };
        tile_group.bench_with_input(BenchmarkId::new("tile", tile_size), &config, |b, config| {
            b.iter(|| fit_censored_terminal_candidates(&terminal_batch, config).unwrap())
        });
    }
    tile_group.finish();
}

criterion_group!(benches, bench_likelihood);
criterion_main!(benches);
