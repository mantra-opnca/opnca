//! Information geometry, Riemannian optimization, and curvature diagnostic benchmarks.
//!
//! Evaluates speedup and scaling of:
//! - $O(K)$ Thomas-algorithm tridiagonal Riemannian metric solve vs $O(K^3)$ dense matrix inversion.
//! - Riemannian simplex descent vs Diffeomorphic log-gap Adam vs Euclidean Adam.
//! - Amari $\alpha$-connection exposure evaluation across linear, log, and Fisher-Rao geodesics.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_ml::differentiable::OneCompParameters;
use opnca_ml::geometry::{
    evaluate_alpha_auc_and_sensitivity, invert_symmetric_metric,
    optimize_sampling_design_diffeomorphic, optimize_sampling_design_riemannian,
    SamplingSimplexManifold,
};
use opnca_ml::optimization::{optimize_sampling_design_gradient, DesignOptimizationConfig};

fn bench_metric_inversion_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("metric_inversion_scaling");

    for &k in &[8usize, 16, 32, 64, 128] {
        let manifold = SamplingSimplexManifold::new(0.0, 24.0, k).unwrap();
        let times: Vec<f64> = (1..=k)
            .map(|i| (i as f64) * (24.0 / (k as f64 + 1.0)))
            .collect();
        let grad = vec![1.0; k];

        let (diag, super_diag) = manifold.tridiagonal_metric_elements(&times).unwrap();
        let mut dense = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            dense[[i, i]] = diag[i];
            if i < k - 1 {
                dense[[i, i + 1]] = super_diag[i];
                dense[[i + 1, i]] = super_diag[i];
            }
        }

        group.bench_function(BenchmarkId::new("thomas_linear_ok", k), |b| {
            b.iter(|| manifold.solve_riemannian_gradient(&times, &grad).unwrap())
        });

        group.bench_function(BenchmarkId::new("dense_inverse_ok3", k), |b| {
            b.iter(|| invert_symmetric_metric(&dense).unwrap())
        });
    }
    group.finish();
}

fn bench_simplex_design_optimization(c: &mut Criterion) {
    let mut group = c.benchmark_group("simplex_design_optimization");
    let initial_times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let params = OneCompParameters {
        dose: 100.0,
        clearance: 5.0,
        volume: 20.0,
        ka: Some(1.5),
        bioavailability: 1.0,
    };
    let true_auc = 20.0;
    let config = DesignOptimizationConfig {
        max_iterations: 30,
        learning_rate: 0.05,
        ..Default::default()
    };

    group.bench_function("riemannian_simplex_descent", |b| {
        b.iter(|| {
            optimize_sampling_design_riemannian(&initial_times, true_auc, &params, &config).unwrap()
        })
    });

    group.bench_function("diffeomorphic_log_gap_adam", |b| {
        b.iter(|| {
            optimize_sampling_design_diffeomorphic(&initial_times, true_auc, &params, &config)
                .unwrap()
        })
    });

    group.bench_function("euclidean_adam_clipped", |b| {
        b.iter(|| {
            optimize_sampling_design_gradient(&initial_times, true_auc, &params, &config).unwrap()
        })
    });

    group.finish();
}

fn bench_alpha_exposure_evaluations(c: &mut Criterion) {
    let mut group = c.benchmark_group("alpha_exposure_evaluations");
    let times =
        Array2::from_shape_vec((64, 16), (0..64 * 16).map(|i| (i % 16) as f64).collect()).unwrap();
    let conc = Array2::from_shape_vec(
        (64, 16),
        (0..64 * 16)
            .map(|i| 10.0 / ((i % 16) as f64 + 1.0))
            .collect(),
    )
    .unwrap();

    let usable = Array2::from_elem((64, 16), true);

    group.bench_function("linear_alpha_1", |b| {
        b.iter(|| evaluate_alpha_auc_and_sensitivity(&times, &conc, &usable, 1.0).unwrap())
    });

    group.bench_function("fisher_rao_alpha_0", |b| {
        b.iter(|| evaluate_alpha_auc_and_sensitivity(&times, &conc, &usable, 0.0).unwrap())
    });

    group.bench_function("log_alpha_neg_1", |b| {
        b.iter(|| evaluate_alpha_auc_and_sensitivity(&times, &conc, &usable, -1.0).unwrap())
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_metric_inversion_scaling,
    bench_simplex_design_optimization,
    bench_alpha_exposure_evaluations
);
criterion_main!(benches);
