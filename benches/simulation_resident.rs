//! Simulation-scale and differentiable workflow benchmarks.
//!
//! Evaluates speedup of tensor-resident multi-dimensional simulation vs.
//! profile-by-profile unrolling, and gradient-based vs. finite-difference
//! design optimization. Run single-threaded unless studying parallelism.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_ml::differentiable::OneCompParameters;
use opnca_ml::optimization::{
    optimize_sampling_design_finite_difference, optimize_sampling_design_gradient,
    DesignOptimizationConfig,
};
use opnca_ml::simulation::{
    run_profile_wise_unrolled_pipeline, run_tensor_resident_simulation_pipeline,
    BioequivalenceCriteria, SimulationConfig,
};

fn bench_simulation_residency(c: &mut Criterion) {
    let mut group = c.benchmark_group("simulation_scale_residency");
    let criteria = BioequivalenceCriteria::default();
    let designs = vec![
        vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        vec![0.0, 1.0, 3.0, 6.0, 12.0, 24.0],
    ];

    for &n_sim in &[10usize, 50, 200] {
        let config = SimulationConfig {
            simulations: n_sim,
            subjects: 24,
            periods: 2,
            seed: 20_260_825,
            ..Default::default()
        };

        let total_profiles = n_sim * designs.len() * 24 * 2;

        group.bench_function(BenchmarkId::new("tensor_resident", total_profiles), |b| {
            b.iter(|| {
                run_tensor_resident_simulation_pipeline(&config, &designs, &criteria).unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("profile_unrolled", total_profiles), |b| {
            b.iter(|| run_profile_wise_unrolled_pipeline(&config, &designs, &criteria).unwrap())
        });
    }
    group.finish();
}

fn bench_differentiable_optimization(c: &mut Criterion) {
    let mut group = c.benchmark_group("differentiable_design_optimization");
    let initial_times = vec![0.0, 1.0, 4.0, 8.0, 24.0];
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

    group.bench_function("analytical_gradient_adam", |b| {
        b.iter(|| {
            optimize_sampling_design_gradient(&initial_times, true_auc, &params, &config).unwrap()
        })
    });

    group.bench_function("finite_difference_adam", |b| {
        b.iter(|| {
            optimize_sampling_design_finite_difference(&initial_times, true_auc, &params, &config)
                .unwrap()
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_simulation_residency,
    bench_differentiable_optimization
);
criterion_main!(benches);
