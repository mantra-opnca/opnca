//! Simulation-scale and design-optimization benchmarks.
//!
//! `simulation_scale_pipelines` times three pipelines that make the same exposures from the same
//! simulation (agreement is asserted before timing): scalar loops with an inline trapezoid, one
//! tensor-engine call per design on a single `BatchInput`, and one `BatchInput` plus one engine
//! call per profile. The last measures the cost of constructing the input object for every
//! profile (a baseline that no one would use), not a difference between tensor and profile-wise
//! execution; the first two are the matched comparison. The simulation is a shared scalar loop.
//!
//! `differentiable_design_optimization` compares analytical with finite-difference gradients. That
//! is an algorithm effect: a loop over profiles with analytical gradients gets it too.
//! Run single-threaded.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_ml::differentiable::OneCompParameters;
use opnca_ml::optimization::{
    optimize_sampling_design_finite_difference, optimize_sampling_design_gradient,
    DesignOptimizationConfig,
};
use opnca_ml::simulation::{
    run_inline_loop_pipeline, run_profile_wise_unrolled_pipeline, run_whole_batch_engine_pipeline,
    BioequivalenceCriteria, SimulationConfig,
};

fn bench_simulation_pipelines(c: &mut Criterion) {
    let mut group = c.benchmark_group("simulation_scale_pipelines");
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

        let (inline, _) = run_inline_loop_pipeline(&config, &designs, &criteria).unwrap();
        let (whole, _) = run_whole_batch_engine_pipeline(&config, &designs, &criteria).unwrap();
        let (unrolled, _) =
            run_profile_wise_unrolled_pipeline(&config, &designs, &criteria).unwrap();
        assert_eq!(
            inline.be_pass_joint, whole.be_pass_joint,
            "pipelines disagree"
        );
        assert_eq!(
            inline.be_pass_joint, unrolled.be_pass_joint,
            "pipelines disagree"
        );

        group.bench_function(
            BenchmarkId::new("inline_scalar_loops", total_profiles),
            |b| b.iter(|| run_inline_loop_pipeline(&config, &designs, &criteria).unwrap()),
        );
        group.bench_function(
            BenchmarkId::new("whole_batch_engine_call_per_design", total_profiles),
            |b| b.iter(|| run_whole_batch_engine_pipeline(&config, &designs, &criteria).unwrap()),
        );
        group.bench_function(
            BenchmarkId::new("per_profile_batchinput_construction", total_profiles),
            |b| {
                b.iter(|| run_profile_wise_unrolled_pipeline(&config, &designs, &criteria).unwrap())
            },
        );
    }
    group.finish();
}

fn bench_differentiable_optimization(c: &mut Criterion) {
    let mut group = c.benchmark_group("differentiable_design_optimization");
    // Algorithm effect (analytical versus finite-difference gradient), not a tensor effect.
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
    bench_simulation_pipelines,
    bench_differentiable_optimization
);
criterion_main!(benches);
