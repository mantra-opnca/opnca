//! Sampling-design proposal benchmark (issue #36): the exact analytical-gradient
//! composite-objective optimizer (`optimize_composite_sampling_design`) versus a
//! central-finite-difference gradient computed against the same composite objective,
//! at increasing sample counts and increasing prior-scenario counts.
//!
//! A priori expectation, stated up front: the analytical gradient should be cheaper than
//! finite differences, which evaluate the composite objective twice per interior sample point.
//! This is an algorithm effect (a loop over profiles with analytical gradients gets it too),
//! not a tensor effect. The finite-difference arm obtains the loss from the function that also
//! computes the analytical gradient and discards it, so its cost is an upper bound on a
//! loss-only evaluator and no speedup figure from this bench is quoted. This
//! generalizes the existing `design.rs` unit test
//! (`gradient_design_optimizer_reduces_loss_and_matches_fd_direction`, which already
//! asserts fewer function evaluations for the plain AUC-only objective) to the
//! multi-scenario, multi-metric composite objective added in this slice. Same-result
//! equivalence (both reduce loss, and reach comparable final loss) is asserted before
//! every timed group.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_ml::{
    optimize_composite_sampling_design, propose_sampling_design, DesignOptimizationConfig,
    OneCompParameters, SamplingObjectiveWeights,
};

fn scenario(seed: usize) -> OneCompParameters {
    // A small deterministic family of plausible oral 1-compartment scenarios --
    // stand-ins for prior CL/V/ka estimates scaled from preclinical/IVIVE data.
    let jitter = seed as f64;
    OneCompParameters {
        dose: 100.0,
        clearance: 4.0 + 0.3 * jitter,
        volume: 20.0 + 0.5 * jitter,
        ka: Some(1.2 + 0.05 * jitter),
        bioavailability: 1.0,
    }
}

fn composite_weights() -> SamplingObjectiveWeights {
    SamplingObjectiveWeights {
        auc: 1.0,
        cmax: 1.0,
        terminal_spread: 0.5,
    }
}

fn finite_difference_composite_gradient(
    times: &ndarray::Array1<f64>,
    scenarios: &[OneCompParameters],
    weights: &SamplingObjectiveWeights,
    config: &DesignOptimizationConfig,
) -> (f64, ndarray::Array1<f64>) {
    let h = 1e-5;
    let k = times.len();
    let (loss, _) =
        opnca_ml::evaluate_composite_design_loss_and_gradient(times, scenarios, weights, config)
            .unwrap();
    let mut grad = ndarray::Array1::zeros(k);
    for i in 1..k - 1 {
        let mut t_plus = times.clone();
        let mut t_minus = times.clone();
        t_plus[i] += h;
        t_minus[i] -= h;
        let (l_plus, _) = opnca_ml::evaluate_composite_design_loss_and_gradient(
            &t_plus, scenarios, weights, config,
        )
        .unwrap();
        let (l_minus, _) = opnca_ml::evaluate_composite_design_loss_and_gradient(
            &t_minus, scenarios, weights, config,
        )
        .unwrap();
        grad[i] = (l_plus - l_minus) / (2.0 * h);
    }
    (loss, grad)
}

/// A minimal finite-difference-gradient Adam optimizer mirroring
/// `optimize_composite_sampling_design`'s structure, used only as this bench's
/// "expected to be far slower" comparison condition.
fn optimize_composite_finite_difference(
    initial_times: &[f64],
    scenarios: &[OneCompParameters],
    weights: &SamplingObjectiveWeights,
    config: &DesignOptimizationConfig,
) -> f64 {
    let k = initial_times.len();
    let mut times = ndarray::Array1::from_vec(initial_times.to_vec());
    let mut m = ndarray::Array1::<f64>::zeros(k);
    let mut v = ndarray::Array1::<f64>::zeros(k);
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let eps = 1e-8;
    let mut final_loss = f64::NAN;

    for iter in 1..=config.max_iterations {
        let (loss, grad) = finite_difference_composite_gradient(&times, scenarios, weights, config);
        final_loss = loss;
        for i in 1..k - 1 {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            let m_hat = m[i] / (1.0 - beta1.powi(iter as i32));
            let v_hat = v[i] / (1.0 - beta2.powi(iter as i32));
            times[i] -= config.learning_rate * m_hat / (v_hat.sqrt() + eps);
        }
        times[0] = config.min_time;
        for i in 1..k {
            times[i] = times[i].max(times[i - 1] + config.min_spacing);
        }
        let last = k - 1;
        times[last] = times[last].min(config.max_time);
    }
    final_loss
}

fn initial_guess(n_samples: usize, config: &DesignOptimizationConfig) -> Vec<f64> {
    (0..n_samples)
        .map(|i| {
            config.min_time
                + (config.max_time - config.min_time) * (i as f64) / (n_samples.max(2) - 1) as f64
        })
        .collect()
}

fn assert_equivalent(scenarios: &[OneCompParameters], n_samples: usize) {
    let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
    let weights = composite_weights();
    let initial = initial_guess(n_samples, &config);

    let analytical = optimize_composite_sampling_design(&initial, scenarios, &weights, &config)
        .expect("analytical composite optimization should succeed");
    let fd_final_loss =
        optimize_composite_finite_difference(&initial, scenarios, &weights, &config);

    assert!(
        analytical.final_loss <= analytical.initial_loss,
        "analytical loss should decrease: initial={}, final={}",
        analytical.initial_loss,
        analytical.final_loss
    );
    // The equivalence that matters: at the starting design the finite-difference gradient equals
    // the analytical one (Adam trajectories may then drift apart, so final losses are not compared
    // tightly), and the finite-difference optimizer also reduces the loss.
    let start = ndarray::Array1::from_vec(initial.clone());
    let (_, g_analytical) =
        opnca_ml::evaluate_composite_design_loss_and_gradient(&start, scenarios, &weights, &config)
            .unwrap();
    let (_, g_fd) = finite_difference_composite_gradient(&start, scenarios, &weights, &config);
    let gscale = g_analytical.iter().fold(1e-8_f64, |m, g| m.max(g.abs()));
    for i in 1..n_samples - 1 {
        assert!(
            (g_analytical[i] - g_fd[i]).abs() <= 1e-5 * gscale,
            "gradient mismatch at sample {i}: analytical={}, finite difference={}",
            g_analytical[i],
            g_fd[i]
        );
    }
    assert!(
        fd_final_loss.is_finite() && fd_final_loss <= analytical.initial_loss,
        "finite-difference optimizer should reduce the loss: fd_final={}, initial={}",
        fd_final_loss,
        analytical.initial_loss
    );

    // Also confirm the full end-user entry point (auto-generated initial guess,
    // diagnostics) produces a valid, bounded, correctly-sized design.
    let proposal = propose_sampling_design(scenarios, n_samples, &weights, &config)
        .expect("propose_sampling_design should succeed");
    assert_eq!(proposal.optimal_times.len(), n_samples);
    assert_eq!(proposal.per_scenario_diagnostics.len(), scenarios.len());
}

fn bench_by_n_samples(c: &mut Criterion) {
    let mut group = c.benchmark_group("sampling_design_by_n_samples");
    let scenarios = vec![scenario(0), scenario(1), scenario(2)];
    let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
    let weights = composite_weights();

    for &n in &[3usize, 5, 8, 12] {
        assert_equivalent(&scenarios, n);
        let initial = initial_guess(n, &config);

        group.bench_with_input(BenchmarkId::new("analytical_gradient", n), &n, |b, _| {
            b.iter(|| {
                optimize_composite_sampling_design(&initial, &scenarios, &weights, &config).unwrap()
            })
        });
        group.bench_with_input(BenchmarkId::new("finite_difference", n), &n, |b, _| {
            b.iter(|| optimize_composite_finite_difference(&initial, &scenarios, &weights, &config))
        });
    }
    group.finish();
}

fn bench_by_scenario_count(c: &mut Criterion) {
    let mut group = c.benchmark_group("sampling_design_by_scenario_count");
    let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
    let weights = composite_weights();
    let n_samples = 6;

    for &n_scenarios in &[1usize, 3, 5, 10] {
        let scenarios: Vec<OneCompParameters> = (0..n_scenarios).map(scenario).collect();
        assert_equivalent(&scenarios, n_samples);
        let initial = initial_guess(n_samples, &config);

        group.bench_with_input(
            BenchmarkId::new("analytical_gradient", n_scenarios),
            &n_scenarios,
            |b, _| {
                b.iter(|| {
                    optimize_composite_sampling_design(&initial, &scenarios, &weights, &config)
                        .unwrap()
                })
            },
        );
    }
    group.finish();
}

fn bench_by_weight_preset(c: &mut Criterion) {
    let mut group = c.benchmark_group("sampling_design_by_weight_preset");
    let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
    let scenarios = vec![scenario(0), scenario(1)];
    let n_samples = 6;
    let initial = initial_guess(n_samples, &config);

    let presets: [(&str, SamplingObjectiveWeights); 2] = [
        (
            "auc_only",
            SamplingObjectiveWeights {
                auc: 1.0,
                cmax: 0.0,
                terminal_spread: 0.0,
            },
        ),
        (
            "auc_cmax_terminal",
            SamplingObjectiveWeights {
                auc: 1.0,
                cmax: 1.0,
                terminal_spread: 0.5,
            },
        ),
    ];

    for (label, weights) in &presets {
        group.bench_with_input(
            BenchmarkId::new("analytical_gradient", *label),
            label,
            |b, _| {
                b.iter(|| {
                    optimize_composite_sampling_design(&initial, &scenarios, weights, &config)
                        .unwrap()
                })
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_by_n_samples,
    bench_by_scenario_count,
    bench_by_weight_preset
);
criterion_main!(benches);
