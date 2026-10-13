//! Full standard NCA panel benchmark (spec §11.1, §12.3, issues #13 & #15).
//!
//! Evaluates the complete standard NCA workflow covering:
//! Extrema (Cmax, Tmax, Cmin, Tmin, Clast, Tlast),
//! Exposure (linear and hybrid AUC_last, AUMC_last),
//! Terminal slope & extrapolation (Lambda_z, Half_life, AUC_inf_obs, AUC_inf_pred, AUMC_inf_obs, PctAucExtrapolated),
//! and Dose clearance/distribution metrics (CL, Vz, Vss, MRT_inf, MRT_system).
//!
//! Compares three causal execution conditions:
//! 1. `reference:rolling`: profile-wise reference engine with rolling sufficient statistics;
//! 2. `tensor:eager`: unfused tensor engine materializing full intermediate candidate frontiers;
//! 3. `tensor:fused_graph`: planned fused tensor execution via `opnca-metric-graph`'s `execute_tensor_plan`.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_metric_graph::execute::{execute_reference_plan, execute_tensor_plan};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, DiagnosticPolicy, ExecutionPlan,
    IntegrationMethod, IntegrationPolicy, IntervalPolicy, MissingnessPolicy, NumericalPolicy,
    OutOfSupportPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::MetricId;

fn full_plan() -> ExecutionPlan {
    ExecutionPlan {
        metrics: vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::Cmin,
            MetricId::Tmin,
            MetricId::Clast,
            MetricId::Tlast,
            MetricId::AucLast,
            MetricId::AumcLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::AucInfPred,
            MetricId::PctAucExtrapolated,
            MetricId::Cl,
            MetricId::Vz,
            MetricId::Vss,
        ],
        integration: IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        },
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        missingness: MissingnessPolicy::ExcludeAndBridge,
        blq: BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
        interval: IntervalPolicy {
            out_of_support: OutOfSupportPolicy::Reject,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: true,
        },
        numerical: NumericalPolicy {
            time_origin_centering: true,
            deterministic_reduction: true,
        },
        diagnostics: DiagnosticPolicy {
            include_terminal_candidates: false,
            include_rejection_reasons: false,
        },
        exposure_strategy: opnca_policy::ExposureStrategy::default(),
    }
}

fn assert_equivalence(
    reference_results: &[Vec<opnca_types::MetricResult>],
    tensor_results: &[Vec<opnca_types::MetricResult>],
) {
    assert_eq!(reference_results.len(), tensor_results.len());
    for (r_row, t_row) in reference_results.iter().zip(tensor_results.iter()) {
        assert_eq!(r_row.len(), t_row.len());
        for (r_res, t_res) in r_row.iter().zip(t_row.iter()) {
            assert_eq!(r_res.metric, t_res.metric);
            match (r_res.value, t_res.value) {
                (Some(rv), Some(tv)) => {
                    let diff = (rv - tv).abs();
                    let denom = rv.abs().max(tv.abs()).max(1.0);
                    assert!(
                        diff / denom < 1e-4,
                        "Metric {:?} mismatch: ref={}, tensor={}",
                        r_res.metric,
                        rv,
                        tv
                    );
                }
                (None, None) => {}
                _ => panic!(
                    "Metric {:?} status mismatch: ref={:?}, tensor={:?}",
                    r_res.metric, r_res.value, t_res.value
                ),
            }
        }
    }
}

fn add_full_panel_conditions(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    parameter: usize,
    batch: &opnca_types::BatchInput,
) {
    let plan = full_plan();
    let ref_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let tensor_engine = TensorEngine::new(NdarrayBackend);

    let ref_res = execute_reference_plan(&ref_engine, batch, &plan, "ref").unwrap();
    let ten_res = execute_tensor_plan(&tensor_engine, batch, &plan).unwrap();
    assert_equivalence(&ref_res, &ten_res);

    group.bench_with_input(
        BenchmarkId::new("reference:rolling", parameter),
        batch,
        |b, batch| b.iter(|| execute_reference_plan(&ref_engine, batch, &plan, "ref").unwrap()),
    );

    // Eager control executing separate eager passes
    group.bench_with_input(
        BenchmarkId::new("tensor:eager", parameter),
        batch,
        |b, batch| {
            b.iter(|| {
                let exp = tensor_engine
                    .compute_exposure_metrics_eager(batch, &plan.integration)
                    .unwrap();
                let term = tensor_engine
                    .compute_terminal_metrics_eager(batch, &plan.integration, &plan.terminal)
                    .unwrap();
                let dose = tensor_engine
                    .compute_dose_metrics(batch, &plan.integration, &plan.terminal, &plan.route)
                    .unwrap();
                (exp, term, dose)
            })
        },
    );

    // Planned fused tensor graph
    group.bench_with_input(
        BenchmarkId::new("tensor:fused_graph", parameter),
        batch,
        |b, batch| b.iter(|| execute_tensor_plan(&tensor_engine, batch, &plan).unwrap()),
    );
}

fn bench_full_panel(c: &mut Criterion) {
    let mut by_profiles = c.benchmark_group("full_panel_by_profiles_t24");
    for &n_profiles in &[8usize, 32, 128, 512, 2048] {
        let batch = synthetic_batch(n_profiles, 24);
        add_full_panel_conditions(&mut by_profiles, n_profiles, &batch);
    }
    by_profiles.finish();

    let mut by_time = c.benchmark_group("full_panel_by_time_n128");
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = synthetic_batch(128, n_time);
        add_full_panel_conditions(&mut by_time, n_time, &batch);
    }
    by_time.finish();
}

criterion_group!(benches, bench_full_panel);
criterion_main!(benches);
