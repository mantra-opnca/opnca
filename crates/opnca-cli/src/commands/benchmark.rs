//! `opnca benchmark` (spec §12.3, §13.4, Phase 10 / Issue #11 deliverable).
//!
//! A lightweight, explicit-control wall-clock benchmark harness and report generator.
//! Supports:
//! - Suites: `terminal`, `exposure`, `full_panel`, `layouts`
//! - Conditions: `tensor`, `reference:rolling`, `reference:refit`, `layout:time_major`, `layout:blocked_aosoa`
//! - Profiling across configurable profile counts and time points.
//! - Emitting structured machine-readable reports (`opnca-benchmark-report/v1`).

use std::time::Instant;

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_backend_ndarray::layout::{
    exposure_metrics_blocked_aosoa, exposure_metrics_time_major, to_blocked_aosoa,
    to_blocked_aosoa_bool, to_time_major, to_time_major_bool,
};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_metric_graph::execute::{execute_reference_plan, execute_tensor_plan};
use opnca_policy::{
    AumcLinearRule, BlqPolicy, BlqSubstitution, CompatibilityMode, DiagnosticPolicy, ExecutionPlan,
    IntegrationMethod, IntegrationPolicy, IntervalPolicy, MissingnessPolicy, NumericalPolicy,
    OutOfSupportPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BatchInput, MetricId};

use opnca_io::input::synthetic_batch;

use crate::cli::BenchmarkArgs;

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn terminal_policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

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

fn time_it<F: FnMut()>(iterations: usize, mut f: F) -> f64 {
    for _ in 0..3 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    start.elapsed().as_secs_f64() * 1000.0 / iterations as f64
}

fn run_terminal_condition(condition: &str, batch: &BatchInput, iterations: usize) -> f64 {
    let integration = integration_policy();
    let terminal = terminal_policy();
    match condition {
        "tensor" => {
            let engine = TensorEngine::new(NdarrayBackend);
            time_it(iterations, || {
                engine
                    .compute_terminal_metrics(batch, &integration, &terminal)
                    .unwrap();
            })
        }
        "reference:refit" => {
            let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
            time_it(iterations, || {
                engine.compute_terminal(batch, &integration, &terminal);
            })
        }
        "reference:rolling" => {
            let engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
            time_it(iterations, || {
                engine.compute_terminal(batch, &integration, &terminal);
            })
        }
        other => panic!("unknown condition {other}"),
    }
}

fn run_exposure_condition(condition: &str, batch: &BatchInput, iterations: usize) -> f64 {
    let integration = integration_policy();
    match condition {
        "tensor" => {
            let engine = TensorEngine::new(NdarrayBackend);
            time_it(iterations, || {
                engine
                    .compute_exposure_metrics(batch, &integration)
                    .unwrap();
            })
        }
        "reference:rolling" | "reference" => {
            let engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
            time_it(iterations, || {
                engine.compute_exposure_metrics(batch);
            })
        }
        other => panic!("unknown condition {other}"),
    }
}

fn run_full_panel_condition(condition: &str, batch: &BatchInput, iterations: usize) -> f64 {
    let plan = full_plan();
    match condition {
        "tensor" => {
            let engine = TensorEngine::new(NdarrayBackend);
            time_it(iterations, || {
                execute_tensor_plan(&engine, batch, &plan).unwrap();
            })
        }
        "reference:rolling" | "reference" => {
            let engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
            time_it(iterations, || {
                execute_reference_plan(&engine, batch, &plan, "ref").unwrap();
            })
        }
        other => panic!("unknown condition {other}"),
    }
}

fn run_layout_condition(condition: &str, batch: &BatchInput, iterations: usize) -> f64 {
    let usable = Array2::from_elem(batch.actual_time.dim(), true);
    let barrier = Array2::from_elem(batch.actual_time.dim(), false);
    match condition {
        "layout:profile_major" => {
            let backend = NdarrayBackend;
            time_it(iterations, || {
                backend
                    .exposure_metrics(
                        &batch.actual_time,
                        &batch.concentration,
                        &usable,
                        &barrier,
                        AumcLinearRule::default(),
                    )
                    .unwrap();
            })
        }
        "layout:time_major" => {
            let time_tm = to_time_major(&batch.actual_time);
            let conc_tm = to_time_major(&batch.concentration);
            let usable_tm = to_time_major_bool(&usable);
            let barrier_tm = to_time_major_bool(&barrier);
            time_it(iterations, || {
                exposure_metrics_time_major(
                    &time_tm,
                    &conc_tm,
                    &usable_tm,
                    &barrier_tm,
                    AumcLinearRule::default(),
                )
                .unwrap();
            })
        }
        "layout:blocked_aosoa" => {
            let (time_b, orig_n) = to_blocked_aosoa::<8>(&batch.actual_time);
            let (conc_b, _) = to_blocked_aosoa::<8>(&batch.concentration);
            let (usable_b, _) = to_blocked_aosoa_bool::<8>(&usable);
            let (barrier_b, _) = to_blocked_aosoa_bool::<8>(&barrier);
            time_it(iterations, || {
                exposure_metrics_blocked_aosoa::<8>(
                    &time_b,
                    &conc_b,
                    &usable_b,
                    &barrier_b,
                    orig_n,
                    AumcLinearRule::default(),
                )
                .unwrap();
            })
        }
        other => panic!("unknown condition {other}"),
    }
}

pub fn run(args: BenchmarkArgs) -> Result<(), String> {
    if args.threads != 1 {
        eprintln!(
            "warning: --threads {} requested, but neither engine spawns worker threads \
             (spec §12.2's fairness invariant is satisfied trivially at any --threads value \
             this phase; the flag is accepted for forward compatibility)",
            args.threads
        );
    }

    let mut conditions: Vec<String> = Vec::new();
    if args.engines.iter().any(|e| e == "tensor") {
        conditions.push("tensor".to_string());
    }
    if args.engines.iter().any(|e| e == "reference") {
        for mode in &args.reference_terminal {
            match mode.as_str() {
                "refit" => conditions.push("reference:refit".to_string()),
                "rolling" => conditions.push("reference:rolling".to_string()),
                other => return Err(format!("unknown --reference-terminal value {other:?}")),
            }
        }
    }

    let mut rows = Vec::new();
    for &n_profiles in &args.profiles {
        for &n_time in &args.samples {
            let batch = synthetic_batch(n_profiles, n_time);
            for suite in &args.suite {
                match suite.as_str() {
                    "terminal" => {
                        for condition in &conditions {
                            let mean_ms =
                                run_terminal_condition(condition, &batch, args.iterations);
                            let samples_per_sec = (n_profiles * n_time) as f64 / (mean_ms / 1000.0);
                            println!(
                                "{suite:<12} {condition:<22} profiles={n_profiles:<6} samples={n_time:<6} \
                                 mean={mean_ms:>8.4}ms ({samples_per_sec:>10.0} samples/s)"
                            );
                            rows.push(serde_json::json!({
                                "suite": suite,
                                "condition": condition,
                                "profiles": n_profiles,
                                "samples": n_time,
                                "iterations": args.iterations,
                                "mean_ms": mean_ms,
                                "samples_per_sec": samples_per_sec,
                            }));
                        }
                    }
                    "exposure" => {
                        for condition in &["tensor", "reference:rolling"] {
                            let mean_ms =
                                run_exposure_condition(condition, &batch, args.iterations);
                            let samples_per_sec = (n_profiles * n_time) as f64 / (mean_ms / 1000.0);
                            println!(
                                "{suite:<12} {condition:<22} profiles={n_profiles:<6} samples={n_time:<6} \
                                 mean={mean_ms:>8.4}ms ({samples_per_sec:>10.0} samples/s)"
                            );
                            rows.push(serde_json::json!({
                                "suite": suite,
                                "condition": condition,
                                "profiles": n_profiles,
                                "samples": n_time,
                                "iterations": args.iterations,
                                "mean_ms": mean_ms,
                                "samples_per_sec": samples_per_sec,
                            }));
                        }
                    }
                    "full_panel" => {
                        for condition in &["tensor", "reference:rolling"] {
                            let mean_ms =
                                run_full_panel_condition(condition, &batch, args.iterations);
                            let samples_per_sec = (n_profiles * n_time) as f64 / (mean_ms / 1000.0);
                            println!(
                                "{suite:<12} {condition:<22} profiles={n_profiles:<6} samples={n_time:<6} \
                                 mean={mean_ms:>8.4}ms ({samples_per_sec:>10.0} samples/s)"
                            );
                            rows.push(serde_json::json!({
                                "suite": suite,
                                "condition": condition,
                                "profiles": n_profiles,
                                "samples": n_time,
                                "iterations": args.iterations,
                                "mean_ms": mean_ms,
                                "samples_per_sec": samples_per_sec,
                            }));
                        }
                    }
                    "layouts" => {
                        for condition in &[
                            "layout:profile_major",
                            "layout:time_major",
                            "layout:blocked_aosoa",
                        ] {
                            let mean_ms = run_layout_condition(condition, &batch, args.iterations);
                            let samples_per_sec = (n_profiles * n_time) as f64 / (mean_ms / 1000.0);
                            println!(
                                "{suite:<12} {condition:<22} profiles={n_profiles:<6} samples={n_time:<6} \
                                 mean={mean_ms:>8.4}ms ({samples_per_sec:>10.0} samples/s)"
                            );
                            rows.push(serde_json::json!({
                                "suite": suite,
                                "condition": condition,
                                "profiles": n_profiles,
                                "samples": n_time,
                                "iterations": args.iterations,
                                "mean_ms": mean_ms,
                                "samples_per_sec": samples_per_sec,
                            }));
                        }
                    }
                    other => {
                        eprintln!("warning: unknown suite {other:?}; skipping");
                    }
                }
            }
        }
    }

    if let Some(path) = &args.report {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let report = serde_json::json!({
            "schema_version": "opnca-benchmark-report/v1",
            "threads": args.threads,
            "results": rows,
        });
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())?;
        println!("wrote report to {}", path.display());
    }

    Ok(())
}
