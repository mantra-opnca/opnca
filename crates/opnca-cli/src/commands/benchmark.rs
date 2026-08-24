//! `opnca benchmark` (spec §13.4): a lightweight, explicit-control wall-clock harness.
//! This is deliberately *not* a Criterion replacement — `benches/` (run via `cargo
//! bench`) remains the source of the rigorous statistical claims in
//! `benches/README.md`. This command exists so `--engines`/`--threads`/`--profiles`/
//! `--samples` are explicit per the issue's gate language, not to re-derive those
//! numbers more rigorously.

use std::time::Instant;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::BatchInput;

use opnca_io::input::synthetic_batch;

use crate::cli::BenchmarkArgs;

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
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

fn time_it<F: FnMut()>(iterations: usize, mut f: F) -> f64 {
    // 3 warmup iterations, matching the Criterion-suite convention noted in
    // benches/README.md, then the mean over `iterations` timed runs.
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
                if suite != "terminal" {
                    eprintln!(
                        "warning: --suite {suite:?} is not implemented this phase (only \
                         \"terminal\" is); skipping"
                    );
                    continue;
                }
                for condition in &conditions {
                    let mean_ms = run_terminal_condition(condition, &batch, args.iterations);
                    println!(
                        "{suite:<10} {condition:<20} profiles={n_profiles:<6} samples={n_time:<6} \
                         mean={mean_ms:.4}ms"
                    );
                    rows.push(serde_json::json!({
                        "suite": suite,
                        "condition": condition,
                        "profiles": n_profiles,
                        "samples": n_time,
                        "iterations": args.iterations,
                        "mean_ms": mean_ms,
                    }));
                }
            }
        }
    }

    if let Some(path) = &args.report {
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
