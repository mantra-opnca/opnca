use std::path::Path;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::MetricId;

use opnca_io::input::{self, CsvColumns};
use opnca_io::output;
use opnca_io::{gather, metric_id};

use crate::cli::{
    BlqChoice, CalculateArgs, CompatibilityChoice, EngineChoice, IntegrationChoice,
    MissingnessChoice,
};

pub fn run(args: CalculateArgs) -> Result<(), String> {
    let metrics: Vec<MetricId> = args
        .metrics
        .iter()
        .map(|token| {
            metric_id::parse(token)
                .filter(|&m| metric_id::is_supported(m))
                .ok_or_else(|| {
                    format!(
                        "unrecognized or not-yet-computed metric {token:?} \
                         (not yet computed by either engine this phase, omit it from --metrics)"
                    )
                })
        })
        .collect::<Result<_, _>>()?;

    let (integration, terminal, route, blq, missingness) = if let Some(config_path) = &args.config {
        let config = input::load_config(config_path).map_err(|e| e.to_string())?;
        (
            config.integration.to_policy().map_err(|e| e.to_string())?,
            config.terminal.to_policy().map_err(|e| e.to_string())?,
            config.route.map(|r| r.to_policy()).unwrap_or(RoutePolicy {
                require_identifiable_systemic_volume: true,
            }),
            config
                .blq
                .map(|b| b.to_policy())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(default_blq_policy()),
            config
                .missingness
                .map(|m| m.to_policy())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(MissingnessPolicy::ExcludeAndBridge),
        )
    } else {
        (
            IntegrationPolicy {
                method: match args.integration {
                    IntegrationChoice::Linear => IntegrationMethod::Linear,
                    IntegrationChoice::LogDown => IntegrationMethod::LogDown,
                    IntegrationChoice::LinearUpLogDown => IntegrationMethod::LinearUpLogDown,
                },
                bridge_missing: true,
                actual_time_required: true,
            },
            TerminalSelectionPolicy {
                min_points: args.terminal_min_points,
                adjusted_r2_tolerance: args.terminal_adjusted_r2_tolerance,
                exclude_tmax: args.terminal_exclude_tmax,
                require_positive_lambda: args.terminal_require_positive_lambda,
                min_adjusted_r2: args.terminal_min_r2_adjusted,
                min_half_life_span: args.terminal_min_half_life_span,
                max_auc_extrapolated_pct: args.terminal_max_auc_extrapolated_pct,
                estimator: TerminalEstimator::Ols,
                compatibility: match args.terminal_compatibility {
                    CompatibilityChoice::Pknca => CompatibilityMode::Pknca,
                    CompatibilityChoice::SignFirst => CompatibilityMode::SignFirst,
                },
            },
            RoutePolicy {
                require_identifiable_systemic_volume: args
                    .route_require_identifiable_systemic_volume,
            },
            BlqPolicy {
                predose: blq_choice(args.blq_predose),
                postdose: blq_choice(args.blq_postdose),
                terminal: blq_choice(args.blq_terminal),
            },
            match args.missingness {
                MissingnessChoice::ExcludeAndBridge => MissingnessPolicy::ExcludeAndBridge,
                MissingnessChoice::ExcludeNoBridge => MissingnessPolicy::ExcludeNoBridge,
            },
        )
    };

    let columns = CsvColumns {
        id: args.id_col.clone(),
        actual_time: args.time_col.clone(),
        nominal_time: args.nominal_time_col.clone(),
        concentration: args.conc_col.clone(),
        dose: args.dose_col.clone(),
        route: args.route_col.clone(),
        lloq: args.lloq_col.clone(),
        blq: args.blq_col.clone(),
        missing: args.missing_col.clone(),
        excluded: args.excluded_col.clone(),
    };
    let raw = input::read_csv(&args.input, &columns).map_err(|e| e.to_string())?;
    let batch = input::batch_from_columns(&raw).map_err(|e| e.to_string())?;

    let (results, engine_label) = match args.engine {
        EngineChoice::Tensor => {
            let engine = TensorEngine::new(NdarrayBackend);
            let r = gather::gather_tensor(
                &engine,
                &batch,
                &metrics,
                &integration,
                &terminal,
                &route,
                &blq,
                missingness,
            )
            .map_err(|e| e.to_string())?;
            (r, "tensor".to_string())
        }
        EngineChoice::Reference => {
            let mode = match args.reference_terminal {
                crate::cli::ReferenceTerminalChoice::Refit => {
                    ReferenceTerminalMode::RefitEachSuffix
                }
                crate::cli::ReferenceTerminalChoice::Rolling => {
                    ReferenceTerminalMode::RollingSufficientStatistics
                }
            };
            let label = match mode {
                ReferenceTerminalMode::RefitEachSuffix => "reference:refit",
                ReferenceTerminalMode::RollingSufficientStatistics => "reference:rolling",
            };
            let engine = ReferenceEngine::new(mode);
            let r = gather::gather_reference(
                &engine,
                &batch,
                &metrics,
                &integration,
                &terminal,
                &route,
                &blq,
                missingness,
                label,
            )
            .map_err(|e| e.to_string())?;
            (r, label.to_string())
        }
    };

    let profile_ids: Vec<String> = batch
        .metadata
        .profile_ids
        .iter()
        .map(|p| p.0.clone())
        .collect();
    let envelope = output::to_envelope(&profile_ids, &results, &engine_label);

    let format = match &args.format {
        Some(f) => f.clone(),
        None => output::infer_format(&args.output)
            .map_err(|e| e.to_string())?
            .to_string(),
    };
    match format.as_str() {
        "csv" => output::write_csv(&args.output, &envelope).map_err(|e| e.to_string())?,
        "json" => output::write_json(&args.output, &envelope).map_err(|e| e.to_string())?,
        other => {
            return Err(format!(
                "unrecognized --format {other:?} (expected csv or json)"
            ))
        }
    }

    if let Some(diag_path) = &args.diagnostics {
        write_diagnostics(
            diag_path,
            &args,
            &batch,
            &integration,
            &terminal,
            &route,
            &blq,
            missingness,
        )?;
    }

    println!(
        "wrote {} profile(s) x {} metric(s) to {}",
        profile_ids.len(),
        metrics.len(),
        args.output.display()
    );
    Ok(())
}

fn blq_choice(choice: BlqChoice) -> BlqSubstitution {
    match choice {
        BlqChoice::Exclude => BlqSubstitution::Exclude,
        BlqChoice::Zero => BlqSubstitution::Zero,
        BlqChoice::HalfLloq => BlqSubstitution::HalfLloq,
        BlqChoice::LloqOverSqrt2 => BlqSubstitution::LloqOverSqrt2,
    }
}

fn default_blq_policy() -> BlqPolicy {
    BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    }
}

/// `--diagnostics`: one JSON array entry per profile with the selected terminal
/// candidate's points/slope/adjusted-R²/extrapolated-% (spec §13.7) — reuses the same
/// terminal computation `calculate` already ran, not a re-executed separate algorithm.
#[allow(clippy::too_many_arguments)]
fn write_diagnostics(
    path: &Path,
    args: &CalculateArgs,
    batch: &opnca_types::BatchInput,
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    _route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> Result<(), String> {
    let n_profiles = batch.metadata.profile_ids.len();
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let mut entries = Vec::with_capacity(n_profiles);

    match args.engine {
        EngineChoice::Tensor => {
            let engine = TensorEngine::new(NdarrayBackend);
            let prepared = engine.apply_conventional_policies(batch, blq, missingness)?;
            let batch = &prepared.batch;
            let term = engine
                .compute_terminal_metrics(batch, integration, terminal)
                .map_err(|e| e.to_string())?;
            for i in 0..n_profiles {
                entries.push(serde_json::json!({
                    "profile_id": batch.metadata.profile_ids[i].0,
                    "selected": term.selected[[i, 0]],
                    "n_points": term.n_points[[i, 0]],
                    "lambda_z": term.lambda_z[[i, 0]],
                    "half_life": term.half_life[[i, 0]],
                    "start_time": term.start_time[[i, 0]],
                    "terminal_span": term.terminal_span[[i, 0]],
                    "n_half_lives": term.n_half_lives[[i, 0]],
                    "pct_auc_extrapolated_obs": term.pct_auc_extrapolated_obs[[i, 0]],
                }));
            }
        }
        EngineChoice::Reference => {
            let mode = match args.reference_terminal {
                crate::cli::ReferenceTerminalChoice::Refit => {
                    ReferenceTerminalMode::RefitEachSuffix
                }
                crate::cli::ReferenceTerminalChoice::Rolling => {
                    ReferenceTerminalMode::RollingSufficientStatistics
                }
            };
            let engine = ReferenceEngine::new(mode);
            let prepared = engine.apply_conventional_policies(batch, blq, missingness)?;
            let batch = &prepared.batch;
            let term = engine.compute_terminal(batch, integration, terminal);
            for (i, t) in term.iter().enumerate() {
                match t {
                    Some(t) => entries.push(serde_json::json!({
                        "profile_id": batch.metadata.profile_ids[i].0,
                        "selected": true,
                        "n_points": t.n_points,
                        "lambda_z": t.lambda_z,
                        "adjusted_r2": t.adjusted_r2,
                        "half_life": t.half_life,
                        "start_time": t.start_time,
                        "terminal_span": t.terminal_span,
                        "n_half_lives": t.n_half_lives,
                        "pct_auc_extrapolated_obs": t.pct_auc_extrapolated_obs,
                    })),
                    None => entries.push(serde_json::json!({
                        "profile_id": batch.metadata.profile_ids[i].0,
                        "selected": false,
                    })),
                }
            }
        }
    }

    let json = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())?;
    Ok(())
}
