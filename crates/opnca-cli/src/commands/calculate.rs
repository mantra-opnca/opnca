use std::path::Path;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_likelihood::{CensoredTerminalConfig, LikelihoodCriterion, MultipleImputationConfig};
use opnca_policy::{
    AumcLinearRule, BlqPolicy, BlqSubstitution, CompatibilityMode, ExposureSpec, IntegrationMethod,
    IntegrationPolicy, MemoryPolicy, MissingnessPolicy, RoutePolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::MetricId;

use opnca_io::input::{self, CsvColumns};
use opnca_io::output;
use opnca_io::{gather, metric_id};

use crate::cli::{
    AumcLinearRuleChoice, BlqAnalysisChoice, BlqChoice, CalculateArgs, CompatibilityChoice,
    EngineChoice, IntegrationChoice, LikelihoodCriterionChoice, MissingnessChoice,
};

/// Distinct ids in order of first appearance, in time linear in the number of rows.
fn first_seen_ids(ids: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for id in ids {
        if seen.insert(id.as_str()) {
            out.push(id.clone());
        }
    }
    out
}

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

    let (integration, terminal, route, blq, missingness, censored, imputation, memory_policy) =
        if let Some(config_path) = &args.config {
            let config = input::load_config(config_path).map_err(|e| e.to_string())?;
            let multiple_imputation = config
                .missingness
                .as_ref()
                .is_some_and(|section| section.policy == "multiple-imputation");
            let imputation = if multiple_imputation {
                Some(
                    config
                        .imputation
                        .as_ref()
                        .ok_or("[missingness].policy = \"multiple-imputation\" requires an [imputation] section")?
                        .to_policy()
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            let censored = if multiple_imputation {
                None
            } else {
                config
                    .censored
                    .as_ref()
                    .map(|section| section.to_policy())
                    .transpose()
                    .map_err(|e| e.to_string())?
            };
            (
                config.integration.to_policy().map_err(|e| e.to_string())?,
                config.terminal.to_policy().map_err(|e| e.to_string())?,
                config
                    .route
                    .as_ref()
                    .map(|r| r.to_policy())
                    .unwrap_or(RoutePolicy {
                        require_identifiable_systemic_volume: true,
                    }),
                config
                    .blq
                    .as_ref()
                    .map(|b| b.to_policy())
                    .transpose()
                    .map_err(|e| e.to_string())?
                    .unwrap_or(default_blq_policy()),
                config
                    .missingness
                    .as_ref()
                    .map(|m| m.to_policy())
                    .transpose()
                    .map_err(|e| e.to_string())?
                    .unwrap_or(MissingnessPolicy::ExcludeAndBridge),
                censored,
                imputation,
                config
                    .memory
                    .as_ref()
                    .map(|m| m.to_policy())
                    .unwrap_or_else(|| {
                        let max_bytes = match args.max_memory_mb {
                            Some(mb) if mb > 0.0 && mb.is_finite() => {
                                Some((mb * 1024.0 * 1024.0) as usize)
                            }
                            Some(_) => None,
                            None => Some(512 * 1024 * 1024),
                        };
                        MemoryPolicy {
                            max_memory_bytes: max_bytes,
                            profile_chunk_size: args.chunk_size,
                        }
                    }),
            )
        } else {
            let multiple_imputation =
                matches!(args.missingness, MissingnessChoice::MultipleImputation);
            let censored = if multiple_imputation {
                None
            } else {
                match args.blq_policy {
                    BlqAnalysisChoice::Conventional => None,
                    BlqAnalysisChoice::CensoredLognormal => {
                        let defaults = CensoredTerminalConfig::default();
                        let criterion = match args.censored_criterion {
                            LikelihoodCriterionChoice::Aic => LikelihoodCriterion::Aic,
                            LikelihoodCriterionChoice::Aicc => LikelihoodCriterion::Aicc,
                            LikelihoodCriterionChoice::Bic => LikelihoodCriterion::Bic,
                        };
                        let config = CensoredTerminalConfig {
                            optimizer: opnca_likelihood::BoundedOptimizerConfig {
                                max_iterations: args.censored_max_iterations,
                                ..defaults.optimizer
                            },
                            shortlist_size: args.censored_shortlist_size,
                            tile_size: args.censored_tile_size,
                            min_observed: args.censored_min_observed,
                            exclude_tmax: args.terminal_exclude_tmax,
                            criterion,
                            ..defaults
                        };
                        Some(gather::CensoredOutputPolicy {
                            config,
                            include_observed_only: args.include_observed_only,
                        })
                    }
                }
            };
            let imputation = multiple_imputation.then(|| {
                let defaults = MultipleImputationConfig::default();
                gather::ImputationOutputPolicy {
                    config: MultipleImputationConfig {
                        replicates: args.imputation_replicates,
                        seed: args.imputation_seed,
                        replicate_tile_size: args.imputation_tile_size,
                        sensitivity_shifts: args.imputation_sensitivity_shifts.clone(),
                        optimizer: opnca_likelihood::BoundedOptimizerConfig {
                            max_iterations: args.imputation_max_iterations,
                            ..defaults.optimizer
                        },
                    },
                    include_observed_only: args.include_observed_only,
                    impute_blq: args.blq_policy == BlqAnalysisChoice::CensoredLognormal,
                }
            });
            (
                IntegrationPolicy {
                    method: match args.integration {
                        IntegrationChoice::Linear => IntegrationMethod::Linear,
                        IntegrationChoice::LogDown => IntegrationMethod::LogDown,
                        IntegrationChoice::LinearUpLogDown => IntegrationMethod::LinearUpLogDown,
                    },
                    bridge_missing: true,
                    actual_time_required: true,
                    aumc_linear_rule: match args.aumc_linear_rule {
                        AumcLinearRuleChoice::TrapezoidOnMoment => {
                            AumcLinearRule::TrapezoidOnMoment
                        }
                        AumcLinearRuleChoice::ExactPiecewiseLinear => {
                            AumcLinearRule::ExactPiecewiseLinear
                        }
                    },
                    iv_bolus_c0: args.iv_bolus_c0.to_policy(),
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
                    MissingnessChoice::MultipleImputation => MissingnessPolicy::ExcludeAndBridge,
                },
                censored,
                imputation,
                {
                    let max_bytes = match args.max_memory_mb {
                        Some(mb) if mb > 0.0 && mb.is_finite() => {
                            Some((mb * 1024.0 * 1024.0) as usize)
                        }
                        Some(_) => None,
                        None => Some(512 * 1024 * 1024),
                    };
                    MemoryPolicy {
                        max_memory_bytes: max_bytes,
                        profile_chunk_size: args.chunk_size,
                    }
                },
            )
        };

    if (censored.is_some() || imputation.is_some()) && args.engine == EngineChoice::Reference {
        return Err(
            "censored-lognormal and multiple-imputation analyses are tensor production modes; use --engine tensor (reference model fits remain validation controls)"
                .into(),
        );
    }

    if args.exposure_engine != crate::cli::ExposureEngineChoice::Fused {
        let name = match args.exposure_engine {
            crate::cli::ExposureEngineChoice::Apso => "apso",
            _ => "blocked",
        };
        if args.engine == EngineChoice::Reference {
            return Err(format!(
                "--exposure-engine {name} only applies to --engine tensor (the reference engine has its own independent exposure implementation)"
            ));
        }
        if censored.is_some() || imputation.is_some() {
            return Err(format!(
                "--exposure-engine {name} is not yet wired into the censored-lognormal or multiple-imputation gather paths; use --exposure-engine fused (the default) with these modes"
            ));
        }
    }

    let columns = CsvColumns {
        id: args.id_col.clone(),
        actual_time: args.time_col.clone(),
        nominal_time: args.nominal_time_col.clone(),
        concentration: args.conc_col.clone(),
        dose: args.dose_col.clone(),
        route: args.route_col.clone(),
        infusion_duration: None,
        lloq: args.lloq_col.clone(),
        blq: args.blq_col.clone(),
        missing: args.missing_col.clone(),
        excluded: args.excluded_col.clone(),
        interval: args.interval_col.clone(),
    };
    let mut raw = input::read_csv(&args.input, &columns).map_err(|e| e.to_string())?;
    if let Some(tau) = args.tau {
        if !(tau.is_finite() && tau > 0.0) {
            return Err("--tau must be a positive, finite dosing interval".into());
        }
        raw.interval = Some(vec![tau; raw.ids.len()]);
    }

    let (results, engine_label) = match args.engine {
        EngineChoice::Tensor => {
            let engine = TensorEngine::new(NdarrayBackend);
            let r = match (&imputation, &censored) {
                (Some(policy), _) => gather::gather_tensor_imputed_chunked(
                    &engine,
                    &raw,
                    &metrics,
                    &integration,
                    &terminal,
                    &route,
                    &blq,
                    missingness,
                    policy,
                    &memory_policy,
                ),
                (None, Some(policy)) => gather::gather_tensor_censored_chunked(
                    &engine,
                    &raw,
                    &metrics,
                    &integration,
                    &terminal,
                    &route,
                    &blq,
                    missingness,
                    policy,
                    &memory_policy,
                ),
                (None, None) => {
                    let exposure_strategy = match args.exposure_engine {
                        crate::cli::ExposureEngineChoice::Fused => {
                            opnca_policy::ExposureStrategy::Fused
                        }
                        crate::cli::ExposureEngineChoice::Apso => {
                            opnca_policy::ExposureStrategy::Apso
                        }
                        crate::cli::ExposureEngineChoice::Blocked => {
                            opnca_policy::ExposureStrategy::Blocked
                        }
                    };
                    gather::gather_tensor_chunked_with_strategy(
                        &engine,
                        &raw,
                        &metrics,
                        &integration,
                        &terminal,
                        &route,
                        &blq,
                        missingness,
                        &memory_policy,
                        exposure_strategy,
                    )
                }
            }
            .map_err(|e| e.to_string())?;
            let label = if imputation.is_some() {
                "tensor+multiple-imputation".to_string()
            } else if censored.is_some() {
                "tensor+censored-lognormal".to_string()
            } else if args.exposure_engine == crate::cli::ExposureEngineChoice::Apso {
                "tensor+exposure-apso".to_string()
            } else if args.exposure_engine == crate::cli::ExposureEngineChoice::Blocked {
                "tensor+exposure-blocked".to_string()
            } else {
                "tensor".to_string()
            };
            (r, label)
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
            let r = gather::gather_reference_chunked(
                &engine,
                &raw,
                &metrics,
                &integration,
                &terminal,
                &route,
                &blq,
                missingness,
                label,
                &memory_policy,
            )
            .map_err(|e| e.to_string())?;
            (r, label.to_string())
        }
    };

    let profile_ids = first_seen_ids(&raw.ids);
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
        let diag_batch = input::batch_from_columns(&raw).map_err(|e| e.to_string())?;
        write_diagnostics(
            diag_path,
            &args,
            &diag_batch,
            &integration,
            &terminal,
            &route,
            &blq,
            missingness,
            censored.as_ref(),
            imputation.as_ref(),
        )?;
    }

    let missing_leading = output::leading_area_missing_profiles(&profile_ids, &results);
    if !missing_leading.is_empty() {
        eprintln!(
            "warning: {} IV-bolus profile(s) have no sample at the dose time and the area from the \
             dose time to the first sample was not added (flag leading_area_missing; AUC-derived \
             metrics are biased low, CL/Vz/Vss high): {}. Use --iv-bolus-c0 back-extrapolate or add a \
             t = 0 row.",
            missing_leading.len(),
            missing_leading.join(", ")
        );
    }

    println!(
        "wrote {} profile(s), {} requested metric(s), {} result variant row(s) to {}",
        profile_ids.len(),
        metrics.len(),
        results.iter().map(Vec::len).sum::<usize>(),
        args.output.display()
    );
    Ok(())
}

pub(crate) fn blq_choice(choice: BlqChoice) -> BlqSubstitution {
    match choice {
        BlqChoice::Exclude => BlqSubstitution::Exclude,
        BlqChoice::Zero => BlqSubstitution::Zero,
        BlqChoice::HalfLloq => BlqSubstitution::HalfLloq,
        BlqChoice::LloqOverSqrt2 => BlqSubstitution::LloqOverSqrt2,
    }
}

/// Builds the exposure policy bundle for analyses that share `calculate`'s exposure path
/// (`bioequivalence`, `outliers`). Multiple imputation is a model-assisted estimand and is
/// not available there.
pub(crate) fn exposure_spec(opts: &crate::cli::ExposureOptions) -> Result<ExposureSpec, String> {
    let missingness = match opts.missingness {
        MissingnessChoice::ExcludeAndBridge => MissingnessPolicy::ExcludeAndBridge,
        MissingnessChoice::ExcludeNoBridge => MissingnessPolicy::ExcludeNoBridge,
        MissingnessChoice::MultipleImputation => {
            return Err(
                "--missing-policy multiple-imputation is a model-assisted estimand and \
                        is only available for `calculate`"
                    .into(),
            )
        }
    };
    Ok(ExposureSpec {
        integration: IntegrationPolicy {
            method: match opts.integration {
                IntegrationChoice::Linear => IntegrationMethod::Linear,
                IntegrationChoice::LogDown => IntegrationMethod::LogDown,
                IntegrationChoice::LinearUpLogDown => IntegrationMethod::LinearUpLogDown,
            },
            iv_bolus_c0: opts.iv_bolus_c0.to_policy(),
            ..IntegrationPolicy::default()
        },
        blq: BlqPolicy {
            predose: blq_choice(opts.blq_predose),
            postdose: blq_choice(opts.blq_postdose),
            terminal: blq_choice(opts.blq_terminal),
        },
        missingness,
    })
}

pub(crate) fn default_blq_policy() -> BlqPolicy {
    BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    }
}

/// `--diagnostics`: terminal selection details for conventional/censored analyses, or
/// fitted occasion/model/axis details for multiple imputation (spec §13.7).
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
    censored: Option<&gather::CensoredOutputPolicy>,
    imputation: Option<&gather::ImputationOutputPolicy>,
) -> Result<(), String> {
    let n_profiles = batch.metadata.profile_ids.len();
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let mut entries = Vec::with_capacity(n_profiles);

    match args.engine {
        EngineChoice::Tensor => {
            if let Some(policy) = imputation {
                let engine = TensorEngine::new(NdarrayBackend);
                let prepared = engine.apply_conventional_policies(batch, blq, missingness)?;
                let model_batch = if policy.impute_blq {
                    batch
                } else {
                    &prepared.batch
                };
                let model =
                    opnca_likelihood::fit_occasion_imputation_model(model_batch, &policy.config)
                        .map_err(|e| e.to_string())?;
                for (time, &required) in model.required_occasion.iter().enumerate() {
                    if !required {
                        continue;
                    }
                    entries.push(serde_json::json!({
                        "nominal_occasion_index": time,
                        "model": "occasion-lognormal",
                        "mean_log_concentration": model.fit.parameters.mean[[0, time]],
                        "sigma_log_concentration": model.fit.parameters.sigma[[0, time]],
                        "observed_count": model.fit.likelihood.observed_count[[0, time]],
                        "blq_count": model.fit.likelihood.blq_count[[0, time]],
                        "converged": model.fit.diagnostics.converged[[0, time]],
                        "iterations": model.fit.diagnostics.iterations[[0, time]],
                        "projected_gradient_norm": model.fit.diagnostics.projected_gradient_norm[[0, time]],
                        "boundary_limited": model.fit.diagnostics.boundary_limited[[0, time]],
                        "separation": model.fit.diagnostics.separation[[0, time]],
                        "replicates": policy.config.replicates,
                        "replicate_tile_size": policy.config.replicate_tile_size,
                        "seed": policy.config.seed,
                        "sensitivity_shifts_log": policy.config.sensitivity_shifts,
                        "impute_blq": policy.impute_blq,
                    }));
                }
            } else if let Some(policy) = censored {
                let fit = opnca_likelihood::fit_censored_terminal_candidates(batch, &policy.config)
                    .map_err(|e| e.to_string())?;
                for i in 0..n_profiles {
                    let mut candidates = Vec::new();
                    for slot in 0..policy.config.shortlist_size {
                        if fit.prescreen.start_index[[i, slot]] < 0 {
                            continue;
                        }
                        candidates.push(serde_json::json!({
                            "slot": slot,
                            "start_index": fit.prescreen.start_index[[i, slot]],
                            "ols_adjusted_r2": fit.prescreen.adjusted_r2[[i, slot]],
                            "observed_count": fit.observed_count[[i, slot]],
                            "blq_count": fit.blq_count[[i, slot]],
                            "lambda_z": -fit.slope[[i, slot]],
                            "sigma": fit.sigma[[i, slot]],
                            "log_likelihood": fit.log_likelihood[[i, slot]],
                            "criterion_value": fit.criterion_value[[i, slot]],
                            "converged": fit.diagnostics.converged[[i, slot]],
                            "iterations": fit.diagnostics.iterations[[i, slot]],
                            "projected_gradient_norm": fit.diagnostics.projected_gradient_norm[[i, slot]],
                            "boundary_limited": fit.diagnostics.boundary_limited[[i, slot]],
                            "separation": fit.diagnostics.separation[[i, slot]],
                            "insufficient_quantifiable_information": fit.diagnostics.insufficient_quantifiable_information[[i, slot]],
                            "selected": fit.selected_slot[[i, 0]] == slot as i64,
                        }));
                    }
                    entries.push(serde_json::json!({
                        "profile_id": batch.metadata.profile_ids[i].0,
                        "model": "terminal-lognormal-tobit",
                        "censoring_assumption": "independent left-censored normal residuals on log concentration at the reported per-cell LLOQ",
                        "selected_slot": fit.selected_slot[[i, 0]],
                        "selected_start_index": fit.selected_start_index[[i, 0]],
                        "candidates": candidates,
                    }));
                }
            } else {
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

#[cfg(test)]
mod first_seen_ids_tests {
    use super::first_seen_ids;

    #[test]
    fn keeps_first_appearance_order_with_interleaved_repeats() {
        let ids: Vec<String> = ["b", "a", "b", "c", "a", "c", "d"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(first_seen_ids(&ids), ["b", "a", "c", "d"]);
    }

    #[test]
    fn handles_many_profiles() {
        let ids: Vec<String> = (0..20_000)
            .flat_map(|p| (0..11).map(move |_| format!("S{p}")))
            .collect();
        let out = first_seen_ids(&ids);
        assert_eq!(out.len(), 20_000);
        assert_eq!(out[0], "S0");
        assert_eq!(out[19_999], "S19999");
    }
}
