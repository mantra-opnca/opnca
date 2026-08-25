//! The presentation-boundary "gather" step spec §11.11 describes: call the engine's
//! independent per-surface methods, then assemble [`MetricResult`]s per profile,
//! filtered to the requested metric list.
//!
//! No `opnca-metric-graph` dependency-graph optimizer exists yet (deferred, spec §6.1,
//! §11.6 — not a Phase 6 gate requirement). Both [`gather_tensor`] and
//! [`gather_reference`] call every applicable engine method unconditionally (cheap per
//! Phase 5 — these are `O(N)` beyond the terminal scan) and filter down to
//! `metrics` only at final assembly.

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_likelihood::{
    build_imputation_tile, fit_censored_terminal_candidates, fit_occasion_imputation_model,
    CensoredTerminalConfig, LikelihoodCriterion, MultipleImputationConfig,
};
use opnca_policy::{
    BlqPolicy, IntegrationMethod, IntegrationPolicy, MissingnessPolicy, RoutePolicy,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::ReferenceEngine;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    BatchInput, Estimand, ImputationProvenance, MetricId, MetricProvenance, MetricResult,
    ModelProvenance, ObservationProvenance, QualityFlag, ResultStatus,
};

use crate::error::GatherError;
use crate::metric_id;

/// Metrics gated on route/dose or urine-collection identifiability (spec §11.11:
/// `RouteMetricNotIdentifiable`/`UrineCollectionIncomplete`).
const URINE_GATED: &[MetricId] = &[
    MetricId::AmountExcreted,
    MetricId::FractionExcreted,
    MetricId::RenalClearance,
];

/// Explicit request for a second, censored-lognormal terminal estimand. Conventional
/// observed-only rows are retained by default and model-assisted rows are appended,
/// never silently substituted in place.
#[derive(Debug, Clone, Copy)]
pub struct CensoredOutputPolicy {
    pub config: CensoredTerminalConfig,
    pub include_observed_only: bool,
}

#[derive(Debug, Clone)]
pub struct ImputationOutputPolicy {
    pub config: MultipleImputationConfig,
    pub include_observed_only: bool,
    pub impute_blq: bool,
}

const CENSORED_TERMINAL_METRICS: &[MetricId] = &[
    MetricId::LambdaZ,
    MetricId::HalfLife,
    MetricId::AucInfObs,
    MetricId::AucInfPred,
    MetricId::PctAucExtrapolated,
    MetricId::AumcInfObs,
    MetricId::AumcInfPred,
    MetricId::TerminalSpan,
    MetricId::NumberTerminalHalfLives,
];

fn censored_terminal_metric(metric: MetricId) -> bool {
    CENSORED_TERMINAL_METRICS.contains(&metric)
}

fn check_supported(metrics: &[MetricId]) -> Result<(), GatherError> {
    for &m in metrics {
        if !metric_id::is_supported(m) {
            return Err(GatherError::UnsupportedMetric(m));
        }
    }
    Ok(())
}

fn ok_or_insufficient(value: f64) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if value.is_finite() {
        (Some(value), ResultStatus::Ok, Vec::new())
    } else {
        (None, ResultStatus::InsufficientData, Vec::new())
    }
}

fn ok_or_not_identifiable(
    value: f64,
    identifiable: bool,
    flag: QualityFlag,
) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if !identifiable {
        (None, ResultStatus::NotIdentifiable, vec![flag])
    } else {
        ok_or_insufficient(value)
    }
}

fn terminal_gated(selected: bool, value: f64) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if !selected {
        (
            None,
            ResultStatus::InsufficientData,
            vec![QualityFlag::TerminalInsufficientPoints],
        )
    } else {
        ok_or_insufficient(value)
    }
}

fn unavailable() -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    (None, ResultStatus::InsufficientData, Vec::new())
}

fn provenance(
    engine: &str,
    backend: &str,
    observations: Option<ObservationProvenance>,
) -> MetricProvenance {
    MetricProvenance {
        engine: engine.to_string(),
        backend: backend.to_string(),
        // Plan hashing is an `opnca-metric-graph`-era concept (spec §11.6) that
        // doesn't exist yet — left `None` rather than fabricated.
        plan_hash: None,
        observations,
        model: None,
        imputation: None,
    }
}

/// Compute [`MetricResult`]s for every profile in `batch` using the tensor engine.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    check_supported(metrics)?;
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let batch = &prepared.batch;
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let n_profiles = batch.concentration.dim().0;
    let backend_name = "ndarray-cpu";

    let simple = engine
        .compute_simple_metrics(batch)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let exposure = engine
        .compute_exposure_metrics(batch, integration)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let term = engine
        .compute_terminal_metrics(batch, integration, terminal)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let dose = engine
        .compute_dose_metrics(batch, integration, terminal, route)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let steady = if batch.metadata.interval_bounds.is_some() {
        Some(
            engine
                .compute_steady_state_metrics(batch, integration)
                .map_err(|e| GatherError::Backend(e.to_string()))?,
        )
    } else {
        None
    };
    let urine = if batch.metadata.urine.is_some() {
        Some(
            engine
                .compute_urine_metrics(batch, integration)
                .map_err(|e| GatherError::Backend(e.to_string()))?,
        )
    } else {
        None
    };
    let dose_norm = engine
        .compute_dose_normalized_metrics(batch, integration)
        .map_err(|e| GatherError::Backend(e.to_string()))?;

    let (auc_last_field, aumc_last_field) = match integration.method {
        IntegrationMethod::Linear => (&exposure.auc_last_linear, &exposure.aumc_last_linear),
        _ => (&exposure.auc_last_hybrid, &exposure.aumc_last_hybrid),
    };

    let mut out = Vec::with_capacity(n_profiles);
    for i in 0..n_profiles {
        let mut row = Vec::with_capacity(metrics.len());
        for &metric in metrics {
            let selected = term.selected[[i, 0]];
            let (value, status, mut flags) = match metric {
                MetricId::Cmax => ok_or_insufficient(simple.cmax[[i, 0]]),
                MetricId::Tmax => ok_or_insufficient(simple.tmax[[i, 0]]),
                MetricId::Cmin => ok_or_insufficient(exposure.cmin[[i, 0]]),
                MetricId::Tmin => ok_or_insufficient(exposure.tmin[[i, 0]]),
                MetricId::Clast => ok_or_insufficient(exposure.clast[[i, 0]]),
                MetricId::Tlast => ok_or_insufficient(exposure.tlast[[i, 0]]),
                MetricId::AucLast => ok_or_insufficient(auc_last_field[[i, 0]]),
                MetricId::AumcLast => ok_or_insufficient(aumc_last_field[[i, 0]]),
                MetricId::AucTau => match &steady {
                    Some(s) => ok_or_not_identifiable(
                        s.auc_tau[[i, 0]],
                        s.auc_tau_identifiable[[i, 0]],
                        QualityFlag::RouteMetricNotIdentifiable,
                    ),
                    None => unavailable(),
                },
                MetricId::LambdaZ => terminal_gated(selected, term.lambda_z[[i, 0]]),
                MetricId::HalfLife => terminal_gated(selected, term.half_life[[i, 0]]),
                MetricId::AucInfObs => terminal_gated(selected, term.auc_inf_obs[[i, 0]]),
                MetricId::AucInfPred => terminal_gated(selected, term.auc_inf_pred[[i, 0]]),
                MetricId::PctAucExtrapolated => {
                    terminal_gated(selected, term.pct_auc_extrapolated_obs[[i, 0]])
                }
                MetricId::AumcInfObs => terminal_gated(selected, term.aumc_inf_obs[[i, 0]]),
                MetricId::AumcInfPred => terminal_gated(selected, term.aumc_inf_pred[[i, 0]]),
                MetricId::TerminalSpan => terminal_gated(selected, term.terminal_span[[i, 0]]),
                MetricId::NumberTerminalHalfLives => {
                    terminal_gated(selected, term.n_half_lives[[i, 0]])
                }
                MetricId::Cl => ok_or_not_identifiable(
                    dose.cl[[i, 0]],
                    dose.cl_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::Vz => ok_or_not_identifiable(
                    dose.vz[[i, 0]],
                    dose.vz_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::ClOverF => ok_or_not_identifiable(
                    dose.cl_over_f[[i, 0]],
                    dose.cl_over_f_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::VzOverF => ok_or_not_identifiable(
                    dose.vz_over_f[[i, 0]],
                    dose.vz_over_f_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::MrtInf => ok_or_insufficient(dose.mrt_inf[[i, 0]]),
                MetricId::Vss => ok_or_not_identifiable(
                    dose.vss[[i, 0]],
                    dose.vss_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::MrtSystem => ok_or_insufficient(dose.mrt_system[[i, 0]]),
                MetricId::Cavgss => match &steady {
                    Some(s) => ok_or_insufficient(s.cavg_ss[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::FluctuationPct => match &steady {
                    Some(s) => ok_or_insufficient(s.fluctuation_pct[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::SwingPct => match &steady {
                    Some(s) => ok_or_insufficient(s.swing_pct[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::PeakTroughRatio => match &steady {
                    Some(s) => ok_or_insufficient(s.peak_trough_ratio[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::RaccAuc => match &steady {
                    Some(s) => ok_or_not_identifiable(
                        s.racc_auc[[i, 0]],
                        s.racc_auc_identifiable[[i, 0]],
                        QualityFlag::RouteMetricNotIdentifiable,
                    ),
                    None => unavailable(),
                },
                MetricId::AmountExcreted => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.amount_excreted[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::FractionExcreted => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.fraction_excreted[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::RenalClearance => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.renal_clearance[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::CmaxDoseNormalized => {
                    ok_or_insufficient(dose_norm.cmax_dose_normalized[[i, 0]])
                }
                MetricId::AucLastDoseNormalized => {
                    ok_or_insufficient(dose_norm.auc_last_dose_normalized[[i, 0]])
                }
                MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
                    return Err(GatherError::UnsupportedMetric(metric))
                }
            };
            if prepared.provenance[i].blq_substituted_cells > 0 {
                flags.push(QualityFlag::BlqSubstituted);
            }
            if prepared.provenance[i].bridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentBridged);
            }
            if prepared.provenance[i].unbridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentNotBridged);
            }
            row.push(MetricResult {
                metric,
                estimand: Estimand::ObservedOnly,
                value,
                unit: unit_for(metric, batch),
                status,
                flags,
                provenance: provenance(
                    "tensor",
                    backend_name,
                    Some(prepared.provenance[i].clone()),
                ),
            });
        }
        let _ = URINE_GATED; // referenced for documentation purposes above
        out.push(row);
    }
    Ok(out)
}

fn criterion_token(criterion: LikelihoodCriterion) -> &'static str {
    match criterion {
        LikelihoodCriterion::Aic => "aic",
        LikelihoodCriterion::Aicc => "aicc",
        LikelihoodCriterion::Bic => "bic",
    }
}

fn finite_option(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// Append explicitly labeled censored-lognormal terminal estimates to the ordinary
/// tensor-engine result surface. The likelihood fit consumes the original orthogonal
/// BLQ mask; the observed-only exposure basis is computed through the conventional
/// policy path and is never overwritten.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_censored<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    censored: &CensoredOutputPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    check_supported(metrics)?;
    if !metrics.iter().copied().any(censored_terminal_metric) {
        return Err(GatherError::InvalidModelAssistedRequest(
            "censored-lognormal mode requires at least one terminal metric (lambda_z, half_life, aucinf_*, aumcinf_*, pct_auc_extrapolated, terminal_span, or n_terminal_half_lives)"
                .into(),
        ));
    }
    if batch.lloq.is_none() {
        return Err(GatherError::InvalidModelAssistedRequest(
            "censored-lognormal mode requires an LLOQ column".into(),
        ));
    }

    let mut out = gather_tensor(
        engine,
        batch,
        metrics,
        integration,
        terminal,
        route,
        blq,
        missingness,
    )?;
    if !censored.include_observed_only {
        for row in &mut out {
            row.retain(|result| !censored_terminal_metric(result.metric));
        }
    }

    let fit = fit_censored_terminal_candidates(batch, &censored.config)
        .map_err(|error| GatherError::Backend(error.to_string()))?;
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let exposure = engine
        .compute_exposure_metrics(&prepared.batch, &effective_integration)
        .map_err(|error| GatherError::Backend(error.to_string()))?;
    let (auc_last, aumc_last) = match effective_integration.method {
        IntegrationMethod::Linear => (&exposure.auc_last_linear, &exposure.aumc_last_linear),
        _ => (&exposure.auc_last_hybrid, &exposure.aumc_last_hybrid),
    };

    for profile in 0..batch.concentration.dim().0 {
        let selected = fit.selected_slot[[profile, 0]];
        let first_candidate = (0..censored.config.shortlist_size)
            .find(|&slot| fit.prescreen.start_index[[profile, slot]] >= 0);
        let diagnostic_slot = (selected >= 0)
            .then_some(selected as usize)
            .or(first_candidate);

        let mut flags = vec![
            QualityFlag::ModelAssistedEstimate,
            QualityFlag::BlqCensoredLikelihood,
        ];
        let any_candidate = first_candidate.is_some();
        let any_separation = (0..censored.config.shortlist_size)
            .any(|slot| fit.diagnostics.separation[[profile, slot]]);
        let any_boundary = (0..censored.config.shortlist_size)
            .any(|slot| fit.diagnostics.boundary_limited[[profile, slot]]);
        let any_insufficient = (0..censored.config.shortlist_size).any(|slot| {
            fit.prescreen.start_index[[profile, slot]] >= 0
                && fit.diagnostics.insufficient_quantifiable_information[[profile, slot]]
        });
        let any_converged = (0..censored.config.shortlist_size)
            .any(|slot| fit.diagnostics.converged[[profile, slot]]);
        if any_separation {
            flags.push(QualityFlag::LikelihoodSeparation);
        }
        if any_boundary {
            flags.push(QualityFlag::LikelihoodBoundaryLimited);
        }
        if any_insufficient || !any_candidate {
            flags.push(QualityFlag::InsufficientQuantifiableInformation);
        }
        if !any_candidate {
            flags.push(QualityFlag::TerminalInsufficientPoints);
        } else if !any_converged || selected < 0 {
            flags.push(QualityFlag::TerminalNonConverged);
        }

        let status = if selected >= 0 {
            ResultStatus::Ok
        } else if !any_candidate || any_insufficient {
            ResultStatus::NotIdentifiable
        } else {
            ResultStatus::Failed
        };

        let model = if let Some(slot) = diagnostic_slot {
            ModelProvenance {
                model: "terminal-lognormal-tobit".into(),
                censoring_assumption:
                    "independent left-censored normal residuals on log concentration at the reported per-cell LLOQ"
                        .into(),
                selection_criterion: criterion_token(censored.config.criterion).into(),
                selected_start_index: (selected >= 0)
                    .then_some(fit.prescreen.start_index[[profile, slot]] as usize),
                observed_cells: fit.observed_count[[profile, slot]],
                censored_cells: fit.blq_count[[profile, slot]],
                converged: fit.diagnostics.converged[[profile, slot]],
                iterations: fit.diagnostics.iterations[[profile, slot]],
                projected_gradient_norm: finite_option(
                    fit.diagnostics.projected_gradient_norm[[profile, slot]],
                ),
                boundary_limited: fit.diagnostics.boundary_limited[[profile, slot]],
                separation: fit.diagnostics.separation[[profile, slot]],
                insufficient_quantifiable_information: fit
                    .diagnostics
                    .insufficient_quantifiable_information[[profile, slot]],
                sigma: finite_option(fit.sigma[[profile, slot]]),
                log_likelihood: finite_option(fit.log_likelihood[[profile, slot]]),
                criterion_value: finite_option(fit.criterion_value[[profile, slot]]),
            }
        } else {
            ModelProvenance {
                model: "terminal-lognormal-tobit".into(),
                censoring_assumption:
                    "independent left-censored normal residuals on log concentration at the reported per-cell LLOQ"
                        .into(),
                selection_criterion: criterion_token(censored.config.criterion).into(),
                selected_start_index: None,
                observed_cells: 0,
                censored_cells: 0,
                converged: false,
                iterations: 0,
                projected_gradient_norm: None,
                boundary_limited: any_boundary,
                separation: any_separation,
                insufficient_quantifiable_information: true,
                sigma: None,
                log_likelihood: None,
                criterion_value: None,
            }
        };

        let selected_values = if selected >= 0 {
            let slot = selected as usize;
            let slope = fit.slope[[profile, slot]];
            let lambda = -slope;
            let half_life = std::f64::consts::LN_2 / lambda;
            let start_index = fit.selected_start_index[[profile, 0]] as usize;
            let start_time = batch.actual_time[[profile, start_index]];
            let tlast = exposure.tlast[[profile, 0]];
            let terminal_span = tlast - start_time;
            let n_half_lives = terminal_span / half_life;
            let observed_clast = exposure.clast[[profile, 0]];
            let predicted_clast = (fit.intercept[[profile, slot]] + slope * tlast).exp();
            let auc_obs = auc_last[[profile, 0]] + observed_clast / lambda;
            let auc_pred = auc_last[[profile, 0]] + predicted_clast / lambda;
            let aumc_obs = aumc_last[[profile, 0]]
                + tlast * observed_clast / lambda
                + observed_clast / (lambda * lambda);
            let aumc_pred = aumc_last[[profile, 0]]
                + tlast * predicted_clast / lambda
                + predicted_clast / (lambda * lambda);
            let pct = 100.0 * (auc_obs - auc_last[[profile, 0]]) / auc_obs;
            Some([
                lambda,
                half_life,
                auc_obs,
                auc_pred,
                pct,
                aumc_obs,
                aumc_pred,
                terminal_span,
                n_half_lives,
            ])
        } else {
            None
        };

        for &metric in metrics
            .iter()
            .filter(|&&metric| censored_terminal_metric(metric))
        {
            let metric_index = CENSORED_TERMINAL_METRICS
                .iter()
                .position(|&candidate| candidate == metric)
                .expect("metric was filtered through the censored terminal list");
            let value = selected_values
                .as_ref()
                .and_then(|values| finite_option(values[metric_index]));
            out[profile].push(MetricResult {
                metric,
                estimand: Estimand::ModelAssisted,
                value,
                unit: unit_for(metric, &prepared.batch),
                status,
                flags: flags.clone(),
                provenance: MetricProvenance {
                    engine: "tensor:censored-lognormal".into(),
                    backend: "ndarray-cpu".into(),
                    plan_hash: None,
                    observations: Some(prepared.provenance[profile].clone()),
                    model: Some(model.clone()),
                    imputation: None,
                },
            });
        }
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct PoolingState {
    count: usize,
    mean: f64,
    m2: f64,
    unit: String,
    status: ResultStatus,
    flags: Vec<QualityFlag>,
}

impl PoolingState {
    fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            unit: String::new(),
            status: ResultStatus::InsufficientData,
            flags: Vec::new(),
        }
    }

    fn update(&mut self, result: &MetricResult) {
        if self.unit.is_empty() {
            self.unit = result.unit.clone();
            self.status = result.status;
        }
        for &flag in &result.flags {
            if !self.flags.contains(&flag) {
                self.flags.push(flag);
            }
        }
        if let Some(value) = result.value.filter(|value| value.is_finite()) {
            self.count += 1;
            let delta = value - self.mean;
            self.mean += delta / self.count as f64;
            self.m2 += delta * (value - self.mean);
        }
    }
}

/// Run occasion-lognormal multiple imputation as tiled retained replicate and MNAR
/// sensitivity axes, then pool each scalar metric online. The production NCA engine is
/// invoked once per replicate tile on the entire expanded batch; it is never
/// dispatched profile by profile. Since current NCA metrics have no valid
/// complete-data variance `U_r`, only between-imputation dispersion is reported and
/// `total_variance` remains explicitly absent.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_imputed<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    imputation: &ImputationOutputPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let config = &imputation.config;
    let include_observed_only = imputation.include_observed_only;
    let impute_blq = imputation.impute_blq;
    check_supported(metrics)?;
    config
        .validate()
        .map_err(|error| GatherError::InvalidModelAssistedRequest(error.to_string()))?;
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let model_batch = if impute_blq { batch } else { &prepared.batch };
    let model = fit_occasion_imputation_model(model_batch, config)
        .map_err(|error| GatherError::InvalidModelAssistedRequest(error.to_string()))?;

    let n_profiles = batch.concentration.dim().0;
    let n_sensitivity = config.sensitivity_shifts.len();
    let n_metrics = metrics.len();
    let mut pools = vec![vec![vec![PoolingState::new(); n_metrics]; n_profiles]; n_sensitivity];

    for replicate_start in (0..config.replicates).step_by(config.replicate_tile_size) {
        let replicate_end = (replicate_start + config.replicate_tile_size).min(config.replicates);
        let tile =
            build_imputation_tile(model_batch, &model, config, replicate_start..replicate_end)
                .map_err(|error| GatherError::Backend(error.to_string()))?;
        let completed = gather_tensor(
            engine,
            &tile.batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            MissingnessPolicy::ExcludeNoBridge,
        )?;
        for (sensitivity, sensitivity_pools) in pools.iter_mut().enumerate() {
            for local_replicate in 0..tile.replicate_count {
                for (profile, profile_pools) in sensitivity_pools.iter_mut().enumerate() {
                    let lane = tile.lane(profile, sensitivity, local_replicate);
                    for (metric_index, result) in completed[lane].iter().enumerate() {
                        profile_pools[metric_index].update(result);
                    }
                }
            }
        }
    }

    let mut out = if include_observed_only {
        gather_tensor(
            engine,
            batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
        )?
    } else {
        vec![Vec::new(); n_profiles]
    };

    let fitted_occasions = model
        .required_occasion
        .iter()
        .filter(|&&value| value)
        .count();
    let optimizer_boundary_limited = model
        .required_occasion
        .iter()
        .enumerate()
        .any(|(time, &required)| required && model.fit.diagnostics.boundary_limited[[0, time]]);
    let optimizer_separation = model
        .required_occasion
        .iter()
        .enumerate()
        .any(|(time, &required)| required && model.fit.diagnostics.separation[[0, time]]);
    let optimizer_converged = model
        .required_occasion
        .iter()
        .enumerate()
        .all(|(time, &required)| !required || model.fit.diagnostics.converged[[0, time]]);

    for (sensitivity, sensitivity_pools) in pools.iter().enumerate() {
        for (profile, profile_pools) in sensitivity_pools.iter().enumerate() {
            let imputed_missing_cells = (0..batch.concentration.dim().1)
                .filter(|&time| {
                    model_batch.missing[[profile, time]]
                        && !model_batch.structural[[profile, time]]
                        && !model_batch.excluded[[profile, time]]
                })
                .count();
            let imputed_blq_cells = (0..batch.concentration.dim().1)
                .filter(|&time| {
                    model_batch.blq[[profile, time]]
                        && !model_batch.structural[[profile, time]]
                        && !model_batch.missing[[profile, time]]
                        && !model_batch.excluded[[profile, time]]
                })
                .count();
            for (metric_index, &metric) in metrics.iter().enumerate() {
                let pool = &profile_pools[metric_index];
                let variance = (pool.count >= 2).then(|| pool.m2 / (pool.count - 1) as f64);
                let mut flags = pool.flags.clone();
                flags.retain(|flag| {
                    !matches!(
                        flag,
                        QualityFlag::BlqSubstituted
                            | QualityFlag::MissingSegmentBridged
                            | QualityFlag::MissingSegmentNotBridged
                    )
                });
                flags.push(QualityFlag::MultipleImputationEstimate);
                if pool.count < config.replicates {
                    flags.push(QualityFlag::PartialImputationReplicates);
                }
                if optimizer_boundary_limited {
                    flags.push(QualityFlag::LikelihoodBoundaryLimited);
                }
                if optimizer_separation {
                    flags.push(QualityFlag::LikelihoodSeparation);
                }
                let (value, status) = if pool.count >= 2 {
                    (Some(pool.mean), ResultStatus::Ok)
                } else if pool.count == 1 {
                    (Some(pool.mean), ResultStatus::InsufficientData)
                } else {
                    (None, pool.status)
                };
                out[profile].push(MetricResult {
                    metric,
                    estimand: Estimand::MultipleImputation,
                    value,
                    unit: pool.unit.clone(),
                    status,
                    flags,
                    provenance: MetricProvenance {
                        engine: "tensor:multiple-imputation".into(),
                        backend: "ndarray-cpu".into(),
                        plan_hash: None,
                        observations: Some(prepared.provenance[profile].clone()),
                        model: None,
                        imputation: Some(ImputationProvenance {
                            model: "occasion-lognormal".into(),
                            missingness_assumption: "MAR conditional on common nominal occasion at shift 0; declared log-scale delta adjustment for MNAR sensitivity scenarios".into(),
                            censoring_assumption: if impute_blq {
                                "independent upper-truncated normal draws on log concentration below the reported per-cell LLOQ".into()
                            } else {
                                "BLQ cells follow the configured conventional policy and are not multiply imputed".into()
                            },
                            seed: config.seed,
                            replicates_requested: config.replicates,
                            replicates_used: pool.count,
                            replicate_tile_size: config.replicate_tile_size,
                            sensitivity_shift_log: config.sensitivity_shifts[sensitivity],
                            sensitivity_index: sensitivity,
                            imputed_missing_cells,
                            imputed_blq_cells,
                            fitted_occasions,
                            optimizer_converged,
                            optimizer_boundary_limited,
                            optimizer_separation,
                            between_imputation_variance: variance,
                            between_imputation_sd: variance.map(f64::sqrt),
                            within_imputation_variance: None,
                            total_variance: None,
                            uncertainty_kind: "between-imputation dispersion only; no valid complete-data within-imputation variance is available, so this is not a full Rubin inferential variance".into(),
                        }),
                    },
                });
            }
        }
    }
    Ok(out)
}

/// Compute [`MetricResult`]s for every profile in `batch` using the reference engine.
/// No per-metric identifiability boolean exists on this side — a `None` field is the
/// reference engine's only signal, so metrics known to be route/completeness-gated
/// (see [`URINE_GATED`] and the `Cl`/`Vz`/... list below) map a `None` to
/// `NotIdentifiable` with the matching flag; every other metric maps `None` to plain
/// `InsufficientData`.
#[allow(clippy::too_many_arguments)]
pub fn gather_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    engine_label: &str,
) -> Result<Vec<Vec<MetricResult>>, GatherError> {
    check_supported(metrics)?;
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let batch = &prepared.batch;
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let n_profiles = batch.concentration.dim().0;

    let simple = engine.compute_simple_metrics(batch);
    let exposure = engine.compute_exposure_metrics_with_policy(batch, integration);
    let term = engine.compute_terminal(batch, integration, terminal);
    let dose = engine.compute_dose_metrics(batch, integration, terminal, route);
    let steady = if batch.metadata.interval_bounds.is_some() {
        Some(engine.compute_steady_state_metrics(batch, integration))
    } else {
        None
    };
    let urine = if batch.metadata.urine.is_some() {
        Some(engine.compute_urine_metrics(batch, integration))
    } else {
        None
    };
    let dose_norm = engine.compute_dose_normalized_metrics(batch, integration);

    fn plain(value: Option<f64>) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
        match value {
            Some(v) if v.is_finite() => (Some(v), ResultStatus::Ok, Vec::new()),
            _ => (None, ResultStatus::InsufficientData, Vec::new()),
        }
    }
    fn gated(
        value: Option<f64>,
        flag: QualityFlag,
    ) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
        match value {
            Some(v) if v.is_finite() => (Some(v), ResultStatus::Ok, Vec::new()),
            None => (None, ResultStatus::NotIdentifiable, vec![flag]),
            Some(_) => (None, ResultStatus::InsufficientData, Vec::new()),
        }
    }

    let mut out = Vec::with_capacity(n_profiles);
    for i in 0..n_profiles {
        let e = &exposure[i];
        let (auc_last, aumc_last) = match integration.method {
            IntegrationMethod::Linear => (e.auc_last_linear, e.aumc_last_linear),
            _ => (e.auc_last_hybrid, e.aumc_last_hybrid),
        };
        let t = term[i].as_ref();
        let d = &dose[i];
        let s = steady.as_ref().map(|v| &v[i]);
        let u = urine.as_ref().map(|v| &v[i]);
        let dn = &dose_norm[i];

        let mut row = Vec::with_capacity(metrics.len());
        for &metric in metrics {
            let (value, status, mut flags) = match metric {
                MetricId::Cmax => plain(simple[i].cmax),
                MetricId::Tmax => plain(simple[i].tmax),
                MetricId::Cmin => plain(e.cmin),
                MetricId::Tmin => plain(e.tmin),
                MetricId::Clast => plain(e.clast),
                MetricId::Tlast => plain(e.tlast),
                MetricId::AucLast => plain(auc_last),
                MetricId::AumcLast => plain(aumc_last),
                MetricId::AucTau => match s {
                    Some(s) => gated(s.auc_tau, QualityFlag::RouteMetricNotIdentifiable),
                    None => unavailable(),
                },
                MetricId::LambdaZ => plain(t.map(|r| r.lambda_z)),
                MetricId::HalfLife => plain(t.map(|r| r.half_life)),
                MetricId::AucInfObs => plain(t.map(|r| r.auc_inf_obs)),
                MetricId::AucInfPred => plain(t.map(|r| r.auc_inf_pred)),
                MetricId::PctAucExtrapolated => plain(t.map(|r| r.pct_auc_extrapolated_obs)),
                MetricId::AumcInfObs => plain(t.map(|r| r.aumc_inf_obs)),
                MetricId::AumcInfPred => plain(t.map(|r| r.aumc_inf_pred)),
                MetricId::TerminalSpan => plain(t.map(|r| r.terminal_span)),
                MetricId::NumberTerminalHalfLives => plain(t.map(|r| r.n_half_lives)),
                MetricId::Cl => gated(d.cl, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::Vz => gated(d.vz, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::ClOverF => gated(d.cl_over_f, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::VzOverF => gated(d.vz_over_f, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::MrtInf => plain(d.mrt_inf),
                MetricId::Vss => gated(d.vss, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::MrtSystem => plain(d.mrt_system),
                MetricId::Cavgss => match s {
                    Some(s) => plain(s.cavg_ss),
                    None => unavailable(),
                },
                MetricId::FluctuationPct => match s {
                    Some(s) => plain(s.fluctuation_pct),
                    None => unavailable(),
                },
                MetricId::SwingPct => match s {
                    Some(s) => plain(s.swing_pct),
                    None => unavailable(),
                },
                MetricId::PeakTroughRatio => match s {
                    Some(s) => plain(s.peak_trough_ratio),
                    None => unavailable(),
                },
                MetricId::RaccAuc => match s {
                    Some(s) => gated(s.racc_auc, QualityFlag::RouteMetricNotIdentifiable),
                    None => unavailable(),
                },
                MetricId::AmountExcreted => match u {
                    Some(u) => gated(u.amount_excreted, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::FractionExcreted => match u {
                    Some(u) => gated(u.fraction_excreted, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::RenalClearance => match u {
                    Some(u) => gated(u.renal_clearance, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::CmaxDoseNormalized => plain(dn.cmax_dose_normalized),
                MetricId::AucLastDoseNormalized => plain(dn.auc_last_dose_normalized),
                MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
                    return Err(GatherError::UnsupportedMetric(metric))
                }
            };
            if prepared.provenance[i].blq_substituted_cells > 0 {
                flags.push(QualityFlag::BlqSubstituted);
            }
            if prepared.provenance[i].bridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentBridged);
            }
            if prepared.provenance[i].unbridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentNotBridged);
            }
            row.push(MetricResult {
                metric,
                estimand: Estimand::ObservedOnly,
                value,
                unit: unit_for(metric, batch),
                status,
                flags,
                provenance: provenance(
                    engine_label,
                    "reference",
                    Some(prepared.provenance[i].clone()),
                ),
            });
        }
        out.push(row);
    }
    Ok(out)
}

/// Best-effort display unit for a metric, composed from the batch's own unit labels
/// (spec §11.10's full unit-consistency checking is not a Phase 6 deliverable — this
/// is presentation only).
fn unit_for(metric: MetricId, batch: &BatchInput) -> String {
    let c = &batch.metadata.units.concentration;
    let t = &batch.metadata.units.time;
    let d = &batch.metadata.units.dose;
    match metric {
        MetricId::Cmax | MetricId::Cmin | MetricId::Clast | MetricId::CmaxDoseNormalized => {
            c.clone()
        }
        MetricId::Tmax
        | MetricId::Tmin
        | MetricId::Tlast
        | MetricId::HalfLife
        | MetricId::TerminalSpan
        | MetricId::MrtInf
        | MetricId::MrtSystem => t.clone(),
        MetricId::AucLast
        | MetricId::AucTau
        | MetricId::AucInfObs
        | MetricId::AucInfPred
        | MetricId::AucLastDoseNormalized => format!("{c}*{t}"),
        MetricId::AumcLast | MetricId::AumcInfObs | MetricId::AumcInfPred => {
            format!("{c}*{t}^2")
        }
        MetricId::LambdaZ => format!("1/{t}"),
        MetricId::Cl | MetricId::ClOverF | MetricId::RenalClearance => format!("{d}/({c}*{t})"),
        MetricId::Vz | MetricId::VzOverF | MetricId::Vss => format!("{d}/{c}"),
        MetricId::Cavgss => c.clone(),
        MetricId::PctAucExtrapolated | MetricId::FluctuationPct | MetricId::SwingPct => {
            "%".to_string()
        }
        MetricId::AmountExcreted => d.clone(),
        MetricId::PeakTroughRatio
        | MetricId::RaccAuc
        | MetricId::FractionExcreted
        | MetricId::NumberTerminalHalfLives => String::new(),
        MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::{
        BlqSubstitution, CompatibilityMode, IntegrationMethod as IM, TerminalEstimator,
    };
    use opnca_reference_engine::ReferenceTerminalMode;

    fn integration() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IM::LogDown,
            bridge_missing: true,
            actual_time_required: true,
        }
    }

    fn terminal() -> TerminalSelectionPolicy {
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

    fn route() -> RoutePolicy {
        RoutePolicy {
            require_identifiable_systemic_volume: true,
        }
    }

    fn blq() -> BlqPolicy {
        BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        }
    }

    fn monoexponential_batch() -> BatchInput {
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids: vec!["S1".into(); 6],
            actual_time: (0..6).map(|i| i as f64).collect(),
            nominal_time: None,
            concentration: (0..6).map(|i| 80.0 * (-0.2 * i as f64).exp()).collect(),
            dose: vec![500.0; 6],
            route: vec!["iv-bolus".into(); 6],
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
        })
        .unwrap()
    }

    fn censored_terminal_batch() -> BatchInput {
        let noise = [
            0.03, -0.04, 0.02, -0.01, 0.04, -0.03, 0.01, -0.02, 0.03, 0.0,
        ];
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids: vec!["S1".into(); 10],
            actual_time: (0..10).map(|time| time as f64).collect(),
            nominal_time: None,
            concentration: (0..10)
                .map(|time| {
                    if time < 8 {
                        (3.0 - 0.32 * time as f64 + noise[time]).exp()
                    } else {
                        0.0
                    }
                })
                .collect(),
            dose: vec![100.0; 10],
            route: vec!["extravascular".into(); 10],
            lloq: Some(vec![1.7; 10]),
            blq: Some((0..10).map(|time| time >= 8).collect()),
            missing: None,
            excluded: None,
        })
        .unwrap()
    }

    fn imputation_batch() -> BatchInput {
        let mut ids = Vec::new();
        let mut actual_time = Vec::new();
        let mut nominal_time = Vec::new();
        let mut concentration = Vec::new();
        let mut missing = Vec::new();
        for profile in 0..4 {
            for time in 0..5 {
                ids.push(format!("S{}", profile + 1));
                actual_time.push(time as f64 + 0.01 * profile as f64);
                nominal_time.push(time as f64);
                let is_missing = profile == 0 && time == 2;
                concentration.push(if is_missing {
                    0.0
                } else {
                    (3.0 - 0.25 * time as f64 + 0.03 * profile as f64).exp()
                });
                missing.push(is_missing);
            }
        }
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids,
            actual_time,
            nominal_time: Some(nominal_time),
            concentration,
            dose: vec![100.0; 20],
            route: vec!["extravascular".into(); 20],
            lloq: None,
            blq: None,
            missing: Some(missing),
            excluded: None,
        })
        .unwrap()
    }

    #[test]
    fn tensor_and_reference_agree_on_cl_vz_half_life() {
        let batch = monoexponential_batch();
        let metrics = [
            MetricId::Cl,
            MetricId::Vz,
            MetricId::HalfLife,
            MetricId::LambdaZ,
        ];

        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let tensor_out = gather_tensor(
            &tensor_engine,
            &batch,
            &metrics,
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap();

        let reference_engine =
            ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let reference_out = gather_reference(
            &reference_engine,
            &batch,
            &metrics,
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
            "reference:rolling",
        )
        .unwrap();

        assert_eq!(tensor_out.len(), 1);
        for (t, r) in tensor_out[0].iter().zip(reference_out[0].iter()) {
            assert_eq!(t.status, ResultStatus::Ok, "metric {:?}", t.metric);
            let (tv, rv) = (t.value.unwrap(), r.value.unwrap());
            assert!(
                (tv - rv).abs() <= 1e-6 * tv.abs().max(rv.abs()).max(1.0),
                "metric {:?}: tensor={tv} reference={rv}",
                t.metric
            );
        }

        let cl = tensor_out[0]
            .iter()
            .find(|r| r.metric == MetricId::Cl)
            .unwrap()
            .value
            .unwrap();
        // CL = dose * lambda_z / C0 = 500 * 0.2 / 80 = 1.25
        assert!((cl - 1.25).abs() < 1e-6);
    }

    #[test]
    fn unsupported_metrics_are_rejected() {
        let batch = monoexponential_batch();
        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let err = gather_tensor(
            &tensor_engine,
            &batch,
            &[MetricId::C0],
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap_err();
        assert!(matches!(err, GatherError::UnsupportedMetric(MetricId::C0)));
    }

    #[test]
    fn censored_terminal_rows_are_distinct_and_fully_labeled() {
        let batch = censored_terminal_batch();
        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let policy = CensoredOutputPolicy {
            config: CensoredTerminalConfig {
                shortlist_size: 3,
                tile_size: 2,
                min_observed: 3,
                exclude_tmax: true,
                ..CensoredTerminalConfig::default()
            },
            include_observed_only: true,
        };
        let out = gather_tensor_censored(
            &tensor_engine,
            &batch,
            &[MetricId::LambdaZ, MetricId::HalfLife],
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
            &policy,
        )
        .unwrap();

        assert_eq!(out[0].len(), 4);
        let assisted: Vec<_> = out[0]
            .iter()
            .filter(|result| result.estimand == Estimand::ModelAssisted)
            .collect();
        assert_eq!(assisted.len(), 2);
        for result in assisted {
            assert_eq!(result.status, ResultStatus::Ok);
            assert!(result.value.is_some());
            assert!(result.flags.contains(&QualityFlag::ModelAssistedEstimate));
            assert!(result.flags.contains(&QualityFlag::BlqCensoredLikelihood));
            let model = result.provenance.model.as_ref().unwrap();
            assert!(model.converged);
            assert!(model.censored_cells > 0);
            assert_eq!(model.model, "terminal-lognormal-tobit");
        }
    }

    #[test]
    fn pooled_imputation_is_replicate_tile_invariant_and_explicitly_labeled() {
        let batch = imputation_batch();
        let engine = TensorEngine::new(NdarrayBackend);
        let base = MultipleImputationConfig {
            replicates: 8,
            seed: 42,
            replicate_tile_size: 1,
            sensitivity_shifts: vec![-0.25, 0.0, 0.25],
            ..MultipleImputationConfig::default()
        };
        let tiled = MultipleImputationConfig {
            replicate_tile_size: 5,
            ..base.clone()
        };
        let run = |config: &MultipleImputationConfig| {
            gather_tensor_imputed(
                &engine,
                &batch,
                &[MetricId::Cmax, MetricId::AucLast],
                &integration(),
                &terminal(),
                &route(),
                &blq(),
                MissingnessPolicy::ExcludeAndBridge,
                &ImputationOutputPolicy {
                    config: config.clone(),
                    include_observed_only: true,
                    impute_blq: false,
                },
            )
            .unwrap()
        };
        let one = run(&base);
        let five = run(&tiled);
        assert_eq!(one.len(), five.len());
        for profile in 0..one.len() {
            let first: Vec<_> = one[profile]
                .iter()
                .filter(|result| result.estimand == Estimand::MultipleImputation)
                .collect();
            let second: Vec<_> = five[profile]
                .iter()
                .filter(|result| result.estimand == Estimand::MultipleImputation)
                .collect();
            assert_eq!(first.len(), 6);
            for (left, right) in first.iter().zip(second.iter()) {
                assert_eq!(left.metric, right.metric);
                assert_eq!(left.value, right.value);
                assert_eq!(
                    left.provenance
                        .imputation
                        .as_ref()
                        .unwrap()
                        .between_imputation_variance,
                    right
                        .provenance
                        .imputation
                        .as_ref()
                        .unwrap()
                        .between_imputation_variance
                );
                assert!(left
                    .flags
                    .contains(&QualityFlag::MultipleImputationEstimate));
                let provenance = left.provenance.imputation.as_ref().unwrap();
                assert_eq!(provenance.replicates_used, 8);
                assert!(provenance.within_imputation_variance.is_none());
                assert!(provenance.total_variance.is_none());
            }
        }
    }
}
