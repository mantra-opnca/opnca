//! Whole-batch calculation through the existing engines.
//!
//! This is orchestration only: it dispatches one resolved [`EffectiveAnalysis`] to the
//! existing `opnca-io` gather functions, which run the tensor or reference engine over
//! the whole batch (in memory-bounded chunks). There is no per-profile scientific loop
//! here.

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather;
use opnca_io::input::RawColumns;
use opnca_policy::MissingnessPolicy;
use opnca_reference_engine::ReferenceEngine;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BatchInput, MetricResult, UnitSpecification};
use serde_json::{json, Value};

use crate::error::{AppError, AppResult, Stage};
use crate::resolve::{EffectiveAnalysis, EngineSpec};

/// Results of one calculation.
#[derive(Debug, Clone)]
pub struct CalculationOutput {
    /// One entry per profile, in first-seen input order.
    pub profile_ids: Vec<String>,
    /// Result rows per profile.
    pub results: Vec<Vec<MetricResult>>,
    /// Engine label as written into result envelopes.
    pub engine_label: String,
}

impl CalculationOutput {
    /// Total result rows.
    pub fn row_count(&self) -> usize {
        self.results.iter().map(Vec::len).sum()
    }

    /// IV-bolus profiles flagged `leading_area_missing`.
    pub fn leading_area_missing(&self) -> Vec<String> {
        opnca_io::output::leading_area_missing_profiles(&self.profile_ids, &self.results)
    }

    /// The CLI's warning text for [`Self::leading_area_missing`], if any.
    pub fn leading_area_warning(&self) -> Option<String> {
        let missing = self.leading_area_missing();
        (!missing.is_empty()).then(|| {
            format!(
                "{} IV-bolus profile(s) have no sample at the dose time and the area from the \
                 dose time to the first sample was not added (flag leading_area_missing; AUC-derived \
                 metrics are biased low, CL/Vz/Vss high): {}. Use --iv-bolus-c0 back-extrapolate or add a \
                 t = 0 row.",
                missing.len(),
                missing.join(", ")
            )
        })
    }
}

/// Distinct ids in order of first appearance, in time linear in the number of rows.
pub fn first_seen_ids(ids: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for id in ids {
        if seen.insert(id.as_str()) {
            out.push(id.clone());
        }
    }
    out
}

fn exec_err(e: impl std::fmt::Display) -> AppError {
    AppError::internal(Stage::Execution, e.to_string())
}

/// Run the calculation over the whole raw input, labelled with the default units
/// (`ng/mL`, `h`, `mg`). The application/MCP path always runs on canonical data (after
/// the explicit `convert_units` transform), so it uses this wrapper.
pub fn run_calculation(raw: &RawColumns, a: &EffectiveAnalysis) -> AppResult<CalculationOutput> {
    run_calculation_with_units(raw, a, &UnitSpecification::default())
}

/// Run the calculation over the whole raw input, labelling results with caller-declared
/// `units` (issue #71). The labels are display/provenance metadata only: they never reach
/// a scientific setting, so `plan_hash` and every estimate are unchanged.
pub fn run_calculation_with_units(
    raw: &RawColumns,
    a: &EffectiveAnalysis,
    units: &UnitSpecification,
) -> AppResult<CalculationOutput> {
    let results = match a.engine {
        EngineSpec::Tensor { exposure } => {
            let engine = TensorEngine::new(NdarrayBackend);
            match (&a.imputation, &a.censored) {
                (Some(policy), _) => gather::gather_tensor_imputed_chunked(
                    &engine,
                    raw,
                    units,
                    &a.metrics,
                    &a.integration,
                    &a.terminal,
                    &a.route,
                    &a.blq,
                    a.missingness,
                    policy,
                    &a.memory,
                ),
                (None, Some(policy)) => gather::gather_tensor_censored_chunked(
                    &engine,
                    raw,
                    units,
                    &a.metrics,
                    &a.integration,
                    &a.terminal,
                    &a.route,
                    &a.blq,
                    a.missingness,
                    policy,
                    &a.memory,
                ),
                (None, None) => gather::gather_tensor_chunked_with_strategy(
                    &engine,
                    raw,
                    units,
                    &a.metrics,
                    &a.integration,
                    &a.terminal,
                    &a.route,
                    &a.blq,
                    a.missingness,
                    &a.memory,
                    exposure,
                ),
            }
            .map_err(exec_err)?
        }
        EngineSpec::Reference { mode } => {
            let engine = ReferenceEngine::new(mode);
            let label = a.engine_label();
            gather::gather_reference_chunked(
                &engine,
                raw,
                units,
                &a.metrics,
                &a.integration,
                &a.terminal,
                &a.route,
                &a.blq,
                a.missingness,
                &label,
                &a.memory,
            )
            .map_err(exec_err)?
        }
    };
    Ok(CalculationOutput {
        profile_ids: first_seen_ids(&raw.ids),
        results,
        engine_label: a.engine_label(),
    })
}

/// The `opnca calculate --diagnostics` JSON entries (spec §13.7): terminal selection for
/// conventional/censored analyses, or fitted occasion-model details for multiple
/// imputation. Produced by the same engine as the calculation.
pub fn legacy_diagnostics(batch: &BatchInput, a: &EffectiveAnalysis) -> AppResult<Vec<Value>> {
    let n_profiles = batch.metadata.profile_ids.len();
    let missingness = a.missingness;
    let mut effective_integration = a.integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let mut entries = Vec::with_capacity(n_profiles);

    match a.engine {
        EngineSpec::Tensor { .. } => {
            if let Some(policy) = &a.imputation {
                let engine = TensorEngine::new(NdarrayBackend);
                let prepared = engine
                    .apply_conventional_policies(batch, &a.blq, missingness)
                    .map_err(exec_err)?;
                let model_batch = if policy.impute_blq {
                    batch
                } else {
                    &prepared.batch
                };
                let model =
                    opnca_likelihood::fit_occasion_imputation_model(model_batch, &policy.config)
                        .map_err(exec_err)?;
                for (time, &required) in model.required_occasion.iter().enumerate() {
                    if !required {
                        continue;
                    }
                    entries.push(json!({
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
            } else if let Some(policy) = &a.censored {
                let fit = opnca_likelihood::fit_censored_terminal_candidates(batch, &policy.config)
                    .map_err(exec_err)?;
                for i in 0..n_profiles {
                    let mut candidates = Vec::new();
                    for slot in 0..policy.config.shortlist_size {
                        if fit.prescreen.start_index[[i, slot]] < 0 {
                            continue;
                        }
                        candidates.push(json!({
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
                    entries.push(json!({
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
                let prepared = engine
                    .apply_conventional_policies(batch, &a.blq, missingness)
                    .map_err(exec_err)?;
                let batch = &prepared.batch;
                let term = engine
                    .compute_terminal_metrics(batch, integration, &a.terminal)
                    .map_err(exec_err)?;
                for i in 0..n_profiles {
                    entries.push(json!({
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
        EngineSpec::Reference { mode } => {
            let engine = ReferenceEngine::new(mode);
            let prepared = engine
                .apply_conventional_policies(batch, &a.blq, missingness)
                .map_err(exec_err)?;
            let batch = &prepared.batch;
            let term = engine.compute_terminal(batch, integration, &a.terminal);
            for (i, t) in term.iter().enumerate() {
                match t {
                    Some(t) => entries.push(json!({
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
                    None => entries.push(json!({
                        "profile_id": batch.metadata.profile_ids[i].0,
                        "selected": false,
                    })),
                }
            }
        }
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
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
