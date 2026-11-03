//! Diagnostics from the exact run input and effective settings.
//!
//! * **Terminal selection** comes from the engine that produced the results, on the
//!   same prepared batch and policies (`origin: tensor_engine_run` or
//!   `reference_engine_run`). The tensor engine keeps no candidate frontier by design
//!   (its suffix scan is linear and does not materialize candidates), so its rows
//!   carry the *selected* suffix only.
//! * **Candidate tables with rejection reasons** are available as a clearly labelled
//!   **secondary reference diagnostic** (`origin: reference_engine_secondary`): the
//!   independently implemented reference engine prepares the same raw batch with its
//!   own BLQ/missingness code; the diagnostic asserts that both engines' prepared
//!   masks are identical and that the reference selection equals the run's selection
//!   (start and point count exactly; λz and adjusted R² within 1e-6), and reports
//!   `verified: false` with both candidates otherwise.
//! * **Observations**: per-cell state (observed / BLQ / missing / excluded), how the
//!   conventional policy handled it, whether it is in the selected terminal suffix,
//!   and its original source row.
//!
//! This module never computes λz itself.

use std::collections::BTreeMap;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::input::RawColumns;
use opnca_policy::MissingnessPolicy;
use opnca_reference_engine::terminal::CandidateRejection;
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BatchInput, Route};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::{AppError, AppResult, Stage};
use crate::resolve::{EffectiveAnalysis, EngineSpec};

/// Diagnostics schema tag.
pub const DIAGNOSTICS_SCHEMA: &str = "opnca-diagnostics/v1";
/// Relative-or-absolute tolerance of the secondary reference comparison.
pub const SECONDARY_TOLERANCE: f64 = 1e-6;

/// Selected terminal fit of one profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerminalRow {
    pub profile_key: String,
    pub selected: bool,
    pub start_time: Option<f64>,
    pub n_points: Option<f64>,
    pub lambda_z: Option<f64>,
    /// Intercept of log concentration at `anchor_time`.
    pub intercept: Option<f64>,
    /// Fitted log concentration at time t: `intercept - lambda_z * (t - anchor_time)`.
    pub anchor_time: Option<f64>,
    pub adjusted_r2: Option<f64>,
    pub half_life: Option<f64>,
    pub terminal_span: Option<f64>,
    pub n_half_lives: Option<f64>,
    pub tlast: Option<f64>,
    pub clast: Option<f64>,
    pub pct_auc_extrapolated_obs: Option<f64>,
}

/// One concentration cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationRow {
    pub profile_key: String,
    /// Original 1-based data row of the source file.
    pub source_row: Option<usize>,
    pub actual_time: f64,
    pub nominal_time: Option<f64>,
    /// Input value (`null` for blank BLQ/missing cells).
    pub concentration: Option<f64>,
    /// Value after the conventional policy (`null` when the cell is not used).
    pub concentration_prepared: Option<f64>,
    pub lloq: Option<f64>,
    /// `observed`, `blq`, `missing` or `excluded` (input state).
    pub state: String,
    /// `used`, `blq_substituted`, `blq_excluded`, `missing` or `excluded`.
    pub handling: String,
    /// Part of the selected terminal suffix.
    pub in_terminal: bool,
}

/// A review warning (diagnostic only; never changes results).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Warning {
    pub code: String,
    pub profile_key: String,
    pub message: String,
}

/// One reference candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SecondaryCandidate {
    pub start_time: f64,
    pub n: usize,
    pub lambda_z: f64,
    pub adjusted_r2: f64,
    pub r2: f64,
    pub selected: bool,
    pub rejections: Vec<String>,
}

/// Comparison summary of one selected fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelectedFit {
    pub start_time: f64,
    pub n: f64,
    pub lambda_z: f64,
    pub adjusted_r2: f64,
}

/// Secondary reference table of one profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SecondaryProfile {
    pub profile_key: String,
    pub candidates: Vec<SecondaryCandidate>,
    pub reference_selected: Option<SelectedFit>,
    pub run_selected: Option<SelectedFit>,
    pub agrees: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The labelled secondary reference diagnostic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SecondaryReference {
    pub origin: String,
    pub mode: String,
    /// Both engines' prepared masks and values are identical.
    pub masks_equal: bool,
    pub profiles: Vec<SecondaryProfile>,
    /// `masks_equal` and every profile agrees.
    pub verified: bool,
    /// More profiles existed than were requested.
    pub truncated: bool,
}

/// Run diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Diagnostics {
    pub schema_version: String,
    /// `tensor_engine_run` or `reference_engine_run`.
    pub origin: String,
    /// The terminal rows describe the observed-only (conventional) fit.
    pub terminal_basis: String,
    pub terminal: Vec<TerminalRow>,
    pub observations: Vec<ObservationRow>,
    /// Observation counts per profile (engine provenance).
    pub counts: BTreeMap<String, serde_json::Value>,
    pub warnings: Vec<Warning>,
    /// Censored/imputation model details for model-assisted runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary: Option<SecondaryReference>,
}

fn fin(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

fn rejection_text(r: &CandidateRejection) -> String {
    match r {
        CandidateRejection::TooFewPoints { n, min } => {
            format!("too_few_points: {n} < min_points {min}")
        }
        CandidateRejection::AdjustedR2BelowMinimum { adjusted_r2, min } => {
            format!("adjusted_r2_below_minimum: {adjusted_r2:.6} < {min}")
        }
        CandidateRejection::HalfLifeSpanTooShort { n_half_lives, min } => {
            format!("half_life_span_too_short: {n_half_lives:.4} < {min}")
        }
        CandidateRejection::ExtrapolationTooHigh { pct, max } => {
            format!("extrapolation_too_high: {pct:.4}% > {max}%")
        }
        CandidateRejection::NonDecayingSlope => "non_decaying_slope".into(),
        CandidateRejection::OutsideAdjustedR2Tolerance {
            adjusted_r2,
            best,
            tolerance,
        } => format!(
            "outside_adjusted_r2_tolerance: {adjusted_r2:.6} < best {best:.6} - {tolerance}"
        ),
        CandidateRejection::NotSelectedByTieBreak => {
            "not_selected_by_tie_break (fewer points, lower adjusted R^2 or later start)".into()
        }
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= SECONDARY_TOLERANCE * a.abs().max(b.abs()).max(1.0)
}

/// Map each batch cell to its raw row index, mirroring `batch_from_columns`
/// (profiles in first-seen order; rows stably sorted by actual time).
fn cell_rows(raw: &RawColumns) -> Vec<Vec<usize>> {
    let mut order: Vec<&str> = Vec::new();
    let mut by: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
    for (i, id) in raw.ids.iter().enumerate() {
        by.entry(id.as_str())
            .or_insert_with(|| {
                order.push(id.as_str());
                Vec::new()
            })
            .push(i);
    }
    order
        .into_iter()
        .map(|id| {
            let mut rows = by.remove(id).unwrap();
            rows.sort_by(|&a, &b| raw.actual_time[a].total_cmp(&raw.actual_time[b]));
            rows
        })
        .collect()
}

fn diag_err(e: impl std::fmt::Display) -> AppError {
    AppError::internal(Stage::Diagnostics, e.to_string())
}

/// Compute diagnostics. `source_rows[i]` is the source-file row of raw row `i`.
pub fn compute(
    raw: &RawColumns,
    source_rows: &[usize],
    a: &EffectiveAnalysis,
    secondary_profiles: Option<usize>,
) -> AppResult<Diagnostics> {
    let batch: BatchInput = opnca_io::input::batch_from_columns(raw).map_err(diag_err)?;
    let n = batch.metadata.profile_ids.len();
    let t = batch.concentration.dim().1;
    let mut integration = a.integration;
    integration.bridge_missing = a.missingness == MissingnessPolicy::ExcludeAndBridge;

    // Terminal rows and the prepared batch, from the run's engine.
    let (origin, prepared, provenance, terminal) = match a.engine {
        EngineSpec::Tensor { .. } => {
            let engine = TensorEngine::new(NdarrayBackend);
            let prepared = engine
                .apply_conventional_policies(&batch, &a.blq, a.missingness)
                .map_err(diag_err)?;
            let term = engine
                .compute_terminal_metrics(&prepared.batch, &integration, &a.terminal)
                .map_err(diag_err)?;
            let rows: Vec<TerminalRow> = (0..n)
                .map(|i| {
                    let sel = term.selected[[i, 0]];
                    let g = |x: &ndarray::Array2<f64>| if sel { fin(x[[i, 0]]) } else { None };
                    TerminalRow {
                        profile_key: batch.metadata.profile_ids[i].0.clone(),
                        selected: sel,
                        start_time: g(&term.start_time),
                        n_points: g(&term.n_points),
                        lambda_z: g(&term.lambda_z),
                        intercept: g(&term.intercept),
                        anchor_time: g(&term.anchor_time),
                        adjusted_r2: g(&term.adjusted_r2),
                        half_life: g(&term.half_life),
                        terminal_span: g(&term.terminal_span),
                        n_half_lives: g(&term.n_half_lives),
                        tlast: fin(term.tlast[[i, 0]]),
                        clast: fin(term.clast[[i, 0]]),
                        pct_auc_extrapolated_obs: g(&term.pct_auc_extrapolated_obs),
                    }
                })
                .collect();
            let starts: Vec<Option<usize>> = (0..n)
                .map(|i| {
                    (term.selected[[i, 0]] && term.start_index[[i, 0]] >= 0)
                        .then(|| term.start_index[[i, 0]] as usize)
                })
                .collect();
            (
                "tensor_engine_run",
                prepared.batch,
                prepared.provenance,
                (rows, starts),
            )
        }
        EngineSpec::Reference { mode } => {
            let engine = ReferenceEngine::new(mode);
            let prepared = engine
                .apply_conventional_policies(&batch, &a.blq, a.missingness)
                .map_err(diag_err)?;
            let results = engine.compute_terminal(&prepared.batch, &integration, &a.terminal);
            let profiles: Vec<usize> = (0..n).collect();
            let evals = engine.terminal_candidate_evaluations(
                &prepared.batch,
                &integration,
                &a.terminal,
                &profiles,
            );
            let mut starts = Vec::with_capacity(n);
            let rows: Vec<TerminalRow> = results
                .iter()
                .zip(&evals)
                .enumerate()
                .map(|(i, (r, e))| {
                    let start_raw = e
                        .evaluations
                        .iter()
                        .find(|c| c.selected)
                        .map(|c| e.points[c.candidate.start].raw_index);
                    starts.push(start_raw);
                    TerminalRow {
                        profile_key: batch.metadata.profile_ids[i].0.clone(),
                        selected: r.is_some(),
                        start_time: r.and_then(|r| fin(r.start_time)),
                        n_points: r.map(|r| r.n_points as f64),
                        lambda_z: r.and_then(|r| fin(r.lambda_z)),
                        intercept: r.and_then(|r| fin(r.intercept)),
                        anchor_time: r.and(e.anchor_time),
                        adjusted_r2: r.and_then(|r| fin(r.adjusted_r2)),
                        half_life: r.and_then(|r| fin(r.half_life)),
                        terminal_span: r.and_then(|r| fin(r.terminal_span)),
                        n_half_lives: r.and_then(|r| fin(r.n_half_lives)),
                        tlast: r.and_then(|r| fin(r.tlast)),
                        clast: r.and_then(|r| fin(r.clast)),
                        pct_auc_extrapolated_obs: r.and_then(|r| fin(r.pct_auc_extrapolated_obs)),
                    }
                })
                .collect();
            (
                "reference_engine_run",
                prepared.batch,
                prepared.provenance,
                (rows, starts),
            )
        }
    };
    let (terminal_rows, starts) = terminal;

    // Observations with source rows.
    let rows_of = cell_rows(raw);
    let mut observations = Vec::new();
    let mut warnings = Vec::new();
    for i in 0..n {
        let key = &batch.metadata.profile_ids[i].0;
        let usable = |j: usize| {
            prepared.observed[[i, j]]
                && !prepared.structural[[i, j]]
                && !prepared.blq[[i, j]]
                && !prepared.missing[[i, j]]
                && !prepared.excluded[[i, j]]
        };
        let tmax_index = (0..t)
            .filter(|&j| usable(j))
            .fold(None::<usize>, |best, j| match best {
                Some(b) if prepared.concentration[[i, b]] >= prepared.concentration[[i, j]] => {
                    Some(b)
                }
                _ => Some(j),
            });
        for (pos, &raw_i) in rows_of[i].iter().enumerate() {
            let j = pos;
            let state = if batch.blq[[i, j]] {
                "blq"
            } else if batch.missing[[i, j]] {
                "missing"
            } else if batch.excluded[[i, j]] {
                "excluded"
            } else {
                "observed"
            };
            let handling = match state {
                "blq" if usable(j) => "blq_substituted",
                "blq" => "blq_excluded",
                "missing" => "missing",
                "excluded" => "excluded",
                _ if usable(j) => "used",
                _ => "excluded",
            };
            let in_terminal = starts[i].is_some_and(|s| {
                j >= s
                    && usable(j)
                    && prepared.concentration[[i, j]] > 0.0
                    && !(a.terminal.exclude_tmax && Some(j) == tmax_index)
            });
            let blank = matches!(state, "blq" | "missing") && raw.concentration[raw_i] == 0.0;
            observations.push(ObservationRow {
                profile_key: key.clone(),
                source_row: source_rows.get(raw_i).copied(),
                actual_time: batch.actual_time[[i, j]],
                nominal_time: batch.nominal_time.as_ref().map(|nt| nt[[i, j]]),
                concentration: (!blank).then_some(raw.concentration[raw_i]),
                concentration_prepared: usable(j).then_some(prepared.concentration[[i, j]]),
                lloq: batch.lloq.as_ref().map(|l| l[[i, j]]),
                state: state.into(),
                handling: handling.into(),
                in_terminal,
            });
        }
        // Review warnings.
        let row = &terminal_rows[i];
        if !row.selected {
            warnings.push(Warning {
                code: "terminal_fit_unavailable".into(),
                profile_key: key.clone(),
                message: "no terminal-phase regression met the selection rules; lambda_z, half-life, AUCinf and dependent metrics are unavailable".into(),
            });
        }
        if let Some(p) = row.pct_auc_extrapolated_obs.filter(|p| *p > 20.0) {
            warnings.push(Warning {
                code: "high_extrapolation".into(),
                profile_key: key.clone(),
                message: format!("{p:.1}% of AUCinf is extrapolated (20% is a common review threshold, not an opnca rule)"),
            });
        }
        let first_post = (0..t).find(|&j| usable(j) && batch.actual_time[[i, j]] > 0.0);
        if batch.metadata.route[i] == Route::Extravascular
            && first_post.is_some()
            && tmax_index == first_post
        {
            warnings.push(Warning {
                code: "cmax_at_first_observation".into(),
                profile_key: key.clone(),
                message: "Cmax is the first post-dose sample; the true peak may have been missed"
                    .into(),
            });
        }
    }

    let counts = batch
        .metadata
        .profile_ids
        .iter()
        .zip(&provenance)
        .map(|(p, prov)| (p.0.clone(), serde_json::to_value(prov).unwrap_or_default()))
        .collect();

    let model = if a.censored.is_some() || a.imputation.is_some() {
        Some(serde_json::Value::Array(
            crate::execute::legacy_diagnostics(&batch, a)?,
        ))
    } else {
        None
    };

    let secondary =
        match secondary_profiles {
            Some(limit) if a.censored.is_none() && a.imputation.is_none() => Some(
                secondary_reference(&batch, &prepared, &terminal_rows, a, &integration, limit)?,
            ),
            Some(_) => None,
            None => None,
        };

    Ok(Diagnostics {
        schema_version: DIAGNOSTICS_SCHEMA.into(),
        origin: origin.into(),
        terminal_basis: "observed_only".into(),
        terminal: terminal_rows,
        observations,
        counts,
        warnings,
        model,
        secondary,
    })
}

fn secondary_reference(
    batch: &BatchInput,
    run_prepared: &BatchInput,
    run_rows: &[TerminalRow],
    a: &EffectiveAnalysis,
    integration: &opnca_policy::IntegrationPolicy,
    limit: usize,
) -> AppResult<SecondaryReference> {
    let engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let prepared = engine
        .apply_conventional_policies(batch, &a.blq, a.missingness)
        .map_err(diag_err)?;
    let p = &prepared.batch;
    let bits = |x: &ndarray::Array2<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let masks_equal = p.observed == run_prepared.observed
        && p.blq == run_prepared.blq
        && p.missing == run_prepared.missing
        && p.excluded == run_prepared.excluded
        && p.structural == run_prepared.structural
        && bits(&p.concentration) == bits(&run_prepared.concentration);
    let n = batch.metadata.profile_ids.len();
    let profiles: Vec<usize> = (0..n.min(limit)).collect();
    let evals = engine.terminal_candidate_evaluations(p, integration, &a.terminal, &profiles);
    let mut out = Vec::new();
    for (&i, e) in profiles.iter().zip(&evals) {
        let candidates: Vec<SecondaryCandidate> = e
            .evaluations
            .iter()
            .map(|c| SecondaryCandidate {
                start_time: e.points[c.candidate.start].time,
                n: c.candidate.n,
                lambda_z: -c.candidate.slope,
                adjusted_r2: c.candidate.adjusted_r2,
                r2: c.candidate.r2,
                selected: c.selected,
                rejections: c.rejections.iter().map(rejection_text).collect(),
            })
            .collect();
        let reference_selected = candidates.iter().find(|c| c.selected).map(|c| SelectedFit {
            start_time: c.start_time,
            n: c.n as f64,
            lambda_z: c.lambda_z,
            adjusted_r2: c.adjusted_r2,
        });
        let r = &run_rows[i];
        let run_selected = r.selected.then(|| SelectedFit {
            start_time: r.start_time.unwrap_or(f64::NAN),
            n: r.n_points.unwrap_or(f64::NAN),
            lambda_z: r.lambda_z.unwrap_or(f64::NAN),
            adjusted_r2: r.adjusted_r2.unwrap_or(f64::NAN),
        });
        let (agrees, note) = match (&reference_selected, &run_selected) {
            (None, None) => (true, None),
            (Some(x), Some(y)) => {
                let ok = x.start_time == y.start_time
                    && x.n == y.n
                    && close(x.lambda_z, y.lambda_z)
                    && close(x.adjusted_r2, y.adjusted_r2);
                (
                    ok,
                    (!ok).then(|| {
                        format!(
                            "selections differ: reference starts at t={} with n={} (adj R^2 {:.8}); run starts at t={} with n={} (adj R^2 {:.8}); adj R^2 gap {:.3e} vs tolerance {}",
                            x.start_time, x.n, x.adjusted_r2, y.start_time, y.n, y.adjusted_r2,
                            (x.adjusted_r2 - y.adjusted_r2).abs(), a.terminal.adjusted_r2_tolerance
                        )
                    }),
                )
            }
            (Some(_), None) => (
                false,
                Some("the reference engine selected a suffix but the run did not".into()),
            ),
            (None, Some(_)) => (
                false,
                Some("the run selected a suffix but the reference engine did not".into()),
            ),
        };
        out.push(SecondaryProfile {
            profile_key: batch.metadata.profile_ids[i].0.clone(),
            candidates,
            reference_selected,
            run_selected,
            agrees,
            note,
        });
    }
    let verified = masks_equal && out.iter().all(|p| p.agrees);
    Ok(SecondaryReference {
        origin: "reference_engine_secondary".into(),
        mode: "rolling".into(),
        masks_equal,
        profiles: out,
        verified,
        truncated: n > limit,
    })
}

#[cfg(test)]
mod tests;
