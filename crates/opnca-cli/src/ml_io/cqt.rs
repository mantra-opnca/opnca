//! CSV I/O and presentation formatting for `opnca-ml`'s Concentration-QTc (C-QT)
//! module: the Garnett et al. white-paper linear mixed-effects model (random
//! intercept, optional random slope, optional categorical time covariate), the joint
//! pooled active/placebo model, rate-correction-method sensitivity, diagnostics, and
//! positive-control assay sensitivity.
//!
//! Like the sibling `dose_proportionality` and `metabolite` modules, this module is pure
//! statistics with no `opnca_types::BatchInput` involvement.

use std::collections::BTreeMap;
use std::path::Path;

use opnca_ml::{
    compute_placebo_corrected_delta_delta, evaluate_assay_sensitivity, evaluate_cqt_at_cmax,
    evaluate_cqt_diagnostics, evaluate_delta_delta_cmax, evaluate_rate_correction_sensitivity,
    fit_cqt_joint_model, fit_cqt_model, AssaySensitivityConfig, AssaySensitivityResult,
    CqtDiagnosticsReport, CqtJointObservation, CqtModelConfig, CqtModelFit, CqtObservation,
    CqtPrediction, DeltaDeltaQtcPair, PositiveControlObservation, RateCorrectionMethod,
    RateCorrectionSensitivityResult, RawQtObservation, SubjectBaseline, TimeCovariateMode,
};
use serde::Serialize;

use opnca_io::IoError;

fn open_reader(path: &Path) -> Result<csv::Reader<std::fs::File>, IoError> {
    csv::Reader::from_path(path).map_err(|source| IoError::Csv {
        path: path.display().to_string(),
        source,
    })
}

fn header_index(path: &Path, headers: &csv::StringRecord, name: &str) -> Result<usize, IoError> {
    headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case(name))
        .ok_or_else(|| IoError::MissingColumn {
            path: path.display().to_string(),
            column: name.to_string(),
        })
}

fn opt_header_index(headers: &csv::StringRecord, name: &str) -> Option<usize> {
    headers.iter().position(|h| h.eq_ignore_ascii_case(name))
}

fn parse_f64(column: &str, row: usize, raw: &str) -> Result<f64, IoError> {
    raw.trim()
        .parse::<f64>()
        .map_err(|e| IoError::InvalidValue {
            column: column.to_string(),
            row,
            value: raw.to_string(),
            reason: e.to_string(),
        })
}

fn parse_bool(column: &str, row: usize, raw: &str) -> Result<bool, IoError> {
    match raw.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "active" => Ok(true),
        "0" | "false" | "no" | "placebo" => Ok(false),
        other => Err(IoError::InvalidValue {
            column: column.to_string(),
            row,
            value: other.to_string(),
            reason: "expected 1/0, true/false, yes/no, or active/placebo".to_string(),
        }),
    }
}

fn subject_index_map(ids: &[String]) -> Vec<usize> {
    let mut index_of: BTreeMap<&str, usize> = BTreeMap::new();
    let mut next = 0usize;
    ids.iter()
        .map(|id| {
            *index_of.entry(id.as_str()).or_insert_with(|| {
                let idx = next;
                next += 1;
                idx
            })
        })
        .collect()
}

pub fn parse_rate_correction_method(raw: &str) -> Result<RateCorrectionMethod, String> {
    match raw.to_lowercase().as_str() {
        "fridericia" => Ok(RateCorrectionMethod::Fridericia),
        "bazett" => Ok(RateCorrectionMethod::Bazett),
        "framingham" => Ok(RateCorrectionMethod::Framingham),
        "hodges" => Ok(RateCorrectionMethod::Hodges),
        other => Err(format!(
            "unrecognized rate correction method {other:?} (expected fridericia, bazett, \
             framingham, or hodges; individualized-exponent correction is not exposed via CLI/R)"
        )),
    }
}

// ---------------------------------------------------------------------------
// Observations mode
// ---------------------------------------------------------------------------

pub struct CqtObservationCsvColumns {
    pub subject_id: String,
    pub concentration: String,
    pub delta_qtc: String,
    pub time: Option<String>,
}

impl Default for CqtObservationCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            concentration: "CONCENTRATION".to_string(),
            delta_qtc: "DELTA_QTC".to_string(),
            time: Some("TIME".to_string()),
        }
    }
}

pub fn read_cqt_observations(
    path: &Path,
    columns: &CqtObservationCsvColumns,
) -> Result<Vec<CqtObservation>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let conc_idx = header_index(path, &headers, &columns.concentration)?;
    let dqtc_idx = header_index(path, &headers, &columns.delta_qtc)?;
    let time_idx = columns
        .time
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));

    let mut raw_ids = Vec::new();
    let mut rows: Vec<(f64, f64, Option<f64>)> = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        raw_ids.push(record[subj_idx].to_string());
        let time = match time_idx {
            Some(i) if !record[i].trim().is_empty() => {
                Some(parse_f64("time", row_idx, &record[i])?)
            }
            _ => None,
        };
        rows.push((
            parse_f64("concentration", row_idx, &record[conc_idx])?,
            parse_f64("delta_qtc", row_idx, &record[dqtc_idx])?,
            time,
        ));
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }
    let subject_ids = subject_index_map(&raw_ids);
    Ok(rows
        .into_iter()
        .zip(subject_ids)
        .map(
            |((concentration, delta_qtc, time), subject_id)| CqtObservation {
                subject_id,
                concentration,
                delta_qtc,
                time,
            },
        )
        .collect())
}

pub struct CqtJointCsvColumns {
    pub subject_id: String,
    pub treatment_active: String,
    pub concentration: String,
    pub delta_qtc: String,
    pub time: Option<String>,
}

impl Default for CqtJointCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            treatment_active: "TREATMENT_ACTIVE".to_string(),
            concentration: "CONCENTRATION".to_string(),
            delta_qtc: "DELTA_QTC".to_string(),
            time: Some("TIME".to_string()),
        }
    }
}

pub fn read_cqt_joint_observations(
    path: &Path,
    columns: &CqtJointCsvColumns,
) -> Result<Vec<CqtJointObservation>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let treat_idx = header_index(path, &headers, &columns.treatment_active)?;
    let conc_idx = header_index(path, &headers, &columns.concentration)?;
    let dqtc_idx = header_index(path, &headers, &columns.delta_qtc)?;
    let time_idx = columns
        .time
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));

    let mut raw_ids = Vec::new();
    let mut rows: Vec<(bool, f64, f64, Option<f64>)> = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        raw_ids.push(record[subj_idx].to_string());
        let time = match time_idx {
            Some(i) if !record[i].trim().is_empty() => {
                Some(parse_f64("time", row_idx, &record[i])?)
            }
            _ => None,
        };
        rows.push((
            parse_bool("treatment_active", row_idx, &record[treat_idx])?,
            parse_f64("concentration", row_idx, &record[conc_idx])?,
            parse_f64("delta_qtc", row_idx, &record[dqtc_idx])?,
            time,
        ));
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }
    let subject_ids = subject_index_map(&raw_ids);
    Ok(rows
        .into_iter()
        .zip(subject_ids)
        .map(
            |((treatment_active, concentration, delta_qtc, time), subject_id)| {
                CqtJointObservation {
                    subject_id,
                    treatment_active,
                    concentration,
                    delta_qtc,
                    time,
                }
            },
        )
        .collect())
}

pub struct DeltaDeltaPairCsvColumns {
    pub subject_id: String,
    pub concentration: String,
    pub active_delta_qtc: String,
    pub placebo_delta_qtc: String,
    pub time: Option<String>,
}

impl Default for DeltaDeltaPairCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            concentration: "CONCENTRATION".to_string(),
            active_delta_qtc: "ACTIVE_DELTA_QTC".to_string(),
            placebo_delta_qtc: "PLACEBO_DELTA_QTC".to_string(),
            time: Some("TIME".to_string()),
        }
    }
}

pub fn read_delta_delta_pairs(
    path: &Path,
    columns: &DeltaDeltaPairCsvColumns,
) -> Result<Vec<DeltaDeltaQtcPair>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let conc_idx = header_index(path, &headers, &columns.concentration)?;
    let active_idx = header_index(path, &headers, &columns.active_delta_qtc)?;
    let placebo_idx = header_index(path, &headers, &columns.placebo_delta_qtc)?;
    let time_idx = columns
        .time
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));

    let mut raw_ids = Vec::new();
    let mut rows: Vec<(f64, f64, f64, Option<f64>)> = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        raw_ids.push(record[subj_idx].to_string());
        let time = match time_idx {
            Some(i) if !record[i].trim().is_empty() => {
                Some(parse_f64("time", row_idx, &record[i])?)
            }
            _ => None,
        };
        rows.push((
            parse_f64("concentration", row_idx, &record[conc_idx])?,
            parse_f64("active_delta_qtc", row_idx, &record[active_idx])?,
            parse_f64("placebo_delta_qtc", row_idx, &record[placebo_idx])?,
            time,
        ));
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }
    let subject_ids = subject_index_map(&raw_ids);
    Ok(rows
        .into_iter()
        .zip(subject_ids)
        .map(
            |((concentration, active_delta_qtc, placebo_delta_qtc, time), subject_id)| {
                DeltaDeltaQtcPair {
                    subject_id,
                    concentration,
                    active_delta_qtc,
                    placebo_delta_qtc,
                    time,
                }
            },
        )
        .collect())
}

pub struct BaselineCsvColumns {
    pub subject_id: String,
    pub qt_ms: String,
    pub rr_ms: String,
}

impl Default for BaselineCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            qt_ms: "BASELINE_QT_MS".to_string(),
            rr_ms: "BASELINE_RR_MS".to_string(),
        }
    }
}

/// Reads a baseline QT/RR (or already rate-corrected QTc/RR) CSV -- used both as
/// `opnca_ml::check_baseline_rate_correction`'s adequacy-check input (paired arrays
/// only, no subject linkage needed) and, keyed by subject, as [`SubjectBaseline`] rows
/// for `--mode raw-qt`'s per-method rate correction of each subject's own baseline.
pub fn read_baselines(
    path: &Path,
    columns: &BaselineCsvColumns,
) -> Result<Vec<SubjectBaseline>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let qt_idx = header_index(path, &headers, &columns.qt_ms)?;
    let rr_idx = header_index(path, &headers, &columns.rr_ms)?;
    let mut out = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        out.push(SubjectBaseline {
            subject_id: 0, // resolved below against the raw-qt subject index map
            baseline_qt_ms: parse_f64("baseline_qt_ms", row_idx, &record[qt_idx])?,
            baseline_rr_ms: parse_f64("baseline_rr_ms", row_idx, &record[rr_idx])?,
        });
        // Keep the raw string id alongside by reusing subject_id as a placeholder;
        // callers that need the string->usize mapping call `read_baselines_raw`.
        let _ = &record[subj_idx];
    }
    if out.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(out)
}

/// Like [`read_baselines`], but also returns each row's raw string subject id, so a
/// caller (e.g. `--mode raw-qt`) can resolve baselines against the same subject index
/// map used for the raw QT/RR observations rather than a fresh, inconsistent one.
pub fn read_baselines_raw(
    path: &Path,
    columns: &BaselineCsvColumns,
) -> Result<Vec<(String, f64, f64)>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let qt_idx = header_index(path, &headers, &columns.qt_ms)?;
    let rr_idx = header_index(path, &headers, &columns.rr_ms)?;
    let mut out = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        out.push((
            record[subj_idx].to_string(),
            parse_f64("baseline_qt_ms", row_idx, &record[qt_idx])?,
            parse_f64("baseline_rr_ms", row_idx, &record[rr_idx])?,
        ));
    }
    if out.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(out)
}

pub struct RawQtCsvColumns {
    pub subject_id: String,
    pub concentration: String,
    pub qt_ms: String,
    pub rr_ms: String,
    pub time: Option<String>,
}

impl Default for RawQtCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            concentration: "CONCENTRATION".to_string(),
            qt_ms: "QT_MS".to_string(),
            rr_ms: "RR_MS".to_string(),
            time: Some("TIME".to_string()),
        }
    }
}

/// Reads raw (uncorrected) QT/RR observations plus a matching baseline CSV, resolving
/// both against the same subject index map (built from the observation file's own
/// subject order) so [`evaluate_rate_correction_sensitivity`] can match them.
pub fn read_raw_qt_with_baselines(
    obs_path: &Path,
    obs_columns: &RawQtCsvColumns,
    baseline_path: &Path,
    baseline_columns: &BaselineCsvColumns,
) -> Result<(Vec<RawQtObservation>, Vec<SubjectBaseline>), IoError> {
    let mut reader = open_reader(obs_path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: obs_path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(obs_path, &headers, &obs_columns.subject_id)?;
    let conc_idx = header_index(obs_path, &headers, &obs_columns.concentration)?;
    let qt_idx = header_index(obs_path, &headers, &obs_columns.qt_ms)?;
    let rr_idx = header_index(obs_path, &headers, &obs_columns.rr_ms)?;
    let time_idx = obs_columns
        .time
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));

    let mut raw_ids = Vec::new();
    let mut rows: Vec<(Option<f64>, f64, f64, f64)> = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: obs_path.display().to_string(),
            source,
        })?;
        raw_ids.push(record[subj_idx].to_string());
        let time = match time_idx {
            Some(i) if !record[i].trim().is_empty() => {
                Some(parse_f64("time", row_idx, &record[i])?)
            }
            _ => None,
        };
        rows.push((
            time,
            parse_f64("concentration", row_idx, &record[conc_idx])?,
            parse_f64("qt_ms", row_idx, &record[qt_idx])?,
            parse_f64("rr_ms", row_idx, &record[rr_idx])?,
        ));
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }

    let mut index_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut next = 0usize;
    let mut subject_ids = Vec::with_capacity(raw_ids.len());
    for id in &raw_ids {
        let idx = *index_of.entry(id.clone()).or_insert_with(|| {
            let idx = next;
            next += 1;
            idx
        });
        subject_ids.push(idx);
    }

    let observations = rows
        .into_iter()
        .zip(subject_ids)
        .map(
            |((time, concentration, qt_ms, rr_ms), subject_id)| RawQtObservation {
                subject_id,
                time,
                concentration,
                qt_ms,
                rr_ms,
            },
        )
        .collect();

    let baseline_rows = read_baselines_raw(baseline_path, baseline_columns)?;
    let baselines = baseline_rows
        .into_iter()
        .filter_map(|(id, qt, rr)| {
            index_of.get(&id).map(|&subject_id| SubjectBaseline {
                subject_id,
                baseline_qt_ms: qt,
                baseline_rr_ms: rr,
            })
        })
        .collect();

    Ok((observations, baselines))
}

pub struct PositiveControlCsvColumns {
    pub subject_id: String,
    pub time: String,
    pub delta_delta_qtc: String,
}

impl Default for PositiveControlCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            time: "TIME".to_string(),
            delta_delta_qtc: "DELTA_DELTA_QTC".to_string(),
        }
    }
}

pub fn read_positive_control_observations(
    path: &Path,
    columns: &PositiveControlCsvColumns,
) -> Result<Vec<PositiveControlObservation>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let time_idx = header_index(path, &headers, &columns.time)?;
    let dqtc_idx = header_index(path, &headers, &columns.delta_delta_qtc)?;

    let mut raw_ids = Vec::new();
    let mut rows: Vec<(f64, f64)> = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        raw_ids.push(record[subj_idx].to_string());
        rows.push((
            parse_f64("time", row_idx, &record[time_idx])?,
            parse_f64("delta_delta_qtc", row_idx, &record[dqtc_idx])?,
        ));
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }
    let subject_ids = subject_index_map(&raw_ids);
    Ok(rows
        .into_iter()
        .zip(subject_ids)
        .map(
            |((time, delta_delta_qtc), subject_id)| PositiveControlObservation {
                subject_id,
                time,
                delta_delta_qtc,
            },
        )
        .collect())
}

// ---------------------------------------------------------------------------
// Reports and presentation
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct CqtFitReport {
    pub fit: CqtModelFit,
    pub therapeutic: CqtPrediction,
    pub supratherapeutic: Option<CqtPrediction>,
    pub diagnostics: Option<CqtDiagnosticsReport>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_cqt_fit_report(
    fit: CqtModelFit,
    observations_for_diagnostics: Option<&[CqtObservation]>,
    baseline_qtc_ms: Option<&[f64]>,
    baseline_rr_ms: Option<&[f64]>,
    therapeutic_cmax: f64,
    supratherapeutic_cmax: Option<f64>,
    config: &CqtModelConfig,
    delta_delta: bool,
    include_intercept: bool,
) -> Result<CqtFitReport, String> {
    let (therapeutic, supratherapeutic) = if delta_delta {
        evaluate_delta_delta_cmax(
            &fit,
            therapeutic_cmax,
            supratherapeutic_cmax,
            config,
            include_intercept,
        )
    } else {
        evaluate_cqt_at_cmax(&fit, therapeutic_cmax, supratherapeutic_cmax, config)
    };
    let diagnostics = match observations_for_diagnostics {
        Some(obs) => Some(evaluate_cqt_diagnostics(
            obs,
            &fit,
            baseline_qtc_ms,
            baseline_rr_ms,
        )?),
        None => None,
    };
    Ok(CqtFitReport {
        fit,
        therapeutic,
        supratherapeutic,
        diagnostics,
    })
}

pub fn format_cqt_fit_table(report: &CqtFitReport) -> String {
    let f = &report.fit;
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("CONCENTRATION-QTc (C-QT) LINEAR MIXED-EFFECTS MODEL\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "Observations           : {} ({} subjects)\n",
        f.n_observations, f.n_subjects
    ));
    out.push_str(&format!(
        "Intercept              : {:.4} ms  (SE {:.4})\n",
        f.intercept, f.se_intercept
    ));
    out.push_str(&format!(
        "Slope (concentration)  : {:.4} ms/unit  (SE {:.4})\n",
        f.slope, f.se_slope
    ));
    out.push_str(&format!(
        "p-value (slope = 0)    : {:.4e}\n",
        f.p_value_slope
    ));
    out.push_str(&format!(
        "sigma_between / sigma  : {:.4} / {:.4} ms   R^2: {:.4}   df: {}\n",
        f.sigma_between, f.sigma_residual, f.r_squared, f.residual_df
    ));
    if let Some(sd) = f.random_slope_sd {
        out.push_str(&format!(
            "Random slope SD        : {:.4}   correlation(b0,b1): {:.4}\n",
            sd,
            f.random_effect_correlation.unwrap_or(f64::NAN)
        ));
    }
    if let Some(idx) = f
        .fixed_effect_names
        .iter()
        .position(|n| n == "treatment_active")
    {
        let est = f.fixed_effect_estimates[idx];
        let se = f.fixed_effect_cov[idx][idx].max(0.0).sqrt();
        out.push_str(&format!(
            "Treatment (placebo-shift) effect: {est:.4} ms  (SE {se:.4}) -- non-concentration-mediated intercept shift\n",
        ));
    }
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str(&format!(
        "At therapeutic Cmax={:.4}: predicted {:.4} ms, 90% CI [{:.4}, {:.4}], ICH E14 negative: {}\n",
        report.therapeutic.concentration,
        report.therapeutic.predicted_delta_qtc,
        report.therapeutic.ci_lower,
        report.therapeutic.ci_upper,
        if report.therapeutic.ich_e14_negative { "YES" } else { "NO" }
    ));
    if let Some(supra) = &report.supratherapeutic {
        out.push_str(&format!(
            "At supratherapeutic Cmax={:.4}: predicted {:.4} ms, 90% CI [{:.4}, {:.4}], ICH E14 negative: {}\n",
            supra.concentration,
            supra.predicted_delta_qtc,
            supra.ci_lower,
            supra.ci_upper,
            if supra.ich_e14_negative { "YES" } else { "NO" }
        ));
    }
    if let Some(diag) = &report.diagnostics {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str(&format!(
            "Linearity check        : is_linear={}  p_curvature={:.4e}\n",
            diag.linearity.is_linear, diag.linearity.p_value_curvature
        ));
        if let Some(h) = &diag.hysteresis {
            out.push_str(&format!(
                "Hysteresis screen       : detected={}  p={:.4e}\n",
                h.hysteresis_detected, h.p_value
            ));
        }
        if let Some(b) = &diag.baseline_correction {
            out.push_str(&format!(
                "Baseline rate correction: adequate={}  p={:.4e}\n",
                b.adequate_rate_correction, b.p_value
            ));
        }
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn cqt_fit_to_csv(report: &CqtFitReport) -> String {
    let f = &report.fit;
    let mut out = String::from("field,value\n");
    out.push_str(&format!("n_observations,{}\n", f.n_observations));
    out.push_str(&format!("n_subjects,{}\n", f.n_subjects));
    out.push_str(&format!("intercept,{}\n", f.intercept));
    out.push_str(&format!("se_intercept,{}\n", f.se_intercept));
    out.push_str(&format!("slope,{}\n", f.slope));
    out.push_str(&format!("se_slope,{}\n", f.se_slope));
    out.push_str(&format!("p_value_slope,{}\n", f.p_value_slope));
    out.push_str(&format!("sigma_between,{}\n", f.sigma_between));
    out.push_str(&format!("sigma_residual,{}\n", f.sigma_residual));
    out.push_str(&format!("r_squared,{}\n", f.r_squared));
    out.push_str(&format!("residual_df,{}\n", f.residual_df));
    out.push_str(&format!(
        "random_slope_sd,{}\n",
        f.random_slope_sd.map(|v| v.to_string()).unwrap_or_default()
    ));
    out.push_str(&format!(
        "random_effect_correlation,{}\n",
        f.random_effect_correlation
            .map(|v| v.to_string())
            .unwrap_or_default()
    ));
    out.push_str(&format!(
        "therapeutic_concentration,{}\n",
        report.therapeutic.concentration
    ));
    out.push_str(&format!(
        "therapeutic_predicted_delta_qtc,{}\n",
        report.therapeutic.predicted_delta_qtc
    ));
    out.push_str(&format!(
        "therapeutic_ci_lower,{}\n",
        report.therapeutic.ci_lower
    ));
    out.push_str(&format!(
        "therapeutic_ci_upper,{}\n",
        report.therapeutic.ci_upper
    ));
    out.push_str(&format!(
        "therapeutic_ich_e14_negative,{}\n",
        report.therapeutic.ich_e14_negative
    ));
    if let Some(supra) = &report.supratherapeutic {
        out.push_str(&format!(
            "supratherapeutic_concentration,{}\n",
            supra.concentration
        ));
        out.push_str(&format!(
            "supratherapeutic_predicted_delta_qtc,{}\n",
            supra.predicted_delta_qtc
        ));
        out.push_str(&format!("supratherapeutic_ci_lower,{}\n", supra.ci_lower));
        out.push_str(&format!("supratherapeutic_ci_upper,{}\n", supra.ci_upper));
        out.push_str(&format!(
            "supratherapeutic_ich_e14_negative,{}\n",
            supra.ich_e14_negative
        ));
    }
    if let Some(diag) = &report.diagnostics {
        out.push_str(&format!(
            "linearity_is_linear,{}\n",
            diag.linearity.is_linear
        ));
        out.push_str(&format!(
            "linearity_p_value_curvature,{}\n",
            diag.linearity.p_value_curvature
        ));
        if let Some(h) = &diag.hysteresis {
            out.push_str(&format!("hysteresis_detected,{}\n", h.hysteresis_detected));
            out.push_str(&format!("hysteresis_p_value,{}\n", h.p_value));
        }
        if let Some(b) = &diag.baseline_correction {
            out.push_str(&format!(
                "baseline_adequate_rate_correction,{}\n",
                b.adequate_rate_correction
            ));
            out.push_str(&format!("baseline_p_value,{}\n", b.p_value));
        }
    }
    out.push('\n');
    out.push_str("fixed_effect_name,estimate\n");
    for (name, est) in f
        .fixed_effect_names
        .iter()
        .zip(f.fixed_effect_estimates.iter())
    {
        out.push_str(&format!("{name},{est}\n"));
    }
    out
}

pub fn format_rate_correction_sensitivity_table(
    results: &[RateCorrectionSensitivityResult],
    any_disagreement: bool,
) -> String {
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("RATE-CORRECTION-METHOD SENSITIVITY (ICH E14 decision by QTc formula)\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "{:>16} {:>14} {:>26} {:>18}\n",
        "method", "predicted_ms", "90% CI", "ich_e14_negative"
    ));
    for r in results {
        out.push_str(&format!(
            "{:>16?} {:>14.4} {:>12.4} - {:<12.4} {:>18}\n",
            r.method,
            r.prediction.predicted_delta_qtc,
            r.prediction.ci_lower,
            r.prediction.ci_upper,
            if r.prediction.ich_e14_negative {
                "YES"
            } else {
                "NO"
            }
        ));
    }
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str(&format!(
        "Any disagreement across methods: {}\n",
        if any_disagreement {
            "YES -- regulatory decision is formula-sensitive"
        } else {
            "no"
        }
    ));
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn rate_correction_sensitivity_to_csv(
    results: &[RateCorrectionSensitivityResult],
    any_disagreement: bool,
) -> String {
    let mut out = String::from(
        "method,predicted_delta_qtc,ci_lower,ci_upper,ich_e14_negative,any_disagreement\n",
    );
    for r in results {
        out.push_str(&format!(
            "{:?},{},{},{},{},{}\n",
            r.method,
            r.prediction.predicted_delta_qtc,
            r.prediction.ci_lower,
            r.prediction.ci_upper,
            r.prediction.ich_e14_negative,
            any_disagreement
        ));
    }
    out
}

pub fn format_assay_sensitivity_table(result: &AssaySensitivityResult) -> String {
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("POSITIVE-CONTROL ASSAY SENSITIVITY (e.g. moxifloxacin)\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "{:>10} {:>14} {:>14} {:>6}\n",
        "time", "mean_dd_qtc", "ci_lower", "n"
    ));
    for tp in &result.per_timepoint {
        out.push_str(&format!(
            "{:>10.3} {:>14.4} {:>14.4} {:>6}\n",
            tp.time, tp.mean_delta_delta_qtc, tp.ci_lower, tp.n
        ));
    }
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str(&format!(
        "Assay sensitive (any timepoint CI lower > {} ms): {}\n",
        result.lower_bound_ms,
        if result.assay_sensitive { "YES" } else { "NO" }
    ));
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn assay_sensitivity_to_csv(result: &AssaySensitivityResult) -> String {
    let mut out = String::from("time,mean_delta_delta_qtc,ci_lower,n\n");
    for tp in &result.per_timepoint {
        out.push_str(&format!(
            "{},{},{},{}\n",
            tp.time, tp.mean_delta_delta_qtc, tp.ci_lower, tp.n
        ));
    }
    out.push('\n');
    out.push_str("field,value\n");
    out.push_str(&format!("assay_sensitive,{}\n", result.assay_sensitive));
    out.push_str(&format!("lower_bound_ms,{}\n", result.lower_bound_ms));
    out
}

/// Re-exported for the CLI/R layer's convenience so callers only need `crate::ml_io::cqt`.
pub fn default_assay_sensitivity_config(lower_bound_ms: f64, alpha: f64) -> AssaySensitivityConfig {
    AssaySensitivityConfig {
        lower_bound_ms,
        alpha,
    }
}

pub fn run_assay_sensitivity(
    observations: &[PositiveControlObservation],
    config: &AssaySensitivityConfig,
) -> Result<AssaySensitivityResult, String> {
    evaluate_assay_sensitivity(observations, config)
}

pub fn run_rate_correction_sensitivity(
    raw_observations: &[RawQtObservation],
    baselines: &[SubjectBaseline],
    methods: &[RateCorrectionMethod],
    config: &CqtModelConfig,
    cmax: f64,
) -> Result<(Vec<RateCorrectionSensitivityResult>, bool), String> {
    evaluate_rate_correction_sensitivity(raw_observations, baselines, methods, config, cmax)
}

pub fn run_cqt_model(
    observations: &[CqtObservation],
    config: &CqtModelConfig,
) -> Result<CqtModelFit, String> {
    fit_cqt_model(observations, config)
}

pub fn run_cqt_joint_model(
    observations: &[CqtJointObservation],
    config: &CqtModelConfig,
) -> Result<CqtModelFit, String> {
    fit_cqt_joint_model(observations, config)
}

pub fn delta_delta_from_pairs(pairs: &[DeltaDeltaQtcPair]) -> Vec<CqtObservation> {
    compute_placebo_corrected_delta_delta(pairs)
}

pub fn build_time_covariate(categorical: bool, bin_tolerance_hours: f64) -> TimeCovariateMode {
    if categorical {
        TimeCovariateMode::Categorical {
            bin_tolerance_hours,
        }
    } else {
        TimeCovariateMode::None
    }
}
