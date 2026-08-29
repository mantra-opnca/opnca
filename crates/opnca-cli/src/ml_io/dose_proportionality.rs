//! CSV I/O and presentation formatting for `opnca-ml`'s dose-proportionality module
//! (Gough/Smith/Hummel power model, curvature/ANOVA diagnostics, lack-of-fit).
//!
//! The module itself is a flat statistical estimator with no `opnca_types::BatchInput`
//! involvement, so this file's job is narrow: turn a CSV (CLI) or already-parsed R
//! columns (R binding) into `Vec<DoseObservation>`, and turn the resulting reports back
//! into table/CSV/JSON presentation shapes both callers share.

use std::collections::BTreeMap;
use std::path::Path;

use opnca_ml::{
    compile_dose_proportionality_csr_summary, evaluate_dose_proportionality, DoseObservation,
    DoseProportionalityCsrSummary, DoseProportionalityDecision, HummelCriteria,
};
use serde::Serialize;

use opnca_io::IoError;

pub struct DoseProportionalityCsvColumns {
    pub subject_id: String,
    pub dose: String,
    pub metric_value: String,
}

impl Default for DoseProportionalityCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            dose: "DOSE".to_string(),
            metric_value: "METRIC_VALUE".to_string(),
        }
    }
}

/// Reads a dose-proportionality CSV (one row per subject x dose observation).
pub fn read_dose_observations(
    path: &Path,
    columns: &DoseProportionalityCsvColumns,
) -> Result<Vec<DoseObservation>, IoError> {
    let mut reader = csv::Reader::from_path(path).map_err(|source| IoError::Csv {
        path: path.display().to_string(),
        source,
    })?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let index_of = |name: &str| -> Result<usize, IoError> {
        headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| IoError::MissingColumn {
                path: path.display().to_string(),
                column: name.to_string(),
            })
    };
    let subj_idx = index_of(&columns.subject_id)?;
    let dose_idx = index_of(&columns.dose)?;
    let metric_idx = index_of(&columns.metric_value)?;

    let mut subject_ids = Vec::new();
    let mut doses = Vec::new();
    let mut metric_values = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        subject_ids.push(record[subj_idx].to_string());
        doses.push(parse_f64(path, "dose", row_idx, &record[dose_idx])?);
        metric_values.push(parse_f64(
            path,
            "metric_value",
            row_idx,
            &record[metric_idx],
        )?);
    }
    if subject_ids.is_empty() {
        return Err(IoError::Empty);
    }
    build_dose_observations(&subject_ids, &doses, &metric_values)
}

fn parse_f64(path: &Path, column: &str, row: usize, raw: &str) -> Result<f64, IoError> {
    raw.trim()
        .parse::<f64>()
        .map_err(|e| IoError::InvalidValue {
            column: column.to_string(),
            row,
            value: raw.to_string(),
            reason: e.to_string(),
        })
        .map_err(|_| IoError::InvalidValue {
            column: column.to_string(),
            row,
            value: format!("{raw:?} in {}", path.display()),
            reason: "not a valid f64".to_string(),
        })
}

/// Builds [`DoseObservation`]s from already-parsed parallel columns (shared by the CSV
/// reader above and the R binding, which extracts columns from a data.frame directly).
/// String subject IDs are mapped to `DoseObservation::subject_id`'s `usize` clustering
/// key in first-seen order -- the mapping is arbitrary but stable and consistent within
/// one call, which is all the cluster-robust sandwich estimator needs.
pub fn build_dose_observations(
    subject_ids: &[String],
    doses: &[f64],
    metric_values: &[f64],
) -> Result<Vec<DoseObservation>, IoError> {
    if subject_ids.len() != doses.len() || subject_ids.len() != metric_values.len() {
        return Err(IoError::InvalidValue {
            column: "subject_id/dose/metric_value".to_string(),
            row: 0,
            value: format!(
                "{} subject_ids, {} doses, {} metric_values",
                subject_ids.len(),
                doses.len(),
                metric_values.len()
            ),
            reason: "column lengths must match".to_string(),
        });
    }
    let mut index_of_subject: BTreeMap<&str, usize> = BTreeMap::new();
    let mut next_index = 0usize;
    let mut observations = Vec::with_capacity(subject_ids.len());
    for i in 0..subject_ids.len() {
        let idx = *index_of_subject
            .entry(subject_ids[i].as_str())
            .or_insert_with(|| {
                let idx = next_index;
                next_index += 1;
                idx
            });
        observations.push(DoseObservation {
            subject_id: idx,
            dose: doses[i],
            metric_value: metric_values[i],
        });
    }
    Ok(observations)
}

#[derive(Debug, Serialize)]
pub struct DoseProportionalityReport {
    pub n_subjects: usize,
    pub strict: DoseProportionalityCsrSummary,
    pub liberal_decision: DoseProportionalityDecision,
}

#[derive(Clone, Copy)]
pub struct DoseProportionalityRunConfig {
    pub strict_criteria: HummelCriteria,
    pub liberal_criteria: HummelCriteria,
    pub min_dose: Option<f64>,
    pub max_dose: Option<f64>,
    pub curvature_proportionality_tolerance: f64,
    pub lack_of_fit_alpha: f64,
}

impl Default for DoseProportionalityRunConfig {
    fn default() -> Self {
        Self {
            strict_criteria: HummelCriteria::default(),
            liberal_criteria: HummelCriteria::liberal_exploratory(),
            min_dose: None,
            max_dose: None,
            curvature_proportionality_tolerance: 0.08,
            lack_of_fit_alpha: 0.05,
        }
    }
}

/// Runs the full CSR-standard bundle (strict + liberal Hummel decisions, curvature/ANOVA,
/// lack-of-fit) -- the shared entry point for both the CLI and the R binding.
pub fn run_dose_proportionality(
    observations: &[DoseObservation],
    config: &DoseProportionalityRunConfig,
) -> Result<DoseProportionalityReport, String> {
    let min_dose = config.min_dose.unwrap_or_else(|| {
        observations
            .iter()
            .map(|o| o.dose)
            .fold(f64::INFINITY, f64::min)
    });
    let max_dose = config.max_dose.unwrap_or_else(|| {
        observations
            .iter()
            .map(|o| o.dose)
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let strict = compile_dose_proportionality_csr_summary(
        observations,
        &config.strict_criteria,
        min_dose,
        max_dose,
        config.curvature_proportionality_tolerance,
        config.lack_of_fit_alpha,
    )?;
    let liberal_decision = evaluate_dose_proportionality(
        &strict.power_model_fit,
        min_dose,
        max_dose,
        &config.liberal_criteria,
    )?;
    let n_subjects = observations
        .iter()
        .map(|o| o.subject_id)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Ok(DoseProportionalityReport {
        n_subjects,
        strict,
        liberal_decision,
    })
}

pub fn format_dose_proportionality_table(report: &DoseProportionalityReport) -> String {
    let fit = &report.strict.power_model_fit;
    let decision = &report.strict.decision;
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("DOSE PROPORTIONALITY: POWER MODEL  ln(Y) = alpha + beta * ln(Dose)\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "Observations          : {} ({} subjects)\n",
        fit.n_observations, fit.n_subjects
    ));
    out.push_str(&format!("SE method             : {:?}\n", fit.se_method));
    out.push_str(&format!(
        "beta (slope)          : {:.4}  (SE {:.4})\n",
        fit.beta_slope, fit.se_beta
    ));
    out.push_str(&format!(
        "beta 90% CI           : [{:.4}, {:.4}]\n",
        fit.ci_beta_lower, fit.ci_beta_upper
    ));
    out.push_str(&format!(
        "p-value (beta = 1)    : {:.4e}\n",
        fit.p_value_slope_one
    ));
    out.push_str(&format!(
        "R-squared             : {:.4}   residual df: {}\n",
        fit.r_squared, fit.residual_df
    ));
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str(&format!(
        "Dose ratio            : {:.3}  [{:.3}, {:.3}]\n",
        decision.dose_ratio, decision.min_dose, decision.max_dose
    ));
    out.push_str(&format!(
        "GMR at dose ratio     : {:.4}  90% CI [{:.4}, {:.4}]\n",
        decision.gmr_at_dose_ratio, decision.gmr_ci_lower, decision.gmr_ci_upper
    ));
    out.push_str(&format!(
        "Strict (Hummel) PASS  : {}   classification: {:?}\n",
        if decision.is_dose_proportional {
            "YES"
        } else {
            "NO"
        },
        decision.classification
    ));
    out.push_str(&format!(
        "Liberal (0.5-2.0) PASS: {}   classification: {:?}\n",
        if report.liberal_decision.is_dose_proportional {
            "YES"
        } else {
            "NO"
        },
        report.liberal_decision.classification
    ));
    if let Some(lof) = &report.strict.lack_of_fit {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str(&format!(
            "Lack-of-fit F-test    : F={:.4}  p={:.4e}  adequate_fit={}\n",
            lof.f_statistic, lof.p_value, lof.adequate_fit
        ));
    }
    out.push_str(&format!(
        "Curvature ANOVA       : F={:.4}  p={:.4e}  onset_dose_tier={}\n",
        report.strict.curvature.anova_f_stat,
        report.strict.curvature.anova_p_value,
        report
            .strict
            .curvature
            .onset_dose_tier
            .map(|d| d.to_string())
            .unwrap_or_else(|| "none".to_string())
    ));
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str("Dose cohorts:\n");
    out.push_str(&format!(
        "{:>10} {:>6} {:>14} {:>16} {:>12}\n",
        "dose", "n", "mean", "geomean", "cv_normalized"
    ));
    for c in &report.strict.curvature.cohorts {
        out.push_str(&format!(
            "{:>10.2} {:>6} {:>14.4} {:>16.4} {:>11.2}%\n",
            c.dose, c.n_subjects, c.mean_metric, c.geometric_mean_metric, c.cv_dose_normalized
        ));
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn dose_proportionality_to_csv(report: &DoseProportionalityReport) -> String {
    let fit = &report.strict.power_model_fit;
    let decision = &report.strict.decision;
    let mut out = String::from("field,value\n");
    out.push_str(&format!("n_observations,{}\n", fit.n_observations));
    out.push_str(&format!("n_subjects,{}\n", fit.n_subjects));
    out.push_str(&format!("se_method,{:?}\n", fit.se_method));
    out.push_str(&format!("alpha_intercept,{}\n", fit.alpha_intercept));
    out.push_str(&format!("beta_slope,{}\n", fit.beta_slope));
    out.push_str(&format!("se_beta,{}\n", fit.se_beta));
    out.push_str(&format!("ci_beta_lower,{}\n", fit.ci_beta_lower));
    out.push_str(&format!("ci_beta_upper,{}\n", fit.ci_beta_upper));
    out.push_str(&format!("p_value_slope_one,{}\n", fit.p_value_slope_one));
    out.push_str(&format!("r_squared,{}\n", fit.r_squared));
    out.push_str(&format!("sigma_residual,{}\n", fit.sigma_residual));
    out.push_str(&format!("residual_df,{}\n", fit.residual_df));
    out.push_str(&format!("dose_ratio,{}\n", decision.dose_ratio));
    out.push_str(&format!(
        "gmr_at_dose_ratio,{}\n",
        decision.gmr_at_dose_ratio
    ));
    out.push_str(&format!("gmr_ci_lower,{}\n", decision.gmr_ci_lower));
    out.push_str(&format!("gmr_ci_upper,{}\n", decision.gmr_ci_upper));
    out.push_str(&format!(
        "hummel_critical_beta_lower,{}\n",
        decision.hummel_critical_beta_lower
    ));
    out.push_str(&format!(
        "hummel_critical_beta_upper,{}\n",
        decision.hummel_critical_beta_upper
    ));
    out.push_str(&format!(
        "strict_is_dose_proportional,{}\n",
        decision.is_dose_proportional
    ));
    out.push_str(&format!(
        "strict_classification,{:?}\n",
        decision.classification
    ));
    out.push_str(&format!(
        "liberal_is_dose_proportional,{}\n",
        report.liberal_decision.is_dose_proportional
    ));
    out.push_str(&format!(
        "liberal_classification,{:?}\n",
        report.liberal_decision.classification
    ));
    if let Some(lof) = &report.strict.lack_of_fit {
        out.push_str(&format!("lack_of_fit_f_statistic,{}\n", lof.f_statistic));
        out.push_str(&format!("lack_of_fit_p_value,{}\n", lof.p_value));
        out.push_str(&format!("lack_of_fit_adequate_fit,{}\n", lof.adequate_fit));
    }
    out.push_str(&format!(
        "curvature_anova_f_stat,{}\n",
        report.strict.curvature.anova_f_stat
    ));
    out.push_str(&format!(
        "curvature_anova_p_value,{}\n",
        report.strict.curvature.anova_p_value
    ));
    out.push_str(&format!(
        "onset_dose_tier,{}\n",
        report
            .strict
            .curvature
            .onset_dose_tier
            .map(|d| d.to_string())
            .unwrap_or_default()
    ));
    out.push('\n');
    out.push_str("dose,n_subjects,mean_metric,geometric_mean_metric,mean_dose_normalized,sd_dose_normalized,cv_dose_normalized\n");
    for c in &report.strict.curvature.cohorts {
        out.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            c.dose,
            c.n_subjects,
            c.mean_metric,
            c.geometric_mean_metric,
            c.mean_dose_normalized,
            c.sd_dose_normalized,
            c.cv_dose_normalized
        ));
    }
    out.push('\n');
    out.push_str("dose_start,dose_end,dose_ratio,local_beta,is_locally_proportional\n");
    for s in &report.strict.curvature.elasticity_segments {
        out.push_str(&format!(
            "{},{},{},{},{}\n",
            s.dose_start, s.dose_end, s.dose_ratio, s.local_beta, s.is_locally_proportional
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_dose_observations_maps_subject_ids_stably() {
        let obs = build_dose_observations(
            &["s2".to_string(), "s1".to_string(), "s2".to_string()],
            &[10.0, 5.0, 20.0],
            &[100.0, 50.0, 200.0],
        )
        .unwrap();
        assert_eq!(obs[0].subject_id, obs[2].subject_id);
        assert_ne!(obs[0].subject_id, obs[1].subject_id);
    }

    #[test]
    fn build_dose_observations_rejects_mismatched_lengths() {
        let err = build_dose_observations(&["s1".to_string()], &[10.0, 20.0], &[100.0]);
        assert!(err.is_err());
    }
}
