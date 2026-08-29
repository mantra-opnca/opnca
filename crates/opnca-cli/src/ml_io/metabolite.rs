//! CSV I/O and presentation formatting for `opnca-ml`'s metabolite/unbound module:
//! molecular-weight-adjusted metabolite-to-parent ratios (MPR) and apparent formation
//! clearance, ICH M3(R2)/FDA-MIST disproportionate-metabolite screening, flip-flop /
//! rate-limiting kinetics diagnosis, and linear or saturable (Langmuir) unbound ($f_u$)
//! exposure with uncertainty propagation.
//!
//! Like the sibling `cqt` and `dose_proportionality` modules, this is pure statistics
//! with no `opnca_types::BatchInput` involvement -- its job is turning a CSV (CLI) or
//! already-parsed R columns into the module's flat observation types, and turning
//! results back into table/CSV/JSON presentation shared by both callers.

use std::collections::BTreeMap;
use std::path::Path;

use opnca_ml::{
    compute_constant_unbound_exposure, compute_constant_unbound_exposure_with_uncertainty,
    compute_metabolite_ratios, compute_saturable_unbound_profile,
    diagnose_cohort_metabolite_kinetics, diagnose_metabolite_kinetics,
    evaluate_mist_disproportionate_metabolite, evaluate_mpr_sensitivity,
    evaluate_saturable_unbound_sensitivity, propagate_saturable_unbound_uncertainty, AucBasis,
    CohortKineticsReport, ConstantUnboundSummaryWithCi, FlipFlopDiagnostic, FuAssayMethod,
    FuMeasurement, LangmuirBindingParameters, MetaboliteRatioSummary,
    MistDisproportionateAssessment, MprSensitivity, ParentMetabolitePair, SaturableUnboundProfile,
    SaturableUnboundSensitivity, SaturableUnboundUncertainty,
};
use serde::Serialize;

use opnca_io::IoError;

/// One subject's grouped (time, total_concentration) profile, keyed by raw subject id.
type SubjectProfile = (String, Vec<f64>, Vec<f64>);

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

fn parse_opt_f64(column: &str, row: usize, raw: &str) -> Result<Option<f64>, IoError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(parse_f64(column, row, trimmed)?))
    }
}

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

pub fn parse_fu_assay_method(raw: &str) -> FuAssayMethod {
    match raw.to_lowercase().replace(['-', ' '], "_").as_str() {
        "equilibrium_dialysis" => FuAssayMethod::EquilibriumDialysis,
        "equilibrium_dialysis_bidirectional" => FuAssayMethod::EquilibriumDialysisBidirectional,
        "ultrafiltration" => FuAssayMethod::Ultrafiltration,
        "ultracentrifugation" => FuAssayMethod::Ultracentrifugation,
        _ => FuAssayMethod::Other(raw.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Ratio / MIST mode
// ---------------------------------------------------------------------------

pub struct MetaboliteRatioCsvColumns {
    pub subject_id: String,
    pub parent_auc: String,
    pub metabolite_auc: String,
    pub parent_cmax: String,
    pub metabolite_cmax: String,
    pub parent_mw: String,
    pub metabolite_mw: String,
    pub parent_dose: Option<String>,
}

impl Default for MetaboliteRatioCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            parent_auc: "PARENT_AUC".to_string(),
            metabolite_auc: "METABOLITE_AUC".to_string(),
            parent_cmax: "PARENT_CMAX".to_string(),
            metabolite_cmax: "METABOLITE_CMAX".to_string(),
            parent_mw: "PARENT_MW".to_string(),
            metabolite_mw: "METABOLITE_MW".to_string(),
            parent_dose: Some("PARENT_DOSE".to_string()),
        }
    }
}

pub fn read_parent_metabolite_pairs(
    path: &Path,
    columns: &MetaboliteRatioCsvColumns,
) -> Result<Vec<ParentMetabolitePair>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let p_auc_idx = header_index(path, &headers, &columns.parent_auc)?;
    let m_auc_idx = header_index(path, &headers, &columns.metabolite_auc)?;
    let p_cmax_idx = header_index(path, &headers, &columns.parent_cmax)?;
    let m_cmax_idx = header_index(path, &headers, &columns.metabolite_cmax)?;
    let p_mw_idx = header_index(path, &headers, &columns.parent_mw)?;
    let m_mw_idx = header_index(path, &headers, &columns.metabolite_mw)?;
    let dose_idx = columns
        .parent_dose
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));

    let mut pairs = Vec::new();
    let mut subject_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut next_index = 0usize;
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        let subj_key = record[subj_idx].to_string();
        let subject_id = *subject_index.entry(subj_key).or_insert_with(|| {
            let idx = next_index;
            next_index += 1;
            idx
        });
        pairs.push(ParentMetabolitePair {
            subject_id,
            parent_auc: parse_f64("parent_auc", row_idx, &record[p_auc_idx])?,
            metabolite_auc: parse_f64("metabolite_auc", row_idx, &record[m_auc_idx])?,
            parent_cmax: parse_f64("parent_cmax", row_idx, &record[p_cmax_idx])?,
            metabolite_cmax: parse_f64("metabolite_cmax", row_idx, &record[m_cmax_idx])?,
            parent_mw: parse_f64("parent_mw", row_idx, &record[p_mw_idx])?,
            metabolite_mw: parse_f64("metabolite_mw", row_idx, &record[m_mw_idx])?,
            parent_dose: match dose_idx {
                Some(i) => parse_opt_f64("parent_dose", row_idx, &record[i])?,
                None => None,
            },
        });
    }
    if pairs.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(pairs)
}

#[derive(Debug, Serialize)]
pub struct MistCohortAssessment {
    pub mean_parent_auc: f64,
    pub mean_metabolite_auc: f64,
    pub assessment: MistDisproportionateAssessment,
}

#[derive(Debug, Serialize)]
pub struct MetaboliteRatioReport {
    pub summary: MetaboliteRatioSummary,
    pub per_pair_mist: Vec<(usize, MistDisproportionateAssessment)>,
    pub cohort_mist: Option<MistCohortAssessment>,
    pub sensitivity: Option<MprSensitivity>,
}

#[derive(Clone)]
pub struct MetaboliteRatioRunConfig {
    pub alpha: f64,
    pub mist_threshold: f64,
    pub auc_basis: AucBasis,
    pub run_mist: bool,
}

impl Default for MetaboliteRatioRunConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            mist_threshold: opnca_ml::DEFAULT_MIST_THRESHOLD_FRACTION,
            auc_basis: AucBasis::SteadyStateTau,
            run_mist: true,
        }
    }
}

pub fn run_metabolite_ratio(
    pairs: &[ParentMetabolitePair],
    config: &MetaboliteRatioRunConfig,
    sensitivity_profile: Option<(&[f64], &[f64], &[f64])>,
) -> Result<MetaboliteRatioReport, String> {
    let summary = compute_metabolite_ratios(pairs, config.alpha)?;

    let mut per_pair_mist = Vec::new();
    let mut cohort_mist = None;
    if config.run_mist {
        for p in pairs {
            if let Ok(a) = evaluate_mist_disproportionate_metabolite(
                p.parent_auc,
                p.metabolite_auc,
                config.mist_threshold,
                config.auc_basis,
            ) {
                per_pair_mist.push((p.subject_id, a));
            }
        }
        let n = pairs.len() as f64;
        if n > 0.0 {
            let mean_parent = pairs.iter().map(|p| p.parent_auc).sum::<f64>() / n;
            let mean_metabolite = pairs.iter().map(|p| p.metabolite_auc).sum::<f64>() / n;
            if let Ok(assessment) = evaluate_mist_disproportionate_metabolite(
                mean_parent,
                mean_metabolite,
                config.mist_threshold,
                config.auc_basis,
            ) {
                cohort_mist = Some(MistCohortAssessment {
                    mean_parent_auc: mean_parent,
                    mean_metabolite_auc: mean_metabolite,
                    assessment,
                });
            }
        }
    }

    let sensitivity = match sensitivity_profile {
        Some((times, parent_concs, metabolite_concs)) => Some(evaluate_mpr_sensitivity(
            times,
            parent_concs,
            metabolite_concs,
            pairs[0].parent_mw,
            pairs[0].metabolite_mw,
        )?),
        None => None,
    };

    Ok(MetaboliteRatioReport {
        summary,
        per_pair_mist,
        cohort_mist,
        sensitivity,
    })
}

pub fn format_metabolite_ratio_table(report: &MetaboliteRatioReport) -> String {
    let s = &report.summary;
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("METABOLITE-TO-PARENT EXPOSURE RATIO (MPR, molecular-weight adjusted)\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!("Pairs evaluated        : {}\n", s.n_pairs));
    out.push_str(&format!(
        "Geometric mean MPR_AUC : {:.4}  90% CI [{:.4}, {:.4}]\n",
        s.geometric_mean_mpr_auc, s.mpr_auc_ci_lower, s.mpr_auc_ci_upper
    ));
    out.push_str(&format!(
        "Geometric mean MPR_Cmax: {:.4}  90% CI [{:.4}, {:.4}]\n",
        s.geometric_mean_mpr_cmax, s.mpr_cmax_ci_lower, s.mpr_cmax_ci_upper
    ));
    match s.apparent_formation_clearance {
        Some(cl) => out.push_str(&format!(
            "Apparent formation CL  : {cl:.4}  (fm-adjacent: dose-normalized apparent metabolite formation clearance)\n"
        )),
        None => out.push_str("Apparent formation CL  : not computed (no parent_dose supplied)\n"),
    }
    if let Some(cohort) = &report.cohort_mist {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str(
            "ICH M3(R2) / FDA-MIST disproportionate-metabolite screen (cohort mean exposure):\n",
        );
        out.push_str(&format!(
            "  metabolite fraction of total : {:.4}  (threshold {:.2})\n",
            cohort.assessment.metabolite_fraction_of_total, cohort.assessment.threshold
        ));
        out.push_str(&format!(
            "  disproportionate             : {}\n",
            if cohort.assessment.is_disproportionate {
                "YES"
            } else {
                "no"
            }
        ));
        if let Some(w) = &cohort.assessment.basis_warning {
            out.push_str(&format!("  warning: {w}\n"));
        }
    }
    if !report.per_pair_mist.is_empty() {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str("Per-subject MIST screen:\n");
        out.push_str(&format!(
            "{:>12} {:>18} {:>16}\n",
            "subject_id", "fraction_of_total", "disproportionate"
        ));
        for (id, a) in &report.per_pair_mist {
            out.push_str(&format!(
                "{:>12} {:>18.4} {:>16}\n",
                id,
                a.metabolite_fraction_of_total,
                if a.is_disproportionate { "YES" } else { "no" }
            ));
        }
    }
    if let Some(sens) = &report.sensitivity {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str(&format!(
            "MPR pointwise sensitivity computed at {} time points (see CSV/JSON for full detail)\n",
            sens.d_mpr_d_parent_conc.len()
        ));
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn metabolite_ratio_to_csv(report: &MetaboliteRatioReport) -> String {
    let s = &report.summary;
    let mut out = String::from("field,value\n");
    out.push_str(&format!("n_pairs,{}\n", s.n_pairs));
    out.push_str(&format!(
        "geometric_mean_mpr_auc,{}\n",
        s.geometric_mean_mpr_auc
    ));
    out.push_str(&format!("mpr_auc_ci_lower,{}\n", s.mpr_auc_ci_lower));
    out.push_str(&format!("mpr_auc_ci_upper,{}\n", s.mpr_auc_ci_upper));
    out.push_str(&format!(
        "geometric_mean_mpr_cmax,{}\n",
        s.geometric_mean_mpr_cmax
    ));
    out.push_str(&format!("mpr_cmax_ci_lower,{}\n", s.mpr_cmax_ci_lower));
    out.push_str(&format!("mpr_cmax_ci_upper,{}\n", s.mpr_cmax_ci_upper));
    out.push_str(&format!(
        "apparent_formation_clearance,{}\n",
        s.apparent_formation_clearance
            .map(|v| v.to_string())
            .unwrap_or_default()
    ));
    if let Some(cohort) = &report.cohort_mist {
        out.push_str(&format!(
            "cohort_mean_parent_auc,{}\n",
            cohort.mean_parent_auc
        ));
        out.push_str(&format!(
            "cohort_mean_metabolite_auc,{}\n",
            cohort.mean_metabolite_auc
        ));
        out.push_str(&format!(
            "cohort_mist_fraction_of_total,{}\n",
            cohort.assessment.metabolite_fraction_of_total
        ));
        out.push_str(&format!(
            "cohort_mist_is_disproportionate,{}\n",
            cohort.assessment.is_disproportionate
        ));
    }
    out.push('\n');
    out.push_str("subject_id,mist_fraction_of_total,mist_is_disproportionate\n");
    for (id, a) in &report.per_pair_mist {
        out.push_str(&format!(
            "{},{},{}\n",
            id, a.metabolite_fraction_of_total, a.is_disproportionate
        ));
    }
    if let Some(sens) = &report.sensitivity {
        out.push('\n');
        out.push_str("point_index,d_mpr_d_parent_conc,d_mpr_d_metabolite_conc\n");
        for i in 0..sens.d_mpr_d_parent_conc.len() {
            out.push_str(&format!(
                "{},{},{}\n",
                i, sens.d_mpr_d_parent_conc[i], sens.d_mpr_d_metabolite_conc[i]
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Kinetics mode
// ---------------------------------------------------------------------------

pub struct KineticsCsvColumns {
    pub subject_id: String,
    pub lambda_z_parent: String,
    pub lambda_z_metabolite: String,
}

impl Default for KineticsCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            lambda_z_parent: "LAMBDA_Z_PARENT".to_string(),
            lambda_z_metabolite: "LAMBDA_Z_METABOLITE".to_string(),
        }
    }
}

pub fn read_kinetics_rows(
    path: &Path,
    columns: &KineticsCsvColumns,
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
    let lp_idx = header_index(path, &headers, &columns.lambda_z_parent)?;
    let lm_idx = header_index(path, &headers, &columns.lambda_z_metabolite)?;
    let mut rows = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        rows.push((
            record[subj_idx].to_string(),
            parse_f64("lambda_z_parent", row_idx, &record[lp_idx])?,
            parse_f64("lambda_z_metabolite", row_idx, &record[lm_idx])?,
        ));
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(rows)
}

#[derive(Debug, Serialize)]
pub struct KineticsReport {
    pub per_subject: Vec<(String, FlipFlopDiagnostic)>,
    pub cohort: Option<CohortKineticsReport>,
}

pub fn run_kinetics(
    rows: &[(String, f64, f64)],
    flip_flop_rel_tol: f64,
) -> Result<KineticsReport, String> {
    let mut per_subject = Vec::new();
    for (id, lp, lm) in rows {
        let diag = diagnose_metabolite_kinetics(*lp, *lm, flip_flop_rel_tol)?;
        per_subject.push((id.clone(), diag));
    }
    let parent_lambdas: Vec<f64> = rows.iter().map(|(_, lp, _)| *lp).collect();
    let metabolite_lambdas: Vec<f64> = rows.iter().map(|(_, _, lm)| *lm).collect();
    let cohort = diagnose_cohort_metabolite_kinetics(
        &parent_lambdas,
        &metabolite_lambdas,
        flip_flop_rel_tol,
    )
    .ok();
    Ok(KineticsReport {
        per_subject,
        cohort,
    })
}

pub fn format_kinetics_table(report: &KineticsReport) -> String {
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("METABOLITE RATE-LIMITING (FLIP-FLOP) KINETICS DIAGNOSTIC\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "{:>12} {:>14} {:>14} {:>12} {:>12} {:>22}\n",
        "subject_id", "lambda_z_P", "lambda_z_M", "t1/2_P", "t1/2_M", "classification"
    ));
    for (id, d) in &report.per_subject {
        out.push_str(&format!(
            "{:>12} {:>14.4} {:>14.4} {:>12.3} {:>12.3} {:>22?}\n",
            id,
            d.lambda_z_parent,
            d.lambda_z_metabolite,
            d.half_life_parent,
            d.half_life_metabolite,
            d.rate_limiting_kinetics
        ));
    }
    if let Some(c) = &report.cohort {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str(&format!(
            "Cohort mean lambda_z: parent {:.4}, metabolite {:.4}\n",
            c.mean_lambda_z_parent, c.mean_lambda_z_metabolite
        ));
        out.push_str(&format!(
            "Paired t-test (H0: lambda_z_M = lambda_z_P): t={:.4} p={:.4e}\n",
            c.paired_t_statistic, c.p_value_equality
        ));
        out.push_str(&format!(
            "Flip-flop prevalence : {:.1}%  ({} profiles)\n",
            c.flip_flop_prevalence * 100.0,
            c.n_profiles
        ));
    } else {
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str("Cohort-level test not computed (fewer than 3 valid pairs).\n");
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn kinetics_to_csv(report: &KineticsReport) -> String {
    let mut out = String::from(
        "subject_id,lambda_z_parent,lambda_z_metabolite,half_life_parent,half_life_metabolite,relative_rate_difference,rate_limiting_kinetics\n",
    );
    for (id, d) in &report.per_subject {
        out.push_str(&format!(
            "{},{},{},{},{},{},{:?}\n",
            id,
            d.lambda_z_parent,
            d.lambda_z_metabolite,
            d.half_life_parent,
            d.half_life_metabolite,
            d.relative_rate_difference,
            d.rate_limiting_kinetics
        ));
    }
    if let Some(c) = &report.cohort {
        out.push('\n');
        out.push_str("field,value\n");
        out.push_str(&format!(
            "mean_lambda_z_parent,{}\n",
            c.mean_lambda_z_parent
        ));
        out.push_str(&format!(
            "mean_lambda_z_metabolite,{}\n",
            c.mean_lambda_z_metabolite
        ));
        out.push_str(&format!("paired_t_statistic,{}\n", c.paired_t_statistic));
        out.push_str(&format!("p_value_equality,{}\n", c.p_value_equality));
        out.push_str(&format!(
            "flip_flop_prevalence,{}\n",
            c.flip_flop_prevalence
        ));
        out.push_str(&format!("n_profiles,{}\n", c.n_profiles));
    }
    out
}

// ---------------------------------------------------------------------------
// Unbound (linear) mode
// ---------------------------------------------------------------------------

pub struct UnboundLinearCsvColumns {
    pub subject_id: String,
    pub total_auc: String,
    pub total_cmax: String,
    pub fu: String,
    pub fu_cv_percent: Option<String>,
    pub fu_n_replicates: Option<String>,
    pub fu_method: Option<String>,
    pub dose: Option<String>,
    pub vss: Option<String>,
}

impl Default for UnboundLinearCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            total_auc: "TOTAL_AUC".to_string(),
            total_cmax: "TOTAL_CMAX".to_string(),
            fu: "FU".to_string(),
            fu_cv_percent: Some("FU_CV_PERCENT".to_string()),
            fu_n_replicates: Some("FU_N_REPLICATES".to_string()),
            fu_method: Some("FU_METHOD".to_string()),
            dose: Some("DOSE".to_string()),
            vss: Some("VSS".to_string()),
        }
    }
}

pub struct UnboundLinearRow {
    pub subject_id: String,
    pub total_auc: f64,
    pub total_cmax: f64,
    pub fu: FuMeasurement,
    pub dose: Option<f64>,
    pub vss: Option<f64>,
}

pub fn read_unbound_linear_rows(
    path: &Path,
    columns: &UnboundLinearCsvColumns,
) -> Result<Vec<UnboundLinearRow>, IoError> {
    let mut reader = open_reader(path)?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let subj_idx = header_index(path, &headers, &columns.subject_id)?;
    let auc_idx = header_index(path, &headers, &columns.total_auc)?;
    let cmax_idx = header_index(path, &headers, &columns.total_cmax)?;
    let fu_idx = header_index(path, &headers, &columns.fu)?;
    let cv_idx = columns
        .fu_cv_percent
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));
    let n_idx = columns
        .fu_n_replicates
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));
    let method_idx = columns
        .fu_method
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));
    let dose_idx = columns
        .dose
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));
    let vss_idx = columns
        .vss
        .as_deref()
        .and_then(|c| opt_header_index(&headers, c));

    let mut rows = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        let cv_percent = match cv_idx {
            Some(i) => parse_opt_f64("fu_cv_percent", row_idx, &record[i])?,
            None => None,
        };
        let n_replicates = match n_idx {
            Some(i) => {
                let trimmed = record[i].trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(
                        trimmed
                            .parse::<usize>()
                            .map_err(|e| IoError::InvalidValue {
                                column: "fu_n_replicates".to_string(),
                                row: row_idx,
                                value: trimmed.to_string(),
                                reason: e.to_string(),
                            })?,
                    )
                }
            }
            None => None,
        };
        let method = match method_idx {
            Some(i) if !record[i].trim().is_empty() => parse_fu_assay_method(record[i].trim()),
            _ => FuAssayMethod::EquilibriumDialysis,
        };
        rows.push(UnboundLinearRow {
            subject_id: record[subj_idx].to_string(),
            total_auc: parse_f64("total_auc", row_idx, &record[auc_idx])?,
            total_cmax: parse_f64("total_cmax", row_idx, &record[cmax_idx])?,
            fu: FuMeasurement {
                value: parse_f64("fu", row_idx, &record[fu_idx])?,
                method,
                cv_percent,
                n_replicates,
            },
            dose: match dose_idx {
                Some(i) => parse_opt_f64("dose", row_idx, &record[i])?,
                None => None,
            },
            vss: match vss_idx {
                Some(i) => parse_opt_f64("vss", row_idx, &record[i])?,
                None => None,
            },
        });
    }
    if rows.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(rows)
}

#[derive(Debug, Serialize)]
pub struct UnboundLinearResult {
    pub subject_id: String,
    pub with_ci: Option<ConstantUnboundSummaryWithCi>,
    pub point_only: Option<opnca_ml::ConstantUnboundSummary>,
}

pub fn run_unbound_linear(rows: &[UnboundLinearRow], alpha: f64) -> Vec<UnboundLinearResult> {
    rows.iter()
        .map(|r| {
            if r.fu.cv_percent.is_some() && r.fu.n_replicates.is_some() {
                match compute_constant_unbound_exposure_with_uncertainty(
                    r.total_auc,
                    r.total_cmax,
                    &r.fu,
                    r.dose,
                    r.vss,
                    alpha,
                ) {
                    Ok(with_ci) => UnboundLinearResult {
                        subject_id: r.subject_id.clone(),
                        with_ci: Some(with_ci),
                        point_only: None,
                    },
                    Err(_) => UnboundLinearResult {
                        subject_id: r.subject_id.clone(),
                        with_ci: None,
                        point_only: compute_constant_unbound_exposure(
                            r.total_auc,
                            r.total_cmax,
                            r.fu.value,
                            r.dose,
                            r.vss,
                        )
                        .ok(),
                    },
                }
            } else {
                UnboundLinearResult {
                    subject_id: r.subject_id.clone(),
                    with_ci: None,
                    point_only: compute_constant_unbound_exposure(
                        r.total_auc,
                        r.total_cmax,
                        r.fu.value,
                        r.dose,
                        r.vss,
                    )
                    .ok(),
                }
            }
        })
        .collect()
}

pub fn format_unbound_linear_table(results: &[UnboundLinearResult]) -> String {
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("LINEAR (CONSTANT) UNBOUND EXPOSURE\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "{:>12} {:>8} {:>14} {:>14} {:>28}\n",
        "subject_id", "fu", "AUC_u", "Cmax_u", "AUC_u 90% CI"
    ));
    for r in results {
        if let Some(ci) = &r.with_ci {
            out.push_str(&format!(
                "{:>12} {:>8.4} {:>14.4} {:>14.4} {:>13.4} - {:<13.4}\n",
                r.subject_id,
                ci.unbound_fraction,
                ci.unbound_auc,
                ci.unbound_cmax,
                ci.unbound_auc_ci_lower,
                ci.unbound_auc_ci_upper
            ));
        } else if let Some(p) = &r.point_only {
            out.push_str(&format!(
                "{:>12} {:>8.4} {:>14.4} {:>14.4} {:>28}\n",
                r.subject_id,
                p.unbound_fraction,
                p.unbound_auc,
                p.unbound_cmax,
                "n/a (no cv%/n_replicates)"
            ));
        }
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn unbound_linear_to_csv(results: &[UnboundLinearResult]) -> String {
    let mut out = String::from(
        "subject_id,fu,unbound_auc,unbound_cmax,unbound_clearance,unbound_vss,unbound_auc_ci_lower,unbound_auc_ci_upper,unbound_cmax_ci_lower,unbound_cmax_ci_upper,fu_method\n",
    );
    for r in results {
        if let Some(ci) = &r.with_ci {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{:?}\n",
                r.subject_id,
                ci.unbound_fraction,
                ci.unbound_auc,
                ci.unbound_cmax,
                ci.unbound_clearance
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                ci.unbound_vss.map(|v| v.to_string()).unwrap_or_default(),
                ci.unbound_auc_ci_lower,
                ci.unbound_auc_ci_upper,
                ci.unbound_cmax_ci_lower,
                ci.unbound_cmax_ci_upper,
                ci.fu_method
            ));
        } else if let Some(p) = &r.point_only {
            out.push_str(&format!(
                "{},{},{},{},{},{},,,,,\n",
                r.subject_id,
                p.unbound_fraction,
                p.unbound_auc,
                p.unbound_cmax,
                p.unbound_clearance
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                p.unbound_vss.map(|v| v.to_string()).unwrap_or_default(),
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Unbound (saturable Langmuir) mode
// ---------------------------------------------------------------------------

pub struct UnboundSaturableCsvColumns {
    pub subject_id: String,
    pub time: String,
    pub total_concentration: String,
}

impl Default for UnboundSaturableCsvColumns {
    fn default() -> Self {
        Self {
            subject_id: "SUBJECT_ID".to_string(),
            time: "TIME".to_string(),
            total_concentration: "TOTAL_CONCENTRATION".to_string(),
        }
    }
}

pub fn read_unbound_saturable_profiles(
    path: &Path,
    columns: &UnboundSaturableCsvColumns,
) -> Result<Vec<SubjectProfile>, IoError> {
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
    let conc_idx = header_index(path, &headers, &columns.total_concentration)?;

    let mut order: Vec<String> = Vec::new();
    let mut grouped: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        let subj = record[subj_idx].to_string();
        if !grouped.contains_key(&subj) {
            order.push(subj.clone());
        }
        let entry = grouped.entry(subj).or_default();
        entry.0.push(parse_f64("time", row_idx, &record[time_idx])?);
        entry.1.push(parse_f64(
            "total_concentration",
            row_idx,
            &record[conc_idx],
        )?);
    }
    if grouped.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(order
        .into_iter()
        .map(|id| {
            let (t, c) = grouped
                .remove(&id)
                .expect("grouped by same key just inserted");
            (id, t, c)
        })
        .collect())
}

#[derive(Debug, Serialize)]
pub struct UnboundSaturableResult {
    pub subject_id: String,
    pub profile: SaturableUnboundProfile,
    pub sensitivity: SaturableUnboundSensitivity,
    pub uncertainty: Option<SaturableUnboundUncertainty>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_unbound_saturable(
    profiles: &[SubjectProfile],
    params: &LangmuirBindingParameters,
    kd_cv_percent: Option<f64>,
    bmax_cv_percent: Option<f64>,
    alpha: f64,
) -> Result<Vec<UnboundSaturableResult>, String> {
    let mut results = Vec::new();
    for (id, times, concs) in profiles {
        let profile = compute_saturable_unbound_profile(times, concs, params)?;
        let sensitivity = evaluate_saturable_unbound_sensitivity(times, concs, params)?;
        let uncertainty = match (kd_cv_percent, bmax_cv_percent) {
            (Some(kd_cv), Some(bmax_cv)) => Some(propagate_saturable_unbound_uncertainty(
                profile.unbound_auc_last,
                &sensitivity,
                params.kd,
                params.bmax,
                kd_cv,
                bmax_cv,
                alpha,
            )?),
            _ => None,
        };
        results.push(UnboundSaturableResult {
            subject_id: id.clone(),
            profile,
            sensitivity,
            uncertainty,
        });
    }
    Ok(results)
}

pub fn format_unbound_saturable_table(results: &[UnboundSaturableResult]) -> String {
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("SATURABLE (LANGMUIR 1-SITE) UNBOUND EXPOSURE\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "{:>12} {:>12} {:>12} {:>14} {:>12} {:>28}\n",
        "subject_id",
        "AUC_u",
        "linear_AUC_u",
        "bias_pct",
        "Cu,max",
        "d(AUC_u)/d(Kd), d(AUC_u)/d(Bmax)"
    ));
    for r in results {
        out.push_str(&format!(
            "{:>12} {:>12.4} {:>12.4} {:>13.1}% {:>12.4} {:>14.4}, {:<14.4}\n",
            r.subject_id,
            r.profile.unbound_auc_last,
            r.profile.linear_approx_auc,
            r.profile.saturation_bias_pct,
            r.profile.unbound_cmax,
            r.sensitivity.d_auc_u_d_kd,
            r.sensitivity.d_auc_u_d_bmax
        ));
        if let Some(u) = &r.uncertainty {
            out.push_str(&format!(
                "             AUC_u 90% CI (Kd/Bmax uncertainty propagated): [{:.4}, {:.4}]\n",
                u.auc_unbound_ci_lower, u.auc_unbound_ci_upper
            ));
        }
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn unbound_saturable_to_csv(results: &[UnboundSaturableResult]) -> String {
    let mut out = String::from(
        "subject_id,unbound_auc_last,linear_approx_auc,saturation_bias_pct,unbound_cmax,unbound_tmax,d_auc_u_d_kd,d_auc_u_d_bmax,auc_u_ci_lower,auc_u_ci_upper\n",
    );
    for r in results {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{}\n",
            r.subject_id,
            r.profile.unbound_auc_last,
            r.profile.linear_approx_auc,
            r.profile.saturation_bias_pct,
            r.profile.unbound_cmax,
            r.profile.unbound_tmax,
            r.sensitivity.d_auc_u_d_kd,
            r.sensitivity.d_auc_u_d_bmax,
            r.uncertainty
                .as_ref()
                .map(|u| u.auc_unbound_ci_lower.to_string())
                .unwrap_or_default(),
            r.uncertainty
                .as_ref()
                .map(|u| u.auc_unbound_ci_upper.to_string())
                .unwrap_or_default(),
        ));
    }
    out
}
