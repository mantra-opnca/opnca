//! CSV I/O and presentation formatting for `opnca-ml`'s Fisher Information Matrix (FIM)
//! and compositional structural-model identification subsystem (`opnca fim`).

use std::collections::HashMap;
use std::path::Path;

use opnca_io::IoError;
use opnca_ml::{
    format_cohort_parameter_blocks, Administration, AdministrationRoute,
    BaseModelIdentificationReport, CohortBaseModelReport, DispositionStructure, EhrStructure,
    EliminationStructure, FimProfile, ModelStructure, OralAbsorptionStructure,
    RobustInitialEstimateReport,
};

/// Column names to read from a concentration-time CSV.
#[derive(Debug, Clone)]
pub struct FimCsvColumns {
    pub id: String,
    pub time: String,
    pub concentration: String,
    pub dose: String,
    pub route: String,
    pub infusion_duration: Option<String>,
    pub lloq: Option<String>,
}

impl Default for FimCsvColumns {
    fn default() -> Self {
        Self {
            id: "USUBJID".to_string(),
            time: "ACTUAL_TIME".to_string(),
            concentration: "CONC".to_string(),
            dose: "DOSE".to_string(),
            route: "ROUTE".to_string(),
            infusion_duration: None,
            lloq: None,
        }
    }
}

/// Reads a concentration-time CSV and groups rows into validated [`FimProfile`]s.
pub fn read_fim_profiles(
    path: &Path,
    columns: &FimCsvColumns,
    fallback_route: Option<AdministrationRoute>,
    fallback_dose: Option<f64>,
    fallback_infusion_duration: Option<f64>,
) -> Result<Vec<FimProfile>, IoError> {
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

    let find_col = |preferred: &str, aliases: &[&str]| -> Option<usize> {
        if let Some(pos) = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(preferred))
        {
            return Some(pos);
        }
        for alias in aliases {
            if let Some(pos) = headers.iter().position(|h| h.eq_ignore_ascii_case(alias)) {
                return Some(pos);
            }
        }
        None
    };

    let id_idx =
        find_col(&columns.id, &["SUBJECT_ID", "ID", "SUBJECT", "SUBJ"]).ok_or_else(|| {
            IoError::MissingColumn {
                path: path.display().to_string(),
                column: columns.id.clone(),
            }
        })?;

    let time_idx = find_col(
        &columns.time,
        &["TIME", "TIME_HR", "TIME_HOURS", "T", "NOMINAL_TIME"],
    )
    .ok_or_else(|| IoError::MissingColumn {
        path: path.display().to_string(),
        column: columns.time.clone(),
    })?;

    let conc_idx = find_col(
        &columns.concentration,
        &["CONCENTRATION", "DV", "CP", "OBS", "Y"],
    )
    .ok_or_else(|| IoError::MissingColumn {
        path: path.display().to_string(),
        column: columns.concentration.clone(),
    })?;

    let dose_idx = find_col(&columns.dose, &["AMT", "DOSE_MG", "DOSE_UG"]);
    let route_idx = find_col(
        &columns.route,
        &["ADMIN_ROUTE", "ROUTE_OF_ADMINISTRATION", "FORMULATION"],
    );
    let tinf_idx = columns
        .infusion_duration
        .as_deref()
        .and_then(|name| find_col(name, &["TINF", "DURATION", "INFUSION_HOURS"]))
        .or_else(|| find_col("INFUSION_DURATION", &["TINF", "DURATION"]));
    let _lloq_idx = columns
        .lloq
        .as_deref()
        .and_then(|name| find_col(name, &["LLOQ", "LIMIT_OF_QUANTIFICATION"]))
        .or_else(|| find_col("LLOQ", &["LIMIT_OF_QUANTIFICATION"]));

    struct AccProfile {
        times: Vec<f64>,
        concentrations: Vec<f64>,
        dose: Option<f64>,
        route: Option<AdministrationRoute>,
        infusion_duration: Option<f64>,
    }

    let mut map: HashMap<String, AccProfile> = HashMap::new();

    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;

        let id = record.get(id_idx).unwrap_or("").trim().to_string();
        if id.is_empty() {
            continue;
        }

        let time_str = record.get(time_idx).unwrap_or("").trim();
        let conc_str = record.get(conc_idx).unwrap_or("").trim();

        if time_str.is_empty() || conc_str.is_empty() {
            continue;
        }

        let time = time_str.parse::<f64>().map_err(|e| IoError::InvalidValue {
            column: columns.time.clone(),
            row: row_idx + 1,
            value: time_str.to_string(),
            reason: e.to_string(),
        })?;

        let conc = conc_str.parse::<f64>().map_err(|e| IoError::InvalidValue {
            column: columns.concentration.clone(),
            row: row_idx + 1,
            value: conc_str.to_string(),
            reason: e.to_string(),
        })?;

        let dose = if let Some(idx) = dose_idx {
            record.get(idx).and_then(|s| s.trim().parse::<f64>().ok())
        } else {
            None
        };

        let route = if let Some(idx) = route_idx {
            let raw = record.get(idx).unwrap_or("").trim();
            if raw.is_empty() {
                None
            } else {
                match parse_route_str(raw) {
                    Some(route) => Some(route),
                    None => return Err(opnca_io::input::route_error(&id, row_idx + 1, raw)),
                }
            }
        } else {
            None
        };

        let tinf = if let Some(idx) = tinf_idx {
            record.get(idx).and_then(|s| s.trim().parse::<f64>().ok())
        } else {
            None
        };

        let entry = map.entry(id).or_insert_with(|| AccProfile {
            times: Vec::new(),
            concentrations: Vec::new(),
            dose: None,
            route: None,
            infusion_duration: None,
        });

        entry.times.push(time);
        entry.concentrations.push(conc);

        if entry.dose.is_none() && dose.is_some() && dose.unwrap() > 0.0 {
            entry.dose = dose;
        }
        if entry.route.is_none() && route.is_some() {
            entry.route = route;
        }
        if entry.infusion_duration.is_none() && tinf.is_some() && tinf.unwrap() > 0.0 {
            entry.infusion_duration = tinf;
        }
    }

    if map.is_empty() {
        return Err(IoError::Empty);
    }

    let mut profiles = Vec::with_capacity(map.len());
    for (profile_id, acc) in map {
        let dose = acc
            .dose
            .or(fallback_dose)
            .ok_or_else(|| IoError::InvalidValue {
                column: columns.dose.clone(),
                row: 0,
                value: format!("missing dose for profile {profile_id}"),
                reason: "dose must be specified in the CSV or via --dose".into(),
            })?;

        let route = acc
            .route
            .or(fallback_route)
            .ok_or_else(|| IoError::InvalidValue {
                column: columns.route.clone(),
                row: 0,
                value: format!("missing route for profile {profile_id}"),
                reason: format!(
                    "route must be specified in the CSV or via --route. Expected one of {}",
                    opnca_io::input::ACCEPTED_ROUTES
                ),
            })?;

        let tinf = acc.infusion_duration.or(fallback_infusion_duration);

        let administration = match route {
            AdministrationRoute::IvBolus => Administration::iv_bolus(),
            AdministrationRoute::Oral => Administration::oral(),
            AdministrationRoute::Infusion => {
                let duration = tinf.ok_or_else(|| IoError::InvalidValue {
                    column: "infusion_duration".into(),
                    row: 0,
                    value: format!("profile {profile_id}"),
                    reason: "IV infusion profiles require infusion duration in CSV or via --infusion-duration".into(),
                })?;
                Administration::infusion(duration).map_err(|e| IoError::InvalidValue {
                    column: "infusion_duration".into(),
                    row: 0,
                    value: duration.to_string(),
                    reason: e.to_string(),
                })?
            }
        };

        // Sort by time
        let mut pairs: Vec<(f64, f64)> = acc.times.into_iter().zip(acc.concentrations).collect();
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let times: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let concentrations: Vec<f64> = pairs.iter().map(|p| p.1).collect();

        let profile = FimProfile {
            profile_id,
            times,
            concentrations,
            dose,
            administration,
            lloq: None,
        };
        profile.validate().map_err(|e| IoError::InvalidValue {
            column: "data".into(),
            row: 0,
            value: profile.profile_id.clone(),
            reason: e.to_string(),
        })?;
        profiles.push(profile);
    }

    profiles.sort_by(|a, b| a.profile_id.cmp(&b.profile_id));
    Ok(profiles)
}

fn parse_route_str(s: &str) -> Option<AdministrationRoute> {
    use opnca_types::Route;
    opnca_io::input::parse_route(s).map(|route| match route {
        Route::IntravenousBolus => AdministrationRoute::IvBolus,
        Route::IntravenousInfusion => AdministrationRoute::Infusion,
        Route::Extravascular => AdministrationRoute::Oral,
    })
}

/// Parses a user-specified model string into a [`ModelStructure`].
pub fn parse_model_structure(
    spec: &str,
    default_route: AdministrationRoute,
) -> Result<ModelStructure, String> {
    let raw = spec.trim().to_lowercase().replace('_', "-");
    let route = if raw.contains("iv-bolus") || raw.contains("ivbolus") || raw.contains("-iv") {
        AdministrationRoute::IvBolus
    } else if raw.contains("infusion") {
        AdministrationRoute::Infusion
    } else if raw.contains("oral") || raw.contains("extravascular") || raw.contains("-po") {
        AdministrationRoute::Oral
    } else {
        default_route
    };

    let disposition = if raw.contains("3-comp") || raw.contains("3c") || raw.contains("three-comp")
    {
        DispositionStructure::ThreeCompartment
    } else if raw.contains("2-comp") || raw.contains("2c") || raw.contains("two-comp") {
        DispositionStructure::TwoCompartment
    } else {
        DispositionStructure::OneCompartment
    };

    let elimination =
        if raw.contains("michaelis") || raw.contains("mm") || raw.contains("saturable-elim") {
            EliminationStructure::MichaelisMenten
        } else {
            EliminationStructure::Linear
        };

    let ehr = if raw.contains("ehr") || raw.contains("biliary") || raw.contains("recirc") {
        EhrStructure::MassBalancedReservoir
    } else {
        EhrStructure::None
    };

    let absorption = if route == AdministrationRoute::Oral {
        if raw.contains("lag") {
            Some(OralAbsorptionStructure::LaggedFirstOrder)
        } else if raw.contains("parallel") {
            Some(OralAbsorptionStructure::ParallelFirstOrder)
        } else if raw.contains("saturable-abs") || raw.contains("saturable-absorption") {
            Some(OralAbsorptionStructure::Saturable)
        } else if raw.contains("double-peak") || raw.contains("doublepeak") {
            Some(OralAbsorptionStructure::DoublePeak)
        } else if raw.contains("zero-order") || raw.contains("zo") {
            Some(OralAbsorptionStructure::ZeroOrder)
        } else if raw.contains("mixed") {
            Some(OralAbsorptionStructure::MixedZeroFirstOrder)
        } else if raw.contains("transit-1") || raw.contains("1-transit") {
            Some(OralAbsorptionStructure::Transit { stages: 1 })
        } else if raw.contains("transit-2") || raw.contains("2-transit") {
            Some(OralAbsorptionStructure::Transit { stages: 2 })
        } else if raw.contains("transit-3") || raw.contains("3-transit") {
            Some(OralAbsorptionStructure::Transit { stages: 3 })
        } else if raw.contains("transit-4") || raw.contains("4-transit") {
            Some(OralAbsorptionStructure::Transit { stages: 4 })
        } else if raw.contains("savic") || raw.contains("gamma-transit") || raw.contains("gamma") {
            Some(OralAbsorptionStructure::SavicGammaTransit)
        } else {
            Some(OralAbsorptionStructure::FirstOrder)
        }
    } else {
        None
    };

    let structure = ModelStructure {
        route,
        absorption,
        disposition,
        elimination,
        ehr,
    };
    structure
        .validate()
        .map_err(|e| format!("invalid model structure {spec:?}: {e}"))
}

// ---------------------------------------------------------------------------
// Table Formatting
// ---------------------------------------------------------------------------

pub fn format_fim_cohort_table(report: &CohortBaseModelReport, show_ie: bool) -> String {
    let mut out = String::new();
    out.push_str("========================================================================================\n");
    out.push_str("          FIM COMPOSITIONAL BASE MODEL IDENTIFICATION & COHORT IIV SCREENING\n");
    out.push_str("========================================================================================\n\n");

    out.push_str(&format!(
        "  Subjects in Cohort : {}\n",
        report.subject_count
    ));
    out.push_str(&format!("  Administration     : {}\n", report.route));
    out.push_str(&format!(
        "  Recommended Model  : {}\n\n",
        report.cohort_recommended_structure
    ));

    // 1. Candidate Model Support Table
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str("  CANDIDATE MODEL SUPPORT & COHORT SCREENING SUMMARY\n");
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "  {:<32} {:>8} {:>10} {:>10} {:>11} {:>9}\n",
        "Candidate Structure", "Eligible", "Converged", "Coverage", "Mean dGIC", "Winners"
    ));
    out.push_str("  --------------------------------------------------------------------------------------\n");

    for cand in &report.candidate_support {
        let is_winner = cand.structure == report.cohort_recommended_structure;
        let prefix = if is_winner { "* " } else { "  " };
        let name = format!("{prefix}{}", cand.structure);
        let name_trimmed = if name.len() > 32 {
            format!("{}...", &name[..29])
        } else {
            name
        };
        out.push_str(&format!(
            "  {:<32} {:>8} {:>10} {:>9.1}% {:>11.2} {:>9}\n",
            name_trimmed,
            cand.eligible_subjects,
            cand.successful_subjects,
            cand.coverage * 100.0,
            cand.mean_delta_gic,
            cand.individual_winner_count
        ));
    }
    out.push_str("  (* = Cohort recommended base structure)\n\n");

    // 2. Cohort Population Parameters & IIV Recommendations
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str("  COHORT POPULATION PARAMETERS & INTER-INDIVIDUAL VARIABILITY (IIV) SCREENING\n");
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "  {:<12} {:>13} {:>19} {:>10} {:>10} {:>8} {:>9}\n",
        "Parameter",
        "Typical Value",
        "95% Confidence Int",
        "BSV (CV%)",
        "Cochran Q",
        "I2 (%)",
        "IIV Rec?"
    ));
    out.push_str("  --------------------------------------------------------------------------------------\n");

    for p in &report.cohort_parameters {
        let ci_str = format!(
            "[{:.3}, {:.3}]",
            p.confidence_interval_lower, p.confidence_interval_upper
        );
        let iiv_str = if p.iiv_recommended { "YES" } else { "NO" };
        out.push_str(&format!(
            "  {:<12} {:>13.4} {:>19} {:>9.1}% {:>10.2} {:>7.1}% {:>9}\n",
            p.name,
            p.typical_value,
            ci_str,
            p.iiv_cv_or_relative_spread_pct,
            p.cochran_q,
            p.i_squared_pct,
            iiv_str
        ));
    }
    out.push_str("\n  Parameter IIV Details:\n");
    for p in &report.cohort_parameters {
        out.push_str(&format!("   - {}: {}\n", p.name, p.recommendation_reason));
    }
    out.push('\n');

    // 3. Pooled Transit Screening (if applicable)
    if let Some(transit) = &report.pooled_transit_screening {
        out.push_str("----------------------------------------------------------------------------------------\n");
        out.push_str("  POOLED TRANSIT SCREENING (SAVIC ANALYTICAL GAMMA TRANSIT)\n");
        out.push_str("----------------------------------------------------------------------------------------\n");
        out.push_str(&format!(
            "  Commutable Subjects : {} ({:.1}% coverage)\n",
            transit.commutable_subjects,
            transit.commutable_coverage * 100.0
        ));
        out.push_str(&format!(
            "  Savic Viable        : {}\n",
            if transit.is_viable_pooled_solution {
                "YES (Recommended as unified model)"
            } else {
                "NO"
            }
        ));
        out.push_str(&format!(
            "  Rationale           : {}\n\n",
            transit.rationale
        ));
    }

    // 4. Individual Subject Selections
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str("  INDIVIDUAL SUBJECT BASE MODEL SELECTIONS\n");
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "  {:<16} {:<30} {:>10} {:>12} {:<18}\n",
        "Subject ID", "Winning Structure", "GIC", "Cond No", "Identifiability"
    ));
    out.push_str("  --------------------------------------------------------------------------------------\n");

    for sub in &report.subject_reports {
        let fit = &sub.recommended_fit;
        let cond_str = if fit.fim_diagnostics.condition_number >= 1e9 {
            format!("{:>12.2e}", fit.fim_diagnostics.condition_number)
        } else {
            format!("{:>12.1}", fit.fim_diagnostics.condition_number)
        };
        let status_str = format!("{:?}", fit.fim_diagnostics.identifiability_status);
        let struct_name = format!("{}", sub.recommended_structure);
        let struct_trimmed = if struct_name.len() > 30 {
            format!("{}...", &struct_name[..27])
        } else {
            struct_name
        };

        out.push_str(&format!(
            "  {:<16} {:<30} {:>10.2} {} {:<18}\n",
            sub.profile_id, struct_trimmed, fit.gic, cond_str, status_str
        ));
    }
    out.push('\n');

    // 5. Initial Estimate Syntax Blocks (if requested)
    if show_ie {
        let (nonmem, monolix, pumas, nlmixr2) =
            format_cohort_parameter_blocks(&report.cohort_parameters);

        out.push_str("========================================================================================\n");
        out.push_str("  INITIAL ESTIMATE SYNTAX BLOCKS (COHORT TYPICAL VALUES)\n");
        out.push_str("========================================================================================\n\n");

        out.push_str("--- NONMEM $THETA Block ---\n");
        out.push_str(&nonmem);
        out.push_str("\n\n--- Monolix [POPULATION] Block ---\n");
        out.push_str(&monolix);
        out.push_str("\n\n--- Pumas @init Block ---\n");
        out.push_str(&pumas);
        out.push_str("\n\n--- nlmixr2 ini Block ---\n");
        out.push_str(&nlmixr2);
        out.push_str("\n\n");
    }

    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!("  Note: {}\n", report.screening_disclaimer));
    out.push_str("========================================================================================\n");

    out
}

pub fn format_fim_profile_table(report: &BaseModelIdentificationReport) -> String {
    let mut out = String::new();
    out.push_str("========================================================================================\n");
    out.push_str("              FIM COMPOSITIONAL BASE MODEL IDENTIFICATION (PROFILE)\n");
    out.push_str("========================================================================================\n\n");

    out.push_str(&format!("  Profile ID         : {}\n", report.profile_id));
    out.push_str(&format!(
        "  Route              : {}\n",
        report.administration.route
    ));
    out.push_str(&format!("  Dose               : {:.2}\n", report.dose));
    out.push_str(&format!("  Sample Count       : {}\n", report.sample_count));
    out.push_str(&format!(
        "  Recommended Model  : {}\n",
        report.recommended_structure
    ));
    out.push_str(&format!(
        "  Rationale          : {}\n",
        report.selection_rationale
    ));
    if let Some(lrt) = report.lrt_p_value {
        out.push_str(&format!("  LRT p-value        : {:.4}\n", lrt));
    }
    out.push('\n');

    // Ranked candidates table
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str("  RANKED CANDIDATE MODELS (GIC ORDER)\n");
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "  {:<4} {:<30} {:>9} {:>9} {:>9} {:>11} {:<16}\n",
        "Rank", "Structure", "Deviance", "AIC", "GIC", "Cond No", "Identifiability"
    ));
    out.push_str("  --------------------------------------------------------------------------------------\n");

    for (rank, fit) in report.ranked_candidates.iter().enumerate() {
        let is_win = fit.structure == report.recommended_structure;
        let prefix = if is_win { "* " } else { "  " };
        let name = format!("{prefix}{}", fit.structure);
        let name_trimmed = if name.len() > 30 {
            format!("{}...", &name[..27])
        } else {
            name
        };
        let cond_str = if fit.fim_diagnostics.condition_number >= 1e9 {
            format!("{:>11.2e}", fit.fim_diagnostics.condition_number)
        } else {
            format!("{:>11.1}", fit.fim_diagnostics.condition_number)
        };
        let status_str = format!("{:?}", fit.fim_diagnostics.identifiability_status);

        out.push_str(&format!(
            "  {:<4} {:<30} {:>9.2} {:>9.2} {:>9.2} {} {:<16}\n",
            rank + 1,
            name_trimmed,
            fit.objective_deviance,
            fit.aic,
            fit.gic,
            cond_str,
            status_str
        ));
    }
    out.push_str("  (* = Recommended model)\n\n");

    // Parameter Estimates of recommended fit
    let win_fit = &report.recommended_fit;
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "  PARAMETER ESTIMATES & FIM DIAGNOSTICS ({})\n",
        win_fit.structure
    ));
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "  {:<16} {:>14} {:>16} {:>12}\n",
        "Parameter", "Estimate", "Standard Error", "%RSE"
    ));
    out.push_str("  --------------------------------------------------------------------------------------\n");

    for i in 0..win_fit.parameter_names.len() {
        let name = &win_fit.parameter_names[i];
        let val = win_fit.parameter_estimates[i];
        let se = win_fit.fim_diagnostics.standard_errors[i];
        let rse = win_fit.fim_diagnostics.relative_standard_errors_pct[i];
        let se_str = if se.is_finite() {
            format!("{se:.4}")
        } else {
            "Inf".into()
        };
        let rse_str = if rse.is_finite() {
            format!("{rse:.1}%")
        } else {
            "Inf".into()
        };
        out.push_str(&format!(
            "  {:<16} {:>14.4} {:>16} {:>12}\n",
            name, val, se_str, rse_str
        ));
    }

    if let Some(curv) = &win_fit.curvature_diagnostics {
        out.push_str("\n  Curvature Diagnostics (Bates-Watts):\n");
        out.push_str(&format!(
            "   - Max Intrinsic Curvature : {:.4} (Acceptable: {})\n",
            curv.max_intrinsic_curvature, curv.is_intrinsic_curvature_acceptable
        ));
        out.push_str(&format!(
            "   - Max Parameter Curvature : {:.4}\n",
            curv.max_parameter_effects_curvature
        ));
    }
    out.push('\n');
    out.push_str("========================================================================================\n");

    out
}

pub fn format_fim_ie_table(report: &RobustInitialEstimateReport) -> String {
    let mut out = String::new();
    out.push_str("========================================================================================\n");
    out.push_str("           ROBUST INITIAL ESTIMATES & NCA-ANCHORED NATURAL GRADIENT\n");
    out.push_str("========================================================================================\n\n");

    out.push_str(&format!(
        "  Target Structure   : {}\n\n",
        report.target_structure
    ));

    // NCA Anchors Table
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str("  MODEL-FREE NONCOMPARTMENTAL ANCHORS\n");
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!("  Cmax       : {:.4}\n", report.nca_anchors.cmax));
    out.push_str(&format!("  Tmax       : {:.4}\n", report.nca_anchors.tmax));
    out.push_str(&format!(
        "  AUClast    : {:.4}\n",
        report.nca_anchors.auc_last
    ));
    out.push_str(&format!(
        "  AUCinf     : {:.4}\n",
        report.nca_anchors.auc_inf
    ));
    out.push_str(&format!(
        "  Lambda_z   : {:.4}\n",
        report.nca_anchors.lambda_z
    ));
    out.push_str(&format!(
        "  CL_anchor  : {:.4}\n",
        report.nca_anchors.cl_anchor
    ));
    out.push_str(&format!(
        "  Vz_anchor  : {:.4}\n",
        report.nca_anchors.vz_anchor
    ));
    if let Some(ka) = report.nca_anchors.ka_anchor {
        out.push_str(&format!("  Ka_anchor  : {:.4}\n", ka));
    }
    out.push('\n');

    // Refined Estimates
    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str("  RIEMANNIAN NATURAL-GRADIENT REFINED ESTIMATES\n");
    out.push_str("----------------------------------------------------------------------------------------\n");
    for (name, val) in report
        .refined_fit
        .parameter_names
        .iter()
        .zip(&report.refined_fit.parameter_estimates)
    {
        out.push_str(&format!("  {:<16} = {:.6}\n", name, val));
    }
    out.push('\n');

    // Syntax Blocks
    out.push_str("========================================================================================\n");
    out.push_str("  INITIAL ESTIMATE SYNTAX BLOCKS\n");
    out.push_str("========================================================================================\n\n");

    out.push_str("--- NONMEM $THETA Block ---\n");
    out.push_str(&report.nonmem_theta_block);
    out.push_str("\n\n--- Monolix [POPULATION] Block ---\n");
    out.push_str(&report.monolix_block);
    out.push_str("\n\n--- Pumas @init Block ---\n");
    out.push_str(&report.pumas_block);
    out.push_str("\n\n--- nlmixr2 ini Block ---\n");
    out.push_str(&report.nlmixr2_block);
    out.push_str("\n\n========================================================================================\n");

    out
}

// ---------------------------------------------------------------------------
// CSV Formatting
// ---------------------------------------------------------------------------

pub fn fim_cohort_to_csv(report: &CohortBaseModelReport) -> String {
    let mut out = String::new();
    out.push_str("section,id_or_structure,parameter_or_field,value,ci_lower,ci_upper,extra\n");

    // Summary
    out.push_str(&format!(
        "summary,cohort,recommended_structure,\"{}\",,,route={}\n",
        report.cohort_recommended_structure, report.route
    ));

    // Support
    for cand in &report.candidate_support {
        out.push_str(&format!(
            "candidate_support,\"{}\",coverage,{:.4},,,eligible={};converged={};mean_dgic={:.2};winners={}\n",
            cand.structure, cand.coverage, cand.eligible_subjects, cand.successful_subjects, cand.mean_delta_gic, cand.individual_winner_count
        ));
    }

    // Parameters
    for p in &report.cohort_parameters {
        out.push_str(&format!(
            "cohort_parameter,\"{}\",{},{:.6},{:.6},{:.6},bsv_pct={:.2};cochran_q={:.2};i2_pct={:.2};iiv_rec={}\n",
            report.cohort_recommended_structure, p.name, p.typical_value, p.confidence_interval_lower, p.confidence_interval_upper, p.iiv_cv_or_relative_spread_pct, p.cochran_q, p.i_squared_pct, p.iiv_recommended
        ));
    }

    // Subject winners
    for sub in &report.subject_reports {
        let fit = &sub.recommended_fit;
        out.push_str(&format!(
            "subject_selection,{},\"{}\",{:.4},,,gic={:.2};cond_no={:.2};status={:?};converged={}\n",
            sub.profile_id, sub.recommended_structure, fit.gic, fit.gic, fit.fim_diagnostics.condition_number, fit.fim_diagnostics.identifiability_status, fit.converged
        ));
    }

    out
}

pub fn fim_profile_to_csv(report: &BaseModelIdentificationReport) -> String {
    let mut out = String::new();
    out.push_str("profile_id,structure,metric_or_parameter,value,se,rse_pct\n");

    for fit in &report.ranked_candidates {
        out.push_str(&format!(
            "{},\"{}\",gic,{:.4},,\n",
            report.profile_id, fit.structure, fit.gic
        ));
        out.push_str(&format!(
            "{},\"{}\",aic,{:.4},,\n",
            report.profile_id, fit.structure, fit.aic
        ));
        out.push_str(&format!(
            "{},\"{}\",condition_number,{:.4},,\n",
            report.profile_id, fit.structure, fit.fim_diagnostics.condition_number
        ));
    }

    for (i, name) in report.recommended_fit.parameter_names.iter().enumerate() {
        let val = report.recommended_fit.parameter_estimates[i];
        let se = report.recommended_fit.fim_diagnostics.standard_errors[i];
        let rse = report
            .recommended_fit
            .fim_diagnostics
            .relative_standard_errors_pct[i];
        out.push_str(&format!(
            "{},\"{}\",{},{:.6},{:.6},{:.2}\n",
            report.profile_id, report.recommended_structure, name, val, se, rse
        ));
    }

    out
}

pub fn fim_ie_to_csv(report: &RobustInitialEstimateReport) -> String {
    let mut out = String::new();
    out.push_str("target_structure,type,parameter,value\n");

    out.push_str(&format!(
        "\"{}\",anchor,cmax,{:.6}\n",
        report.target_structure, report.nca_anchors.cmax
    ));
    out.push_str(&format!(
        "\"{}\",anchor,tmax,{:.6}\n",
        report.target_structure, report.nca_anchors.tmax
    ));
    out.push_str(&format!(
        "\"{}\",anchor,auc_last,{:.6}\n",
        report.target_structure, report.nca_anchors.auc_last
    ));
    out.push_str(&format!(
        "\"{}\",anchor,auc_inf,{:.6}\n",
        report.target_structure, report.nca_anchors.auc_inf
    ));
    out.push_str(&format!(
        "\"{}\",anchor,lambda_z,{:.6}\n",
        report.target_structure, report.nca_anchors.lambda_z
    ));
    out.push_str(&format!(
        "\"{}\",anchor,cl_anchor,{:.6}\n",
        report.target_structure, report.nca_anchors.cl_anchor
    ));
    out.push_str(&format!(
        "\"{}\",anchor,vz_anchor,{:.6}\n",
        report.target_structure, report.nca_anchors.vz_anchor
    ));

    for (name, val) in report
        .refined_fit
        .parameter_names
        .iter()
        .zip(&report.refined_fit.parameter_estimates)
    {
        out.push_str(&format!(
            "\"{}\",refined,{},{:.6}\n",
            report.target_structure, name, val
        ));
    }

    out
}

#[cfg(test)]
mod route_tests {
    use super::*;
    use std::io::Write;

    fn read(csv: &str, fallback: Option<AdministrationRoute>) -> Result<Vec<FimProfile>, IoError> {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(csv.as_bytes()).unwrap();
        read_fim_profiles(f.path(), &FimCsvColumns::default(), fallback, None, None)
    }

    const HEAD: &str = "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n";

    #[test]
    fn unrecognised_route_is_an_error_naming_profile_and_row() {
        let err = read(
            &format!("{HEAD}A,0,1,100,oral\nA,1,2,100,\nB,0,1,100,intravenous\n"),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("\"B\"") && err.contains("row 3"), "{err}");
    }

    #[test]
    fn aliases_work_and_blank_later_rows_are_fine() {
        let p = read(
            &format!("{HEAD}A,0,1,100,PO\nA,1,2,100,\nA,2,1,100,\n"),
            None,
        )
        .unwrap();
        assert_eq!(p[0].administration.route, AdministrationRoute::Oral);
    }

    #[test]
    fn missing_route_everywhere_is_an_error_not_oral() {
        let err = read(&format!("{HEAD}A,0,1,100,\nA,1,2,100,\nA,2,1,100,\n"), None).unwrap_err();
        assert!(err.to_string().contains("missing route"), "{err}");
        let p = read(
            &format!("{HEAD}A,0,1,100,\nA,1,2,100,\nA,2,1,100,\n"),
            Some(AdministrationRoute::IvBolus),
        )
        .unwrap();
        assert_eq!(p[0].administration.route, AdministrationRoute::IvBolus);
    }
}
