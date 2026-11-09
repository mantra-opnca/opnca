//! `opnca morphometry` / `opnca morph` command handler.
//!
//! Executes Bayesian Cohort Morphometry, continuous Riemannian geodesic flows,
//! and latent shape manifold sampling (TNO-Morph).

use std::fs;
use std::path::Path;

use opnca_io::input::{batch_from_columns, read_csv, CsvColumns};
use opnca_ml::clean_curve::{reconstruct_clean_curves, CleanCurveConfig};
use opnca_ml::morphometry::{
    evaluate_feature_attribution, CohortMorphometryConfig, CohortMorphometryReconstructor,
    CohortShapeDictionary,
};
use opnca_ml::readout::{model_assisted_nca, ModelAssistedNcaConfig};
use opnca_ml::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::MetricId;
use serde::Serialize;

use crate::cli::{MorphometryArgs, OutputFormatChoice};

#[derive(Debug, Serialize)]
struct ExposureRow {
    subject: String,
    metric: String,
    observed_value: Option<f64>,
    reconstructed_mean: Option<f64>,
    reconstructed_interval_lower: Option<f64>,
    reconstructed_interval_upper: Option<f64>,
    ratio: Option<f64>,
}

#[derive(Debug, Serialize)]
struct CurveRow {
    subject: String,
    actual_time: f64,
    observed_concentration: Option<f64>,
    reconstructed_mean: f64,
    reconstructed_interval_lower: f64,
    reconstructed_interval_upper: f64,
    contamination_probability: Option<f64>,
    reliability_weight: Option<f64>,
    log_residual: Option<f64>,
}

pub fn run(args: MorphometryArgs) -> Result<(), String> {
    let cols = CsvColumns {
        id: args.id_col,
        actual_time: args.time_col,
        nominal_time: args.nominal_time_col,
        concentration: args.conc_col,
        dose: args.dose_col,
        route: args.route_col,
        infusion_duration: None,
        lloq: args.lloq_col,
        blq: args.blq_col,
        missing: args.missing_col,
        excluded: args.excluded_col,
        interval: None,
    };

    let raw = read_csv(&args.input, &cols).map_err(|e| format!("CSV error: {e}"))?;
    let batch = batch_from_columns(&raw).map_err(|e| format!("Batch construction error: {e}"))?;
    // A fully excluded profile contributes no curve and no cohort denominator.
    let (batch, skipped) = batch.without_fully_excluded_profiles();
    if !skipped.is_empty() {
        eprintln!(
            "note: {} fully excluded profile(s) left out of the morphometry run",
            skipped.len()
        );
    }
    let n_profiles = batch.metadata.profile_ids.len();

    let config = CohortMorphometryConfig {
        grid_size: 48,
        max_eigenmodes: 4,
        base_smoothing_penalty: args.base_smoothing_penalty,
        cohort_feature_relaxation: args.cohort_feature_relaxation,
        correlation_length_scale: args.correlation_length_scale,
        prior_smoothing_scale: args.prior_smoothing_scale,
        mcmc_step_size: args.mcmc_step_size,
        mcmc_draws: args.mcmc_draws,
        assay_cv: args.assay_cv,
        spike_z_threshold: args.spike_z_threshold,
        cohort_evidence_threshold: args.cohort_evidence_threshold,
        blq_penalty_weight: args.blq_penalty_weight,
    };

    let reconstructor = CohortMorphometryReconstructor::new(config);

    // 1. Run NCA readout on input grid
    let input_q_policy = QueryGridPolicy::InputGrid;
    let input_req =
        ReconstructionRequest::from_batch(&batch, &input_q_policy, args.mcmc_draws, 10, 20260827);

    let nca_config = ModelAssistedNcaConfig {
        metrics: vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::ClOverF,
            MetricId::VzOverF,
            MetricId::Cl,
            MetricId::Vz,
        ],
        integration: IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        },
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: true,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: false,
        },
        blq: BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
        observed_missingness: MissingnessPolicy::ExcludeAndBridge,
        include_observed_only: true,
        interval_probability: 0.95,
        retain_draw_values: false,
    };

    let nca_output = model_assisted_nca(&reconstructor, &input_req, &nca_config)
        .map_err(|e| format!("NCA execution error: {e}"))?;

    // 2. Extract feature attributions
    let raw_profiles = CohortMorphometryReconstructor::extract_batch_profiles(&batch);
    let dict = CohortShapeDictionary::fit_from_cohort(&raw_profiles, 48, 4)
        .map_err(|e| format!("Failed to fit shape dictionary: {e}"))?;

    let mut feature_attributions = Vec::with_capacity(n_profiles);
    for (times, concs) in &raw_profiles {
        let (proj, _) = dict.project_profile(times, concs);
        let attr = evaluate_feature_attribution(times, concs, &dict, &proj);
        feature_attributions.push(attr);
    }

    // 3. Build dense continuous query grid
    let n_dense = args.dense_points.max(10);
    let mut dense_grids = Vec::with_capacity(n_profiles);
    for (sample_times, _) in &raw_profiles {
        let t_min = sample_times.first().copied().unwrap_or(0.0);
        let t_max = sample_times.last().copied().unwrap_or(24.0);
        let mut grid_p = Vec::with_capacity(n_dense + sample_times.len());
        for i in 0..=n_dense {
            let t = t_min + (t_max - t_min) * (i as f64) / (n_dense as f64);
            grid_p.push(t);
        }
        for &st in sample_times {
            if !grid_p.iter().any(|&gt| (gt - st).abs() < 1e-6) {
                grid_p.push(st);
            }
        }
        grid_p.sort_by(|a, b| a.partial_cmp(b).unwrap());
        grid_p.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        dense_grids.push(grid_p);
    }
    let dense_q_policy = QueryGridPolicy::ExplicitPerProfile { times: dense_grids };
    let dense_req =
        ReconstructionRequest::from_batch(&batch, &dense_q_policy, args.mcmc_draws, 10, 20260827);

    let clean_config = CleanCurveConfig {
        draws: args.mcmc_draws,
        draw_tile_size: 10,
        seed: 20260827,
        interval_probability: 0.95,
    };
    let clean_output = reconstruct_clean_curves(&reconstructor, &dense_req, &clean_config)
        .map_err(|e| format!("Clean curves error: {e}"))?;

    // 4. Assemble exposure rows
    let mut exposure_rows = Vec::new();
    let mut cmax_ratios = Vec::new();
    let mut auc_ratios = Vec::new();

    for p in 0..n_profiles {
        let subject_id = batch.metadata.profile_ids[p].0.clone();
        let obs_metrics = &nca_output.observed_only[p];
        let ml_metrics = &nca_output.model_assisted[p];

        for ml_m in ml_metrics {
            let metric_id = ml_m.result.metric;
            let metric_name = format!("{metric_id:?}");
            let obs_m = obs_metrics.iter().find(|m| m.metric == metric_id);

            let obs_val = obs_m.and_then(|m| m.value);
            let ml_val = ml_m.result.value;
            let ratio = match (obs_val, ml_val) {
                (Some(o), Some(m)) if o > 0.0 => Some(m / o),
                _ => None,
            };

            if let Some(r) = ratio {
                match metric_id {
                    MetricId::Cmax => cmax_ratios.push(r),
                    MetricId::AucLast => auc_ratios.push(r),
                    _ => {}
                }
            }

            exposure_rows.push(ExposureRow {
                subject: subject_id.clone(),
                metric: metric_name,
                observed_value: obs_val,
                reconstructed_mean: ml_val,
                reconstructed_interval_lower: ml_m.interval_lower,
                reconstructed_interval_upper: ml_m.interval_upper,
                ratio,
            });
        }
    }

    // 5. Assemble curve rows
    let mut curve_rows = Vec::new();
    let mut log_sq_errs = Vec::new();

    for p in 0..n_profiles {
        let subject_id = batch.metadata.profile_ids[p].0.clone();
        let curve = &clean_output.curves[p];

        for pt in &curve.points {
            if let Some(obs) = pt.observed_concentration {
                if obs > 0.0 && pt.clean_median > 0.0 {
                    let diff = obs.ln() - pt.clean_median.ln();
                    log_sq_errs.push(diff * diff);
                }
            }

            curve_rows.push(CurveRow {
                subject: subject_id.clone(),
                actual_time: pt.actual_time,
                observed_concentration: pt.observed_concentration,
                reconstructed_mean: pt.clean_median,
                reconstructed_interval_lower: pt.clean_lower,
                reconstructed_interval_upper: pt.clean_upper,
                contamination_probability: pt.contamination_probability,
                reliability_weight: pt.reliability_weight,
                log_residual: pt.log_residual,
            });
        }
    }

    let mean_cmax_ratio = if !cmax_ratios.is_empty() {
        cmax_ratios.iter().sum::<f64>() / cmax_ratios.len() as f64
    } else {
        1.0
    };
    let mean_auc_ratio = if !auc_ratios.is_empty() {
        auc_ratios.iter().sum::<f64>() / auc_ratios.len() as f64
    } else {
        1.0
    };
    let log_rmse = if !log_sq_errs.is_empty() {
        (log_sq_errs.iter().sum::<f64>() / log_sq_errs.len() as f64).sqrt()
    } else {
        0.0
    };

    // 6. Write output files if output_dir / output specified
    if let Some(ref dir) = args.output_dir {
        fs::create_dir_all(dir).map_err(|e| format!("Failed to create output dir: {e}"))?;

        let exp_path = dir.join("morphometry_exposures.csv");
        write_exposures_csv(&exp_path, &exposure_rows)?;

        let curve_path = dir.join("morphometry_curves.csv");
        write_curves_csv(&curve_path, &curve_rows)?;

        let attr_path = dir.join("morphometry_attributions.json");
        let json_str = serde_json::to_string_pretty(&feature_attributions)
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        fs::write(&attr_path, json_str)
            .map_err(|e| format!("Failed to write attributions: {e}"))?;

        eprintln!("Wrote morphometry outputs to {}", dir.display());
    } else if let Some(ref file_path) = args.output {
        if file_path.extension().map(|e| e == "json").unwrap_or(false) {
            let json_str = serde_json::to_string_pretty(&exposure_rows)
                .map_err(|e| format!("JSON serialize error: {e}"))?;
            fs::write(file_path, json_str).map_err(|e| format!("Failed to write output: {e}"))?;
        } else {
            write_exposures_csv(file_path, &exposure_rows)?;
        }
        eprintln!("Wrote morphometry exposures to {}", file_path.display());
    }

    // 7. Output summary format
    match args.format {
        OutputFormatChoice::Json => {
            let out_json = serde_json::json!({
                "profiles_count": n_profiles,
                "cohort_cmax_ratio": mean_cmax_ratio,
                "cohort_auc_last_ratio": mean_auc_ratio,
                "cohort_log_rmse": log_rmse,
                "exposures": exposure_rows,
            });
            println!("{}", serde_json::to_string_pretty(&out_json).unwrap());
        }
        OutputFormatChoice::Table | OutputFormatChoice::Csv => {
            println!("# Cohort Morphometry & Geodesic Manifold Report");
            println!("Profiles: {n_profiles}");
            println!("Cohort Cmax Ratio: {mean_cmax_ratio:.4}");
            println!("Cohort AUC_last Ratio: {mean_auc_ratio:.4}");
            println!("Denoised Log-RMSE: {log_rmse:.4}\n");

            println!(
                "{:<12} {:<12} {:<14} {:<16} {:<14} {:<14} {:<8}",
                "Subject", "Metric", "Observed", "Recon Mean", "90% Low", "90% High", "Ratio"
            );
            println!("{:-<90}", "");
            for row in &exposure_rows {
                if matches!(
                    row.metric.as_str(),
                    "Cmax" | "Tmax" | "AucLast" | "HalfLife" | "AucInfObs"
                ) {
                    println!(
                        "{:<12} {:<12} {:<14.4} {:<16.4} {:<14.4} {:<14.4} {:<8.4}",
                        row.subject,
                        row.metric,
                        row.observed_value.unwrap_or(0.0),
                        row.reconstructed_mean.unwrap_or(0.0),
                        row.reconstructed_interval_lower.unwrap_or(0.0),
                        row.reconstructed_interval_upper.unwrap_or(0.0),
                        row.ratio.unwrap_or(1.0),
                    );
                }
            }
        }
    }

    Ok(())
}

fn write_exposures_csv(path: &Path, rows: &[ExposureRow]) -> Result<(), String> {
    let mut w = String::from("subject,metric,observed_value,reconstructed_mean,reconstructed_interval_lower,reconstructed_interval_upper,ratio\n");
    for r in rows {
        w.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            r.subject,
            r.metric,
            r.observed_value.map(|v| v.to_string()).unwrap_or_default(),
            r.reconstructed_mean
                .map(|v| v.to_string())
                .unwrap_or_default(),
            r.reconstructed_interval_lower
                .map(|v| v.to_string())
                .unwrap_or_default(),
            r.reconstructed_interval_upper
                .map(|v| v.to_string())
                .unwrap_or_default(),
            r.ratio.map(|v| v.to_string()).unwrap_or_default(),
        ));
    }
    fs::write(path, w).map_err(|e| format!("Failed to write CSV {}: {e}", path.display()))
}

fn write_curves_csv(path: &Path, rows: &[CurveRow]) -> Result<(), String> {
    let mut w = String::from("subject,actual_time,observed_concentration,reconstructed_mean,reconstructed_interval_lower,reconstructed_interval_upper,contamination_probability,reliability_weight,log_residual\n");
    for r in rows {
        w.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            r.subject,
            r.actual_time,
            r.observed_concentration
                .map(|v| v.to_string())
                .unwrap_or_default(),
            r.reconstructed_mean,
            r.reconstructed_interval_lower,
            r.reconstructed_interval_upper,
            r.contamination_probability
                .map(|v| v.to_string())
                .unwrap_or_default(),
            r.reliability_weight
                .map(|v| v.to_string())
                .unwrap_or_default(),
            r.log_residual.map(|v| v.to_string()).unwrap_or_default(),
        ));
    }
    fs::write(path, w).map_err(|e| format!("Failed to write CSV {}: {e}", path.display()))
}
