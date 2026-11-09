//! `opnca outliers` command handler.
//!
//! Multi-tiered outlier screening: observation-level statistical rules (Z-Score,
//! MAD, IQR, Dixon Q, Grubbs, Curvature), trajectory-level Mahalanobis distance,
//! scalar metric outliers, crossover delta exposure outliers, LOTO leverage, and
//! design-independent cohort bias sensitivity.

use std::fs;
use std::path::Path;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::input::{batch_from_columns, read_csv, CsvColumns};
use opnca_io::metric_id;
use opnca_io::outliers::{
    build_point_rules, cohort_mean_sensitivity_to_csv, crossover_delta_report_to_csv,
    format_observation_outliers_table, metric_outlier_report_to_csv, metric_sensitivity_to_csv,
    observation_triggers_to_csv, trajectory_report_to_csv, PointRuleConfig,
};
use opnca_io::stats::{read_crossover_batch, CrossoverCsvColumns};
use opnca_reference_engine::outliers::{
    compute_cohort_mean_sensitivity_reference, compute_metric_sensitivity_and_loto_reference,
    detect_trajectory_outliers_reference, screen_crossover_delta_outliers_reference,
    screen_metric_outliers_reference, screen_observation_outliers_reference,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::outliers::{
    compute_cohort_mean_sensitivity, compute_metric_sensitivity_and_loto,
    detect_trajectory_outliers, screen_crossover_delta_outliers, screen_metric_outliers,
    screen_observation_outliers,
};
use opnca_types::{
    CohortMeanSensitivityReport, CrossoverDeltaOutlierReport, CrossoverDesignSpec, MetricId,
    MetricOutlierReport, MetricSensitivityReport, ObservationOutlierReport, OutlierScale,
    TrajectoryOutlierReport,
};

use opnca_tensor_engine::TensorEngine;

use crate::cli::{EngineChoice, OutlierArgs, OutputFormatChoice};
use crate::commands::calculate::exposure_spec;

pub fn run(args: OutlierArgs) -> Result<(), String> {
    let metrics: Vec<MetricId> = args
        .metrics
        .iter()
        .map(|token| {
            metric_id::parse(token)
                .filter(|&m| {
                    matches!(
                        m,
                        MetricId::AucLast | MetricId::Cmax | MetricId::Clast | MetricId::Tmax
                    )
                })
                .ok_or_else(|| {
                    format!(
                        "unrecognized or unsupported metric for outlier screening {token:?} \
                         (expected auclast, cmax, clast, or tmax)"
                    )
                })
        })
        .collect::<Result<_, _>>()?;

    if !args.group_cols.is_empty() && args.period_col.is_some() && args.treatment_col.is_some() {
        return Err(
            "--group-col cannot be combined with --period-col/--treatment-col: crossover-delta \
             screening compares each subject across periods and has no grouped form; run it \
             without --group-col (pooled), or drop the crossover columns to compare within groups"
                .into(),
        );
    }

    let scale: OutlierScale = args.scale.into();
    let exposure = exposure_spec(&args.exposure)?;
    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);

    let rule_config = PointRuleConfig {
        zscore_threshold: Some(args.zscore_threshold),
        mad_threshold: Some(args.mad_threshold),
        iqr_multiplier: Some(args.iqr_multiplier),
        dixon_alpha: Some(args.dixon_alpha),
        grubbs_alpha: Some(args.grubbs_alpha),
        max_curvature: Some(args.max_curvature),
    };
    let rules = build_point_rules(&rule_config);

    // Read batch (and optional crossover design if columns provided)
    let (batch, design): (opnca_types::BatchInput, Option<CrossoverDesignSpec>) =
        if let (Some(period_col), Some(trt_col)) = (&args.period_col, &args.treatment_col) {
            let cols = CrossoverCsvColumns {
                base: CsvColumns {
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
                    interval: None,
                },
                period: period_col.clone(),
                treatment: trt_col.clone(),
                sequence: args.sequence_col.clone(),
                subject: args.subject_col.clone(),
            };
            let design_choice = args
                .design
                .map(Into::into)
                .unwrap_or(opnca_types::CrossoverDesignType::TwoByTwo);
            let (b, d) = read_crossover_batch(&args.input, &cols, design_choice)
                .map_err(|e| e.to_string())?;
            (b, Some(d))
        } else {
            let cols = CsvColumns {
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
                interval: None,
            };
            let raw = read_csv(&args.input, &cols).map_err(|e| e.to_string())?;
            let b = batch_from_columns(&raw).map_err(|e| e.to_string())?;
            // A profile that is excluded entirely contributes no data and no cohort
            // denominator; it is reported and left out of the cohort-relative screens.
            let (b, skipped) = b.without_fully_excluded_profiles();
            if !skipped.is_empty() {
                eprintln!(
                    "note: {} fully excluded profile(s) left out of the screen",
                    skipped.len()
                );
            }
            (b, None)
        };

    // Group-aware screening (issue #72) is a separate path, so the pooled output below is
    // unchanged whenever no --group-col is given.
    if !args.group_cols.is_empty() {
        return crate::commands::outliers_grouped::run(
            &args, &batch, &rules, scale, &exposure, &metrics,
        );
    }

    // 1. Observation outlier screening
    let obs_report: ObservationOutlierReport = match args.engine {
        EngineChoice::Tensor => screen_observation_outliers(&batch, &rules, scale)?,
        EngineChoice::Reference => screen_observation_outliers_reference(&batch, &rules, scale),
    };

    // 2. Trajectory outlier detection
    let traj_report: TrajectoryOutlierReport = match args.engine {
        EngineChoice::Tensor => {
            detect_trajectory_outliers(&tensor, &batch, args.trajectory_quantile, scale, &exposure)?
        }
        EngineChoice::Reference => detect_trajectory_outliers_reference(
            &reference,
            &batch,
            args.trajectory_quantile,
            scale,
            &exposure,
        )?,
    };

    // 3. Metric scalar outlier screening
    let mut metric_reports: Vec<MetricOutlierReport> = Vec::new();
    for &m in &metrics {
        let vals = match args.engine {
            EngineChoice::Tensor => tensor.profile_metric_values(&batch, m, &exposure)?,
            EngineChoice::Reference => reference.profile_metric_values(&batch, m, &exposure)?,
        };
        let rep = match args.engine {
            EngineChoice::Tensor => {
                screen_metric_outliers(&vals, &batch.metadata.profile_ids, m, &rules, scale)?
            }
            EngineChoice::Reference => screen_metric_outliers_reference(
                &vals,
                &batch.metadata.profile_ids,
                m,
                &rules,
                scale,
            )?,
        };
        metric_reports.push(rep);
    }

    // 4. Crossover delta outlier screening (if design spec available)
    let mut crossover_reports: Vec<CrossoverDeltaOutlierReport> = Vec::new();
    if let Some(d) = &design {
        // Delta screening is defined for the exposure metrics BE analyses (cmax, auclast).
        for &m in metrics
            .iter()
            .filter(|m| matches!(m, MetricId::AucLast | MetricId::Cmax))
        {
            let rep = match args.engine {
                EngineChoice::Tensor => {
                    screen_crossover_delta_outliers(&tensor, &batch, d, m, &rules, &exposure)?
                }
                EngineChoice::Reference => screen_crossover_delta_outliers_reference(
                    &reference, &batch, d, m, &rules, &exposure,
                )?,
            };
            crossover_reports.push(rep);
        }
    }

    // 5. Leave-One-Timepoint-Out sensitivity impacts
    let mut sensitivity_reports: Vec<MetricSensitivityReport> = Vec::new();
    if args.loto_sensitivity {
        // Sensitivity/LOTO is defined for cmax, tmax and auclast; clast is skipped.
        for &m in metrics.iter().filter(|m| **m != MetricId::Clast) {
            let rep = match args.engine {
                EngineChoice::Tensor => {
                    compute_metric_sensitivity_and_loto(&tensor, &batch, m, &exposure)?
                }
                EngineChoice::Reference => {
                    compute_metric_sensitivity_and_loto_reference(&reference, &batch, m, &exposure)?
                }
            };
            sensitivity_reports.push(rep);
        }
    }

    // 6. Design-independent cohort bias sensitivity (requires >= 2 profiles)
    let mut bias_sensitivity_reports: Vec<CohortMeanSensitivityReport> = Vec::new();
    if args.bias_sensitivity && batch.metadata.profile_ids.len() >= 2 {
        for &m in metrics.iter().filter(|m| **m != MetricId::Clast) {
            let rep = match args.engine {
                EngineChoice::Tensor => {
                    compute_cohort_mean_sensitivity(&tensor, &batch, m, &exposure)?
                }
                EngineChoice::Reference => {
                    compute_cohort_mean_sensitivity_reference(&reference, &batch, m, &exposure)?
                }
            };
            bias_sensitivity_reports.push(rep);
        }
    }

    // Output formatting and presentation
    match args.format {
        OutputFormatChoice::Table => {
            let mut table_out = format_observation_outliers_table(&batch, &obs_report);

            let flagged_trajs: Vec<usize> = traj_report
                .flagged_profiles
                .iter()
                .enumerate()
                .filter(|&(_, &flg)| flg)
                .map(|(i, _)| i)
                .collect();

            table_out.push_str(&format!(
                "\n================================================================================\n\
                 TRAJECTORY OUTLIER DETECTION (Mahalanobis Distance > {:.2} quantile, scale={:?})\n\
                 ================================================================================\n\
                 Flagged Profiles (N = {}): {:?}\n\
                 ================================================================================\n",
                args.trajectory_quantile,
                scale,
                flagged_trajs.len(),
                flagged_trajs.iter().map(|&i| &batch.metadata.profile_ids[i].0).collect::<Vec<_>>()
            ));

            for rep in &metric_reports {
                table_out.push_str(&format!(
                    "\nMETRIC OUTLIERS ({}): {} subject(s) flagged | Clean Mean = {:.4}, SD = {:.4}\n",
                    metric_id::token(rep.metric),
                    rep.outlier_indices.len(),
                    rep.clean_mean,
                    rep.clean_sd
                ));
                if !rep.triggers.is_empty() {
                    for trg in &rep.triggers {
                        table_out.push_str(&format!(
                            "  - Profile: {:<12} | Value: {:.4} | Rule: {:<18} | Stat: {:.4} (Thresh: {:.4})\n",
                            trg.profile_id.0, trg.value, trg.rule, trg.test_statistic, trg.threshold
                        ));
                    }
                }
            }

            if !crossover_reports.is_empty() {
                table_out.push_str(
                    "\n================================================================================\n\
                     CROSSOVER DELTA OUTLIERS (Within-Subject dAUC / dCmax)\n\
                     ================================================================================\n",
                );
                for rep in &crossover_reports {
                    table_out.push_str(&format!(
                        "Metric: {:<10} | Flagged Subjects (N = {}): {:?}\n",
                        metric_id::token(rep.metric),
                        rep.flagged_subjects.len(),
                        rep.flagged_subjects
                    ));
                }
                table_out.push_str("================================================================================\n");
            }

            if !bias_sensitivity_reports.is_empty() {
                table_out.push_str(
                    "\n================================================================================\n\
                     COHORT BIAS SENSITIVITY (design-independent; no crossover contrast required)\n\
                     ================================================================================\n",
                );
                for rep in &bias_sensitivity_reports {
                    table_out.push_str(&format!(
                        "Metric: {:<10} | Mean Kind: {:?} | Cohort Mean = {:.4}\n",
                        metric_id::token(rep.metric),
                        rep.mean_kind,
                        rep.cohort_mean
                    ));
                    for s in rep.top_influential_samples.iter().take(5) {
                        table_out.push_str(&format!(
                            "  - Profile: {:<12} | t = {:.3} | C = {:.4} | d(mean)/d(C) = {:.6}\n",
                            s.profile_id.0, s.actual_time, s.concentration, s.d_gmr_d_conc
                        ));
                    }
                }
                table_out.push_str("================================================================================\n");
            }

            print!("{table_out}");
            if let Some(out_path) = &args.output {
                write_output(out_path, &table_out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let mut csv_out = observation_triggers_to_csv(&obs_report);
            csv_out.push('\n');
            csv_out.push_str(&trajectory_report_to_csv(&batch, &traj_report));
            for rep in &metric_reports {
                csv_out.push('\n');
                csv_out.push_str(&metric_outlier_report_to_csv(rep));
            }
            for rep in &crossover_reports {
                csv_out.push('\n');
                csv_out.push_str(&crossover_delta_report_to_csv(rep));
            }
            for rep in &sensitivity_reports {
                csv_out.push('\n');
                csv_out.push_str(&metric_sensitivity_to_csv(&batch, rep));
            }
            for rep in &bias_sensitivity_reports {
                csv_out.push('\n');
                csv_out.push_str(&cohort_mean_sensitivity_to_csv(rep));
            }

            if let Some(out_path) = &args.output {
                write_output(out_path, &csv_out)?;
            } else {
                print!("{csv_out}");
            }
        }
        OutputFormatChoice::Json => {
            #[derive(serde::Serialize)]
            struct FullOutlierOutput<'a> {
                observation_screening: &'a ObservationOutlierReport,
                trajectory_detection: &'a TrajectoryOutlierReport,
                metric_screening: &'a [MetricOutlierReport],
                crossover_delta_screening: &'a [CrossoverDeltaOutlierReport],
                sensitivity_leverage: &'a [MetricSensitivityReport],
                bias_sensitivity: &'a [CohortMeanSensitivityReport],
            }

            let full = FullOutlierOutput {
                observation_screening: &obs_report,
                trajectory_detection: &traj_report,
                metric_screening: &metric_reports,
                crossover_delta_screening: &crossover_reports,
                sensitivity_leverage: &sensitivity_reports,
                bias_sensitivity: &bias_sensitivity_reports,
            };

            let json_str = serde_json::to_string_pretty(&full)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;

            if let Some(out_path) = &args.output {
                write_output(out_path, &json_str)?;
            } else {
                println!("{json_str}");
            }
        }
    }

    Ok(())
}

pub(crate) fn write_output(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create output directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }
    fs::write(path, content)
        .map_err(|e| format!("failed to write output to {}: {e}", path.display()))
}
