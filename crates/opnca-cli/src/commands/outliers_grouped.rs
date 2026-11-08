//! `opnca outliers --group-col ...`: group-aware outlier screening (issue #72).
//!
//! The cohort-relative tiers (point fences, trajectory shape, parameter fences, cohort bias
//! sensitivity) are fitted within each comparison stratum. Tier 4 (leave-one-timepoint-out)
//! and kinetic curvature are per profile and are computed exactly as in a pooled run.
//! Reached only when at least one `--group-col` is given, so the pooled command is untouched.

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::grouping::read_profile_groups;
use opnca_io::outliers_grouped::StratifiedScreen;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::outliers::compute_metric_sensitivity_and_loto_reference;
use opnca_reference_engine::outliers_stratified::{
    compute_cohort_mean_sensitivity_stratified_reference,
    detect_trajectory_outliers_stratified_reference, screen_metric_outliers_stratified_reference,
    screen_observation_outliers_stratified_reference,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto;
use opnca_tensor_engine::outliers_stratified::{
    compute_cohort_mean_sensitivity_stratified, detect_trajectory_outliers_stratified,
    screen_metric_outliers_stratified, screen_observation_outliers_stratified,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    BatchInput, MetricId, MetricSensitivityReport, OutlierScale, PointOutlierRule,
    StratifiedCohortMeanReport, StratifiedMetricOutlierReport,
};

use crate::cli::{EngineChoice, OutlierArgs, OutputFormatChoice};
use crate::commands::outliers::write_output;

pub fn run(
    args: &OutlierArgs,
    batch: &BatchInput,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
    exposure: &ExposureSpec,
    metrics: &[MetricId],
) -> Result<(), String> {
    let groups = read_profile_groups(&args.input, &args.id_col, &args.group_cols)
        .map_err(|e| e.to_string())?;
    for note in groups.missing_notes() {
        eprintln!("{note}");
    }
    let ids: Vec<&str> = batch
        .metadata
        .profile_ids
        .iter()
        .map(|p| p.0.as_str())
        .collect();
    let strata = groups
        .stratum_map(&ids, Some(&args.group_cols))
        .map_err(|e| e.to_string())?;

    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let profile_ids = &batch.metadata.profile_ids;

    let observation = match args.engine {
        EngineChoice::Tensor => {
            screen_observation_outliers_stratified(batch, rules, scale, &strata)?
        }
        EngineChoice::Reference => {
            screen_observation_outliers_stratified_reference(batch, rules, scale, &strata)?
        }
    };

    let trajectory = match args.engine {
        EngineChoice::Tensor => detect_trajectory_outliers_stratified(
            &tensor,
            batch,
            args.trajectory_quantile,
            scale,
            exposure,
            &strata,
        )?,
        EngineChoice::Reference => detect_trajectory_outliers_stratified_reference(
            &reference,
            batch,
            args.trajectory_quantile,
            scale,
            exposure,
            &strata,
        )?,
    };

    let mut metric_reports: Vec<StratifiedMetricOutlierReport> = Vec::new();
    for &m in metrics {
        let values = match args.engine {
            EngineChoice::Tensor => tensor.profile_metric_values(batch, m, exposure)?,
            EngineChoice::Reference => reference.profile_metric_values(batch, m, exposure)?,
        };
        metric_reports.push(match args.engine {
            EngineChoice::Tensor => {
                screen_metric_outliers_stratified(&values, profile_ids, m, rules, scale, &strata)?
            }
            EngineChoice::Reference => screen_metric_outliers_stratified_reference(
                &values,
                profile_ids,
                m,
                rules,
                scale,
                &strata,
            )?,
        });
    }

    // Tier 4: per profile, so exactly the pooled computation.
    let mut sensitivity: Vec<MetricSensitivityReport> = Vec::new();
    if args.loto_sensitivity {
        for &m in metrics.iter().filter(|m| **m != MetricId::Clast) {
            sensitivity.push(match args.engine {
                EngineChoice::Tensor => {
                    compute_metric_sensitivity_and_loto(&tensor, batch, m, exposure)?
                }
                EngineChoice::Reference => {
                    compute_metric_sensitivity_and_loto_reference(&reference, batch, m, exposure)?
                }
            });
        }
    }

    let mut bias: Vec<StratifiedCohortMeanReport> = Vec::new();
    if args.bias_sensitivity {
        for &m in metrics.iter().filter(|m| **m != MetricId::Clast) {
            bias.push(match args.engine {
                EngineChoice::Tensor => compute_cohort_mean_sensitivity_stratified(
                    &tensor, batch, m, exposure, &strata,
                )?,
                EngineChoice::Reference => compute_cohort_mean_sensitivity_stratified_reference(
                    &reference, batch, m, exposure, &strata,
                )?,
            });
        }
    }

    let screen = StratifiedScreen {
        strata: &strata,
        observation: &observation,
        trajectory: &trajectory,
        metrics: &metric_reports,
        sensitivity: &sensitivity,
        bias: &bias,
    };

    let (text, print_always) = match args.format {
        OutputFormatChoice::Table => (
            screen.to_table(batch, args.trajectory_quantile, scale),
            true,
        ),
        OutputFormatChoice::Csv => (screen.to_csv(batch), false),
        OutputFormatChoice::Json => (
            screen
                .to_json()
                .map_err(|e| format!("failed to serialize JSON: {e}"))?,
            false,
        ),
    };
    match &args.output {
        Some(path) => {
            // The table is echoed to the terminal as well as written, as in a pooled run.
            if print_always {
                print!("{text}");
            }
            write_output(path, &text)?;
        }
        None => {
            if matches!(args.format, OutputFormatChoice::Json) {
                println!("{text}");
            } else {
                print!("{text}");
            }
        }
    }
    Ok(())
}
