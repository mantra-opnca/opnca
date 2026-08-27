//! `opnca bioequivalence` command handler.
//!
//! Evaluates clinical bioequivalence (2x2, 2x4 replicated with RSABE, parallel, Williams),
//! joint multivariate TOST, Studentized wild bootstrap, and decision sensitivity.

use std::fs;
use std::path::Path;

use opnca_io::metric_id;
use opnca_io::stats::{
    bioequivalence_summaries_to_csv, bootstrap_bioequivalence_to_csv, decision_sensitivity_to_csv,
    format_bioequivalence_table, joint_bioequivalence_to_csv, read_crossover_batch,
    CrossoverCsvColumns,
};
use opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference;
use opnca_tensor_engine::bioequivalence::{
    compute_decision_sensitivity, evaluate_bioequivalence, evaluate_joint_bioequivalence,
    wild_bootstrap_bioequivalence,
};
use opnca_types::{
    BioequivalenceCriteria, BioequivalenceSummary, BootstrapBioequivalenceSummary,
    DecisionSensitivityReport, JointBioequivalenceSummary, MetricId,
};

use crate::cli::{BioequivalenceArgs, EngineChoice, OutputFormatChoice};

pub fn run(args: BioequivalenceArgs) -> Result<(), String> {
    let metrics: Vec<MetricId> = args
        .metrics
        .iter()
        .map(|token| {
            metric_id::parse(token)
                .filter(|&m| matches!(m, MetricId::AucLast | MetricId::Cmax | MetricId::AucInfObs))
                .ok_or_else(|| {
                    format!(
                        "unrecognized or unsupported bioequivalence metric {token:?} \
                         (expected auclast, cmax, or aucinf_obs)"
                    )
                })
        })
        .collect::<Result<_, _>>()?;

    if metrics.is_empty() {
        return Err("at least one metric must be specified for bioequivalence analysis".into());
    }

    let cols = CrossoverCsvColumns {
        base: opnca_io::input::CsvColumns {
            id: args.id_col.clone(),
            actual_time: args.time_col.clone(),
            nominal_time: args.nominal_time_col.clone(),
            concentration: args.conc_col.clone(),
            dose: args.dose_col.clone(),
            route: args.route_col.clone(),
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
        },
        period: args.period_col.clone(),
        treatment: args.treatment_col.clone(),
        sequence: args.sequence_col.clone(),
        subject: args.subject_col.clone(),
    };

    let (batch, design) =
        read_crossover_batch(&args.input, &cols, args.design.into()).map_err(|e| e.to_string())?;

    let criteria = BioequivalenceCriteria {
        lower_limit: args.lower_limit,
        upper_limit: args.upper_limit,
        alpha: args.alpha,
    };

    let mut summaries = Vec::new();
    for &m in &metrics {
        let summary = match args.engine {
            EngineChoice::Tensor => evaluate_bioequivalence(&batch, &design, &criteria, m)?,
            EngineChoice::Reference => {
                evaluate_bioequivalence_reference(&batch, &design, &criteria, m)?
            }
        };
        summaries.push(summary);
    }

    let joint_summary: Option<JointBioequivalenceSummary> = if args.joint {
        Some(evaluate_joint_bioequivalence(&batch, &design, &criteria)?)
    } else {
        None
    };

    let mut bootstrap_summaries: Vec<BootstrapBioequivalenceSummary> = Vec::new();
    if args.bootstrap {
        for &m in &metrics {
            let boot = wild_bootstrap_bioequivalence(
                &batch,
                &design,
                &criteria,
                m,
                args.bootstrap_replicates,
                args.bootstrap_seed,
            )?;
            bootstrap_summaries.push(boot);
        }
    }

    let mut sensitivity_reports: Vec<DecisionSensitivityReport> = Vec::new();
    if args.sensitivity {
        for &m in &metrics {
            let rep = compute_decision_sensitivity(&batch, &design, m)?;
            sensitivity_reports.push(rep);
        }
    }

    // Output formatting and presentation
    match args.format {
        OutputFormatChoice::Table => {
            let mut table_out = String::new();
            for s in &summaries {
                table_out.push_str(&format_bioequivalence_table(s));
                table_out.push('\n');
            }
            if let Some(j) = &joint_summary {
                table_out.push_str(&format!(
                    "\n================================================================================\n\
                     JOINT MULTIVARIATE BIOEQUIVALENCE (AUC & Cmax)\n\
                     ================================================================================\n\
                     Hotelling F-Statistic : {:.4}\n\
                     Joint TOST p-value    : {:.5e}\n\
                     Exposure Correlation  : {:.4}\n\
                     Joint BE Acceptance   : {}\n\
                     ================================================================================\n",
                    j.hotelling_f_stat,
                    j.joint_p_value,
                    j.correlation_auc_cmax,
                    if j.joint_passed { "PASS (JOINT BE)" } else { "FAIL" }
                ));
            }
            if !bootstrap_summaries.is_empty() {
                table_out.push_str(
                    "\n================================================================================\n\
                     WILD BOOTSTRAP RESAMPLING SUMMARY (Bootstrap-t)\n\
                     ================================================================================\n",
                );
                for (idx, b) in bootstrap_summaries.iter().enumerate() {
                    table_out.push_str(&format!(
                        "Metric: {:<10} | B = {:<6} | Mean: {:.4} | Median: {:.4} | 90% CI: [{:.4}, {:.4}] | Passed: {}\n",
                        metric_id::token(metrics[idx]),
                        b.n_replicates,
                        b.gmr_mean,
                        b.gmr_median,
                        b.bootstrap_ci_lower,
                        b.bootstrap_ci_upper,
                        if b.bootstrap_passed { "YES" } else { "NO" }
                    ));
                }
                table_out.push_str("================================================================================\n");
            }
            if !sensitivity_reports
                .iter()
                .all(|r| r.top_influential_samples.is_empty())
            {
                table_out.push_str(
                    "\n================================================================================\n\
                     DECISION SENSITIVITY: TOP INFLUENTIAL OBSERVATIONS\n\
                     ================================================================================\n",
                );
                for rep in &sensitivity_reports {
                    table_out.push_str(&format!("Metric: {}\n", metric_id::token(rep.metric)));
                    table_out.push_str(&format!(
                        "{:<12} {:>8} {:>10} {:>14} {:>16} {:>12}\n",
                        "profile_id", "time", "conc", "d(GMR)/d(C)", "d(CI_W)/d(C)", "leverage"
                    ));
                    table_out.push_str(&format!("{:-<76}\n", ""));
                    for s in &rep.top_influential_samples {
                        table_out.push_str(&format!(
                            "{:<12} {:>8.3} {:>10.4} {:>14.6} {:>16.6} {:>12.4}\n",
                            s.profile_id.0,
                            s.actual_time,
                            s.concentration,
                            s.d_gmr_d_conc,
                            s.d_ci_width_d_conc,
                            s.leverage_score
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
            let mut csv_out = bioequivalence_summaries_to_csv(&summaries);
            if let Some(j) = &joint_summary {
                csv_out.push('\n');
                csv_out.push_str(&joint_bioequivalence_to_csv(j));
            }
            if !bootstrap_summaries.is_empty() {
                csv_out.push('\n');
                for (idx, b) in bootstrap_summaries.iter().enumerate() {
                    csv_out.push_str(&bootstrap_bioequivalence_to_csv(b, metrics[idx]));
                }
            }
            if !sensitivity_reports.is_empty() {
                csv_out.push('\n');
                for rep in &sensitivity_reports {
                    csv_out.push_str(&decision_sensitivity_to_csv(rep));
                }
            }

            if let Some(out_path) = &args.output {
                write_output(out_path, &csv_out)?;
            } else {
                print!("{csv_out}");
            }
        }
        OutputFormatChoice::Json => {
            #[derive(serde::Serialize)]
            struct FullBeOutput<'a> {
                summaries: &'a [BioequivalenceSummary],
                joint_summary: &'a Option<JointBioequivalenceSummary>,
                bootstrap_summaries: &'a [BootstrapBioequivalenceSummary],
                decision_sensitivities: &'a [DecisionSensitivityReport],
            }

            let full = FullBeOutput {
                summaries: &summaries,
                joint_summary: &joint_summary,
                bootstrap_summaries: &bootstrap_summaries,
                decision_sensitivities: &sensitivity_reports,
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

fn write_output(path: &Path, content: &str) -> Result<(), String> {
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
