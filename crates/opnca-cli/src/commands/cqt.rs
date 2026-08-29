//! `opnca cqt` command handler.

use std::fs;
use std::path::Path;

use opnca_ml::{CqtModelConfig, CqtObservation};

use crate::cli::{CqtArgs, CqtModeChoice, OutputFormatChoice};
use crate::ml_io::cqt::{
    self, BaselineCsvColumns, CqtJointCsvColumns, CqtObservationCsvColumns,
    DeltaDeltaPairCsvColumns, PositiveControlCsvColumns, RawQtCsvColumns,
};

pub fn run(args: CqtArgs) -> Result<(), String> {
    match args.mode {
        CqtModeChoice::Observations => run_observations(&args, false),
        CqtModeChoice::Joint => run_joint(&args),
        CqtModeChoice::RawQt => run_raw_qt(&args),
        CqtModeChoice::AssaySensitivity => run_assay_sensitivity(&args),
    }
}

fn model_config(args: &CqtArgs) -> CqtModelConfig {
    CqtModelConfig {
        alpha: args.alpha,
        target_threshold_ms: args.target_threshold_ms,
        random_slope: args.random_slope,
        time_covariate: cqt::build_time_covariate(
            args.categorical_time,
            args.time_bin_tolerance_hours,
        ),
    }
}

type BaselineArrays = (Vec<f64>, Vec<f64>);

fn read_baselines_for_diagnostics(args: &CqtArgs) -> Result<Option<BaselineArrays>, String> {
    match &args.baseline_input {
        Some(path) => {
            let columns = BaselineCsvColumns {
                subject_id: args.baseline_id_col.clone(),
                qt_ms: args.baseline_qt_ms_col.clone(),
                rr_ms: args.baseline_rr_ms_col.clone(),
            };
            let rows = cqt::read_baselines(path, &columns).map_err(|e| e.to_string())?;
            Ok(Some((
                rows.iter().map(|b| b.baseline_qt_ms).collect(),
                rows.iter().map(|b| b.baseline_rr_ms).collect(),
            )))
        }
        None => Ok(None),
    }
}

fn run_observations(args: &CqtArgs, joint_already_fit: bool) -> Result<(), String> {
    let _ = joint_already_fit;
    let observations: Vec<CqtObservation> = if args.from_placebo_pair {
        let columns = DeltaDeltaPairCsvColumns {
            subject_id: args.id_col.clone(),
            concentration: args.concentration_col.clone(),
            active_delta_qtc: args.active_delta_qtc_col.clone(),
            placebo_delta_qtc: args.placebo_delta_qtc_col.clone(),
            time: Some(args.time_col.clone()),
        };
        let pairs =
            cqt::read_delta_delta_pairs(&args.input, &columns).map_err(|e| e.to_string())?;
        cqt::delta_delta_from_pairs(&pairs)
    } else {
        let columns = CqtObservationCsvColumns {
            subject_id: args.id_col.clone(),
            concentration: args.concentration_col.clone(),
            delta_qtc: args.delta_qtc_col.clone(),
            time: Some(args.time_col.clone()),
        };
        cqt::read_cqt_observations(&args.input, &columns).map_err(|e| e.to_string())?
    };

    let config = model_config(args);
    let fit = cqt::run_cqt_model(&observations, &config)?;
    emit_fit_report(args, &config, fit, Some(&observations))
}

fn run_joint(args: &CqtArgs) -> Result<(), String> {
    let columns = CqtJointCsvColumns {
        subject_id: args.id_col.clone(),
        treatment_active: args.treatment_active_col.clone(),
        concentration: args.concentration_col.clone(),
        delta_qtc: args.delta_qtc_col.clone(),
        time: Some(args.time_col.clone()),
    };
    let observations =
        cqt::read_cqt_joint_observations(&args.input, &columns).map_err(|e| e.to_string())?;
    let config = model_config(args);
    let fit = cqt::run_cqt_joint_model(&observations, &config)?;
    // Diagnostics operate on plain CqtObservation rows; the joint model's treatment
    // structure isn't representable there, so diagnostics are skipped for --mode joint
    // (documented via the table/CSV/JSON output simply omitting that section).
    emit_fit_report(args, &config, fit, None)
}

fn emit_fit_report(
    args: &CqtArgs,
    config: &CqtModelConfig,
    fit: opnca_ml::CqtModelFit,
    observations_for_diagnostics: Option<&[CqtObservation]>,
) -> Result<(), String> {
    let therapeutic_cmax = args
        .therapeutic_cmax
        .ok_or("--therapeutic-cmax is required to evaluate a fitted model")?;
    let (baseline_qtc, baseline_rr) = match read_baselines_for_diagnostics(args)? {
        Some((qt, rr)) => (Some(qt), Some(rr)),
        None => (None, None),
    };
    let diagnostics_input = if args.diagnostics {
        observations_for_diagnostics
    } else {
        None
    };
    let report = cqt::run_cqt_fit_report(
        fit,
        diagnostics_input,
        baseline_qtc.as_deref(),
        baseline_rr.as_deref(),
        therapeutic_cmax,
        args.supratherapeutic_cmax,
        config,
        args.delta_delta_cmax,
        args.include_intercept,
    )?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = cqt::format_cqt_fit_table(&report);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = cqt::cqt_fit_to_csv(&report);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            let json = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            if let Some(path) = &args.output {
                write_output(path, &json)?;
            } else {
                println!("{json}");
            }
        }
    }
    Ok(())
}

fn run_raw_qt(args: &CqtArgs) -> Result<(), String> {
    let baseline_path = args
        .baseline_input
        .as_ref()
        .ok_or("--baseline-input is required for --mode raw-qt")?;
    let cmax = args.cmax.ok_or("--cmax is required for --mode raw-qt")?;

    let obs_columns = RawQtCsvColumns {
        subject_id: args.id_col.clone(),
        concentration: args.concentration_col.clone(),
        qt_ms: args.qt_ms_col.clone(),
        rr_ms: args.rr_ms_col.clone(),
        time: Some(args.time_col.clone()),
    };
    let baseline_columns = BaselineCsvColumns {
        subject_id: args.baseline_id_col.clone(),
        qt_ms: args.baseline_qt_ms_col.clone(),
        rr_ms: args.baseline_rr_ms_col.clone(),
    };
    let (raw_observations, baselines) = cqt::read_raw_qt_with_baselines(
        &args.input,
        &obs_columns,
        baseline_path,
        &baseline_columns,
    )
    .map_err(|e| e.to_string())?;

    let methods: Vec<_> = args
        .rate_correction_methods
        .iter()
        .map(|m| cqt::parse_rate_correction_method(m))
        .collect::<Result<_, _>>()?;

    let config = model_config(args);
    let (results, any_disagreement) = cqt::run_rate_correction_sensitivity(
        &raw_observations,
        &baselines,
        &methods,
        &config,
        cmax,
    )?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = cqt::format_rate_correction_sensitivity_table(&results, any_disagreement);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = cqt::rate_correction_sensitivity_to_csv(&results, any_disagreement);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            #[derive(serde::Serialize)]
            struct Out<'a> {
                results: &'a [opnca_ml::RateCorrectionSensitivityResult],
                any_disagreement: bool,
            }
            let json = serde_json::to_string_pretty(&Out {
                results: &results,
                any_disagreement,
            })
            .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            if let Some(path) = &args.output {
                write_output(path, &json)?;
            } else {
                println!("{json}");
            }
        }
    }
    Ok(())
}

fn run_assay_sensitivity(args: &CqtArgs) -> Result<(), String> {
    let columns = PositiveControlCsvColumns {
        subject_id: args.id_col.clone(),
        time: args.time_col.clone(),
        delta_delta_qtc: args.delta_delta_qtc_col.clone(),
    };
    let observations = cqt::read_positive_control_observations(&args.input, &columns)
        .map_err(|e| e.to_string())?;
    let config = cqt::default_assay_sensitivity_config(args.assay_lower_bound_ms, args.assay_alpha);
    let result = cqt::run_assay_sensitivity(&observations, &config)?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = cqt::format_assay_sensitivity_table(&result);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = cqt::assay_sensitivity_to_csv(&result);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            let json = serde_json::to_string_pretty(&result)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            if let Some(path) = &args.output {
                write_output(path, &json)?;
            } else {
                println!("{json}");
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
