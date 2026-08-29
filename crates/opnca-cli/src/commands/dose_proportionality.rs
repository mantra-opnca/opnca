//! `opnca dose-proportionality` command handler.

use std::fs;
use std::path::Path;

use opnca_ml::HummelCriteria;

use crate::cli::{DoseProportionalityArgs, OutputFormatChoice};
use crate::ml_io::dose_proportionality::{
    dose_proportionality_to_csv, format_dose_proportionality_table, read_dose_observations,
    run_dose_proportionality, DoseProportionalityCsvColumns, DoseProportionalityRunConfig,
};

pub fn run(args: DoseProportionalityArgs) -> Result<(), String> {
    let columns = DoseProportionalityCsvColumns {
        subject_id: args.id_col.clone(),
        dose: args.dose_col.clone(),
        metric_value: args.metric_value_col.clone(),
    };
    let observations = read_dose_observations(&args.input, &columns).map_err(|e| e.to_string())?;

    let config = DoseProportionalityRunConfig {
        strict_criteria: HummelCriteria {
            lower_limit: args.lower_limit,
            upper_limit: args.upper_limit,
            alpha: args.alpha,
        },
        liberal_criteria: HummelCriteria {
            lower_limit: args.liberal_lower_limit,
            upper_limit: args.liberal_upper_limit,
            alpha: args.alpha,
        },
        min_dose: args.min_dose,
        max_dose: args.max_dose,
        curvature_proportionality_tolerance: args.curvature_tolerance,
        lack_of_fit_alpha: args.lack_of_fit_alpha,
    };

    let report = run_dose_proportionality(&observations, &config)?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = format_dose_proportionality_table(&report);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = dose_proportionality_to_csv(&report);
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
