//! `opnca sampling-design` command handler.

use std::fs;
use std::path::Path;

use opnca_ml::{
    propose_sampling_design, DesignOptimizationConfig, OneCompParameters, SamplingObjectiveWeights,
};

use crate::cli::{OutputFormatChoice, SamplingDesignArgs};
use crate::ml_io::sampling_design::{
    format_sampling_design_table, read_priors_csv, sampling_design_to_csv,
    SamplingDesignCsvColumns, SamplingDesignReport,
};

pub fn run(args: SamplingDesignArgs) -> Result<(), String> {
    let scenarios = build_scenarios(&args)?;

    let mut config =
        DesignOptimizationConfig::with_bounds(args.min_time, args.max_time, args.min_spacing);
    config.max_iterations = args.max_iterations;
    config.learning_rate = args.learning_rate;

    let weights = SamplingObjectiveWeights {
        auc: args.weight_auc,
        cmax: args.weight_cmax,
        terminal_spread: args.weight_terminal,
    };

    let proposal = propose_sampling_design(&scenarios, args.n_samples, &weights, &config)
        .map_err(|e| e.to_string())?;
    let report = SamplingDesignReport { proposal };

    match args.format {
        OutputFormatChoice::Table => {
            let out = format_sampling_design_table(&report);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = sampling_design_to_csv(&report);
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

fn build_scenarios(args: &SamplingDesignArgs) -> Result<Vec<OneCompParameters>, String> {
    let single_scenario_given =
        args.dose.is_some() || args.clearance.is_some() || args.volume.is_some();

    match (&args.priors_csv, single_scenario_given) {
        (Some(_), true) => Err(
            "give either --priors-csv or the single-scenario flags (--dose/--clearance/--volume), not both"
                .to_string(),
        ),
        (None, false) => Err(
            "one of --priors-csv or the single-scenario flags (--dose/--clearance/--volume) is required"
                .to_string(),
        ),
        (Some(path), false) => {
            let columns = SamplingDesignCsvColumns::default();
            read_priors_csv(path, &columns).map_err(|e| e.to_string())
        }
        (None, true) => {
            let dose = args
                .dose
                .ok_or_else(|| "--dose is required for a single-scenario proposal".to_string())?;
            let clearance = args.clearance.ok_or_else(|| {
                "--clearance is required for a single-scenario proposal".to_string()
            })?;
            let volume = args
                .volume
                .ok_or_else(|| "--volume is required for a single-scenario proposal".to_string())?;
            Ok(vec![OneCompParameters {
                dose,
                clearance,
                volume,
                ka: args.ka,
                bioavailability: args.bioavailability,
            }])
        }
    }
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
