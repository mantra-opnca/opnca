//! `opnca fim` command handler.
//!
//! Executes information-geometric Fisher Information Matrix (FIM) diagnostics,
//! compositional base model identification, and cohort IIV screening.

use std::fs;
use std::path::Path;

use opnca_ml::{
    identify_base_model, identify_cohort_base_model, provide_robust_initial_estimates,
    AdministrationRoute, ModelSearchConfig, ResidualErrorStructure,
};

use crate::cli::{FimArgs, FimErrorModelChoice, FimModeChoice, FimRouteChoice, OutputFormatChoice};
use crate::ml_io::fim::{
    fim_cohort_to_csv, fim_ie_to_csv, fim_profile_to_csv, format_fim_cohort_table,
    format_fim_ie_table, format_fim_profile_table, parse_model_structure, read_fim_profiles,
    FimCsvColumns,
};

pub fn run(args: FimArgs) -> Result<(), String> {
    let columns = FimCsvColumns {
        id: args.id_col.clone(),
        time: args.time_col.clone(),
        concentration: args.conc_col.clone(),
        dose: args.dose_col.clone(),
        route: args.route_col.clone(),
        infusion_duration: args.infusion_duration_col.clone(),
        lloq: args.lloq_col.clone(),
    };

    let fallback_route = args.route.map(|r| match r {
        FimRouteChoice::Oral => AdministrationRoute::Oral,
        FimRouteChoice::IvBolus => AdministrationRoute::IvBolus,
        FimRouteChoice::Infusion => AdministrationRoute::Infusion,
    });

    let profiles = read_fim_profiles(
        &args.input,
        &columns,
        fallback_route,
        args.dose,
        args.infusion_duration,
    )
    .map_err(|e| format!("failed to read concentration-time dataset: {e}"))?;

    let default_route = profiles
        .first()
        .map(|p| p.administration.route)
        .unwrap_or(AdministrationRoute::Oral);

    let error_structure = match args.error_model {
        FimErrorModelChoice::Lognormal => ResidualErrorStructure::LogNormal {
            sigma_log: args.sigma,
            lloq: args.lloq,
        },
        FimErrorModelChoice::Additive => ResidualErrorStructure::Additive {
            sigma_add: args.sigma_add,
        },
        FimErrorModelChoice::Proportional => ResidualErrorStructure::Proportional {
            sigma_prop: args.sigma_prop,
        },
        FimErrorModelChoice::Combined => ResidualErrorStructure::Combined {
            sigma_add: args.sigma_add,
            sigma_prop: args.sigma_prop,
        },
    };

    let candidate_pool = if let Some(spec) = &args.model {
        let structure = parse_model_structure(spec, default_route)?;
        Some(vec![structure])
    } else {
        None
    };

    let search_config = ModelSearchConfig {
        error_structure,
        candidate_pool,
        max_iterations: args.max_iterations,
        tolerance: args.tolerance,
        minimum_cohort_coverage: args.min_coverage,
        alternative_delta_gic: args.delta_gic,
        iiv_minimum_subjects: args.iiv_min_subjects,
        iiv_heterogeneity_alpha: args.iiv_alpha,
        iiv_minimum_i_squared_pct: args.iiv_min_i_squared,
        iiv_minimum_practical_variability_pct: args.iiv_min_variability,
    };

    match args.mode {
        FimModeChoice::Cohort => {
            let report = identify_cohort_base_model(&profiles, &search_config)
                .map_err(|e| format!("cohort base model identification failed: {e}"))?;

            match args.format {
                OutputFormatChoice::Table => {
                    let out = format_fim_cohort_table(&report, args.export_ie);
                    print!("{out}");
                    if let Some(path) = &args.output {
                        write_output(path, &out)?;
                    }
                }
                OutputFormatChoice::Csv => {
                    let out = fim_cohort_to_csv(&report);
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
        }
        FimModeChoice::Profile => {
            let profile = if let Some(target_id) = &args.profile_id {
                profiles
                    .iter()
                    .find(|p| p.profile_id.eq_ignore_ascii_case(target_id))
                    .ok_or_else(|| format!("profile {target_id:?} not found in dataset"))?
            } else {
                profiles
                    .first()
                    .ok_or_else(|| "no profiles found in dataset".to_string())?
            };

            let report = identify_base_model(profile, &search_config)
                .map_err(|e| format!("profile base model identification failed: {e}"))?;

            match args.format {
                OutputFormatChoice::Table => {
                    let out = format_fim_profile_table(&report);
                    print!("{out}");
                    if let Some(path) = &args.output {
                        write_output(path, &out)?;
                    }
                }
                OutputFormatChoice::Csv => {
                    let out = fim_profile_to_csv(&report);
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
        }
        FimModeChoice::InitialEstimates => {
            let profile = if let Some(target_id) = &args.profile_id {
                profiles
                    .iter()
                    .find(|p| p.profile_id.eq_ignore_ascii_case(target_id))
                    .ok_or_else(|| format!("profile {target_id:?} not found in dataset"))?
            } else {
                profiles
                    .first()
                    .ok_or_else(|| "no profiles found in dataset".to_string())?
            };

            let target_structure = if let Some(spec) = &args.model {
                parse_model_structure(spec, profile.administration.route)?
            } else {
                // If model not explicitly given, identify the winning model first
                let ident = identify_base_model(profile, &search_config).map_err(|e| {
                    format!("failed to determine base model for initial estimates: {e}")
                })?;
                ident.recommended_structure
            };

            let report =
                provide_robust_initial_estimates(profile, target_structure, &search_config)
                    .map_err(|e| format!("robust initial estimate computation failed: {e}"))?;

            match args.format {
                OutputFormatChoice::Table => {
                    let out = format_fim_ie_table(&report);
                    print!("{out}");
                    if let Some(path) = &args.output {
                        write_output(path, &out)?;
                    }
                }
                OutputFormatChoice::Csv => {
                    let out = fim_ie_to_csv(&report);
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
