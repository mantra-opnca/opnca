//! `opnca metabolite` command handler.

use std::fs;
use std::path::Path;

use opnca_ml::LangmuirBindingParameters;

use crate::cli::{AucBasisChoice, MetaboliteArgs, MetaboliteModeChoice, OutputFormatChoice};
use crate::ml_io::metabolite::{
    self, KineticsCsvColumns, MetaboliteRatioCsvColumns, MetaboliteRatioRunConfig,
    UnboundLinearCsvColumns, UnboundSaturableCsvColumns,
};

pub fn run(args: MetaboliteArgs) -> Result<(), String> {
    match args.mode {
        MetaboliteModeChoice::Ratio => run_ratio(&args),
        MetaboliteModeChoice::Kinetics => run_kinetics(&args),
        MetaboliteModeChoice::UnboundLinear => run_unbound_linear(&args),
        MetaboliteModeChoice::UnboundSaturable => run_unbound_saturable(&args),
    }
}

fn run_ratio(args: &MetaboliteArgs) -> Result<(), String> {
    let columns = MetaboliteRatioCsvColumns {
        subject_id: args.id_col.clone(),
        parent_auc: args.parent_auc_col.clone(),
        metabolite_auc: args.metabolite_auc_col.clone(),
        parent_cmax: args.parent_cmax_col.clone(),
        metabolite_cmax: args.metabolite_cmax_col.clone(),
        parent_mw: args.parent_mw_col.clone(),
        metabolite_mw: args.metabolite_mw_col.clone(),
        parent_dose: Some(args.parent_dose_col.clone()),
    };
    let pairs = metabolite::read_parent_metabolite_pairs(&args.input, &columns)
        .map_err(|e| e.to_string())?;

    let auc_basis = match args.auc_basis {
        AucBasisChoice::Last => opnca_ml::AucBasis::Last,
        AucBasisChoice::Inf => opnca_ml::AucBasis::Inf,
        AucBasisChoice::SteadyStateTau => opnca_ml::AucBasis::SteadyStateTau,
    };
    let run_config = MetaboliteRatioRunConfig {
        alpha: args.alpha,
        mist_threshold: args.mist_threshold,
        auc_basis,
        run_mist: args.mist,
    };

    let profile: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = match &args.profile_input {
        Some(path) => Some(read_mpr_profile(path, &args.time_col)?),
        None => None,
    };
    let profile_refs = profile
        .as_ref()
        .map(|(t, p, m)| (t.as_slice(), p.as_slice(), m.as_slice()));

    let report = metabolite::run_metabolite_ratio(&pairs, &run_config, profile_refs)?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = metabolite::format_metabolite_ratio_table(&report);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = metabolite::metabolite_ratio_to_csv(&report);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            let json = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            emit_json(args, &json)?;
        }
    }
    Ok(())
}

type MprProfile = (Vec<f64>, Vec<f64>, Vec<f64>);

fn read_mpr_profile(path: &Path, time_col: &str) -> Result<MprProfile, String> {
    let mut reader = csv::Reader::from_path(path).map_err(|e| format!("{path:?}: {e}"))?;
    let headers = reader.headers().map_err(|e| e.to_string())?.clone();
    let idx = |name: &str| -> Result<usize, String> {
        headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| format!("profile-input {path:?} is missing column {name:?}"))
    };
    let t_idx = idx(time_col)?;
    let p_idx = idx("parent_conc")?;
    let m_idx = idx("metabolite_conc")?;
    let mut times = Vec::new();
    let mut parent = Vec::new();
    let mut metab = Vec::new();
    for record in reader.records() {
        let record = record.map_err(|e| e.to_string())?;
        times.push(
            record[t_idx]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?,
        );
        parent.push(
            record[p_idx]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?,
        );
        metab.push(
            record[m_idx]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?,
        );
    }
    Ok((times, parent, metab))
}

fn run_kinetics(args: &MetaboliteArgs) -> Result<(), String> {
    let columns = KineticsCsvColumns {
        subject_id: args.id_col.clone(),
        lambda_z_parent: args.lambda_z_parent_col.clone(),
        lambda_z_metabolite: args.lambda_z_metabolite_col.clone(),
    };
    let rows = metabolite::read_kinetics_rows(&args.input, &columns).map_err(|e| e.to_string())?;
    let report = metabolite::run_kinetics(&rows, args.flip_flop_rel_tol)?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = metabolite::format_kinetics_table(&report);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = metabolite::kinetics_to_csv(&report);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            let json = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            emit_json(args, &json)?;
        }
    }
    Ok(())
}

fn run_unbound_linear(args: &MetaboliteArgs) -> Result<(), String> {
    let columns = UnboundLinearCsvColumns {
        subject_id: args.id_col.clone(),
        total_auc: args.total_auc_col.clone(),
        total_cmax: args.total_cmax_col.clone(),
        fu: args.fu_col.clone(),
        fu_cv_percent: Some(args.fu_cv_percent_col.clone()),
        fu_n_replicates: Some(args.fu_n_replicates_col.clone()),
        fu_method: Some(args.fu_method_col.clone()),
        dose: Some(args.dose_col.clone()),
        vss: Some(args.vss_col.clone()),
    };
    let rows =
        metabolite::read_unbound_linear_rows(&args.input, &columns).map_err(|e| e.to_string())?;
    let results = metabolite::run_unbound_linear(&rows, args.alpha);

    match args.format {
        OutputFormatChoice::Table => {
            let out = metabolite::format_unbound_linear_table(&results);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = metabolite::unbound_linear_to_csv(&results);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            let json = serde_json::to_string_pretty(&results)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            emit_json(args, &json)?;
        }
    }
    Ok(())
}

fn run_unbound_saturable(args: &MetaboliteArgs) -> Result<(), String> {
    let kd = args
        .kd
        .ok_or("--kd is required for --mode unbound-saturable")?;
    let bmax = args
        .bmax
        .ok_or("--bmax is required for --mode unbound-saturable")?;
    let columns = UnboundSaturableCsvColumns {
        subject_id: args.id_col.clone(),
        time: args.time_col.clone(),
        total_concentration: args.total_concentration_col.clone(),
    };
    let profiles = metabolite::read_unbound_saturable_profiles(&args.input, &columns)
        .map_err(|e| e.to_string())?;
    let params = LangmuirBindingParameters { kd, bmax };
    let results = metabolite::run_unbound_saturable(
        &profiles,
        &params,
        args.kd_cv_percent,
        args.bmax_cv_percent,
        args.alpha,
    )?;

    match args.format {
        OutputFormatChoice::Table => {
            let out = metabolite::format_unbound_saturable_table(&results);
            print!("{out}");
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            }
        }
        OutputFormatChoice::Csv => {
            let out = metabolite::unbound_saturable_to_csv(&results);
            if let Some(path) = &args.output {
                write_output(path, &out)?;
            } else {
                print!("{out}");
            }
        }
        OutputFormatChoice::Json => {
            let json = serde_json::to_string_pretty(&results)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            emit_json(args, &json)?;
        }
    }
    Ok(())
}

fn emit_json(args: &MetaboliteArgs, json: &str) -> Result<(), String> {
    if let Some(path) = &args.output {
        write_output(path, json)?;
    } else {
        println!("{json}");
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
