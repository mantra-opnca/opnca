//! CSV I/O and presentation formatting for `opnca-ml`'s prior-driven sampling-design
//! proposal utility (`opnca_ml::optimization::design::propose_sampling_design`, issue
//! #36). No `opnca_types::BatchInput` involvement -- this module turns a small priors
//! table (CSV, CLI) or already-parsed columns (R binding) into
//! `Vec<opnca_ml::OneCompParameters>`, and turns the resulting
//! `SamplingDesignProposal` back into table/CSV/JSON presentation shapes both callers
//! share, matching the established pattern in this directory's `dose_proportionality`/
//! `cqt`/`metabolite`/`fim` siblings.

use std::path::Path;

use opnca_ml::OneCompParameters;
use serde::Serialize;

use opnca_io::IoError;

pub struct SamplingDesignCsvColumns {
    pub dose: String,
    pub clearance: String,
    pub volume: String,
    pub ka: String,
    pub bioavailability: String,
}

impl Default for SamplingDesignCsvColumns {
    fn default() -> Self {
        Self {
            dose: "dose".to_string(),
            clearance: "clearance".to_string(),
            volume: "volume".to_string(),
            ka: "ka".to_string(),
            bioavailability: "bioavailability".to_string(),
        }
    }
}

/// Reads a priors CSV (one row per prior PK scenario). `ka` may be blank (IV bolus);
/// `bioavailability` defaults to `1.0` when the column is absent or a cell is blank.
pub fn read_priors_csv(
    path: &Path,
    columns: &SamplingDesignCsvColumns,
) -> Result<Vec<OneCompParameters>, IoError> {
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
    let index_of = |name: &str| -> Result<usize, IoError> {
        headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| IoError::MissingColumn {
                path: path.display().to_string(),
                column: name.to_string(),
            })
    };
    let dose_idx = index_of(&columns.dose)?;
    let clearance_idx = index_of(&columns.clearance)?;
    let volume_idx = index_of(&columns.volume)?;
    let ka_idx = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case(&columns.ka));
    let bioavailability_idx = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case(&columns.bioavailability));

    let mut scenarios = Vec::new();
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        let dose = parse_f64(path, "dose", row_idx, &record[dose_idx])?;
        let clearance = parse_f64(path, "clearance", row_idx, &record[clearance_idx])?;
        let volume = parse_f64(path, "volume", row_idx, &record[volume_idx])?;
        let ka = match ka_idx {
            Some(idx) if !record[idx].trim().is_empty() => {
                Some(parse_f64(path, "ka", row_idx, &record[idx])?)
            }
            _ => None,
        };
        let bioavailability = match bioavailability_idx {
            Some(idx) if !record[idx].trim().is_empty() => {
                parse_f64(path, "bioavailability", row_idx, &record[idx])?
            }
            _ => 1.0,
        };
        scenarios.push(OneCompParameters {
            dose,
            clearance,
            volume,
            ka,
            bioavailability,
        });
    }
    if scenarios.is_empty() {
        return Err(IoError::Empty);
    }
    Ok(scenarios)
}

fn parse_f64(path: &Path, column: &str, row: usize, raw: &str) -> Result<f64, IoError> {
    raw.trim()
        .parse::<f64>()
        .map_err(|e| IoError::InvalidValue {
            column: column.to_string(),
            row,
            value: format!("{raw:?} in {}", path.display()),
            reason: e.to_string(),
        })
}

#[derive(Debug, Serialize)]
pub struct SamplingDesignReport {
    pub proposal: opnca_ml::SamplingDesignProposal,
}

pub fn format_sampling_design_table(report: &SamplingDesignReport) -> String {
    let proposal = &report.proposal;
    let mut out = String::new();
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("OPTIMAL SAMPLING DESIGN PROPOSAL\n");
    out.push_str(
        "================================================================================\n",
    );
    out.push_str(&format!(
        "Method                : {}\n",
        proposal.optimization.method
    ));
    out.push_str(&format!(
        "Iterations            : {}   initial_loss: {:.6}   final_loss: {:.6}\n",
        proposal.optimization.iterations,
        proposal.optimization.initial_loss,
        proposal.optimization.final_loss
    ));
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str("Proposed sample times (time units consistent with the input parameters):\n");
    let times_str: Vec<String> = proposal
        .optimal_times
        .iter()
        .map(|t| format!("{t:.3}"))
        .collect();
    out.push_str(&format!("  {}\n", times_str.join(", ")));
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str("Per-scenario diagnostics at the proposed design:\n");
    out.push_str(&format!(
        "{:>4} {:>12} {:>12} {:>10} {:>10} {:>10} {:>14} {:>14}\n",
        "scn",
        "true_auc",
        "achv_auc",
        "auc_rel%",
        "true_tmax",
        "true_cmax",
        "cmax_proxy",
        "term_spread"
    ));
    for (i, d) in proposal.per_scenario_diagnostics.iter().enumerate() {
        out.push_str(&format!(
            "{:>4} {:>12.4} {:>12.4} {:>9.2}% {:>10.3} {:>10.4} {:>14.4} {:>14.4}\n",
            i,
            d.true_auc,
            d.achieved_auc,
            d.auc_relative_error * 100.0,
            d.true_tmax,
            d.true_cmax,
            d.achieved_cmax_proxy,
            d.terminal_spread
        ));
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

pub fn sampling_design_to_csv(report: &SamplingDesignReport) -> String {
    let proposal = &report.proposal;
    let mut out = String::from("index,proposed_time\n");
    for (i, t) in proposal.optimal_times.iter().enumerate() {
        out.push_str(&format!("{i},{t}\n"));
    }
    out.push('\n');
    out.push_str(
        "scenario,true_auc,achieved_auc,auc_relative_error,true_tmax,true_cmax,achieved_cmax_proxy,terminal_spread\n",
    );
    for (i, d) in proposal.per_scenario_diagnostics.iter().enumerate() {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{}\n",
            i,
            d.true_auc,
            d.achieved_auc,
            d.auc_relative_error,
            d.true_tmax,
            d.true_cmax,
            d.achieved_cmax_proxy,
            d.terminal_spread
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn read_priors_csv_handles_blank_ka_as_bolus_and_defaults_bioavailability() {
        let mut file = tempfile_with_content(
            "dose,clearance,volume,ka,bioavailability\n\
             100,5,20,,1.0\n\
             100,4,25,1.5,\n",
        );
        let columns = SamplingDesignCsvColumns::default();
        let scenarios = read_priors_csv(file.path(), &columns).unwrap();
        assert_eq!(scenarios.len(), 2);
        assert_eq!(scenarios[0].ka, None);
        assert_eq!(scenarios[1].ka, Some(1.5));
        assert_eq!(scenarios[1].bioavailability, 1.0);
        let _ = file.flush();
    }

    fn tempfile_with_content(content: &str) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(content.as_bytes()).unwrap();
        file
    }
}
