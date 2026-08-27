//! Integration tests for `opnca morphometry` / `opnca morph` CLI commands.

use std::fs;
use std::path::PathBuf;

use tempfile::tempdir;

fn create_temp_morph_csv(path: &PathBuf) {
    let mut csv_content = String::from("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n");
    let times: [f64; 6] = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
    for s in 0..6 {
        let s_id = format!("S{s}");
        for &t in &times {
            let c = 12.0 * (-(0.15 * t)).exp() * (1.0 - (-(1.8 * t)).exp());
            csv_content.push_str(&format!(
                "{},{:.2},{:.4},100.0,extravascular\n",
                s_id,
                t,
                c.max(0.0)
            ));
        }
    }
    fs::write(path, csv_content).expect("failed to write temp CSV");
}

#[test]
fn test_cli_morphometry_execution_and_file_exports() {
    let dir = tempdir().expect("failed to create tempdir");
    let csv_path = dir.path().join("input.csv");
    let out_dir = dir.path().join("morph_output");
    create_temp_morph_csv(&csv_path);

    // Call morphometry command runner directly
    let args = opnca_cli::MorphometryArgs {
        input: csv_path,
        id_col: "USUBJID".to_string(),
        time_col: "ACTUAL_TIME".to_string(),
        nominal_time_col: None,
        conc_col: "CONC".to_string(),
        dose_col: "DOSE".to_string(),
        route_col: "ROUTE".to_string(),
        lloq_col: None,
        blq_col: None,
        missing_col: None,
        excluded_col: None,
        base_smoothing_penalty: 12.0,
        cohort_feature_relaxation: 0.85,
        correlation_length_scale: 0.20,
        prior_smoothing_scale: 0.10,
        mcmc_step_size: 0.15,
        mcmc_draws: 10,
        assay_cv: 0.05,
        spike_z_threshold: 3.5,
        cohort_evidence_threshold: 0.20,
        blq_penalty_weight: 1.0,
        dense_points: 20,
        output_dir: Some(out_dir.clone()),
        output: None,
        format: opnca_cli::OutputFormatChoice::Table,
    };

    let res = opnca_cli::commands::morphometry::run(args);
    assert!(res.is_ok(), "morphometry run failed: {:?}", res.err());

    let exp_file = out_dir.join("morphometry_exposures.csv");
    let curve_file = out_dir.join("morphometry_curves.csv");
    let attr_file = out_dir.join("morphometry_attributions.json");

    assert!(exp_file.exists(), "exposures CSV must exist");
    assert!(curve_file.exists(), "curves CSV must exist");
    assert!(attr_file.exists(), "attributions JSON must exist");

    let exp_content = fs::read_to_string(&exp_file).unwrap();
    assert!(exp_content.contains("Cmax"));
    assert!(exp_content.contains("AucLast"));

    let curve_content = fs::read_to_string(&curve_file).unwrap();
    assert!(curve_content.contains("reconstructed_mean"));
    assert!(
        curve_content.lines().count() > 50,
        "must contain dense query points"
    );
}
