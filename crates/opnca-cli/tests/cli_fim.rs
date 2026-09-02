//! Integration tests for `opnca fim` CLI commands.

use std::fs;
use std::path::PathBuf;

use tempfile::tempdir;

fn create_temp_fim_csv(path: &PathBuf) {
    let mut csv_content = String::from("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n");
    let times: [f64; 7] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
    for s in 1..=6 {
        let s_id = format!("SUBJ-{s}");
        let ka = 1.8;
        let ke = 0.15;
        let v = 0.9;
        let dose = 100.0;
        for &t in &times {
            let c = if t == 0.0 {
                0.0
            } else {
                (dose / v) * (ka / (ka - ke)) * ((-ke * t).exp() - (-ka * t).exp())
            };
            csv_content.push_str(&format!("{s_id},{t:.2},{c:.4},{dose:.1},oral\n"));
        }
    }
    fs::write(path, csv_content).expect("failed to write temp CSV");
}

#[test]
fn test_cli_fim_cohort_table_and_export() {
    let dir = tempdir().expect("failed to create tempdir");
    let csv_path = dir.path().join("fim_input.csv");
    let out_path = dir.path().join("fim_cohort_table.txt");
    create_temp_fim_csv(&csv_path);

    let args = opnca_cli::FimArgs {
        mode: opnca_cli::FimModeChoice::Cohort,
        input: csv_path,
        id_col: "USUBJID".to_string(),
        time_col: "ACTUAL_TIME".to_string(),
        conc_col: "CONC".to_string(),
        dose_col: "DOSE".to_string(),
        route_col: "ROUTE".to_string(),
        infusion_duration_col: None,
        lloq_col: None,
        route: None,
        dose: None,
        infusion_duration: None,
        lloq: None,
        error_model: opnca_cli::FimErrorModelChoice::Lognormal,
        sigma: 0.10,
        sigma_add: 0.0,
        sigma_prop: 0.0,
        model: Some("1-comp-oral".to_string()),
        max_iterations: 20,
        tolerance: 1e-4,
        min_coverage: 0.80,
        delta_gic: 2.0,
        iiv_min_subjects: 4,
        iiv_alpha: 0.05,
        iiv_min_i_squared: 25.0,
        iiv_min_variability: 10.0,
        profile_id: None,
        export_ie: true,
        output: Some(out_path.clone()),
        format: opnca_cli::OutputFormatChoice::Table,
    };

    let result = opnca_cli::commands::fim::run(args);
    assert!(result.is_ok(), "fim command failed: {:?}", result.err());

    let content = fs::read_to_string(&out_path).expect("failed to read output file");
    assert!(content.contains("FIM COMPOSITIONAL BASE MODEL IDENTIFICATION"));
    assert!(content.contains("1-Comp Oral / first-order"));
    assert!(content.contains("COHORT POPULATION PARAMETERS"));
    assert!(content.contains("NONMEM $THETA Block"));
    assert!(content.contains("Monolix [POPULATION] Block"));
    assert!(content.contains("Pumas @init Block"));
    assert!(content.contains("nlmixr2 ini Block"));
}

#[test]
fn test_cli_fim_cohort_csv_output() {
    let dir = tempdir().expect("failed to create tempdir");
    let csv_path = dir.path().join("fim_input.csv");
    let out_path = dir.path().join("fim_cohort.csv");
    create_temp_fim_csv(&csv_path);

    let args = opnca_cli::FimArgs {
        mode: opnca_cli::FimModeChoice::Cohort,
        input: csv_path,
        id_col: "USUBJID".to_string(),
        time_col: "ACTUAL_TIME".to_string(),
        conc_col: "CONC".to_string(),
        dose_col: "DOSE".to_string(),
        route_col: "ROUTE".to_string(),
        infusion_duration_col: None,
        lloq_col: None,
        route: None,
        dose: None,
        infusion_duration: None,
        lloq: None,
        error_model: opnca_cli::FimErrorModelChoice::Lognormal,
        sigma: 0.10,
        sigma_add: 0.0,
        sigma_prop: 0.0,
        model: Some("1-comp-oral".to_string()),
        max_iterations: 20,
        tolerance: 1e-4,
        min_coverage: 0.80,
        delta_gic: 2.0,
        iiv_min_subjects: 4,
        iiv_alpha: 0.05,
        iiv_min_i_squared: 25.0,
        iiv_min_variability: 10.0,
        profile_id: None,
        export_ie: false,
        output: Some(out_path.clone()),
        format: opnca_cli::OutputFormatChoice::Csv,
    };

    let result = opnca_cli::commands::fim::run(args);
    assert!(result.is_ok(), "fim command failed: {:?}", result.err());

    let content = fs::read_to_string(&out_path).expect("failed to read output file");
    assert!(content
        .contains("section,id_or_structure,parameter_or_field,value,ci_lower,ci_upper,extra"));
    assert!(content.contains("summary,cohort,recommended_structure"));
}

#[test]
fn test_cli_fim_profile_mode() {
    let dir = tempdir().expect("failed to create tempdir");
    let csv_path = dir.path().join("fim_input.csv");
    let out_path = dir.path().join("fim_profile.json");
    create_temp_fim_csv(&csv_path);

    let args = opnca_cli::FimArgs {
        mode: opnca_cli::FimModeChoice::Profile,
        input: csv_path,
        id_col: "USUBJID".to_string(),
        time_col: "ACTUAL_TIME".to_string(),
        conc_col: "CONC".to_string(),
        dose_col: "DOSE".to_string(),
        route_col: "ROUTE".to_string(),
        infusion_duration_col: None,
        lloq_col: None,
        route: None,
        dose: None,
        infusion_duration: None,
        lloq: None,
        error_model: opnca_cli::FimErrorModelChoice::Lognormal,
        sigma: 0.10,
        sigma_add: 0.0,
        sigma_prop: 0.0,
        model: Some("1-comp-oral".to_string()),
        max_iterations: 20,
        tolerance: 1e-4,
        min_coverage: 0.80,
        delta_gic: 2.0,
        iiv_min_subjects: 4,
        iiv_alpha: 0.05,
        iiv_min_i_squared: 25.0,
        iiv_min_variability: 10.0,
        profile_id: Some("SUBJ-1".to_string()),
        export_ie: false,
        output: Some(out_path.clone()),
        format: opnca_cli::OutputFormatChoice::Json,
    };

    let result = opnca_cli::commands::fim::run(args);
    assert!(result.is_ok(), "fim command failed: {:?}", result.err());

    let content = fs::read_to_string(&out_path).expect("failed to read output file");
    assert!(content.contains("\"profile_id\": \"SUBJ-1\""));
    assert!(content.contains("\"ranked_candidates\""));
}

#[test]
fn test_cli_fim_initial_estimates_mode() {
    let dir = tempdir().expect("failed to create tempdir");
    let csv_path = dir.path().join("fim_input.csv");
    let out_path = dir.path().join("fim_ie.txt");
    create_temp_fim_csv(&csv_path);

    let args = opnca_cli::FimArgs {
        mode: opnca_cli::FimModeChoice::InitialEstimates,
        input: csv_path,
        id_col: "USUBJID".to_string(),
        time_col: "ACTUAL_TIME".to_string(),
        conc_col: "CONC".to_string(),
        dose_col: "DOSE".to_string(),
        route_col: "ROUTE".to_string(),
        infusion_duration_col: None,
        lloq_col: None,
        route: None,
        dose: None,
        infusion_duration: None,
        lloq: None,
        error_model: opnca_cli::FimErrorModelChoice::Lognormal,
        sigma: 0.10,
        sigma_add: 0.0,
        sigma_prop: 0.0,
        model: Some("1-comp-oral".to_string()),
        max_iterations: 20,
        tolerance: 1e-4,
        min_coverage: 0.80,
        delta_gic: 2.0,
        iiv_min_subjects: 4,
        iiv_alpha: 0.05,
        iiv_min_i_squared: 25.0,
        iiv_min_variability: 10.0,
        profile_id: Some("SUBJ-1".to_string()),
        export_ie: false,
        output: Some(out_path.clone()),
        format: opnca_cli::OutputFormatChoice::Table,
    };

    let result = opnca_cli::commands::fim::run(args);
    assert!(result.is_ok(), "fim command failed: {:?}", result.err());

    let content = fs::read_to_string(&out_path).expect("failed to read output file");
    assert!(content.contains("ROBUST INITIAL ESTIMATES & NCA-ANCHORED NATURAL GRADIENT"));
    assert!(content.contains("MODEL-FREE NONCOMPARTMENTAL ANCHORS"));
    assert!(content.contains("NONMEM $THETA Block"));
    assert!(content.contains("nlmixr2 ini Block"));
}
