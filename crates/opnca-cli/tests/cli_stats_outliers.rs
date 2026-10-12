//! Integration tests for `opnca bioequivalence` and `opnca outliers` CLI commands.

use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use std::fs;
use std::path::PathBuf;

use opnca_io::outliers::PointRuleConfig;
use opnca_io::stats::{read_crossover_batch, CrossoverCsvColumns};
use opnca_types::CrossoverDesignType;

fn create_temp_crossover_csv(path: &PathBuf) {
    let mut csv_content =
        String::from("USUBJID,PERIOD,TREATMENT,SEQUENCE,ACTUAL_TIME,CONC,DOSE,ROUTE\n");
    // 12 subjects, 2 sequences (RT, TR), 2 periods
    let times: [f64; 7] = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    for s in 0..12 {
        let seq = if s % 2 == 0 { "RT" } else { "TR" };
        let s_id = format!("SUBJ{s:02}");
        for p in 1..=2 {
            let trt = if (seq == "RT" && p == 1) || (seq == "TR" && p == 2) {
                "R"
            } else {
                "T"
            };
            let scale = if trt == "T" { 1.05 } else { 1.0 };
            let subj_effect = 1.0 + 0.05 * (s as f64 - 6.0) / 12.0;

            for &t in &times {
                let c =
                    scale * subj_effect * 15.0 * (-(0.12 * t)).exp() * (1.0 - (-(1.5 * t)).exp());
                csv_content.push_str(&format!(
                    "{},{},{},{},{:.2},{:.4},100.0,extravascular\n",
                    s_id,
                    p,
                    trt,
                    seq,
                    t,
                    c.max(0.0)
                ));
            }
        }
    }
    fs::write(path, csv_content).expect("failed to write temp crossover CSV");
}

fn create_temp_outlier_csv(path: &PathBuf) {
    let mut csv_content =
        String::from("USUBJID,PERIOD,TREATMENT,SEQUENCE,ACTUAL_TIME,CONC,DOSE,ROUTE\n");
    let times: [f64; 6] = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
    for s in 0..8 {
        let s_id = format!("S{s}");
        for &t in &times {
            let mut c = 10.0 * (-(0.1 * t)).exp();
            // Inject point outlier at S2, t=2.0
            if s == 2 && (t - 2.0).abs() < 1e-6 {
                c = 45.0; // massive spike
            }
            // Inject trajectory outlier at S5
            if s == 5 {
                c *= 3.5;
            }
            csv_content.push_str(&format!(
                "{},1,R,RT,{:.2},{:.4},100.0,extravascular\n",
                s_id, t, c
            ));
        }
    }
    fs::write(path, csv_content).expect("failed to write temp outlier CSV");
}

#[test]
fn test_crossover_batch_reading_and_design_inference() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let csv_path = temp_dir.path().join("crossover.csv");
    create_temp_crossover_csv(&csv_path);

    let cols = CrossoverCsvColumns::default();
    let (batch, design) =
        read_crossover_batch(&csv_path, &cols, CrossoverDesignType::TwoByTwo).unwrap();

    assert_eq!(batch.metadata.profile_ids.len(), 24);
    assert_eq!(design.sequences.len(), 2);
    assert_eq!(design.subject_sequence.len(), 12);
    assert_eq!(design.profile_period.len(), 24);
    assert_eq!(design.profile_treatment.len(), 24);
}

#[test]
fn test_bioequivalence_tensor_and_reference_execution() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let csv_path = temp_dir.path().join("crossover.csv");
    create_temp_crossover_csv(&csv_path);

    let cols = CrossoverCsvColumns::default();
    let (batch, design) =
        read_crossover_batch(&csv_path, &cols, CrossoverDesignType::TwoByTwo).unwrap();

    let criteria = opnca_types::BioequivalenceCriteria::default();

    let tensor_auc = opnca_tensor_engine::bioequivalence::evaluate_bioequivalence(
        &te(),
        &batch,
        &design,
        &criteria,
        opnca_types::MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    let ref_auc = opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference(
        &re(),
        &batch,
        &design,
        &criteria,
        opnca_types::MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert!((tensor_auc.geometric_mean_ratio - ref_auc.geometric_mean_ratio).abs() < 1e-8);
    assert!((tensor_auc.ci_lower - ref_auc.ci_lower).abs() < 1e-8);
    assert!((tensor_auc.ci_upper - ref_auc.ci_upper).abs() < 1e-8);
    assert_eq!(tensor_auc.is_be_regulatory, ref_auc.is_be_regulatory);
    assert!(tensor_auc.is_be_regulatory);
}

#[test]
fn test_outlier_screening_detects_injected_anomalies() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let csv_path = temp_dir.path().join("outlier.csv");
    create_temp_outlier_csv(&csv_path);

    let cols = opnca_io::input::CsvColumns::default();
    let raw = opnca_io::input::read_csv(&csv_path, &cols).unwrap();
    let batch = opnca_io::input::batch_from_columns(&raw).unwrap();

    let rules = opnca_io::outliers::build_point_rules(&PointRuleConfig::default());
    let obs_rep = opnca_tensor_engine::outliers::screen_observation_outliers(
        &batch,
        &rules,
        opnca_types::OutlierScale::Identity,
    )
    .unwrap();

    // S2 must have a triggered point at t=2.0
    let s2_idx = batch
        .metadata
        .profile_ids
        .iter()
        .position(|p| p.0 == "S2")
        .expect("S2 profile");
    assert!(obs_rep.flags_per_profile[s2_idx] > 0);

    // Trajectory detection must flag S5 as the most extreme Mahalanobis distance
    let traj_rep = opnca_tensor_engine::outliers::detect_trajectory_outliers(
        &te(),
        &batch,
        0.85,
        opnca_types::OutlierScale::Identity,
        &ExposureSpec::default(),
    )
    .unwrap();
    let s5_idx = batch
        .metadata
        .profile_ids
        .iter()
        .position(|p| p.0 == "S5")
        .expect("S5 profile");
    assert!(traj_rep.flagged_profiles[s5_idx]);
}

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}
