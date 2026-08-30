//! Comprehensive integration tests for FIM analysis, structural base model identification,
//! identifiability diagnostics, and robust initial estimate (IE) provision.

use ndarray::Array2;
use opnca_ml::data::synthetic::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::geometry::*;
use proptest::prelude::*;

#[test]
fn test_jacobi_eigenvalue_solver_properties() {
    let matrix =
        Array2::from_shape_vec((3, 3), vec![10.0, 2.0, 1.0, 2.0, 8.0, 0.5, 1.0, 0.5, 5.0]).unwrap();

    let (evals, evecs) = compute_symmetric_eigenvalues(&matrix).unwrap();
    assert_eq!(evals.len(), 3);
    assert_eq!(evecs.dim(), (3, 3));

    // Eigenvalues should be sorted descending and all strictly positive
    assert!(evals[0] >= evals[1]);
    assert!(evals[1] >= evals[2]);
    assert!(evals[2] > 0.0);

    // Sum of eigenvalues = Trace of matrix (10 + 8 + 5 = 23)
    let trace_sum = evals.iter().sum::<f64>();
    assert!((trace_sum - 23.0).abs() < 1e-10);

    // Orthogonality of eigenvectors: V^T * V = I
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for k in 0..3 {
                dot += evecs[[k, i]] * evecs[[k, j]];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_fim_diagnostics_detects_overparameterization() {
    // Generate purely 1-comp IV data
    let true_1comp = PkManifoldModel::OneCompIvBolus {
        dose: 100.0,
        cl: 5.0,
        vc: 20.0,
    };
    let times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let (_concs, _) = true_1comp
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.05,
    };

    // 1-Comp FIM should be well-identified
    let diag_1comp = evaluate_fim_diagnostics(&true_1comp, &times, &error).unwrap();
    assert_eq!(
        diag_1comp.identifiability_status,
        IdentifiabilityStatus::WellIdentified
    );
    assert!(diag_1comp.condition_number < 1e4);
    assert!(diag_1comp.max_rse_pct < 20.0);

    // Try fitting a 2-comp model to 1-comp data: peripheral parameters Q and V2 will be unidentifiable
    let candidate_2comp = PkManifoldModel::TwoCompIvBolus {
        dose: 100.0,
        cl: 5.0,
        v1: 18.0,
        q: 0.01,
        v2: 2.0,
    };
    let diag_2comp = evaluate_fim_diagnostics(&candidate_2comp, &times, &error).unwrap();
    // 2-comp on 1-comp data exhibits severe ill-conditioning or high %RSE
    assert!(
        diag_2comp.condition_number > 1e4
            || diag_2comp.max_rse_pct > 50.0
            || diag_2comp.identifiability_status != IdentifiabilityStatus::WellIdentified
    );
}

#[test]
fn test_nca_anchored_initial_estimates_and_feathering() {
    // 2-Compartment IV Bolus with distinct distribution phase
    let true_2comp = PkManifoldModel::TwoCompIvBolus {
        dose: 100.0,
        cl: 4.0,
        v1: 15.0,
        q: 3.0,
        v2: 30.0,
    };
    let times = vec![0.08, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let (concs, _) = true_2comp
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();

    let anchors = extract_nca_anchors(&times, &concs, 100.0).unwrap();
    assert!(anchors.cmax > 0.0);
    assert!(anchors.auc_inf > 0.0);
    assert!(anchors.lambda_z > 0.0);
    assert!(anchors.two_comp_macro_constants.is_some());

    let macro_c = anchors.two_comp_macro_constants.unwrap();
    assert!(macro_c.alpha_rate > macro_c.beta_rate);

    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.02,
        sigma_prop: 0.05,
    };

    let ie_report = provide_robust_initial_estimates(
        &times,
        &concs,
        100.0,
        ModelCandidateType::TwoCompIvBolus,
        &error,
    )
    .unwrap();

    assert_eq!(ie_report.target_model, ModelCandidateType::TwoCompIvBolus);
    assert!(ie_report.refined_fit.converged);
    assert!(!ie_report.nonmem_theta_block.is_empty());
    assert!(!ie_report.monolix_block.is_empty());
    assert!(!ie_report.pumas_block.is_empty());
}

#[test]
fn test_base_model_identification_oral_selection() {
    // True 1-comp Oral profile
    let dose = 100.0;
    let true_oral = PkManifoldModel::OneCompOral {
        dose,
        cl: 5.0,
        vc: 20.0,
        ka: 1.5,
        bioavailability: 1.0,
    };
    let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let (concs, _) = true_oral
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();

    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.05,
    };

    let report =
        identify_base_model(&times, &concs, dose, AdministrationRoute::Oral, &error).unwrap();

    assert_eq!(report.route, AdministrationRoute::Oral);
    assert_eq!(report.recommended_model, ModelCandidateType::OneCompOral);
    assert!(report.ranked_candidates.len() >= 2);
    assert_eq!(
        report
            .recommended_fit
            .fim_diagnostics
            .identifiability_status,
        IdentifiabilityStatus::WellIdentified
    );
}

#[test]
fn test_cohort_base_model_identification() {
    let dose = 100.0;
    let n_subjects = 8;
    let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];

    let mut cohort_times = Vec::new();
    let mut cohort_concs = Vec::new();
    let mut doses = Vec::new();

    for i in 0..n_subjects {
        let cl_i = 4.5 + (i as f64) * 0.15;
        let vc_i = 20.0 + (i as f64) * 0.5;
        let ka_i = 1.3 + (i as f64) * 0.05;

        let model_i = PkManifoldModel::OneCompOral {
            dose,
            cl: cl_i,
            vc: vc_i,
            ka: ka_i,
            bioavailability: 1.0,
        };

        let (c_i, _) = model_i
            .evaluate_concentrations_and_jacobians(&times)
            .unwrap();
        cohort_times.push(times.clone());
        cohort_concs.push(c_i);
        doses.push(dose);
    }

    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.05,
    };

    let cohort_report = identify_cohort_base_model(
        &cohort_times,
        &cohort_concs,
        &doses,
        AdministrationRoute::Oral,
        &error,
    )
    .unwrap();

    assert_eq!(cohort_report.subject_count, n_subjects);
    assert_eq!(
        cohort_report.cohort_recommended_model,
        ModelCandidateType::OneCompOral
    );
    assert_eq!(cohort_report.cohort_parameters.len(), 3);

    // Verify CL_F mean is near 5.0
    let cl_summary = cohort_report
        .cohort_parameters
        .iter()
        .find(|p| p.name == "CL_F")
        .unwrap();
    assert!((cl_summary.arithmetic_mean - 5.0).abs() < 0.5);
    assert!(cl_summary.cv_pct > 0.0);
}

#[test]
fn test_zero_order_absorption_fim_and_identification() {
    let true_zero_order = PkManifoldModel::OneCompZeroOrder {
        dose: 100.0,
        cl: 4.0,
        vc: 20.0,
        tk0: 3.5,
    };
    let times = vec![0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0];
    let (concs, _) = true_zero_order
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.02,
        sigma_prop: 0.05,
    };

    let diag = evaluate_fim_diagnostics(&true_zero_order, &times, &error).unwrap();
    assert_eq!(diag.parameter_dim, 3);
    assert_eq!(
        diag.identifiability_status,
        IdentifiabilityStatus::WellIdentified
    );
    assert!(diag.condition_number < 1e5);

    let report =
        identify_base_model(&times, &concs, 100.0, AdministrationRoute::Oral, &error).unwrap();
    assert!(
        report.recommended_model == ModelCandidateType::OneCompZeroOrder
            || report.recommended_model == ModelCandidateType::OneCompOral
    );
}

#[test]
fn test_double_peak_parallel_absorption_fim() {
    let true_dp = PkManifoldModel::OneCompDoublePeak {
        dose: 100.0,
        cl: 3.5,
        vc: 22.0,
        ka1: 2.0,
        ka2: 0.8,
        f_fast: 0.60,
        t_lag2: 3.0,
    };
    let times = vec![
        0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 24.0,
    ];
    let (concs, _) = true_dp
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.02,
        sigma_prop: 0.05,
    };

    let diag = evaluate_fim_diagnostics(&true_dp, &times, &error).unwrap();
    assert_eq!(diag.parameter_dim, 6);
    assert!(diag.condition_number > 0.0);
    assert_eq!(concs.len(), times.len());
}

#[test]
fn test_ehr_biliary_pulse_fim() {
    let true_ehr = PkManifoldModel::OneCompEhr {
        dose: 100.0,
        cl: 3.5,
        vc: 20.0,
        ka: 1.5,
        t_ehr: 6.0,
        f_ehr: 0.30,
        k_ehr: 1.2,
    };
    let times = vec![
        0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 24.0,
    ];
    let (concs, _) = true_ehr
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.02,
        sigma_prop: 0.05,
    };

    let diag = evaluate_fim_diagnostics(&true_ehr, &times, &error).unwrap();
    assert_eq!(diag.parameter_dim, 6);
    assert!(diag.condition_number > 0.0);
    assert_eq!(concs.len(), times.len());
}

#[test]
fn test_three_comp_iv_bolus_fim() {
    let true_3comp = PkManifoldModel::ThreeCompIvBolus {
        dose: 100.0,
        cl: 3.0,
        v1: 10.0,
        q2: 2.0,
        v2: 20.0,
        q3: 0.8,
        v3: 40.0,
    };
    let times = vec![0.05, 0.15, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0, 48.0];
    let (concs, _) = true_3comp
        .evaluate_concentrations_and_jacobians(&times)
        .unwrap();
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.02,
        sigma_prop: 0.05,
    };

    let diag = evaluate_fim_diagnostics(&true_3comp, &times, &error).unwrap();
    assert_eq!(diag.parameter_dim, 6);
    assert!(diag.condition_number > 0.0);
    assert_eq!(concs.len(), times.len());
}

#[test]
fn test_synthetic_corpus_fim_evaluation() {
    let config = SyntheticCorpusConfig {
        profiles: 48,
        samples_per_profile: 16,
        seed: 20_260_829,
        ..Default::default()
    };
    let corpus = generate_synthetic_corpus(&config).unwrap();
    let report = evaluate_corpus_fim_analysis(&corpus).unwrap();
    println!(
        "Corpus FIM evaluation: acc={:.2}%, overparam_rej={:.2}%, ie_conv={:.2}%, avg_cond={:.1}",
        report.disposition_identification_accuracy_pct,
        report.overparameterization_rejection_rate_pct,
        report.ie_convergence_rate_pct,
        report.average_condition_number,
    );

    assert_eq!(report.total_profiles, 48);
    assert!(report.disposition_identification_accuracy_pct > 40.0);
    assert!(report.overparameterization_rejection_rate_pct > 70.0);
    assert!(report.ie_convergence_rate_pct > 80.0);
    assert!(!report.mechanism_selection_matrix.is_empty());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(30))]

    #[test]
    fn proptest_fim_eigenvalues_are_always_nonnegative(
        cl in 0.5f64..20.0,
        vc in 5.0f64..100.0,
        ka in 0.2f64..5.0,
    ) {
        let model = PkManifoldModel::OneCompOral {
            dose: 100.0,
            cl,
            vc,
            ka,
            bioavailability: 1.0,
        };
        let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let error = ResidualErrorStructure::Combined {
            sigma_add: 0.05,
            sigma_prop: 0.05,
        };

        let fim = evaluate_fisher_information_matrix(&model, &times, &error).unwrap();
        let (evals, _) = compute_symmetric_eigenvalues(&fim).unwrap();

        for &val in &evals {
            prop_assert!(val >= -1e-12, "Negative eigenvalue: {val}");
        }
        prop_assert!(evals[0] >= evals[1]);
        prop_assert!(evals[1] >= evals[2]);
    }
}
