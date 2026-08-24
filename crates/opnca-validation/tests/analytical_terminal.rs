//! Analytical fixture for Phase 4's terminal-slope/extrapolation surface (spec
//! §14.2): a pure monoexponential decline has an exactly known `lambda_z`, half-life,
//! and (via the exact identity `AUC_last + Clast/lambda_z = C0/lambda_z`, which holds
//! for *any* observation range on a pure exponential) AUC∞, checked on both engines.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

fn batch(times: &[f64], concentrations: &[f64]) -> BatchInput {
    let n = times.len();
    let mut actual_time = Array2::<f64>::zeros((1, n));
    let mut concentration = Array2::<f64>::zeros((1, n));
    for j in 0..n {
        actual_time[[0, j]] = times[j];
        concentration[[0, j]] = concentrations[j];
    }
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        observed: Array2::from_elem((1, n), true),
        blq: Array2::from_elem((1, n), false),
        missing: Array2::from_elem((1, n), false),
        excluded: Array2::from_elem((1, n), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: vec![ProfileId("P0".into())],
            dose: Array2::from_elem((1, 1), 100.0),
            route: vec![Route::Extravascular],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    }
}

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
    }
}

fn terminal_policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

#[test]
fn monoexponential_decline_matches_exact_lambda_z_half_life_and_auc_infinity_on_both_engines() {
    let lambda_true = 0.2_f64;
    let c0 = 60.0_f64;
    let times: Vec<f64> = (0..9).map(|i| i as f64 * 0.75).collect();
    let concentrations: Vec<f64> = times
        .iter()
        .map(|&t| c0 * (-lambda_true * t).exp())
        .collect();
    let b = batch(&times, &concentrations);
    let expected_half_life = std::f64::consts::LN_2 / lambda_true;
    let expected_auc_inf = c0 / lambda_true;

    let tensor = TensorEngine::new(NdarrayBackend);
    let t_out = tensor
        .compute_terminal_metrics(&b, &integration_policy(), &terminal_policy())
        .unwrap();
    assert!(t_out.selected[[0, 0]]);
    assert!((t_out.lambda_z[[0, 0]] - lambda_true).abs() < 1e-8);
    assert!((t_out.half_life[[0, 0]] - expected_half_life).abs() < 1e-8);
    assert!((t_out.auc_inf_obs[[0, 0]] - expected_auc_inf).abs() < 1e-6);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r_out = reference.compute_terminal(&b, &integration_policy(), &terminal_policy())[0]
        .expect("a terminal slope must be selectable");
    assert!((r_out.lambda_z - lambda_true).abs() < 1e-8);
    assert!((r_out.half_life - expected_half_life).abs() < 1e-8);
    assert!((r_out.auc_inf_obs - expected_auc_inf).abs() < 1e-6);
}
