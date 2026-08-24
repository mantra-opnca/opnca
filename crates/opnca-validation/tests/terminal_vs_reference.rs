//! Randomized tensor-versus-reference differential testing for Phase 4's
//! terminal-slope/extrapolation surface (spec §14.1 Layer 2; Phase 4 gate: "All
//! terminal candidates are produced by batch scans"). Random batches routinely have no
//! selectable terminal candidate at all (no decaying suffix within tolerance) — both
//! engines agreeing on *that* is as much a check as agreeing on the selected slope
//! when one exists.

use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_validation::strategies::arbitrary_batch;
use proptest::prelude::*;

/// Relative-or-absolute agreement, for quantities like half-life and AUC∞ that scale
/// as `1/lambda_z`: near a decaying-but-nearly-flat candidate, `lambda_z` itself can
/// agree between engines to `1e-6` while `1/lambda_z` (and anything built from it)
/// still differs by an enormous *absolute* amount purely from that tiny relative
/// difference being amplified by division — not a real disagreement. A fixed
/// absolute tolerance is the wrong tool for a quantity with no fixed scale; this
/// checks relative error once magnitudes exceed 1.0, falling back to `1e-6` absolute
/// for anything smaller.
fn close_enough(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn tensor_and_reference_agree_on_terminal_selection(
        batch in arbitrary_batch(4, 8)
    ) {
        let integration = integration_policy();
        let policy = terminal_policy();

        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_results = reference.compute_terminal(&batch, &integration, &policy);

        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_results = tensor
            .compute_terminal_metrics(&batch, &integration, &policy)
            .unwrap();

        for (i, r) in reference_results.iter().enumerate() {
            match r {
                Some(r) => {
                    prop_assert!(
                        tensor_results.selected[[i, 0]],
                        "profile {i}: reference selected a candidate, tensor did not"
                    );
                    prop_assert!(
                        (tensor_results.lambda_z[[i, 0]] - r.lambda_z).abs() < 1e-6,
                        "lambda_z mismatch at profile {i}: tensor={}, reference={}",
                        tensor_results.lambda_z[[i, 0]],
                        r.lambda_z
                    );
                    prop_assert!((tensor_results.n_points[[i, 0]] - r.n_points as f64).abs() < 1e-9);
                    prop_assert!(
                        (tensor_results.adjusted_r2[[i, 0]] - r.adjusted_r2).abs() < 1e-6,
                        "adjusted_r2 mismatch at profile {i}: tensor={}, reference={}",
                        tensor_results.adjusted_r2[[i, 0]],
                        r.adjusted_r2
                    );
                    prop_assert!(
                        close_enough(tensor_results.half_life[[i, 0]], r.half_life),
                        "half_life mismatch at profile {i}: tensor={}, reference={}",
                        tensor_results.half_life[[i, 0]],
                        r.half_life
                    );
                    prop_assert!(
                        (tensor_results.terminal_span[[i, 0]] - r.terminal_span).abs() < 1e-9
                    );
                    prop_assert!(
                        close_enough(tensor_results.auc_inf_obs[[i, 0]], r.auc_inf_obs),
                        "auc_inf_obs mismatch at profile {i}: tensor={}, reference={}",
                        tensor_results.auc_inf_obs[[i, 0]],
                        r.auc_inf_obs
                    );
                    prop_assert!(
                        close_enough(
                            tensor_results.pct_auc_extrapolated_obs[[i, 0]],
                            r.pct_auc_extrapolated_obs
                        ),
                        "pct_auc_extrapolated_obs mismatch at profile {i}: tensor={}, reference={}",
                        tensor_results.pct_auc_extrapolated_obs[[i, 0]],
                        r.pct_auc_extrapolated_obs
                    );
                }
                None => {
                    prop_assert!(
                        !tensor_results.selected[[i, 0]],
                        "profile {i}: tensor selected a candidate, reference did not"
                    );
                }
            }
        }
    }
}
