//! Research module for Concentration-QTc (C-QT) modeling and pharmacometric ECG analysis.
//!
//! Features:
//! - Rate correction methods: [`RateCorrectionMethod`] (Fridericia, Bazett, Framingham, Hodges, Individualized).
//! - Garnett et al. White Paper Linear Mixed-Effects / Generalized Least Squares (GLS) Model: [`fit_cqt_model`], [`predict_cqt`], [`evaluate_cqt_at_cmax`].
//! - Regulatory ICH E14 10 ms upper-bound threshold evaluation.
//! - Diagnostic screening: [`evaluate_cqt_diagnostics`], [`test_cqt_linearity`], [`screen_cqt_hysteresis`], [`check_baseline_rate_correction`].

pub mod corrections;
pub mod diagnostics;
pub mod model;

pub use corrections::{
    apply_rate_correction_batch, correct_qt, estimate_individual_qtc_exponent, RateCorrectionMethod,
};
pub use diagnostics::{
    check_baseline_rate_correction, evaluate_cqt_diagnostics, screen_cqt_hysteresis,
    test_cqt_linearity, BaselineCorrectionCheckResult, CqtDiagnosticsReport, HysteresisTestResult,
    LinearityTestResult,
};
pub use model::{
    compute_placebo_corrected_delta_delta, evaluate_cqt_at_cmax, evaluate_delta_delta_cmax,
    fit_cqt_model, predict_cqt, predict_delta_delta_qtc, CqtModelConfig, CqtModelFit,
    CqtObservation, CqtPrediction, DeltaDeltaQtcPair,
};
