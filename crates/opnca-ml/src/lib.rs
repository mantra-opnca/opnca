//! Optional model-assisted pharmacokinetic profile reconstruction.
//!
//! This crate deliberately sits outside the validated production dependency graph.
//! A reconstructor may use `f32` Burn tensors, but every scientific NCA result is
//! computed after an explicit conversion to a completed `f64` [`BatchInput`] and a
//! call to the existing [`opnca_tensor_engine::TensorEngine`].

pub mod clean_curve;
pub mod data;
pub mod design;
#[cfg(feature = "burn-flex")]
pub mod empirical_ode_model;
pub mod endpoints;
pub mod error;
pub mod evaluation;
pub mod readout;
pub mod reconstruction;

#[cfg(feature = "burn-flex")]
pub mod burn_model;
#[cfg(feature = "flex-nca-experiments")]
pub mod flex_experiments;
#[cfg(feature = "burn-flex")]
pub mod pk_ode;
#[cfg(feature = "burn-flex")]
pub mod pk_ode_model;

pub use clean_curve::{
    reconstruct_clean_curves, CleanCurveConfig, CleanCurveOutput, CleanCurvePoint,
    CleanProfileCurve,
};
pub use design::{rank_sampling_times, SamplingRecommendation};
pub use endpoints::{
    EndpointConditioningBatch, EndpointEvidenceSource, EndpointMetric, ENDPOINT_COUNT,
};
pub use error::MlError;
pub use evaluation::{
    evaluate_masked_folds, evaluate_synthetic_robustness, EndpointErrorSummary,
    MaskedEvaluationConfig, MaskedEvaluationReport, PointPredictionSummary, RobustnessGateConfig,
    SyntheticRobustnessReport,
};
pub use readout::{
    model_assisted_nca, MlMetricSummary, ModelAssistedNcaConfig, ModelAssistedNcaOutput,
};
pub use reconstruction::{
    CovariateBatch, DoseEvent, DrawLayout, EndpointConditioningProvenance,
    PointReliabilityDiagnostics, ProfileReconstructor, QueryGridPolicy, ReconstructionDiagnostics,
    ReconstructionProvenance, ReconstructionRequest, ReconstructionTile,
};
