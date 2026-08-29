//! Optional model-assisted pharmacokinetic profile reconstruction and differentiable workflows.
//!
//! This crate deliberately sits outside the validated production dependency graph.
//! A reconstructor may use `f32` Burn tensors, but every scientific NCA result is
//! computed after an explicit conversion to a completed `f64` [`BatchInput`] and a
//! call to the existing [`opnca_tensor_engine::TensorEngine`].

pub mod clean_curve;
pub mod cqt;
pub mod data;
pub mod design;
pub mod differentiable;
pub mod dose_proportionality;
#[cfg(feature = "burn-flex")]
pub mod empirical_ode_model;
pub mod endpoints;
pub mod error;
pub mod evaluation;
pub mod geometry;
pub mod metabolite;
pub mod morphometry;
pub mod optimization;
pub mod readout;

pub mod reconstruction;
pub mod simulation;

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
pub use cqt::{
    apply_rate_correction_batch, check_baseline_rate_correction,
    compute_placebo_corrected_delta_delta, correct_qt, estimate_individual_qtc_exponent,
    evaluate_cqt_at_cmax, evaluate_cqt_diagnostics, evaluate_delta_delta_cmax, fit_cqt_model,
    predict_cqt, predict_delta_delta_qtc, screen_cqt_hysteresis, test_cqt_linearity,
    BaselineCorrectionCheckResult, CqtDiagnosticsReport, CqtModelConfig, CqtModelFit,
    CqtObservation, CqtPrediction, DeltaDeltaQtcPair, HysteresisTestResult, LinearityTestResult,
    RateCorrectionMethod,
};
pub use design::{rank_sampling_times, SamplingRecommendation};
pub use differentiable::{
    end_to_end_auc_sensitivity, evaluate_soft_blq_gate, evaluate_soft_cmax, evaluate_soft_tmax,
    exposure_sensitivity, frozen_suffix_terminal_sensitivity, hybrid_auc_sensitivity,
    hybrid_aumc_sensitivity, linear_auc_sensitivity, linear_aumc_sensitivity,
    one_compartment_sensitivities, ExposureSensitivity, OneCompParameters, SurrogateEvaluation,
    SurrogateMetric, TerminalSensitivity,
};
pub use dose_proportionality::{
    evaluate_dose_curvature, evaluate_dose_proportionality, fit_power_model, DoseCohortSummary,
    DoseCurvatureReport, DoseObservation, DoseProportionalityDecision, HummelCriteria,
    LocalElasticitySegment, PowerModelFit, ProportionalityClassification,
};
pub use endpoints::{
    EndpointConditioningBatch, EndpointEvidenceSource, EndpointMetric, ENDPOINT_COUNT,
};
pub use error::MlError;
pub use evaluation::{
    evaluate_masked_folds, evaluate_synthetic_robustness, EndpointErrorSummary,
    MaskedEvaluationConfig, MaskedEvaluationReport, PointPredictionSummary, RobustnessGateConfig,
    SyntheticRobustnessReport,
};
pub use geometry::{
    alpha_geodesic_mean, alpha_geodesic_mean_derivatives, compute_natural_gradient,
    evaluate_alpha_auc_and_sensitivity, evaluate_bates_watts_curvature,
    evaluate_fisher_information_matrix, invert_symmetric_metric,
    optimize_sampling_design_diffeomorphic, optimize_sampling_design_riemannian,
    AlphaConnectionConfig, BatesWattsDiagnostics, PkManifoldModel, ResidualErrorStructure,
    SamplingSimplexManifold,
};
pub use metabolite::{
    compute_constant_unbound_exposure, compute_metabolite_ratios,
    compute_saturable_unbound_profile, diagnose_cohort_metabolite_kinetics,
    diagnose_metabolite_kinetics, evaluate_mpr_sensitivity, evaluate_saturable_unbound_sensitivity,
    solve_langmuir_unbound_concentration, CohortKineticsReport, ConstantUnboundSummary,
    FlipFlopDiagnostic, LangmuirBindingParameters, MetaboliteRatioSummary, MprSensitivity,
    ParentMetabolitePair, RateLimitingKinetics, SaturableUnboundProfile,
    SaturableUnboundSensitivity,
};
pub use morphometry::{
    evaluate_feature_attribution, extract_morphological_features, find_optimal_warping,
    srvf_l2_distance, AbsorptionGeometry, CohortMorphometryConfig, CohortMorphometryReconstructor,
    CohortShapeDictionary, DiffeomorphicWarping, ElasticCurve, ExtremumFeature,
    FeatureAttributionReport, LogSlopeInflection, MorphologicalDiagnostics, PeakSamplePlacement,
    ProfileLatentCoordinates, ReboundHumpFeature, ShapeEigenmode, SrvfRepresentation,
};
pub use optimization::{
    evaluate_design_loss_and_gradient, optimize_dose_bisection, optimize_dose_gradient,
    optimize_sampling_design_finite_difference, optimize_sampling_design_gradient,
    DesignOptimizationConfig, DesignOptimizationResult, DoseOptimizationConfig,
    DoseOptimizationResult,
};
pub use readout::{
    model_assisted_nca, MlMetricSummary, ModelAssistedNcaConfig, ModelAssistedNcaOutput,
};
pub use reconstruction::{
    CovariateBatch, DoseEvent, DrawLayout, EndpointConditioningProvenance,
    PointReliabilityDiagnostics, ProfileReconstructor, QueryGridPolicy, ReconstructionDiagnostics,
    ReconstructionProvenance, ReconstructionRequest, ReconstructionTile,
};
pub use simulation::{
    compute_batched_exposure, evaluate_batched_bioequivalence, run_profile_wise_unrolled_pipeline,
    run_tensor_resident_simulation_pipeline, simulate_batched_population_pk,
    student_t_critical_value, BioequivalenceCriteria, BioequivalenceReport, PipelineTelemetry,
    SimulationBatch, SimulationConfig,
};
