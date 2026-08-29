//! Research module for pharmacokinetic Dose Proportionality analysis.
//!
//! Features:
//! - Gough / Smith / Hummel Power Model: [`fit_power_model`], [`evaluate_dose_proportionality`].
//! - Hummel equivalence region and dose-adjusted geometric mean ratio (GMR) CI.
//! - Local power elasticity $\beta(D)$, non-proportionality onset detection, and dose-normalized ANOVA: [`evaluate_dose_curvature`].

pub mod curvature;
pub mod power_model;

pub use curvature::{
    evaluate_dose_curvature, DoseCohortSummary, DoseCurvatureReport, LocalElasticitySegment,
};
pub use power_model::{
    evaluate_dose_proportionality, fit_power_model, DoseObservation, DoseProportionalityDecision,
    HummelCriteria, PowerModelFit, ProportionalityClassification,
};
