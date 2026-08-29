//! Research module for Metabolite and Unbound / Free-Fraction pharmacokinetic analysis.
//!
//! Features:
//! - Molecular-weight adjusted Metabolite-to-Parent exposure ratios ($\text{MPR}_{\text{AUC}}$, $\text{MPR}_{C_{\max}}$) and apparent formation clearance: [`compute_metabolite_ratios`].
//! - Rate-limiting elimination vs formation "flip-flop" kinetics diagnostics: [`diagnose_metabolite_kinetics`], [`diagnose_cohort_metabolite_kinetics`].
//! - Linear and saturable (Langmuir 1-site) unbound exposure and time-resolved profile integration: [`compute_constant_unbound_exposure`], [`compute_saturable_unbound_profile`], [`solve_langmuir_unbound_concentration`].
//! - Multi-analyte and unbound analytical sensitivity gradients: [`evaluate_mpr_sensitivity`], [`evaluate_saturable_unbound_sensitivity`].

pub mod gradients;
pub mod kinetics;
pub mod ratio;
pub mod unbound;

pub use gradients::{
    evaluate_mpr_sensitivity, evaluate_saturable_unbound_sensitivity, MprSensitivity,
    SaturableUnboundSensitivity,
};
pub use kinetics::{
    diagnose_cohort_metabolite_kinetics, diagnose_metabolite_kinetics, CohortKineticsReport,
    FlipFlopDiagnostic, RateLimitingKinetics,
};
pub use ratio::{compute_metabolite_ratios, MetaboliteRatioSummary, ParentMetabolitePair};
pub use unbound::{
    compute_constant_unbound_exposure, compute_saturable_unbound_profile,
    solve_langmuir_unbound_concentration, ConstantUnboundSummary, LangmuirBindingParameters,
    SaturableUnboundProfile,
};
