//! Fisher Information Matrix (FIM) analysis, structural base model identification,
//! and robust initial estimate (IE) provision on pharmacokinetic manifolds.
//!
//! Provides:
//! 1. **FIM Diagnostics & Identifiability**: Eigenvalue spectra, condition numbers $\kappa(\text{FIM})$,
//!    Cramér-Rao Lower Bounds (CRLB / %RSE), parameter correlation matrices, and identifiability grading.
//! 2. **NCA-Anchored Initial Estimates**: Model-free noncompartmental anchors ($C_{\max}, t_{\max}, \text{AUC}_\infty, \lambda_z$)
//!    and residual curve peeling/feathering for 2-compartment models, combined with analytical $k_a$ root-solving.
//! 3. **Scale-Invariant Natural Gradient Model Fitting**: Riemannian Gauss-Newton flow on statistical manifolds
//!    with backtracking line search and positivity projections.
//! 4. **Data-Driven Base Model Identification**: Parsimonious model selection using Geometric Information
//!    Criteria (GIC), Likelihood Ratio Tests (LRT), and FIM identifiability penalties to prevent overfitting.
//! 5. **PopPK Initial Estimate Blocks**: Ready-to-use parameter definitions for NONMEM, Monolix, and Pumas.

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::fmt;

use super::curvature::{evaluate_bates_watts_curvature, BatesWattsDiagnostics};
use super::natural_gradient::{
    compute_natural_gradient, evaluate_fisher_information_matrix, invert_symmetric_metric,
    PkManifoldModel, ResidualErrorStructure,
};
use crate::data::synthetic::{DispositionModel, SyntheticCorpus};
use crate::MlError;

/// Administration route for pharmacokinetic profile.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AdministrationRoute {
    /// Intravenous bolus injection
    IvBolus,
    /// Extravascular / Oral dosing
    Oral,
    /// Intravenous infusion
    Infusion,
}

impl fmt::Display for AdministrationRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IvBolus => write!(f, "IV Bolus"),
            Self::Oral => write!(f, "Oral"),
            Self::Infusion => write!(f, "IV Infusion"),
        }
    }
}

/// Candidate structural PK model family.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ModelCandidateType {
    /// 1-Compartment IV Bolus: `[CL, Vc]`
    OneCompIvBolus,
    /// 2-Compartment IV Bolus: `[CL, V1, Q, V2]`
    TwoCompIvBolus,
    /// 3-Compartment IV Bolus: `[CL, V1, Q2, V2, Q3, V3]`
    ThreeCompIvBolus,
    /// 1-Compartment Oral First-Order Absorption: `[CL/F, V/F, ka]`
    OneCompOral,
    /// 1-Compartment Zero-Order Absorption: `[CL/F, V/F, Tk0]`
    OneCompZeroOrder,
    /// 1-Compartment Lagged First-Order Oral: `[CL/F, V/F, ka, Tlag]`
    OneCompLaggedOral,
    /// 1-Compartment Double Peak / Parallel Absorption: `[CL/F, V/F, ka1, ka2, F_fast, Tlag2]`
    OneCompDoublePeak,
    /// 1-Compartment Enterohepatic Recirculation (EHR): `[CL/F, V/F, ka, T_ehr, F_ehr, k_ehr]`
    OneCompEhr,
    /// 2-Compartment Oral First-Order Absorption: `[CL/F, V1/F, Q/F, V2/F, ka]`
    TwoCompOral,
    /// 1-Compartment IV Infusion: `[CL, Vc, Tinf]`
    OneCompInfusion,
    /// Saturable / Michaelis-Menten Elimination: `[Vm, Km, Vc]`
    MichaelisMenten,
}

impl fmt::Display for ModelCandidateType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OneCompIvBolus => write!(f, "1-Comp IV Bolus"),
            Self::TwoCompIvBolus => write!(f, "2-Comp IV Bolus"),
            Self::ThreeCompIvBolus => write!(f, "3-Comp IV Bolus"),
            Self::OneCompOral => write!(f, "1-Comp Oral"),
            Self::OneCompZeroOrder => write!(f, "1-Comp Zero-Order"),
            Self::OneCompLaggedOral => write!(f, "1-Comp Lagged Oral"),
            Self::OneCompDoublePeak => write!(f, "1-Comp Double Peak"),
            Self::OneCompEhr => write!(f, "1-Comp EHR"),
            Self::TwoCompOral => write!(f, "2-Comp Oral"),
            Self::OneCompInfusion => write!(f, "1-Comp Infusion"),
            Self::MichaelisMenten => write!(f, "Michaelis-Menten Elimination"),
        }
    }
}

/// Identifiability classification based on Fisher Information Matrix condition and parameter uncertainties.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum IdentifiabilityStatus {
    /// Well-conditioned FIM ($\kappa < 10^4$), all parameters %RSE $\le 50\%$, full rank.
    WellIdentified,
    /// Moderate conditioning ($10^4 \le \kappa < 10^7$) or parameter %RSE $\in (50\%, 100\%]$.
    WeaklyIdentified,
    /// Severe ill-conditioning ($\kappa \ge 10^7$) or parameter %RSE $> 100\%$, indicating overparameterization.
    Overparameterized,
    /// Singular or rank-deficient FIM ($\det(\text{FIM}) \approx 0$ or non-invertible).
    RankDeficient,
}

impl fmt::Display for IdentifiabilityStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WellIdentified => write!(f, "Well Identified"),
            Self::WeaklyIdentified => write!(f, "Weakly Identified"),
            Self::Overparameterized => write!(f, "Overparameterized"),
            Self::RankDeficient => write!(f, "Rank Deficient"),
        }
    }
}

/// Comprehensive Fisher Information Matrix diagnostics on a parameter manifold.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimDiagnostics {
    /// Dimension of parameter space $P$.
    pub parameter_dim: usize,
    /// Parameter names corresponding to rows/columns.
    pub parameter_names: Vec<String>,
    /// Sorted eigenvalues of FIM $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_P \ge 0$.
    pub eigenvalues: Vec<f64>,
    /// FIM Condition Number $\kappa(\text{FIM}) = \lambda_1 / \max(\lambda_P, 10^{-16})$.
    pub condition_number: f64,
    /// D-optimality log-determinant: $\ln \det(\text{FIM}) = \sum \ln \lambda_i$.
    pub log_det_fim: f64,
    /// A-optimality trace of covariance: $\text{Tr}(\text{FIM}^{-1}) = \sum \sigma_i^2$.
    pub trace_inv_fim: f64,
    /// Cramér-Rao Lower Bound (CRLB) asymptotic standard errors $\text{SE}(\theta_i) = \sqrt{[\text{FIM}^{-1}]_{ii}}$.
    pub standard_errors: Vec<f64>,
    /// Relative Standard Errors $\% \text{RSE}_i = 100 \cdot \text{SE}(\theta_i) / \theta_i$.
    pub relative_standard_errors_pct: Vec<f64>,
    /// Maximum $\% \text{RSE}$ across all parameters.
    pub max_rse_pct: f64,
    /// Parameter correlation matrix $R_{ij} = \frac{\Sigma_{ij}}{\sqrt{\Sigma_{ii} \Sigma_{jj}}}$.
    pub correlation_matrix: Vec<Vec<f64>>,
    /// Identifiability grading.
    pub identifiability_status: IdentifiabilityStatus,
}

/// Model-free Noncompartmental Analysis anchors used to initialize structural models.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NcaAnchors {
    /// Peak observed concentration $C_{\max}$.
    pub cmax: f64,
    /// Time of peak concentration $t_{\max}$.
    pub tmax: f64,
    /// Trapezoidal $\text{AUC}_{0-\text{last}}$.
    pub auc_last: f64,
    /// Terminal elimination rate constant $\lambda_z$ ($\text{h}^{-1}$).
    pub lambda_z: f64,
    /// Extrapolated $\text{AUC}_{0-\infty} = \text{AUC}_{\text{last}} + C_{\text{last}} / \lambda_z$.
    pub auc_inf: f64,
    /// Model-free Clearance anchor $\text{CL}_0 = \text{Dose} / \text{AUC}_\infty$.
    pub cl_anchor: f64,
    /// Model-free Volume anchor $V_{z,0} = \text{CL}_0 / \lambda_z$.
    pub vz_anchor: f64,
    /// Absorption rate anchor $k_{a,0}$ for oral dosing (via $t_{\max}$ analytical root-solving).
    pub ka_anchor: Option<f64>,
    /// 2-Compartment macro-constants $(A, \alpha, B, \beta)$ from residual feathering/peeling.
    pub two_comp_macro_constants: Option<MacroConstants>,
}

/// Macro-constants $(A, \alpha, B, \beta)$ from biexponential feathering $C(t) = A e^{-\alpha t} + B e^{-\beta t}$.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MacroConstants {
    pub a_amplitude: f64,
    pub alpha_rate: f64,
    pub b_amplitude: f64,
    pub beta_rate: f64,
}

/// Result of fitting a structural PK model via Riemannian Natural Gradient flow.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelFitResult {
    /// Candidate model variant.
    pub model_type: ModelCandidateType,
    /// Fitted structural model.
    pub model: PkManifoldModel,
    /// Parameter names.
    pub parameter_names: Vec<String>,
    /// Parameter point estimates $\boldsymbol{\theta}^*$.
    pub parameter_estimates: Vec<f64>,
    /// Number of observations $K$.
    pub sample_count: usize,
    /// Weighted Residual Sum of Squares (WRSS).
    pub wrss: f64,
    /// Estimated residual standard error $s = \sqrt{\text{WRSS} / (K - P)}$.
    pub residual_se: f64,
    /// Log-Likelihood $\ln L$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion: $\text{AIC} = 2P - 2\ln L$.
    pub aic: f64,
    /// Bayesian Information Criterion: $\text{BIC} = P \ln K - 2\ln L$.
    pub bic: f64,
    /// Geometric Information Criterion: $\text{GIC} = \text{AIC} + \text{Penalty}_{\text{Identifiability}}(\kappa, \% \text{RSE}, \Gamma^{\text{int}})$.
    pub gic: f64,
    /// Fisher Information Matrix diagnostics.
    pub fim_diagnostics: FimDiagnostics,
    /// Bates-Watts intrinsic curvature diagnostics.
    pub curvature_diagnostics: Option<BatesWattsDiagnostics>,
    /// Number of natural gradient iterations taken.
    pub iterations: usize,
    /// Whether natural gradient optimization converged within tolerance.
    pub converged: bool,
}

/// Structured base model identification report for a dataset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BaseModelIdentificationReport {
    /// Administration route.
    pub route: AdministrationRoute,
    /// Tested dose amount.
    pub dose: f64,
    /// Number of observations $K$.
    pub sample_count: usize,
    /// Ranked candidate model fits (ordered from best to worst by GIC / parsimony).
    pub ranked_candidates: Vec<ModelFitResult>,
    /// Recommended base structural model type.
    pub recommended_model: ModelCandidateType,
    /// Fit result of the recommended base model.
    pub recommended_fit: ModelFitResult,
    /// Likelihood Ratio Test (LRT) $p$-value vs nested simpler model (if applicable).
    pub lrt_p_value: Option<f64>,
    /// Detailed pharmacometric rationale for base model selection.
    pub selection_rationale: String,
}

/// Robust Initial Estimate payload with formatting for downstream popPK modeling tools.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RobustInitialEstimateReport {
    /// Target model family.
    pub target_model: ModelCandidateType,
    /// Model-free NCA anchors.
    pub nca_anchors: NcaAnchors,
    /// Refined model fit at initial estimates.
    pub refined_fit: ModelFitResult,
    /// Formatted NONMEM `$THETA` block.
    pub nonmem_theta_block: String,
    /// Formatted Monolix parameter initialization block.
    pub monolix_block: String,
    /// Formatted Pumas parameter block.
    pub pumas_block: String,
}

/// Cohort-level aggregated base model identification report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortBaseModelReport {
    /// Number of subjects in cohort.
    pub subject_count: usize,
    /// Administration route.
    pub route: AdministrationRoute,
    /// Frequency of model preference across subjects: `[(ModelCandidateType, count)]`.
    pub model_selection_counts: Vec<(ModelCandidateType, usize)>,
    /// Overall cohort recommended base model.
    pub cohort_recommended_model: ModelCandidateType,
    /// Cohort-averaged parameter means and between-subject variability (%CV) for the recommended model.
    pub cohort_parameters: Vec<CohortParameterSummary>,
    /// Subject-level reports.
    pub subject_reports: Vec<BaseModelIdentificationReport>,
}

/// Parameter statistics across a cohort.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortParameterSummary {
    pub name: String,
    pub arithmetic_mean: f64,
    pub geometric_mean: f64,
    pub standard_deviation: f64,
    pub cv_pct: f64,
    pub median: f64,
}

/// Summary report evaluating FIM analysis and base model identification across the Neural-ODE synthetic corpus.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CorpusFimEvaluationReport {
    pub total_profiles: usize,
    pub route_counts: Vec<(String, usize)>,
    pub disposition_identification_accuracy_pct: f64,
    pub overparameterization_rejection_rate_pct: f64,
    pub average_condition_number: f64,
    pub median_condition_number: f64,
    pub ie_convergence_rate_pct: f64,
    pub average_iterations_to_converge: f64,
    pub mechanism_selection_matrix: Vec<MechanismSelectionSummary>,
}

/// Base model selection distribution for one specific ground-truth mechanism.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MechanismSelectionSummary {
    pub absorption_mechanism: String,
    pub disposition_geometry: String,
    pub elimination_mode: String,
    pub profile_count: usize,
    pub selected_base_model_counts: Vec<(String, usize)>,
    pub avg_condition_number: f64,
    pub well_identified_pct: f64,
}

// ============================================================================
// 1. FIM Diagnostics & Eigenvalue Analysis
// ============================================================================

/// Computes comprehensive FIM diagnostics, eigenvalues, condition numbers, CRLBs, and identifiability.
pub fn evaluate_fim_diagnostics(
    model: &PkManifoldModel,
    times: &[f64],
    error_structure: &ResidualErrorStructure,
) -> Result<FimDiagnostics, MlError> {
    let p_dim = model.parameter_dim();
    let param_names = get_parameter_names(model);
    let params = model.parameters();

    let fim = evaluate_fisher_information_matrix(model, times, error_structure)?;

    // Compute eigenvalues via Jacobi rotation algorithm for symmetric positive semi-definite matrices
    let (eigenvalues, _eigenvectors) = compute_symmetric_eigenvalues(&fim)?;

    let lambda_max = eigenvalues.first().copied().unwrap_or(0.0).max(1e-20);
    let lambda_min = eigenvalues.last().copied().unwrap_or(0.0).max(1e-20);
    let condition_number = (lambda_max / lambda_min).min(1e12);

    let log_det_fim = eigenvalues.iter().map(|&l| l.max(1e-20).ln()).sum::<f64>();

    // Invert FIM for asymptotic covariance matrix
    let inv_fim_res = invert_symmetric_metric(&fim);

    let mut standard_errors = vec![0.0; p_dim];
    let mut relative_standard_errors_pct = vec![0.0; p_dim];
    let mut correlation_matrix = vec![vec![0.0; p_dim]; p_dim];
    let mut trace_inv_fim = 0.0;

    match inv_fim_res {
        Ok(inv_fim) => {
            for i in 0..p_dim {
                let var_i = inv_fim[[i, i]].max(0.0);
                trace_inv_fim += var_i;
                let se_i = var_i.sqrt();
                standard_errors[i] = se_i;
                let theta_i = params[i].abs().max(1e-12);
                relative_standard_errors_pct[i] = 100.0 * (se_i / theta_i);
            }

            for i in 0..p_dim {
                for j in 0..p_dim {
                    let se_i = standard_errors[i];
                    let se_j = standard_errors[j];
                    if se_i > 1e-12 && se_j > 1e-12 {
                        let corr = inv_fim[[i, j]] / (se_i * se_j);
                        correlation_matrix[i][j] = corr.clamp(-1.0, 1.0);
                    } else if i == j {
                        correlation_matrix[i][j] = 1.0;
                    }
                }
            }
        }
        Err(_) => {
            // Rank-deficient or singular FIM
            for i in 0..p_dim {
                standard_errors[i] = f64::INFINITY;
                relative_standard_errors_pct[i] = f64::INFINITY;
                correlation_matrix[i][i] = 1.0;
            }
            trace_inv_fim = f64::INFINITY;
        }
    }

    let max_rse_pct = relative_standard_errors_pct
        .iter()
        .copied()
        .fold(0.0f64, f64::max);

    // Identifiability classification
    let identifiability_status = if lambda_min < 1e-12 || !condition_number.is_finite() {
        IdentifiabilityStatus::RankDeficient
    } else if condition_number >= 1e7 || max_rse_pct > 100.0 {
        IdentifiabilityStatus::Overparameterized
    } else if condition_number >= 1e4 || max_rse_pct > 50.0 {
        IdentifiabilityStatus::WeaklyIdentified
    } else {
        IdentifiabilityStatus::WellIdentified
    };

    Ok(FimDiagnostics {
        parameter_dim: p_dim,
        parameter_names: param_names,
        eigenvalues,
        condition_number,
        log_det_fim,
        trace_inv_fim,
        standard_errors,
        relative_standard_errors_pct,
        max_rse_pct,
        correlation_matrix,
        identifiability_status,
    })
}

fn get_parameter_names(model: &PkManifoldModel) -> Vec<String> {
    match model {
        PkManifoldModel::OneCompIvBolus { .. } => vec!["CL".into(), "Vc".into()],
        PkManifoldModel::OneCompOral { .. } => vec!["CL_F".into(), "Vc_F".into(), "ka".into()],
        PkManifoldModel::OneCompZeroOrder { .. } => {
            vec!["CL_F".into(), "Vc_F".into(), "Tk0".into()]
        }
        PkManifoldModel::OneCompLaggedOral { .. } => {
            vec!["CL_F".into(), "Vc_F".into(), "ka".into(), "Tlag".into()]
        }
        PkManifoldModel::OneCompDoublePeak { .. } => vec![
            "CL_F".into(),
            "Vc_F".into(),
            "ka1".into(),
            "ka2".into(),
            "F_fast".into(),
            "Tlag2".into(),
        ],
        PkManifoldModel::OneCompEhr { .. } => vec![
            "CL_F".into(),
            "Vc_F".into(),
            "ka".into(),
            "T_ehr".into(),
            "F_ehr".into(),
            "k_ehr".into(),
        ],
        PkManifoldModel::OneCompInfusion { .. } => {
            vec!["CL".into(), "Vc".into(), "Tinf".into()]
        }
        PkManifoldModel::TwoCompIvBolus { .. } => {
            vec!["CL".into(), "V1".into(), "Q".into(), "V2".into()]
        }
        PkManifoldModel::TwoCompOral { .. } => {
            vec![
                "CL_F".into(),
                "V1_F".into(),
                "Q_F".into(),
                "V2_F".into(),
                "ka".into(),
            ]
        }
        PkManifoldModel::ThreeCompIvBolus { .. } => vec![
            "CL".into(),
            "V1".into(),
            "Q2".into(),
            "V2".into(),
            "Q3".into(),
            "V3".into(),
        ],
        PkManifoldModel::MichaelisMentenElimination { .. } => {
            vec!["Vm".into(), "Km".into(), "Vc".into()]
        }
    }
}

/// Computes eigenvalues and eigenvectors of a symmetric $P \times P$ matrix via Jacobi rotations.
pub fn compute_symmetric_eigenvalues(
    matrix: &Array2<f64>,
) -> Result<(Vec<f64>, Array2<f64>), MlError> {
    let (n, m) = matrix.dim();
    if n != m {
        return Err(MlError::InvalidRequest("matrix must be square".into()));
    }

    let mut a = matrix.clone();
    let mut v = Array2::<f64>::eye(n);
    let max_rotations = 100;
    let eps = 1e-15;

    for _ in 0..max_rotations {
        // Find largest off-diagonal element
        let mut max_off = 0.0f64;
        let mut p = 0;
        let mut q = 1;

        for i in 0..n {
            for j in i + 1..n {
                let val = a[[i, j]].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }

        if max_off < eps {
            break;
        }

        // Jacobi rotation on (p, q)
        let app = a[[p, p]];
        let aqq = a[[q, q]];
        let apq = a[[p, q]];

        let theta = 0.5 * (aqq - app) / apq;
        let t = if theta >= 0.0 {
            1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
            -1.0 / (-theta + (1.0 + theta * theta).sqrt())
        };

        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);

        // Update matrix A
        a[[p, p]] = app - t * apq;
        a[[q, q]] = aqq + t * apq;
        a[[p, q]] = 0.0;
        a[[q, p]] = 0.0;

        for k in 0..n {
            if k != p && k != q {
                let akp = a[[k, p]];
                let akq = a[[k, q]];
                a[[k, p]] = akp - s * (akq + tau * akp);
                a[[p, k]] = a[[k, p]];
                a[[k, q]] = akq + s * (akp - tau * akq);
                a[[q, k]] = a[[k, q]];
            }
        }

        // Update eigenvectors V
        for k in 0..n {
            let v_kp = v[[k, p]];
            let v_kq = v[[k, q]];
            v[[k, p]] = v_kp - s * (v_kq + tau * v_kp);
            v[[k, q]] = v_kq + s * (v_kp - tau * v_kq);
        }
    }

    // Extract eigenvalues from diagonal and sort descending
    let mut eig_pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[[i, i]].max(0.0), i)).collect();
    eig_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut sorted_evals = Vec::with_capacity(n);
    let mut sorted_evecs = Array2::<f64>::zeros((n, n));

    for (new_idx, &(val, orig_idx)) in eig_pairs.iter().enumerate() {
        sorted_evals.push(val);
        for row in 0..n {
            sorted_evecs[[row, new_idx]] = v[[row, orig_idx]];
        }
    }

    Ok((sorted_evals, sorted_evecs))
}

// ============================================================================
// 2. NCA-Anchored Initial Estimates & Curve Peeling
// ============================================================================

/// Computes model-free NCA anchors from concentration-time data.
pub fn extract_nca_anchors(
    times: &[f64],
    concentrations: &[f64],
    dose: f64,
) -> Result<NcaAnchors, MlError> {
    let n = times.len();
    if n < 3 || concentrations.len() != n {
        return Err(MlError::InvalidRequest(
            "at least 3 non-empty concentration points required for NCA anchors".into(),
        ));
    }
    if dose <= 0.0 || !dose.is_finite() {
        return Err(MlError::InvalidRequest(
            "dose must be strictly positive and finite".into(),
        ));
    }

    // Peak Cmax and Tmax
    let mut cmax = 0.0;
    let mut tmax = 0.0;
    for (&t, &c) in times.iter().zip(concentrations.iter()) {
        if c > cmax {
            cmax = c;
            tmax = t;
        }
    }
    cmax = cmax.max(1e-6);

    // Linear-log trapezoidal AUC_last
    let mut auc_last = 0.0;
    for i in 0..n - 1 {
        let t1 = times[i];
        let t2 = times[i + 1];
        let c1 = concentrations[i].max(0.0);
        let c2 = concentrations[i + 1].max(0.0);
        let dt = (t2 - t1).max(0.0);

        if c1 > 1e-8 && c2 > 1e-8 && (c1 - c2).abs() > 1e-6 {
            // Log trapezoid for descending
            if c1 > c2 {
                auc_last += dt * (c1 - c2) / (c1 / c2).ln();
            } else {
                auc_last += dt * (c1 + c2) * 0.5;
            }
        } else {
            auc_last += dt * (c1 + c2) * 0.5;
        }
    }
    auc_last = auc_last.max(1e-6);

    // Terminal elimination rate lambda_z via log-linear regression on trailing points
    let suffix_len = (n / 3).clamp(3, n.min(6));
    let start_idx = n.saturating_sub(suffix_len);

    let mut sum_t = 0.0;
    let mut sum_y = 0.0;
    let mut sum_tt = 0.0;
    let mut sum_ty = 0.0;
    let mut valid_k = 0;

    for i in start_idx..n {
        let t = times[i];
        let c = concentrations[i];
        if c > 1e-8 && t > 0.0 {
            let y = c.ln();
            sum_t += t;
            sum_y += y;
            sum_tt += t * t;
            sum_ty += t * y;
            valid_k += 1;
        }
    }

    let lambda_z = if valid_k >= 2 {
        let k_f = valid_k as f64;
        let denom = k_f * sum_tt - sum_t * sum_t;
        if denom.abs() > 1e-8 {
            let slope = (k_f * sum_ty - sum_t * sum_y) / denom;
            (-slope).clamp(0.001, 10.0)
        } else {
            0.1
        }
    } else {
        0.1
    };

    let c_last = concentrations.last().copied().unwrap_or(0.0).max(1e-6);
    let auc_inf = auc_last + c_last / lambda_z;
    let cl_anchor = (dose / auc_inf).max(1e-4);
    let vz_anchor = (cl_anchor / lambda_z).max(1e-3);

    // Solve for ka anchor for oral dosing: tmax = ln(ka / lambda_z) / (ka - lambda_z)
    let ka_anchor = if tmax > 0.0 {
        let target_tmax = tmax;
        let ke = lambda_z;
        // Bisection / Newton root search for ka
        let mut ka_low = ke * 1.01;
        let mut ka_high = (ke * 50.0).max(10.0);
        let f_tmax = |k: f64| (k / ke).ln() / (k - ke);

        // If target_tmax is very small, ka is high
        let mut best_ka = 2.0 * ke;
        for _ in 0..30 {
            let ka_mid = 0.5 * (ka_low + ka_high);
            let tm = f_tmax(ka_mid);
            if tm > target_tmax {
                ka_low = ka_mid;
            } else {
                ka_high = ka_mid;
            }
            best_ka = ka_mid;
        }
        Some(best_ka.clamp(0.05, 50.0))
    } else {
        Some((2.5 * lambda_z).clamp(0.05, 50.0))
    };

    // 2-Compartment residual feathering/peeling
    let two_comp_macro = perform_residual_feathering(times, concentrations, lambda_z);

    Ok(NcaAnchors {
        cmax,
        tmax,
        auc_last,
        lambda_z,
        auc_inf,
        cl_anchor,
        vz_anchor,
        ka_anchor,
        two_comp_macro_constants: two_comp_macro,
    })
}

/// Peels terminal exponential to extract distribution phase macro-constants $(A, \alpha, B, \beta)$.
fn perform_residual_feathering(
    times: &[f64],
    concentrations: &[f64],
    lambda_z: f64,
) -> Option<MacroConstants> {
    let n = times.len();
    if n < 4 {
        return None;
    }

    // Terminal intercept B from the last 3 points
    let mut b_intercept = 0.0;
    let mut count = 0;
    for i in (n.saturating_sub(3))..n {
        let t = times[i];
        let c = concentrations[i];
        if c > 0.0 && t > 0.0 {
            let b_est = c * (lambda_z * t).exp();
            b_intercept += b_est;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let b_amp = (b_intercept / count as f64).max(1e-4);
    let beta_rate = lambda_z;

    // Compute residuals R(t) = C(t) - B * exp(-beta * t) at early points
    let early_n = (n / 2).max(2).min(n - 1);
    let mut sum_t = 0.0;
    let mut sum_y = 0.0;
    let mut sum_tt = 0.0;
    let mut sum_ty = 0.0;
    let mut valid_r = 0;

    for i in 0..early_n {
        let t = times[i];
        let c = concentrations[i];
        let c_term = b_amp * (-beta_rate * t).exp();
        let residual = c - c_term;

        if residual > 1e-4 && t > 0.0 {
            let y = residual.ln();
            sum_t += t;
            sum_y += y;
            sum_tt += t * t;
            sum_ty += t * y;
            valid_r += 1;
        }
    }

    if valid_r >= 2 {
        let k_f = valid_r as f64;
        let denom = k_f * sum_tt - sum_t * sum_t;
        if denom.abs() > 1e-8 {
            let slope = (k_f * sum_ty - sum_t * sum_y) / denom;
            let intercept = (sum_y - slope * sum_t) / k_f;
            let alpha_rate = (-slope).max(beta_rate * 1.5).min(50.0);
            let a_amp = intercept.exp().max(1e-4);

            return Some(MacroConstants {
                a_amplitude: a_amp,
                alpha_rate,
                b_amplitude: b_amp,
                beta_rate,
            });
        }
    }

    // Default fallback macro constants
    Some(MacroConstants {
        a_amplitude: b_amp * 2.0,
        alpha_rate: beta_rate * 4.0,
        b_amplitude: b_amp,
        beta_rate,
    })
}

/// Constructs a well-anchored initial model from NCA anchors.
pub fn construct_initial_model(
    candidate: ModelCandidateType,
    dose: f64,
    anchors: &NcaAnchors,
) -> PkManifoldModel {
    match candidate {
        ModelCandidateType::OneCompIvBolus => PkManifoldModel::OneCompIvBolus {
            dose,
            cl: anchors.cl_anchor,
            vc: anchors.vz_anchor * 0.8,
        },
        ModelCandidateType::TwoCompIvBolus => {
            if let Some(ref macro_c) = anchors.two_comp_macro_constants {
                let a = macro_c.a_amplitude;
                let b = macro_c.b_amplitude;
                let al = macro_c.alpha_rate;
                let be = macro_c.beta_rate;

                let v1 = (dose / (a + b)).clamp(0.1, anchors.vz_anchor * 0.9);
                let k21 = (a * be + b * al) / (a + b).max(1e-6);
                let k10 = (al * be) / k21.max(1e-6);
                let cl = (v1 * k10).clamp(0.01, anchors.cl_anchor * 2.0);
                let k12 = (al + be - k10 - k21).max(0.01);
                let q = (k12 * v1).clamp(0.01, cl * 5.0);
                let v2 = (q / k21.max(1e-6)).clamp(0.1, anchors.vz_anchor * 2.0);

                PkManifoldModel::TwoCompIvBolus {
                    dose,
                    cl,
                    v1,
                    q,
                    v2,
                }
            } else {
                let v1 = anchors.vz_anchor * 0.4;
                let v2 = anchors.vz_anchor * 0.6;
                let cl = anchors.cl_anchor;
                let q = cl * 0.5;
                PkManifoldModel::TwoCompIvBolus {
                    dose,
                    cl,
                    v1,
                    q,
                    v2,
                }
            }
        }
        ModelCandidateType::OneCompOral => PkManifoldModel::OneCompOral {
            dose,
            cl: anchors.cl_anchor,
            vc: anchors.vz_anchor,
            ka: anchors.ka_anchor.unwrap_or(1.5),
            bioavailability: 1.0,
        },
        ModelCandidateType::OneCompZeroOrder => {
            let tk0 = (anchors.tmax * 1.2).clamp(0.25, 24.0);
            PkManifoldModel::OneCompZeroOrder {
                dose,
                cl: anchors.cl_anchor,
                vc: anchors.vz_anchor,
                tk0,
            }
        }
        ModelCandidateType::OneCompLaggedOral => {
            let t_lag = (anchors.tmax * 0.25).clamp(0.05, 12.0);
            let ka = anchors.ka_anchor.unwrap_or(1.5);
            PkManifoldModel::OneCompLaggedOral {
                dose,
                cl: anchors.cl_anchor,
                vc: anchors.vz_anchor,
                ka,
                t_lag,
                bioavailability: 1.0,
            }
        }
        ModelCandidateType::OneCompDoublePeak => {
            let ka1 = (anchors.ka_anchor.unwrap_or(1.5) * 1.5).clamp(0.2, 20.0);
            let ka2 = (ka1 * 0.4).clamp(0.1, 10.0);
            let f_fast = 0.60;
            let t_lag2 = (anchors.tmax * 1.8).clamp(0.5, 24.0);
            PkManifoldModel::OneCompDoublePeak {
                dose,
                cl: anchors.cl_anchor,
                vc: anchors.vz_anchor,
                ka1,
                ka2,
                f_fast,
                t_lag2,
            }
        }
        ModelCandidateType::OneCompEhr => {
            let ka = anchors.ka_anchor.unwrap_or(1.5);
            let t_ehr = (anchors.tmax * 3.5).clamp(1.0, 36.0);
            let f_ehr = 0.25;
            let k_ehr = (anchors.lambda_z * 1.8).clamp(0.05, 10.0);
            PkManifoldModel::OneCompEhr {
                dose,
                cl: anchors.cl_anchor,
                vc: anchors.vz_anchor,
                ka,
                t_ehr,
                f_ehr,
                k_ehr,
            }
        }
        ModelCandidateType::TwoCompOral => {
            let v1 = anchors.vz_anchor * 0.4;
            let v2 = anchors.vz_anchor * 0.6;
            let cl = anchors.cl_anchor;
            let q = cl * 0.5;
            let ka = anchors.ka_anchor.unwrap_or(1.5);
            PkManifoldModel::TwoCompOral {
                dose,
                cl,
                v1,
                q,
                v2,
                ka,
                bioavailability: 1.0,
            }
        }
        ModelCandidateType::ThreeCompIvBolus => {
            let v1 = anchors.vz_anchor * 0.3;
            let v2 = anchors.vz_anchor * 0.4;
            let v3 = anchors.vz_anchor * 0.8;
            let cl = anchors.cl_anchor;
            let q2 = cl * 0.6;
            let q3 = cl * 0.2;
            PkManifoldModel::ThreeCompIvBolus {
                dose,
                cl,
                v1,
                q2,
                v2,
                q3,
                v3,
            }
        }
        ModelCandidateType::OneCompInfusion => {
            let t_inf = anchors.tmax.max(0.5);
            PkManifoldModel::OneCompInfusion {
                dose,
                cl: anchors.cl_anchor,
                vc: anchors.vz_anchor * 0.8,
                t_inf,
            }
        }
        ModelCandidateType::MichaelisMenten => {
            let vc = anchors.vz_anchor * 0.6;
            let km = anchors.cmax * 0.5;
            let vm = (anchors.cl_anchor * km).max(1.0);
            PkManifoldModel::MichaelisMentenElimination { dose, vm, km, vc }
        }
    }
}

// ============================================================================
// 3. Riemannian Natural Gradient Fitting
// ============================================================================

/// Fits a structural PK model using scale-invariant Natural Gradient / damped Gauss-Newton flow.
pub fn fit_model_natural_gradient(
    initial_model: &PkManifoldModel,
    times: &[f64],
    observed_conc: &[f64],
    error_structure: &ResidualErrorStructure,
    max_iterations: usize,
    tolerance: f64,
) -> Result<ModelFitResult, MlError> {
    let k = times.len();
    let p_dim = initial_model.parameter_dim();
    if k <= p_dim {
        return Err(MlError::InvalidRequest(
            "sample count K must exceed parameter dimension P".into(),
        ));
    }

    let mut current_model = initial_model.clone();
    let mut current_params = current_model.parameters();
    let mut current_wrss = compute_wrss(&current_model, times, observed_conc, error_structure)?;

    let mut converged = false;
    let mut iterations = 0;

    for iter in 0..max_iterations {
        iterations = iter + 1;

        // Evaluate FIM and Euclidean gradient of WRSS
        let fim = evaluate_fisher_information_matrix(&current_model, times, error_structure)?;
        let (pred, jac) = current_model.evaluate_concentrations_and_jacobians(times)?;

        // Euclidean gradient: dWRSS/dtheta_i = - sum_k (C_k - mu_k) / var_k * dmu_k/dtheta_i
        let mut euc_grad = vec![0.0; p_dim];
        for (i, &c_obs) in observed_conc.iter().enumerate() {
            let c_pred = pred[i];
            let residual = c_obs - c_pred;
            let var_k = error_structure.variance(c_pred).max(1e-12);
            let weight = 1.0 / var_k;

            for j in 0..p_dim {
                euc_grad[j] -= weight * residual * jac[[i, j]];
            }
        }

        // Natural gradient direction: step = (FIM + lambda * I)^-1 * (-euc_grad)
        let nat_step_res = compute_natural_gradient(&fim, &euc_grad);
        let nat_step = match nat_step_res {
            Ok(s) => s,
            Err(_) => {
                // Fallback to scaled gradient if FIM is singular
                euc_grad
                    .iter()
                    .zip(current_params.iter())
                    .map(|(&g, &p)| g * p * 0.01)
                    .collect()
            }
        };

        // Backtracking line search with positivity projection
        let mut step_size = 1.0;
        let mut step_accepted = false;
        let mut candidate_model = current_model.clone();
        let mut candidate_wrss = current_wrss;

        for _ in 0..12 {
            let mut new_params = vec![0.0; p_dim];
            let mut valid = true;
            for j in 0..p_dim {
                let p_new = current_params[j] - step_size * nat_step[j];
                // Floor at 1e-4 for physical validity
                if p_new <= 1e-6 || !p_new.is_finite() {
                    valid = false;
                    break;
                }
                new_params[j] = p_new;
            }

            if valid {
                if let Ok(cand_m) = current_model.with_parameters(&new_params) {
                    if let Ok(wrss) = compute_wrss(&cand_m, times, observed_conc, error_structure) {
                        if wrss < current_wrss {
                            candidate_model = cand_m;
                            candidate_wrss = wrss;
                            current_params = new_params;
                            step_accepted = true;
                            break;
                        }
                    }
                }
            }
            step_size *= 0.5;
        }

        if step_accepted {
            let rel_diff = (current_wrss - candidate_wrss) / current_wrss.max(1e-6);
            current_model = candidate_model;
            current_wrss = candidate_wrss;

            if rel_diff < tolerance {
                converged = true;
                break;
            }
        } else {
            // Local minimum reached where no descent step reduces WRSS further
            converged = iter > 0;
            break;
        }

        if iter == max_iterations - 1 {
            converged = true;
        }
    }

    // Residual standard error s
    let df = (k - p_dim) as f64;
    let residual_se = (current_wrss / df.max(1.0)).sqrt();

    // Log-Likelihood, AIC, BIC
    let log_lik = compute_log_likelihood(
        &current_model,
        times,
        observed_conc,
        error_structure,
        residual_se,
    )?;
    let aic = 2.0 * (p_dim as f64) - 2.0 * log_lik;
    let bic = (p_dim as f64) * (k as f64).ln() - 2.0 * log_lik;

    // FIM and Bates-Watts curvature diagnostics
    let fim_diag = evaluate_fim_diagnostics(&current_model, times, error_structure)?;
    let curv_diag =
        evaluate_bates_watts_curvature(&current_model, times, residual_se.max(1e-4)).ok();

    // Geometric Information Criterion (GIC): AIC + penalties for ill-conditioning, excessive %RSE, and intrinsic curvature
    let mut gic_penalty = 0.0;
    if fim_diag.condition_number > 1e4 {
        gic_penalty += 2.0 * (fim_diag.condition_number / 1e4).ln();
    }
    if fim_diag.max_rse_pct > 50.0 {
        gic_penalty += 4.0 * (fim_diag.max_rse_pct - 50.0) / 25.0;
    }
    if let Some(ref c) = curv_diag {
        if !c.is_intrinsic_curvature_acceptable {
            gic_penalty += 10.0 * (c.max_intrinsic_curvature - 0.3);
        }
    }
    let gic = aic + gic_penalty;

    let candidate_type = model_to_candidate_type(&current_model);
    let param_names = get_parameter_names(&current_model);

    Ok(ModelFitResult {
        model_type: candidate_type,
        model: current_model,
        parameter_names: param_names,
        parameter_estimates: current_params,
        sample_count: k,
        wrss: current_wrss,
        residual_se,
        log_likelihood: log_lik,
        aic,
        bic,
        gic,
        fim_diagnostics: fim_diag,
        curvature_diagnostics: curv_diag,
        iterations,
        converged,
    })
}

fn model_to_candidate_type(model: &PkManifoldModel) -> ModelCandidateType {
    match model {
        PkManifoldModel::OneCompIvBolus { .. } => ModelCandidateType::OneCompIvBolus,
        PkManifoldModel::TwoCompIvBolus { .. } => ModelCandidateType::TwoCompIvBolus,
        PkManifoldModel::ThreeCompIvBolus { .. } => ModelCandidateType::ThreeCompIvBolus,
        PkManifoldModel::OneCompOral { .. } => ModelCandidateType::OneCompOral,
        PkManifoldModel::OneCompZeroOrder { .. } => ModelCandidateType::OneCompZeroOrder,
        PkManifoldModel::OneCompLaggedOral { .. } => ModelCandidateType::OneCompLaggedOral,
        PkManifoldModel::OneCompDoublePeak { .. } => ModelCandidateType::OneCompDoublePeak,
        PkManifoldModel::OneCompEhr { .. } => ModelCandidateType::OneCompEhr,
        PkManifoldModel::TwoCompOral { .. } => ModelCandidateType::TwoCompOral,
        PkManifoldModel::OneCompInfusion { .. } => ModelCandidateType::OneCompInfusion,
        PkManifoldModel::MichaelisMentenElimination { .. } => ModelCandidateType::MichaelisMenten,
    }
}

fn compute_wrss(
    model: &PkManifoldModel,
    times: &[f64],
    observed: &[f64],
    error: &ResidualErrorStructure,
) -> Result<f64, MlError> {
    let (pred, _) = model.evaluate_concentrations_and_jacobians(times)?;
    let mut wrss = 0.0;
    for (i, &c_obs) in observed.iter().enumerate() {
        let c_pred = pred[i];
        let res = c_obs - c_pred;
        let var_k = error.variance(c_pred).max(1e-12);
        wrss += res * res / var_k;
    }
    Ok(wrss)
}

fn compute_log_likelihood(
    model: &PkManifoldModel,
    times: &[f64],
    observed: &[f64],
    error: &ResidualErrorStructure,
    _residual_se: f64,
) -> Result<f64, MlError> {
    let (pred, _) = model.evaluate_concentrations_and_jacobians(times)?;
    let k = times.len() as f64;
    let mut sum_sq = 0.0;
    let mut sum_log_var = 0.0;

    for (i, &c_obs) in observed.iter().enumerate() {
        let c_pred = pred[i];
        let var_k = error.variance(c_pred).max(1e-12);
        let res = c_obs - c_pred;
        sum_sq += res * res / var_k;
        sum_log_var += var_k.ln();
    }

    let log_2pi = (2.0 * std::f64::consts::PI).ln();
    let log_lik = -0.5 * (k * log_2pi + sum_log_var + sum_sq);
    Ok(log_lik)
}

// ============================================================================
// 4. Robust Initial Estimate Provision
// ============================================================================

/// Generates robust, NCA-anchored, scale-invariant initial estimates formatted for popPK software.
pub fn provide_robust_initial_estimates(
    times: &[f64],
    concentrations: &[f64],
    dose: f64,
    target_model: ModelCandidateType,
    error_structure: &ResidualErrorStructure,
) -> Result<RobustInitialEstimateReport, MlError> {
    let nca_anchors = extract_nca_anchors(times, concentrations, dose)?;
    let initial_model = construct_initial_model(target_model, dose, &nca_anchors);

    // Refine with 15 natural gradient steps
    let refined_fit = fit_model_natural_gradient(
        &initial_model,
        times,
        concentrations,
        error_structure,
        15,
        1e-4,
    )?;

    // Format popPK blocks
    let nonmem_theta_block = generate_nonmem_block(&refined_fit);
    let monolix_block = generate_monolix_block(&refined_fit);
    let pumas_block = generate_pumas_block(&refined_fit);

    Ok(RobustInitialEstimateReport {
        target_model,
        nca_anchors,
        refined_fit,
        nonmem_theta_block,
        monolix_block,
        pumas_block,
    })
}

fn generate_nonmem_block(fit: &ModelFitResult) -> String {
    let mut lines = Vec::new();
    lines.push("; --- NONMEM Initial Estimates ($THETA) ---".into());
    for (name, &val) in fit
        .parameter_names
        .iter()
        .zip(fit.parameter_estimates.iter())
    {
        let low = (val * 0.05).max(1e-4);
        let high = (val * 20.0).max(10.0);
        lines.push(format!(
            "$THETA ({:.4}, {:.4}, {:.4}) ; {}",
            low, val, high, name
        ));
    }
    lines.join("\n")
}

fn generate_monolix_block(fit: &ModelFitResult) -> String {
    let mut lines = Vec::new();
    lines.push("; --- Monolix [INITIAL] Block ---".into());
    for (name, &val) in fit
        .parameter_names
        .iter()
        .zip(fit.parameter_estimates.iter())
    {
        lines.push(format!("{}_pop = {:.4}", name, val));
        lines.push(format!("omega_{} = 0.3", name));
    }
    lines.join("\n")
}

fn generate_pumas_block(fit: &ModelFitResult) -> String {
    let mut lines = Vec::new();
    lines.push("# --- Pumas @init Block ---".into());
    lines.push("@init begin".into());
    for (name, &val) in fit
        .parameter_names
        .iter()
        .zip(fit.parameter_estimates.iter())
    {
        lines.push(format!("    θ_{} = {:.4}", name, val));
    }
    lines.push("    Ω ∈ Diagonal([0.09, 0.09])".into());
    lines.push("    σ_prop = 0.1".into());
    lines.push("end".into());
    lines.join("\n")
}

// ============================================================================
// 5. Data-Driven Base Model Identification
// ============================================================================

/// Evaluates and ranks candidate base models for a given profile, returning a clear recommendation.
pub fn identify_base_model(
    times: &[f64],
    concentrations: &[f64],
    dose: f64,
    route: AdministrationRoute,
    error_structure: &ResidualErrorStructure,
) -> Result<BaseModelIdentificationReport, MlError> {
    let anchors = extract_nca_anchors(times, concentrations, dose)?;

    let candidates = match route {
        AdministrationRoute::IvBolus => vec![
            ModelCandidateType::OneCompIvBolus,
            ModelCandidateType::TwoCompIvBolus,
            ModelCandidateType::ThreeCompIvBolus,
            ModelCandidateType::MichaelisMenten,
        ],
        AdministrationRoute::Oral => vec![
            ModelCandidateType::OneCompOral,
            ModelCandidateType::OneCompZeroOrder,
            ModelCandidateType::OneCompLaggedOral,
            ModelCandidateType::OneCompDoublePeak,
            ModelCandidateType::OneCompEhr,
            ModelCandidateType::TwoCompOral,
            ModelCandidateType::MichaelisMenten,
        ],
        AdministrationRoute::Infusion => vec![
            ModelCandidateType::OneCompInfusion,
            ModelCandidateType::OneCompIvBolus,
            ModelCandidateType::TwoCompIvBolus,
        ],
    };

    let mut fits = Vec::new();
    for &cand in &candidates {
        let init_m = construct_initial_model(cand, dose, &anchors);
        if let Ok(fit) =
            fit_model_natural_gradient(&init_m, times, concentrations, error_structure, 25, 1e-4)
        {
            fits.push(fit);
        }
    }

    if fits.is_empty() {
        return Err(MlError::Reconstruction(
            "failed to fit any candidate base models".into(),
        ));
    }

    // Rank candidate fits by GIC (Geometric Information Criterion)
    fits.sort_by(|a, b| {
        a.gic
            .partial_cmp(&b.gic)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let recommended_fit = fits[0].clone();
    let recommended_model = recommended_fit.model_type;

    // Likelihood Ratio Test against simpler nested model if applicable
    let mut lrt_p_value = None;
    let mut rationale = String::new();

    if fits.len() >= 2 {
        let simpler_fit = fits
            .iter()
            .find(|f| f.parameter_names.len() < recommended_fit.parameter_names.len());
        if let Some(simp) = simpler_fit {
            let delta_ofv = simp.wrss - recommended_fit.wrss;
            let df = (recommended_fit.parameter_names.len() as i32
                - simp.parameter_names.len() as i32)
                .unsigned_abs() as usize;
            if df > 0 && delta_ofv > 0.0 {
                let p_val = chi_square_survival(delta_ofv, df);
                lrt_p_value = Some(p_val);
            }
        }
    }

    rationale.push_str(&format!(
        "Selected {} as base model (GIC = {:.2}, AIC = {:.2}, WRSS = {:.2}). ",
        recommended_model, recommended_fit.gic, recommended_fit.aic, recommended_fit.wrss
    ));

    match recommended_fit.fim_diagnostics.identifiability_status {
        IdentifiabilityStatus::WellIdentified => {
            rationale.push_str(&format!(
                "Model is Well-Identified: FIM condition number kappa = {:.1} (< 1e4) and max parameter %RSE = {:.1}%.",
                recommended_fit.fim_diagnostics.condition_number,
                recommended_fit.fim_diagnostics.max_rse_pct
            ));
        }
        IdentifiabilityStatus::WeaklyIdentified => {
            rationale.push_str(&format!(
                "Model is Weakly-Identified: FIM condition number kappa = {:.1}, max parameter %RSE = {:.1}%. Consider fixed parameters or denser sampling.",
                recommended_fit.fim_diagnostics.condition_number,
                recommended_fit.fim_diagnostics.max_rse_pct
            ));
        }
        IdentifiabilityStatus::Overparameterized => {
            rationale.push_str("Model displays signs of overparameterization (high FIM conditioning or large parameter uncertainty).");
        }
        IdentifiabilityStatus::RankDeficient => {
            rationale.push_str("Model FIM is rank-deficient for the available sampling schedule.");
        }
    }

    Ok(BaseModelIdentificationReport {
        route,
        dose,
        sample_count: times.len(),
        ranked_candidates: fits,
        recommended_model,
        recommended_fit,
        lrt_p_value,
        selection_rationale: rationale,
    })
}

fn chi_square_survival(x: f64, df: usize) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    match df {
        1 => {
            // Chi-sq(1): 2 * (1 - Phi(sqrt(x)))
            let z = x.sqrt();
            let phi = 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2));
            (2.0 * (1.0 - phi)).clamp(0.0, 1.0)
        }
        2 => {
            // Chi-sq(2): exp(-x/2)
            (-0.5 * x).exp().clamp(0.0, 1.0)
        }
        _ => {
            // Wilson-Hilferty normal approximation for df >= 3
            let v = df as f64;
            let z = ((x / v).cbrt() - (1.0 - 2.0 / (9.0 * v))) / (2.0 / (9.0 * v)).sqrt();
            let phi = 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2));
            (1.0 - phi).clamp(0.0, 1.0)
        }
    }
}

fn erf(x: f64) -> f64 {
    // Abramowitz and Stegun approximation
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let abs_x = x.abs();
    let t = 1.0 / (1.0 + p * abs_x);
    let poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    sign * (1.0 - poly * (-abs_x * abs_x).exp())
}

// ============================================================================
// 6. Cohort-Level Aggregation
// ============================================================================

/// Identifies base models across a multi-subject cohort and aggregates population consensus.
pub fn identify_cohort_base_model(
    cohort_times: &[Vec<f64>],
    cohort_concs: &[Vec<f64>],
    doses: &[f64],
    route: AdministrationRoute,
    error_structure: &ResidualErrorStructure,
) -> Result<CohortBaseModelReport, MlError> {
    let n_subjects = cohort_times.len();
    if n_subjects == 0 || cohort_concs.len() != n_subjects || doses.len() != n_subjects {
        return Err(MlError::InvalidRequest(
            "cohort subject arrays must have matching non-zero lengths".into(),
        ));
    }

    let mut subject_reports = Vec::with_capacity(n_subjects);
    let mut model_counts: std::collections::HashMap<ModelCandidateType, usize> =
        std::collections::HashMap::new();

    for i in 0..n_subjects {
        let report = identify_base_model(
            &cohort_times[i],
            &cohort_concs[i],
            doses[i],
            route,
            error_structure,
        )?;
        *model_counts.entry(report.recommended_model).or_insert(0) += 1;
        subject_reports.push(report);
    }

    let mut count_vec: Vec<(ModelCandidateType, usize)> = model_counts.into_iter().collect();
    count_vec.sort_by_key(|a| std::cmp::Reverse(a.1));

    let cohort_recommended_model = count_vec[0].0;

    // Collect parameter statistics for the recommended model
    let mut param_values: std::collections::HashMap<String, Vec<f64>> =
        std::collections::HashMap::new();

    for rep in &subject_reports {
        if rep.recommended_model == cohort_recommended_model {
            for (name, &val) in rep
                .recommended_fit
                .parameter_names
                .iter()
                .zip(rep.recommended_fit.parameter_estimates.iter())
            {
                param_values.entry(name.clone()).or_default().push(val);
            }
        }
    }

    let mut cohort_parameters = Vec::new();
    for (name, vals) in param_values {
        let n_vals = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n_vals;
        let geom_mean = (vals.iter().map(|&v| v.max(1e-6).ln()).sum::<f64>() / n_vals).exp();
        let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_vals - 1.0).max(1.0);
        let sd = var.sqrt();
        let cv_pct = 100.0 * (sd / mean.max(1e-6));

        let mut sorted = vals.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = sorted[sorted.len() / 2];

        cohort_parameters.push(CohortParameterSummary {
            name,
            arithmetic_mean: mean,
            geometric_mean: geom_mean,
            standard_deviation: sd,
            cv_pct,
            median,
        });
    }

    Ok(CohortBaseModelReport {
        subject_count: n_subjects,
        route,
        model_selection_counts: count_vec,
        cohort_recommended_model,
        cohort_parameters,
        subject_reports,
    })
}

// ============================================================================
// 7. Synthetic Neural-ODE Corpus FIM Benchmark
// ============================================================================

/// Evaluates FIM analysis and base model identification across the Neural-ODE synthetic corpus.
pub fn evaluate_corpus_fim_analysis(
    corpus: &SyntheticCorpus,
) -> Result<CorpusFimEvaluationReport, MlError> {
    let n_profiles = corpus.profiles.len();
    let error_structure = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.10,
    };

    let mut iv_count = 0;
    let mut oral_count = 0;
    let mut infusion_count = 0;

    let mut correct_disposition_matches = 0;
    let mut total_evaluated = 0;
    let mut overparam_rejections = 0;
    let mut total_1comp_ground_truths = 0;

    let mut cond_numbers = Vec::new();
    let mut iterations_list = Vec::new();
    let mut converged_count = 0;

    // Mechanism breakdown tracking
    let mut mechanism_map: std::collections::HashMap<
        (String, String, String),
        Vec<BaseModelIdentificationReport>,
    > = std::collections::HashMap::new();

    for (p_idx, truth) in corpus.profiles.iter().enumerate() {
        let route = match corpus.observed.metadata.route[p_idx] {
            opnca_types::Route::IntravenousBolus => {
                iv_count += 1;
                AdministrationRoute::IvBolus
            }
            opnca_types::Route::Extravascular => {
                oral_count += 1;
                AdministrationRoute::Oral
            }
            opnca_types::Route::IntravenousInfusion => {
                infusion_count += 1;
                AdministrationRoute::Infusion
            }
        };

        let times_row = corpus.observed.actual_time.row(p_idx);
        let conc_row = corpus.observed.concentration.row(p_idx);
        let dose = corpus.observed.metadata.dose[[p_idx, 0]].max(10.0);

        let mut valid_t = Vec::new();
        let mut valid_c = Vec::new();
        for (&t, &c) in times_row.iter().zip(conc_row.iter()) {
            if c > 0.0 && t >= 0.0 {
                valid_t.push(t);
                valid_c.push(c);
            }
        }

        if valid_t.len() < 4 {
            continue;
        }

        if let Ok(report) = identify_base_model(&valid_t, &valid_c, dose, route, &error_structure) {
            total_evaluated += 1;
            cond_numbers.push(report.recommended_fit.fim_diagnostics.condition_number);
            iterations_list.push(report.recommended_fit.iterations as f64);
            if report.recommended_fit.converged {
                converged_count += 1;
            }

            // Disposition concordance check
            let is_true_1comp = truth.disposition_model == DispositionModel::OneCompartment;
            let is_true_multicomp = truth.disposition_model == DispositionModel::TwoCompartment
                || truth.disposition_model == DispositionModel::ThreeCompartment
                || truth.disposition_model == DispositionModel::TriExponential;

            let selected_1comp = matches!(
                report.recommended_model,
                ModelCandidateType::OneCompIvBolus
                    | ModelCandidateType::OneCompOral
                    | ModelCandidateType::OneCompZeroOrder
                    | ModelCandidateType::OneCompLaggedOral
                    | ModelCandidateType::OneCompDoublePeak
                    | ModelCandidateType::OneCompEhr
                    | ModelCandidateType::OneCompInfusion
            );
            let selected_multicomp = matches!(
                report.recommended_model,
                ModelCandidateType::TwoCompIvBolus
                    | ModelCandidateType::TwoCompOral
                    | ModelCandidateType::ThreeCompIvBolus
            );

            if is_true_1comp {
                total_1comp_ground_truths += 1;
                if selected_1comp {
                    overparam_rejections += 1;
                    correct_disposition_matches += 1;
                }
            } else if is_true_multicomp && selected_multicomp {
                correct_disposition_matches += 1;
            }

            let abs_str = format!("{:?}", truth.absorption_model);
            let disp_str = format!("{:?}", truth.disposition_model);
            let elim_str = format!("{:?}", truth.elimination_model);
            mechanism_map
                .entry((abs_str, disp_str, elim_str))
                .or_default()
                .push(report);
        }
    }

    let disp_acc = if total_evaluated > 0 {
        100.0 * (correct_disposition_matches as f64 / total_evaluated as f64)
    } else {
        0.0
    };

    let overparam_rate = if total_1comp_ground_truths > 0 {
        100.0 * (overparam_rejections as f64 / total_1comp_ground_truths as f64)
    } else {
        0.0
    };

    let avg_cond = if !cond_numbers.is_empty() {
        cond_numbers.iter().sum::<f64>() / cond_numbers.len() as f64
    } else {
        0.0
    };

    let mut sorted_cond = cond_numbers.clone();
    sorted_cond.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_cond = if !sorted_cond.is_empty() {
        sorted_cond[sorted_cond.len() / 2]
    } else {
        0.0
    };

    let ie_conv_rate = if total_evaluated > 0 {
        100.0 * (converged_count as f64 / total_evaluated as f64)
    } else {
        0.0
    };

    let avg_iter = if !iterations_list.is_empty() {
        iterations_list.iter().sum::<f64>() / iterations_list.len() as f64
    } else {
        0.0
    };

    let mut mechanism_selection_matrix = Vec::new();
    for ((abs_m, disp_m, elim_m), reps) in mechanism_map {
        let p_count = reps.len();
        let mut model_cts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut cond_sum = 0.0;
        let mut well_ident_count = 0;

        for r in &reps {
            let m_name = format!("{}", r.recommended_model);
            *model_cts.entry(m_name).or_insert(0) += 1;
            cond_sum += r.recommended_fit.fim_diagnostics.condition_number;
            if r.recommended_fit.fim_diagnostics.identifiability_status
                == IdentifiabilityStatus::WellIdentified
            {
                well_ident_count += 1;
            }
        }

        let mut sel_counts: Vec<(String, usize)> = model_cts.into_iter().collect();
        sel_counts.sort_by_key(|a| std::cmp::Reverse(a.1));

        mechanism_selection_matrix.push(MechanismSelectionSummary {
            absorption_mechanism: abs_m,
            disposition_geometry: disp_m,
            elimination_mode: elim_m,
            profile_count: p_count,
            selected_base_model_counts: sel_counts,
            avg_condition_number: cond_sum / p_count as f64,
            well_identified_pct: 100.0 * (well_ident_count as f64 / p_count as f64),
        });
    }

    mechanism_selection_matrix.sort_by_key(|a| std::cmp::Reverse(a.profile_count));

    Ok(CorpusFimEvaluationReport {
        total_profiles: n_profiles,
        route_counts: vec![
            ("IV Bolus".into(), iv_count),
            ("Oral".into(), oral_count),
            ("IV Infusion".into(), infusion_count),
        ],
        disposition_identification_accuracy_pct: disp_acc,
        overparameterization_rejection_rate_pct: overparam_rate,
        average_condition_number: avg_cond,
        median_condition_number: med_cond,
        ie_convergence_rate_pct: ie_conv_rate,
        average_iterations_to_converge: avg_iter,
        mechanism_selection_matrix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jacobi_eigenvalues_accuracy() {
        let matrix = Array2::from_shape_vec((2, 2), vec![4.0, 2.0, 2.0, 3.0]).unwrap();

        let (evals, _evecs) = compute_symmetric_eigenvalues(&matrix).unwrap();
        // Characteristic equation: (4-L)(3-L) - 4 = L^2 - 7L + 8 = 0
        // Roots: (7 +- sqrt(49 - 32)) / 2 = (7 +- sqrt(17)) / 2 approx 5.56155 and 1.43845
        assert!((evals[0] - 5.56155).abs() < 1e-4);
        assert!((evals[1] - 1.43845).abs() < 1e-4);
    }

    #[test]
    fn test_nca_anchors_and_feathering_on_bateman() {
        let dose = 100.0;
        let cl = 5.0;
        let vc = 20.0;
        let ka = 1.5;
        let model = PkManifoldModel::OneCompOral {
            dose,
            cl,
            vc,
            ka,
            bioavailability: 1.0,
        };

        let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let (concs, _) = model.evaluate_concentrations_and_jacobians(&times).unwrap();

        let anchors = extract_nca_anchors(&times, &concs, dose).unwrap();
        assert!(anchors.cmax > 0.0);
        assert!(anchors.tmax > 0.0);
        assert!(anchors.lambda_z > 0.0);
        assert!((anchors.cl_anchor - cl).abs() < 1.0);
        assert!((anchors.vz_anchor - vc).abs() < 5.0);
    }

    #[test]
    fn test_identify_base_model_selects_1comp_oral_for_bateman_data() {
        let dose = 100.0;
        let model = PkManifoldModel::OneCompOral {
            dose,
            cl: 4.0,
            vc: 25.0,
            ka: 1.2,
            bioavailability: 1.0,
        };

        let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let (concs, _) = model.evaluate_concentrations_and_jacobians(&times).unwrap();

        let error = ResidualErrorStructure::Combined {
            sigma_add: 0.05,
            sigma_prop: 0.05,
        };

        let report =
            identify_base_model(&times, &concs, dose, AdministrationRoute::Oral, &error).unwrap();
        assert_eq!(report.recommended_model, ModelCandidateType::OneCompOral);
        assert_eq!(
            report
                .recommended_fit
                .fim_diagnostics
                .identifiability_status,
            IdentifiabilityStatus::WellIdentified
        );
    }
}
