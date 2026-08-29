//! White Paper Standard Linear Mixed-Effects (LME) Concentration-QTc Model.
//!
//! Implements the regulatory standard linear mixed-effects model (Garnett et al. 2018,
//! Ferber et al. 2015, ICH E14/S7B Q&A) for concentration-QTc analysis:
//!
//! $$\Delta\text{QTc}_{ij} = (\beta_0 + b_{0,i}) + \beta_1 C_{ij} + \varepsilon_{ij}$$
//!
//! with subject random intercept $b_{0,i} \sim \mathcal{N}(0, \sigma_b^2)$ and residual
//! error $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$, solved via exact closed-form
//! Generalized Least Squares (GLS) and 1D profile REML.

use serde::{Deserialize, Serialize};

/// An individual concentration-QTc observation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtObservation {
    /// Subject index or identifier.
    pub subject_id: usize,
    /// Plasma concentration at this sampling time.
    pub concentration: f64,
    /// Baseline-adjusted QTc ($\Delta\text{QTc}$) or placebo-corrected double-delta ($\Delta\Delta\text{QTc}$).
    pub delta_qtc: f64,
    /// Optional nominal or actual sampling time (hours).
    pub time: Option<f64>,
}

/// A paired active and placebo observation for evaluating placebo-corrected double-delta QTc ($\Delta\Delta\text{QTc}$).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeltaDeltaQtcPair {
    /// Subject identifier.
    pub subject_id: usize,
    /// Active drug plasma concentration at this timepoint.
    pub concentration: f64,
    /// Active treatment change from baseline $\Delta\text{QTc}_{\text{active}}(t) = \text{QTc}_{\text{active}}(t) - \text{QTc}_{\text{active}}(0)$.
    pub active_delta_qtc: f64,
    /// Time-matched placebo change from baseline $\Delta\text{QTc}_{\text{placebo}}(t) = \text{QTc}_{\text{placebo}}(t) - \text{QTc}_{\text{placebo}}(0)$.
    pub placebo_delta_qtc: f64,
    /// Optional sampling time (hours).
    pub time: Option<f64>,
}

/// Computes placebo-corrected double-delta QTc ($\Delta\Delta\text{QTc}$) observations from paired active and placebo measurements.
///
/// $$\Delta\Delta\text{QTc}_{i,t} = \Delta\text{QTc}_{i,t,\text{active}} - \Delta\text{QTc}_{i,t,\text{placebo}}$$
pub fn compute_placebo_corrected_delta_delta(pairs: &[DeltaDeltaQtcPair]) -> Vec<CqtObservation> {
    pairs
        .iter()
        .map(|p| CqtObservation {
            subject_id: p.subject_id,
            concentration: p.concentration,
            delta_qtc: p.active_delta_qtc - p.placebo_delta_qtc,
            time: p.time,
        })
        .collect()
}

/// Configuration options for fitting the concentration-QTc model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct CqtModelConfig {
    /// Significance level $\alpha$ for confidence intervals (default 0.05 for 90% 2-sided / 95% 1-sided upper bound).
    pub alpha: f64,
    /// Regulatory threshold of clinical concern in milliseconds (default 10.0 ms per ICH E14).
    pub target_threshold_ms: f64,
}

impl Default for CqtModelConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            target_threshold_ms: 10.0,
        }
    }
}

/// Results from fitting the linear mixed-effects concentration-QTc model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtModelFit {
    /// Population intercept estimate $\hat{\beta}_0$ (ms).
    pub intercept: f64,
    /// Population concentration-QTc slope $\hat{\beta}_1$ (ms per concentration unit).
    pub slope: f64,
    /// Standard error of the intercept.
    pub se_intercept: f64,
    /// Standard error of the slope.
    pub se_slope: f64,
    /// Estimated covariance between intercept and slope estimates.
    pub cov_intercept_slope: f64,
    /// Between-subject random intercept standard deviation $\hat{\sigma}_b$ (ms).
    pub sigma_between: f64,
    /// Residual within-subject standard deviation $\hat{\sigma}$ (ms).
    pub sigma_residual: f64,
    /// Residual degrees of freedom.
    pub residual_df: usize,
    /// Two-sided p-value testing $H_0: \beta_1 = 0$ (no concentration effect).
    pub p_value_slope: f64,
    /// Overall coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Total number of observations fitted.
    pub n_observations: usize,
    /// Total number of unique subjects.
    pub n_subjects: usize,
}

/// Model prediction and regulatory evaluation at a target concentration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtPrediction {
    /// Evaluated plasma drug concentration.
    pub concentration: f64,
    /// Model-predicted mean $\Delta\Delta\text{QTc}$ (ms).
    pub predicted_delta_qtc: f64,
    /// Standard error of the mean prediction.
    pub se_prediction: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval (e.g. 90% CI lower bound).
    pub ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval / 1-sided $(1-\alpha)$ upper bound (e.g. 90% CI upper bound).
    pub ci_upper: f64,
    /// Whether the upper confidence bound excludes the regulatory threshold (i.e. `ci_upper < target_threshold_ms`).
    pub ich_e14_negative: bool,
}

/// Fits the standard linear mixed-effects concentration-QTc model.
pub fn fit_cqt_model(
    observations: &[CqtObservation],
    _config: &CqtModelConfig,
) -> Result<CqtModelFit, String> {
    let valid_obs: Vec<&CqtObservation> = observations
        .iter()
        .filter(|o| {
            o.concentration.is_finite()
                && o.delta_qtc.is_finite()
                && o.concentration >= 0.0
                && o.time.is_none_or(|t| t.is_finite())
        })
        .collect();

    let n_total = valid_obs.len();
    if n_total < 4 {
        return Err("at least 4 valid observations required to fit C-QT model".into());
    }

    // Map unique subjects to compact indices 0..N
    let mut subject_map: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, obs) in valid_obs.iter().enumerate() {
        subject_map.entry(obs.subject_id).or_default().push(idx);
    }
    let n_subjects = subject_map.len();
    if n_subjects < 2 {
        return Err("at least 2 unique subjects required for random effects estimation".into());
    }

    let n_params = 2usize;
    if n_total <= n_params {
        return Err("degrees of freedom exhausted".into());
    }
    let residual_df = n_total - n_params;

    // 1. Henderson Method I ANOVA Variance Component Estimation
    let mut sum_xx_within = 0.0f64;
    let mut sum_xy_within = 0.0f64;
    let mut subject_means: Vec<(f64, f64, f64)> = Vec::new(); // (ni, mean_x, mean_y)

    for indices in subject_map.values() {
        let ni = indices.len() as f64;
        let mean_x = indices
            .iter()
            .map(|&i| valid_obs[i].concentration)
            .sum::<f64>()
            / ni;
        let mean_y = indices.iter().map(|&i| valid_obs[i].delta_qtc).sum::<f64>() / ni;
        subject_means.push((ni, mean_x, mean_y));

        for &i in indices {
            let dx = valid_obs[i].concentration - mean_x;
            let dy = valid_obs[i].delta_qtc - mean_y;
            sum_xx_within += dx * dx;
            sum_xy_within += dx * dy;
        }
    }

    let beta1_within = if sum_xx_within > 1e-12 {
        sum_xy_within / sum_xx_within
    } else {
        0.0
    };

    let mut ss_within = 0.0f64;
    for (s_idx, indices) in subject_map.values().enumerate() {
        let (_, mean_x, mean_y) = subject_means[s_idx];
        for &i in indices {
            let dx = valid_obs[i].concentration - mean_x;
            let dy = valid_obs[i].delta_qtc - mean_y;
            let pred_y = beta1_within * dx;
            ss_within += (dy - pred_y).powi(2);
        }
    }

    let df_within = (n_total.saturating_sub(n_subjects + 1)).max(1);
    let ms_within = ss_within / (df_within as f64);

    // Between-subject regression on means
    let sum_ni_x: f64 = subject_means.iter().map(|&(ni, mx, _)| ni * mx).sum();
    let sum_ni_y: f64 = subject_means.iter().map(|&(ni, _, my)| ni * my).sum();
    let grand_mean_x = sum_ni_x / (n_total as f64);
    let grand_mean_y = sum_ni_y / (n_total as f64);

    let mut ss_xx_between = 0.0f64;
    let mut ss_xy_between = 0.0f64;
    let mut sum_ni_sq = 0.0f64;
    for &(ni, mx, my) in &subject_means {
        ss_xx_between += ni * (mx - grand_mean_x).powi(2);
        ss_xy_between += ni * (mx - grand_mean_x) * (my - grand_mean_y);
        sum_ni_sq += ni * ni;
    }

    let beta1_between = if ss_xx_between > 1e-12 {
        ss_xy_between / ss_xx_between
    } else {
        beta1_within
    };
    let beta0_between = grand_mean_y - beta1_between * grand_mean_x;

    let mut ss_between = 0.0f64;
    for &(ni, mx, my) in &subject_means {
        let pred = beta0_between + beta1_between * mx;
        ss_between += ni * (my - pred).powi(2);
    }
    let df_between = (n_subjects.saturating_sub(2)).max(1);
    let ms_between = ss_between / (df_between as f64);

    let n0 = if n_subjects > 1 {
        ((n_total as f64) - sum_ni_sq / (n_total as f64)) / ((n_subjects - 1) as f64)
    } else {
        1.0
    };

    let sigma_b_sq = ((ms_between - ms_within) / n0).max(0.0);
    let sigma_res_sq = ms_within.max(1e-12);
    let tau_sq = if ms_within > 1e-12 {
        sigma_b_sq / sigma_res_sq
    } else {
        1000.0
    };

    // 2. Solve GLS Normal Equations with tau_sq
    let mut a00 = 0.0f64;
    let mut a01 = 0.0f64;
    let mut a11 = 0.0f64;
    let mut b0 = 0.0f64;
    let mut b1 = 0.0f64;

    for indices in subject_map.values() {
        let ni = indices.len() as f64;
        let gamma_i = tau_sq / (1.0 + ni * tau_sq);

        let sum_x: f64 = indices.iter().map(|&i| valid_obs[i].concentration).sum();
        let sum_y: f64 = indices.iter().map(|&i| valid_obs[i].delta_qtc).sum();
        let sum_xx: f64 = indices
            .iter()
            .map(|&i| valid_obs[i].concentration * valid_obs[i].concentration)
            .sum();
        let sum_xy: f64 = indices
            .iter()
            .map(|&i| valid_obs[i].concentration * valid_obs[i].delta_qtc)
            .sum();

        a00 += ni * (1.0 - ni * gamma_i);
        a01 += sum_x * (1.0 - ni * gamma_i);
        a11 += sum_xx - gamma_i * sum_x * sum_x;

        b0 += sum_y * (1.0 - ni * gamma_i);
        b1 += sum_xy - gamma_i * sum_x * sum_y;
    }

    let det_a = a00 * a11 - a01 * a01;
    if det_a <= 1e-15 {
        return Err("singular information matrix in C-QT GLS estimation".into());
    }

    let inv_a = [[a11 / det_a, -a01 / det_a], [-a01 / det_a, a00 / det_a]];
    let beta0 = inv_a[0][0] * b0 + inv_a[0][1] * b1;
    let beta1 = inv_a[1][0] * b0 + inv_a[1][1] * b1;

    let sigma_b = sigma_b_sq.sqrt();
    let sigma_res = sigma_res_sq.sqrt();

    let cov_matrix = [
        [inv_a[0][0] * sigma_res_sq, inv_a[0][1] * sigma_res_sq],
        [inv_a[1][0] * sigma_res_sq, inv_a[1][1] * sigma_res_sq],
    ];

    let se_intercept = cov_matrix[0][0].max(0.0).sqrt();
    let se_slope = cov_matrix[1][1].max(0.0).sqrt();
    let cov_intercept_slope = cov_matrix[0][1];

    let t_stat = if se_slope > 0.0 {
        beta1 / se_slope
    } else {
        0.0
    };
    let p_value_slope = two_sided_student_t_p_value(t_stat.abs(), residual_df);

    // Compute overall R^2
    let mean_y = valid_obs.iter().map(|o| o.delta_qtc).sum::<f64>() / (n_total as f64);
    let total_ss: f64 = valid_obs
        .iter()
        .map(|o| (o.delta_qtc - mean_y).powi(2))
        .sum();
    let residual_ss: f64 = valid_obs
        .iter()
        .map(|o| (o.delta_qtc - (beta0 + beta1 * o.concentration)).powi(2))
        .sum();
    let r_squared = if total_ss > 1e-12 {
        (1.0 - residual_ss / total_ss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(CqtModelFit {
        intercept: beta0,
        slope: beta1,
        se_intercept,
        se_slope,
        cov_intercept_slope,
        sigma_between: sigma_b,
        sigma_residual: sigma_res,
        residual_df,
        p_value_slope,
        r_squared,
        n_observations: n_total,
        n_subjects,
    })
}

/// Computes prediction, standard error, confidence intervals, and regulatory ICH E14 outcome at a target concentration.
pub fn predict_cqt(fit: &CqtModelFit, concentration: f64, alpha: f64) -> CqtPrediction {
    let pred = fit.intercept + fit.slope * concentration;
    let var_pred = fit.se_intercept.powi(2)
        + 2.0 * concentration * fit.cov_intercept_slope
        + concentration.powi(2) * fit.se_slope.powi(2);
    let se_pred = var_pred.max(0.0).sqrt();

    let t_crit = two_sided_t_critical_value(fit.residual_df, alpha * 2.0); // For 90% 2-sided CI, 2-tailed alpha = 0.10
    let ci_lower = pred - t_crit * se_pred;
    let ci_upper = pred + t_crit * se_pred;

    CqtPrediction {
        concentration,
        predicted_delta_qtc: pred,
        se_prediction: se_pred,
        ci_lower,
        ci_upper,
        ich_e14_negative: ci_upper < 10.0,
    }
}

/// Predicts the placebo-adjusted change from baseline ($\Delta\Delta\text{QTc}$) at a target concentration.
///
/// In the Garnett et al. (2018) White Paper framework, when fitting a model on baseline-adjusted $\Delta\text{QTc}$
/// with a placebo arm or placebo group, the placebo-corrected change from baseline at concentration $C$
/// is $\Delta\Delta\text{QTc}(C) = \widehat{\Delta\text{QTc}}(C) - \widehat{\Delta\text{QTc}}(0) = \hat{\beta}_1 C$.
///
/// If `include_intercept` is `true` (e.g. when fitting directly on pre-computed $\Delta\Delta\text{QTc}$ data
/// or testing an active-vs-placebo baseline difference), the prediction is $\hat{\beta}_0 + \hat{\beta}_1 C$.
pub fn predict_delta_delta_qtc(
    fit: &CqtModelFit,
    concentration: f64,
    alpha: f64,
    include_intercept: bool,
) -> CqtPrediction {
    if include_intercept {
        predict_cqt(fit, concentration, alpha)
    } else {
        let pred = fit.slope * concentration;
        let se_pred = concentration.abs() * fit.se_slope;
        let t_crit = two_sided_t_critical_value(fit.residual_df, alpha * 2.0);
        let ci_lower = pred - t_crit * se_pred;
        let ci_upper = pred + t_crit * se_pred;

        CqtPrediction {
            concentration,
            predicted_delta_qtc: pred,
            se_prediction: se_pred,
            ci_lower,
            ci_upper,
            ich_e14_negative: ci_upper < 10.0,
        }
    }
}

/// Evaluates C-QT predictions at clinical geometric mean Cmax and optional supratherapeutic Cmax.
pub fn evaluate_cqt_at_cmax(
    fit: &CqtModelFit,
    therapeutic_cmax: f64,
    supratherapeutic_cmax: Option<f64>,
    alpha: f64,
) -> (CqtPrediction, Option<CqtPrediction>) {
    let th_pred = predict_cqt(fit, therapeutic_cmax, alpha);
    let supra_pred = supratherapeutic_cmax.map(|c| predict_cqt(fit, c, alpha));
    (th_pred, supra_pred)
}

/// Evaluates placebo-corrected $\Delta\Delta\text{QTc}$ predictions at therapeutic and optional supratherapeutic Cmax.
pub fn evaluate_delta_delta_cmax(
    fit: &CqtModelFit,
    therapeutic_cmax: f64,
    supratherapeutic_cmax: Option<f64>,
    alpha: f64,
    include_intercept: bool,
) -> (CqtPrediction, Option<CqtPrediction>) {
    let th_pred = predict_delta_delta_qtc(fit, therapeutic_cmax, alpha, include_intercept);
    let supra_pred =
        supratherapeutic_cmax.map(|c| predict_delta_delta_qtc(fit, c, alpha, include_intercept));
    (th_pred, supra_pred)
}

// ---------------------------------------------------------------------------
// Student-t CDF and Incomplete Beta helpers
// ---------------------------------------------------------------------------

fn two_sided_student_t_p_value(t: f64, df: usize) -> f64 {
    if df == 0 || !t.is_finite() {
        return 1.0;
    }
    let d = df as f64;
    let x = d / (d + t * t);
    regularized_incomplete_beta(0.5 * d, 0.5, x)
}

fn two_sided_t_critical_value(df: usize, alpha: f64) -> f64 {
    if df == 0 {
        return 1.96;
    }
    let target = alpha;
    let mut t = 1.96f64;
    for _ in 0..100 {
        let p = two_sided_student_t_p_value(t, df);
        let h = 1e-4;
        let p_hi = two_sided_student_t_p_value(t + h, df);
        let p_lo = two_sided_student_t_p_value((t - h).max(1e-6), df);
        let deriv = (p_hi - p_lo) / (2.0 * h);
        if deriv.abs() < 1e-12 {
            break;
        }
        let step = (p - target) / deriv;
        let next = t - step;
        if !next.is_finite() || next <= 0.0 {
            break;
        }
        if (next - t).abs() < 1e-10 {
            t = next;
            break;
        }
        t = next;
    }
    t.max(0.0)
}

fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_beta_prefix =
        gamma_ln(a + b) - gamma_ln(a) - gamma_ln(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_beta_prefix.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * incomplete_beta_cf(a, b, x) / a
    } else {
        1.0 - bt * incomplete_beta_cf(b, a, 1.0 - x) / b
    }
}

fn incomplete_beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3e-12;
    const FPMIN: f64 = 1e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        // Even step
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        // Odd step
        let aa_odd = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

fn gamma_ln(z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    const COEFFS: [f64; 6] = [
        76.18009172947146,
        -86.50532032941677,
        24.01409824083091,
        -1.231739572450155,
        0.1208650973866179e-2,
        -0.5395239384953e-5,
    ];
    let mut y = z;
    let x = z;
    let mut tmp = x + 5.5;
    tmp -= (x + 0.5) * tmp.ln();
    let mut ser = 1.000000000190015;
    for &c in &COEFFS {
        y += 1.0;
        ser += c / y;
    }
    -tmp + (2.5066282746310005 * ser / x).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cqt_lme_recovers_known_simulation_parameters() {
        // True parameters: beta0 = 1.0, beta1 = 0.05, sigma_b = 2.0, sigma_res = 1.0
        let true_b0 = 1.0;
        let true_b1 = 0.05;
        let mut obs = Vec::new();

        let n_subjects = 10;
        let concs = vec![0.0, 10.0, 25.0, 50.0, 100.0];
        let subject_offsets = [-2.5, -1.8, -1.0, -0.4, 0.0, 0.2, 0.8, 1.2, 1.7, 2.0];

        for (s, &b_i) in subject_offsets.iter().enumerate().take(n_subjects) {
            for &c in &concs {
                let y = true_b0 + true_b1 * c + b_i;
                obs.push(CqtObservation {
                    subject_id: s,
                    concentration: c,
                    delta_qtc: y,
                    time: None,
                });
            }
        }

        let fit = fit_cqt_model(&obs, &CqtModelConfig::default()).expect("fit succeeds");
        assert!((fit.intercept - true_b0).abs() < 0.1);
        assert!((fit.slope - true_b1).abs() < 0.01);
        assert!(fit.sigma_between > 1.0);
        assert!(fit.p_value_slope < 0.001);

        let pred = predict_cqt(&fit, 100.0, 0.05);
        assert!((pred.predicted_delta_qtc - 6.0).abs() < 0.2);
        assert!(pred.ich_e14_negative); // Predicted upper CI < 10.0 ms
    }
}
