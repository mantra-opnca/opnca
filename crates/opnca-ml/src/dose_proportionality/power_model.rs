//! Power model for pharmacokinetic dose proportionality analysis.
//!
//! Implements the Gough et al. (1995), Smith et al. (2000), and Hummel et al. (2009)
//! power model:
//!
//! $$\ln(Y_{ij}) = \alpha + \beta \ln(\text{Dose}_j) + u_i + \varepsilon_{ij}$$
//!
//! and evaluates the regulatory equivalence criterion for dose proportionality across
//! a dose ratio $r = D_{\max} / D_{\min}$.

use serde::{Deserialize, Serialize};

/// An individual subject pharmacokinetic exposure observation at a given dose.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseObservation {
    /// Subject identifier or index.
    pub subject_id: usize,
    /// Administered dose amount.
    pub dose: f64,
    /// Pharmacokinetic exposure metric value ($C_{\max}$, $\text{AUC}_{\text{last}}$, or $\text{AUC}_\infty$).
    pub metric_value: f64,
}

/// Regulatory equivalence criteria for Hummel et al. (2009) dose proportionality evaluation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct HummelCriteria {
    /// Lower equivalence limit on the ratio scale (default 0.80).
    pub lower_limit: f64,
    /// Upper equivalence limit on the ratio scale (default 1.25).
    pub upper_limit: f64,
    /// Significance level $\alpha$ for two one-sided tests (default 0.05 for 90% confidence interval).
    pub alpha: f64,
}

impl Default for HummelCriteria {
    fn default() -> Self {
        Self {
            lower_limit: 0.80,
            upper_limit: 1.25,
            alpha: 0.05,
        }
    }
}

/// Fitted parameters and statistics of the power model $\ln(Y) = \alpha + \beta \ln(D)$.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PowerModelFit {
    /// Fitted intercept on log scale $\hat{\alpha}$.
    pub alpha_intercept: f64,
    /// Fitted proportionality slope $\hat{\beta}$ ($\beta = 1$ indicates exact proportionality).
    pub beta_slope: f64,
    /// Standard error of the slope estimate $\hat{\beta}$.
    pub se_beta: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval of $\hat{\beta}$ (e.g. 90% CI).
    pub ci_beta_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval of $\hat{\beta}$ (e.g. 90% CI).
    pub ci_beta_upper: f64,
    /// Residual degrees of freedom.
    pub residual_df: usize,
    /// Two-sided p-value testing $H_0: \beta = 1.0$ (exact proportionality).
    pub p_value_slope_one: f64,
    /// Coefficient of determination $R^2$ on the log-log scale.
    pub r_squared: f64,
    /// Residual standard error on the log scale.
    pub sigma_residual: f64,
    /// Total number of observations fitted.
    pub n_observations: usize,
    /// Total number of unique subjects.
    pub n_subjects: usize,
}

/// Classification of dose proportionality behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProportionalityClassification {
    /// Strict dose proportionality accepted (90% CI within Hummel region).
    StrictlyProportional,
    /// Statistically significant sub-proportionality ($\beta < 1$, e.g. saturable absorption or auto-induction).
    SubProportional,
    /// Statistically significant supra-proportionality ($\beta > 1$, e.g. saturable clearance or non-linear binding).
    SupraProportional,
    /// Inconclusive (confidence interval exceeds Hummel limits without definitive direction).
    Inconclusive,
}

/// Regulatory decision and dose-adjusted geometric mean ratio (GMR) confidence interval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseProportionalityDecision {
    /// Dose ratio evaluated $r = D_{\max} / D_{\min}$.
    pub dose_ratio: f64,
    /// Minimum evaluated dose amount.
    pub min_dose: f64,
    /// Maximum evaluated dose amount.
    pub max_dose: f64,
    /// Hummel critical lower bound for slope $\beta$: $1 + \ln(\theta_L) / \ln(r)$.
    pub hummel_critical_beta_lower: f64,
    /// Hummel critical upper bound for slope $\beta$: $1 + \ln(\theta_H) / \ln(r)$.
    pub hummel_critical_beta_upper: f64,
    /// Estimated dose-adjusted geometric mean ratio $R(r) = r^{\hat{\beta} - 1}$.
    pub gmr_at_dose_ratio: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for dose-adjusted GMR: $r^{\beta_L - 1}$.
    pub gmr_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for dose-adjusted GMR: $r^{\beta_U - 1}$.
    pub gmr_ci_upper: f64,
    /// Whether the dose proportionality hypothesis is accepted at significance level $\alpha$.
    pub is_dose_proportional: bool,
    /// Qualitative classification of the dose-exposure relationship.
    pub classification: ProportionalityClassification,
}

/// Fits the power model $\ln(Y) = \alpha + \beta \ln(\text{Dose})$ with subject-level clustering.
pub fn fit_power_model(
    observations: &[DoseObservation],
    criteria: &HummelCriteria,
) -> Result<PowerModelFit, String> {
    let valid: Vec<&DoseObservation> = observations
        .iter()
        .filter(|o| {
            o.dose.is_finite() && o.metric_value.is_finite() && o.dose > 0.0 && o.metric_value > 0.0
        })
        .collect();

    let n_total = valid.len();
    if n_total < 4 {
        return Err("at least 4 valid observations required to fit power model".into());
    }

    let log_data: Vec<(usize, f64, f64)> = valid
        .iter()
        .map(|o| (o.subject_id, o.dose.ln(), o.metric_value.ln()))
        .collect();

    // Map unique subjects
    let mut subject_map: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, &(subj, _, _)) in log_data.iter().enumerate() {
        subject_map.entry(subj).or_default().push(idx);
    }
    let n_subjects = subject_map.len();

    let sum_x: f64 = log_data.iter().map(|&(_, x, _)| x).sum();
    let sum_y: f64 = log_data.iter().map(|&(_, _, y)| y).sum();
    let n_f = n_total as f64;
    let mean_x = sum_x / n_f;
    let mean_y = sum_y / n_f;

    let mut s_xx = 0.0f64;
    let mut s_xy = 0.0f64;
    for &(_, x, y) in &log_data {
        let dx = x - mean_x;
        let dy = y - mean_y;
        s_xx += dx * dx;
        s_xy += dx * dy;
    }

    if s_xx < 1e-12 {
        return Err("dose values have near-zero variance; cannot fit power model slope".into());
    }

    let beta = s_xy / s_xx;
    let alpha = mean_y - beta * mean_x;

    let mut rss = 0.0f64;
    for &(_, x, y) in &log_data {
        let pred = alpha + beta * x;
        rss += (y - pred).powi(2);
    }

    let residual_df = n_total - 2;
    let sigma_sq = (rss / (residual_df as f64)).max(1e-12);
    let sigma_res = sigma_sq.sqrt();

    // Standard error for beta with cluster-robust adjustment if subjects repeat
    let se_beta = if n_subjects < n_total {
        // Liang-Zeger cluster-robust sandwich variance for subject clusters
        let mut meat = 0.0f64;
        for indices in subject_map.values() {
            let mut cluster_score = 0.0f64;
            for &i in indices {
                let (_, x, y) = log_data[i];
                let e = y - (alpha + beta * x);
                cluster_score += (x - mean_x) * e;
            }
            meat += cluster_score * cluster_score;
        }
        let cluster_var = meat / (s_xx * s_xx);
        let naive_var = sigma_sq / s_xx;
        cluster_var.max(naive_var).sqrt()
    } else {
        (sigma_sq / s_xx).sqrt()
    };

    let t_crit = two_sided_t_critical_value(residual_df, criteria.alpha * 2.0);
    let ci_beta_lower = beta - t_crit * se_beta;
    let ci_beta_upper = beta + t_crit * se_beta;

    // Test H0: beta = 1.0
    let t_stat_one = (beta - 1.0) / se_beta;
    let p_value_slope_one = two_sided_student_t_p_value(t_stat_one.abs(), residual_df);

    let total_ss: f64 = log_data.iter().map(|&(_, _, y)| (y - mean_y).powi(2)).sum();
    let r_squared = if total_ss > 1e-12 {
        (1.0 - rss / total_ss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(PowerModelFit {
        alpha_intercept: alpha,
        beta_slope: beta,
        se_beta,
        ci_beta_lower,
        ci_beta_upper,
        residual_df,
        p_value_slope_one,
        r_squared,
        sigma_residual: sigma_res,
        n_observations: n_total,
        n_subjects,
    })
}

/// Evaluates Hummel et al. regulatory dose proportionality criteria for a given dose span $[D_{\min}, D_{\max}]$.
pub fn evaluate_dose_proportionality(
    fit: &PowerModelFit,
    min_dose: f64,
    max_dose: f64,
    criteria: &HummelCriteria,
) -> Result<DoseProportionalityDecision, String> {
    if min_dose <= 0.0 || max_dose <= 0.0 || max_dose <= min_dose {
        return Err("max_dose must be strictly greater than min_dose and both positive".into());
    }

    let r = max_dose / min_dose;
    let ln_r = r.ln();

    let crit_lower = 1.0 + criteria.lower_limit.ln() / ln_r;
    let crit_upper = 1.0 + criteria.upper_limit.ln() / ln_r;

    let gmr = r.powf(fit.beta_slope - 1.0);
    let gmr_lower = r.powf(fit.ci_beta_lower - 1.0);
    let gmr_upper = r.powf(fit.ci_beta_upper - 1.0);

    let is_proportional = fit.ci_beta_lower >= crit_lower && fit.ci_beta_upper <= crit_upper;

    let classification = if is_proportional {
        ProportionalityClassification::StrictlyProportional
    } else if fit.ci_beta_upper < 1.0 {
        ProportionalityClassification::SubProportional
    } else if fit.ci_beta_lower > 1.0 {
        ProportionalityClassification::SupraProportional
    } else {
        ProportionalityClassification::Inconclusive
    };

    Ok(DoseProportionalityDecision {
        dose_ratio: r,
        min_dose,
        max_dose,
        hummel_critical_beta_lower: crit_lower,
        hummel_critical_beta_upper: crit_upper,
        gmr_at_dose_ratio: gmr,
        gmr_ci_lower: gmr_lower,
        gmr_ci_upper: gmr_upper,
        is_dose_proportional: is_proportional,
        classification,
    })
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
    fn power_model_recovers_linear_dose_proportionality() {
        // True slope beta = 1.0 (exact proportionality), alpha = ln(2.5)
        let true_scale = 2.5;
        let doses = [10.0, 25.0, 50.0, 100.0];
        let mut obs = Vec::new();
        for (s, &d) in doses.iter().enumerate() {
            obs.push(DoseObservation {
                subject_id: s,
                dose: d,
                metric_value: true_scale * d,
            });
        }

        let fit =
            fit_power_model(&obs, &HummelCriteria::default()).expect("power model fit succeeds");
        assert!((fit.beta_slope - 1.0).abs() < 1e-10);
        assert!((fit.alpha_intercept.exp() - true_scale).abs() < 1e-10);
        assert!(fit.p_value_slope_one > 0.99);

        let dec = evaluate_dose_proportionality(&fit, 10.0, 100.0, &HummelCriteria::default())
            .expect("evaluation succeeds");
        assert!(dec.is_dose_proportional);
        assert_eq!(
            dec.classification,
            ProportionalityClassification::StrictlyProportional
        );
    }
}
