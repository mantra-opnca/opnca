//! Metabolite-to-parent exposure ratios and formation clearance analysis.
//!
//! Evaluates molecular-weight normalized exposure ratios:
//!
//! $$\text{MPR}_{\text{AUC}} = \frac{\text{AUC}_{M} / \text{MW}_M}{\text{AUC}_{P} / \text{MW}_P}, \qquad \text{MPR}_{C_{\max}} = \frac{C_{\max, M} / \text{MW}_M}{C_{\max, P} / \text{MW}_P}$$
//!
//! and delta-method confidence intervals across subjects.

use serde::{Deserialize, Serialize};

/// Paired pharmacokinetic exposure values for parent drug and a metabolite.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParentMetabolitePair {
    /// Subject identifier.
    pub subject_id: usize,
    /// Parent drug AUC ($\text{AUC}_{\text{last}}$ or $\text{AUC}_\infty$).
    pub parent_auc: f64,
    /// Metabolite AUC.
    pub metabolite_auc: f64,
    /// Parent drug $C_{\max}$.
    pub parent_cmax: f64,
    /// Metabolite $C_{\max}$.
    pub metabolite_cmax: f64,
    /// Parent molecular weight (g/mol).
    pub parent_mw: f64,
    /// Metabolite molecular weight (g/mol).
    pub metabolite_mw: f64,
    /// Parent administered dose amount (optional, for formation clearance estimation).
    pub parent_dose: Option<f64>,
}

/// Summary report of parent-to-metabolite exposure ratios.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetaboliteRatioSummary {
    /// Geometric mean of the molecular-weight adjusted AUC ratio ($\text{MPR}_{\text{AUC}}$).
    pub geometric_mean_mpr_auc: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{\text{AUC}}$ (e.g. 90% CI).
    pub mpr_auc_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{\text{AUC}}$ (e.g. 90% CI).
    pub mpr_auc_ci_upper: f64,
    /// Geometric mean of the molecular-weight adjusted $C_{\max}$ ratio ($\text{MPR}_{C_{\max}}$).
    pub geometric_mean_mpr_cmax: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{C_{\max}}$.
    pub mpr_cmax_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{C_{\max}}$.
    pub mpr_cmax_ci_upper: f64,
    /// Apparent metabolic formation clearance $\text{CL}_{\text{form}, M}$ (if dose provided).
    pub apparent_formation_clearance: Option<f64>,
    /// Number of paired profiles evaluated.
    pub n_pairs: usize,
}

/// Computes molecular-weight adjusted metabolite-to-parent exposure ratios and confidence intervals.
pub fn compute_metabolite_ratios(
    pairs: &[ParentMetabolitePair],
    alpha: f64,
) -> Result<MetaboliteRatioSummary, String> {
    let valid: Vec<&ParentMetabolitePair> = pairs
        .iter()
        .filter(|p| {
            p.parent_auc.is_finite()
                && p.metabolite_auc.is_finite()
                && p.parent_cmax.is_finite()
                && p.metabolite_cmax.is_finite()
                && p.parent_mw.is_finite()
                && p.metabolite_mw.is_finite()
                && p.parent_auc > 0.0
                && p.metabolite_auc > 0.0
                && p.parent_cmax > 0.0
                && p.metabolite_cmax > 0.0
                && p.parent_mw > 0.0
                && p.metabolite_mw > 0.0
        })
        .collect();

    let n = valid.len();
    if n == 0 {
        return Err("no valid parent-metabolite pairs found".into());
    }

    let mut log_mpr_auc = Vec::with_capacity(n);
    let mut log_mpr_cmax = Vec::with_capacity(n);
    let mut form_clearances = Vec::new();

    for p in &valid {
        let mw_ratio = p.parent_mw / p.metabolite_mw;
        let mpr_auc = (p.metabolite_auc / p.parent_auc) * mw_ratio;
        let mpr_cmax = (p.metabolite_cmax / p.parent_cmax) * mw_ratio;

        log_mpr_auc.push(mpr_auc.ln());
        log_mpr_cmax.push(mpr_cmax.ln());

        if let Some(dose) = p.parent_dose {
            if dose > 0.0 {
                // Apparent formation clearance CL_form = (Dose_parent * MPR_AUC) / AUC_parent
                let cl_form = (dose * mpr_auc) / p.parent_auc;
                form_clearances.push(cl_form);
            }
        }
    }

    let nf = n as f64;
    let mean_log_auc = log_mpr_auc.iter().sum::<f64>() / nf;
    let mean_log_cmax = log_mpr_cmax.iter().sum::<f64>() / nf;

    let var_log_auc = if n > 1 {
        log_mpr_auc
            .iter()
            .map(|&v| (v - mean_log_auc).powi(2))
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };
    let var_log_cmax = if n > 1 {
        log_mpr_cmax
            .iter()
            .map(|&v| (v - mean_log_cmax).powi(2))
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };

    let se_log_auc = (var_log_auc / nf).sqrt();
    let se_log_cmax = (var_log_cmax / nf).sqrt();

    let t_crit = two_sided_t_critical_value(n.saturating_sub(1), alpha * 2.0);

    let gmr_auc = mean_log_auc.exp();
    let gmr_auc_lower = (mean_log_auc - t_crit * se_log_auc).exp();
    let gmr_auc_upper = (mean_log_auc + t_crit * se_log_auc).exp();

    let gmr_cmax = mean_log_cmax.exp();
    let gmr_cmax_lower = (mean_log_cmax - t_crit * se_log_cmax).exp();
    let gmr_cmax_upper = (mean_log_cmax + t_crit * se_log_cmax).exp();

    let mean_form_cl = if !form_clearances.is_empty() {
        let sum: f64 = form_clearances.iter().sum();
        Some(sum / (form_clearances.len() as f64))
    } else {
        None
    };

    Ok(MetaboliteRatioSummary {
        geometric_mean_mpr_auc: gmr_auc,
        mpr_auc_ci_lower: gmr_auc_lower,
        mpr_auc_ci_upper: gmr_auc_upper,
        geometric_mean_mpr_cmax: gmr_cmax,
        mpr_cmax_ci_lower: gmr_cmax_lower,
        mpr_cmax_ci_upper: gmr_cmax_upper,
        apparent_formation_clearance: mean_form_cl,
        n_pairs: n,
    })
}

// ---------------------------------------------------------------------------
// Distribution helpers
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
    fn metabolite_ratio_recovers_known_mpr() {
        // Parent MW = 300, Metabolite MW = 316 (hydroxylation)
        // Parent AUC = 100, Metabolite AUC = 25
        // Expected MPR = (25 / 100) * (300 / 316) = 0.25 * 0.949367 = 0.2373418
        let pair = ParentMetabolitePair {
            subject_id: 1,
            parent_auc: 100.0,
            metabolite_auc: 25.0,
            parent_cmax: 10.0,
            metabolite_cmax: 2.0,
            parent_mw: 300.0,
            metabolite_mw: 316.0,
            parent_dose: Some(100.0),
        };

        let summary = compute_metabolite_ratios(&[pair], 0.05).expect("ratio compute succeeds");
        assert!((summary.geometric_mean_mpr_auc - (25.0 / 100.0 * 300.0 / 316.0)).abs() < 1e-10);
        assert!((summary.geometric_mean_mpr_cmax - (2.0 / 10.0 * 300.0 / 316.0)).abs() < 1e-10);
    }
}
