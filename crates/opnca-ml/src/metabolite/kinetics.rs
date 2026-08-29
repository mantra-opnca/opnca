//! Rate-limiting kinetics and flip-flop disposition diagnostics.
//!
//! Diagnoses whether a metabolite exhibits:
//! - **Elimination-rate limited disposition**: $\lambda_{z, M} < \lambda_{z, P}$ (metabolite is eliminated slower than parent; observed terminal phase reflects true metabolite clearance).
//! - **Formation-rate limited disposition ("flip-flop kinetics")**: $\lambda_{z, M} \approx \lambda_{z, P}$ (metabolite is eliminated faster than formed; observed terminal slope mirrors parent disposition rate).

use serde::{Deserialize, Serialize};

/// Classification of metabolite kinetic rate-limiting disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RateLimitingKinetics {
    /// True metabolite disposition observable (metabolite clearance slower than formation).
    EliminationRateLimited,
    /// Formation-rate limited / flip-flop kinetics (metabolite clearance faster than formation; terminal phase governed by parent).
    FormationRateLimited,
    /// Indeterminate or conflicting rates.
    Indeterminate,
}

/// Subject-level flip-flop and terminal rate constant diagnostic result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FlipFlopDiagnostic {
    /// Parent drug terminal elimination rate constant $\lambda_{z, P}$ ($h^{-1}$).
    pub lambda_z_parent: f64,
    /// Metabolite terminal elimination rate constant $\lambda_{z, M}$ ($h^{-1}$).
    pub lambda_z_metabolite: f64,
    /// Parent drug terminal half-life $t_{1/2, P}$ ($h$).
    pub half_life_parent: f64,
    /// Metabolite terminal half-life $t_{1/2, M}$ ($h$).
    pub half_life_metabolite: f64,
    /// Relative rate constant difference $|\lambda_{z, M} - \lambda_{z, P}| / \max(\lambda_{z, M}, \lambda_{z, P})$.
    pub relative_rate_difference: f64,
    /// Diagnostic classification.
    pub rate_limiting_kinetics: RateLimitingKinetics,
}

/// Cohort-level statistical test report on parent vs metabolite terminal rate constants.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortKineticsReport {
    /// Cohort mean parent terminal rate constant $\bar{\lambda}_{z, P}$.
    pub mean_lambda_z_parent: f64,
    /// Cohort mean metabolite terminal rate constant $\bar{\lambda}_{z, M}$.
    pub mean_lambda_z_metabolite: f64,
    /// Paired t-statistic testing $H_0: \lambda_{z, M} = \lambda_{z, P}$.
    pub paired_t_statistic: f64,
    /// Two-sided p-value for paired slope equality.
    pub p_value_equality: f64,
    /// Proportion of subjects exhibiting formation-rate limited (flip-flop) kinetics.
    pub flip_flop_prevalence: f64,
    /// Number of paired profiles evaluated.
    pub n_profiles: usize,
}

/// Diagnoses single-subject metabolite rate-limiting kinetics.
pub fn diagnose_metabolite_kinetics(
    lambda_z_parent: f64,
    lambda_z_metabolite: f64,
    flip_flop_rel_tol: f64,
) -> Result<FlipFlopDiagnostic, String> {
    if !lambda_z_parent.is_finite()
        || !lambda_z_metabolite.is_finite()
        || lambda_z_parent <= 0.0
        || lambda_z_metabolite <= 0.0
    {
        return Err("rate constants must be strictly positive and finite".into());
    }

    let t_half_p = std::f64::consts::LN_2 / lambda_z_parent;
    let t_half_m = std::f64::consts::LN_2 / lambda_z_metabolite;

    let max_rate = lambda_z_parent.max(lambda_z_metabolite);
    let rel_diff = (lambda_z_metabolite - lambda_z_parent).abs() / max_rate;

    let kinetics = if rel_diff <= flip_flop_rel_tol {
        RateLimitingKinetics::FormationRateLimited
    } else if lambda_z_metabolite < lambda_z_parent {
        RateLimitingKinetics::EliminationRateLimited
    } else {
        RateLimitingKinetics::Indeterminate
    };

    Ok(FlipFlopDiagnostic {
        lambda_z_parent,
        lambda_z_metabolite,
        half_life_parent: t_half_p,
        half_life_metabolite: t_half_m,
        relative_rate_difference: rel_diff,
        rate_limiting_kinetics: kinetics,
    })
}

/// Evaluates cohort-wide paired terminal slopes to detect flip-flop kinetics prevalence.
pub fn diagnose_cohort_metabolite_kinetics(
    parent_lambdas: &[f64],
    metabolite_lambdas: &[f64],
    flip_flop_rel_tol: f64,
) -> Result<CohortKineticsReport, String> {
    let n = parent_lambdas.len();
    if n != metabolite_lambdas.len() {
        return Err("parent and metabolite lambda_z slices must have matching length".into());
    }

    let valid: Vec<(f64, f64)> = parent_lambdas
        .iter()
        .zip(metabolite_lambdas.iter())
        .filter(|(&lp, &lm)| lp.is_finite() && lm.is_finite() && lp > 0.0 && lm > 0.0)
        .map(|(&lp, &lm)| (lp, lm))
        .collect();

    let m = valid.len();
    if m < 3 {
        return Err("at least 3 valid pairs required for cohort kinetics assessment".into());
    }

    let mf = m as f64;
    let sum_p: f64 = valid.iter().map(|&(lp, _)| lp).sum();
    let sum_m: f64 = valid.iter().map(|&(_, lm)| lm).sum();
    let mean_p = sum_p / mf;
    let mean_m = sum_m / mf;

    let diffs: Vec<f64> = valid.iter().map(|&(lp, lm)| lm - lp).collect();
    let mean_diff = diffs.iter().sum::<f64>() / mf;
    let var_diff = diffs.iter().map(|&d| (d - mean_diff).powi(2)).sum::<f64>() / ((m - 1) as f64);
    let se_diff = (var_diff / mf).sqrt();

    let t_stat = if se_diff > 0.0 {
        mean_diff / se_diff
    } else {
        0.0
    };
    let df = m - 1;
    let p_val = two_sided_t_p_value(t_stat.abs(), df);

    let flip_flop_count = valid
        .iter()
        .filter(|&&(lp, lm)| {
            let max_r = lp.max(lm);
            (lm - lp).abs() / max_r <= flip_flop_rel_tol
        })
        .count();

    let prevalence = (flip_flop_count as f64) / mf;

    Ok(CohortKineticsReport {
        mean_lambda_z_parent: mean_p,
        mean_lambda_z_metabolite: mean_m,
        paired_t_statistic: t_stat,
        p_value_equality: p_val,
        flip_flop_prevalence: prevalence,
        n_profiles: m,
    })
}

// ---------------------------------------------------------------------------
// Distribution helpers
// ---------------------------------------------------------------------------

fn two_sided_t_p_value(t: f64, df: usize) -> f64 {
    if df == 0 || !t.is_finite() {
        return 1.0;
    }
    let d = df as f64;
    let x = d / (d + t * t);
    regularized_incomplete_beta(0.5 * d, 0.5, x)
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
    fn flip_flop_diagnostics_correctly_distinguishes_cases() {
        // Case 1: True metabolite disposition (metabolite lambda_z = 0.05, parent lambda_z = 0.20)
        let diag1 = diagnose_metabolite_kinetics(0.20, 0.05, 0.10).unwrap();
        assert_eq!(
            diag1.rate_limiting_kinetics,
            RateLimitingKinetics::EliminationRateLimited
        );

        // Case 2: Flip-flop kinetics (metabolite lambda_z = 0.195, parent lambda_z = 0.20)
        let diag2 = diagnose_metabolite_kinetics(0.20, 0.195, 0.10).unwrap();
        assert_eq!(
            diag2.rate_limiting_kinetics,
            RateLimitingKinetics::FormationRateLimited
        );
    }
}
