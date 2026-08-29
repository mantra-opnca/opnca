//! Diagnostic and linearity assessment tools for concentration-QTc modeling.
//!
//! Provides statistical tests for:
//! 1. **Linearity vs Curvature**: $F$-test comparing linear vs quadratic concentration models.
//! 2. **Hysteresis Screening**: Evaluating pre-$T_{\max}$ vs post-$T_{\max}$ residual asymmetry to detect delayed equilibration.
//! 3. **Baseline Rate Correction Adequacy**: Checking whether baseline QTc remains correlated with heart rate (RR interval).

use serde::{Deserialize, Serialize};

use super::model::{CqtModelFit, CqtObservation};

/// Report of statistical linearity and diagnostic screening for C-QT data.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtDiagnosticsReport {
    /// Linearity test comparing linear vs quadratic models.
    pub linearity: LinearityTestResult,
    /// Hysteresis screening result (if time information is present).
    pub hysteresis: Option<HysteresisTestResult>,
    /// Baseline QTc vs RR independence assessment (if baseline data provided).
    pub baseline_correction: Option<BaselineCorrectionCheckResult>,
}

/// Result of testing linearity vs quadratic curvature in the concentration-QTc relationship.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LinearityTestResult {
    /// Linear model residual sum of squares ($RSS_{\text{linear}}$).
    pub rss_linear: f64,
    /// Quadratic model residual sum of squares ($RSS_{\text{quadratic}}$).
    pub rss_quadratic: f64,
    /// Estimated quadratic coefficient $\hat{\beta}_2$.
    pub quadratic_coefficient: f64,
    /// $F$-test statistic testing $H_0: \beta_2 = 0$.
    pub f_statistic: f64,
    /// $p$-value for the quadratic model improvement.
    pub p_value_curvature: f64,
    /// Whether the relationship is adequately described by a linear model ($p > 0.05$).
    pub is_linear: bool,
}

/// Result of screening for kinetic/pharmacodynamic hysteresis across absorption vs elimination phases.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HysteresisTestResult {
    /// Mean model residual during the absorption phase ($t \le T_{\max}$).
    pub mean_residual_absorption: f64,
    /// Mean model residual during the post-peak elimination phase ($t > T_{\max}$).
    pub mean_residual_elimination: f64,
    /// Difference in mean residuals (absorption minus elimination).
    pub residual_shift: f64,
    /// $t$-statistic testing for significant phase asymmetry.
    pub t_statistic: f64,
    /// $p$-value for hysteresis asymmetry.
    pub p_value: f64,
    /// Whether significant hysteresis / delay is detected ($p < 0.05$).
    pub hysteresis_detected: bool,
}

/// Result of evaluating the independence of baseline QTc from heart rate (RR interval).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BaselineCorrectionCheckResult {
    /// Slope of baseline QTc vs RR interval.
    pub slope_qtc_vs_rr: f64,
    /// Standard error of the slope.
    pub se_slope: f64,
    /// $p$-value testing $H_0: \text{slope} = 0$.
    pub p_value: f64,
    /// Whether rate correction adequately abolished heart-rate dependence ($p > 0.05$).
    pub adequate_rate_correction: bool,
}

/// Evaluates full concentration-QTc diagnostics.
pub fn evaluate_cqt_diagnostics(
    observations: &[CqtObservation],
    fit: &CqtModelFit,
    baseline_qtc_ms: Option<&[f64]>,
    baseline_rr_ms: Option<&[f64]>,
) -> Result<CqtDiagnosticsReport, String> {
    let linearity = test_cqt_linearity(observations)?;
    let hysteresis = screen_cqt_hysteresis(observations, fit);
    let baseline_correction = match (baseline_qtc_ms, baseline_rr_ms) {
        (Some(qtc), Some(rr)) => Some(check_baseline_rate_correction(qtc, rr)?),
        _ => None,
    };

    Ok(CqtDiagnosticsReport {
        linearity,
        hysteresis,
        baseline_correction,
    })
}

/// Tests whether the concentration-QTc relationship exhibits significant quadratic curvature.
pub fn test_cqt_linearity(observations: &[CqtObservation]) -> Result<LinearityTestResult, String> {
    let valid: Vec<(f64, f64)> = observations
        .iter()
        .filter(|o| {
            o.concentration.is_finite() && o.delta_qtc.is_finite() && o.concentration >= 0.0
        })
        .map(|o| (o.concentration, o.delta_qtc))
        .collect();

    let n = valid.len();
    if n < 5 {
        return Err("at least 5 observations required to test linearity vs quadratic".into());
    }

    // Fit linear model y = a0 + a1 * x
    let sum_x: f64 = valid.iter().map(|&(x, _)| x).sum();
    let sum_y: f64 = valid.iter().map(|&(_, y)| y).sum();
    let sum_xx: f64 = valid.iter().map(|&(x, _)| x * x).sum();
    let sum_xy: f64 = valid.iter().map(|&(x, y)| x * y).sum();
    let nf = n as f64;

    let det_lin = nf * sum_xx - sum_x * sum_x;
    if det_lin <= 1e-12 {
        return Err("near-zero concentration variance in linearity test".into());
    }
    let a0 = (sum_y * sum_xx - sum_x * sum_xy) / det_lin;
    let a1 = (nf * sum_xy - sum_x * sum_y) / det_lin;

    let rss_linear: f64 = valid
        .iter()
        .map(|&(x, y)| (y - (a0 + a1 * x)).powi(2))
        .sum();

    // Fit quadratic model y = b0 + b1 * x + b2 * x^2
    // Normal equations X'X beta = X'y for 3x3 system
    let sum_x3: f64 = valid.iter().map(|&(x, _)| x.powi(3)).sum();
    let sum_x4: f64 = valid.iter().map(|&(x, _)| x.powi(4)).sum();
    let sum_x2y: f64 = valid.iter().map(|&(x, y)| x * x * y).sum();

    let mat = [
        [nf, sum_x, sum_xx],
        [sum_x, sum_xx, sum_x3],
        [sum_xx, sum_x3, sum_x4],
    ];
    let rhs = [sum_y, sum_xy, sum_x2y];

    let quad_params = solve_3x3_linear_system(mat, rhs)?;
    let b0 = quad_params[0];
    let b1 = quad_params[1];
    let b2 = quad_params[2];

    let rss_quad: f64 = valid
        .iter()
        .map(|&(x, y)| (y - (b0 + b1 * x + b2 * x * x)).powi(2))
        .sum();

    let df_num = 1.0f64;
    let df_den = (n - 3) as f64;
    let delta_rss = (rss_linear - rss_quad).max(0.0);
    let f_stat = if rss_quad > 1e-12 {
        (delta_rss / df_num) / (rss_quad / df_den)
    } else if delta_rss > 1e-6 {
        1e9
    } else {
        0.0
    };

    let p_value_curvature = f_distribution_upper_tail(df_num, df_den, f_stat);
    let is_linear = p_value_curvature >= 0.05;

    Ok(LinearityTestResult {
        rss_linear,
        rss_quadratic: rss_quad,
        quadratic_coefficient: b2,
        f_statistic: f_stat,
        p_value_curvature,
        is_linear,
    })
}

/// Screens for hysteresis asymmetry between absorption and post-peak elimination phases.
pub fn screen_cqt_hysteresis(
    observations: &[CqtObservation],
    fit: &CqtModelFit,
) -> Option<HysteresisTestResult> {
    // Check if at least some observations carry time
    let valid: Vec<(&CqtObservation, f64)> = observations
        .iter()
        .filter_map(|o| o.time.map(|t| (o, t)))
        .filter(|(o, _)| o.concentration.is_finite() && o.delta_qtc.is_finite())
        .collect();

    if valid.len() < 6 {
        return None;
    }

    // Find Tmax (time of maximum observed concentration)
    let mut max_c = f64::NEG_INFINITY;
    let mut tmax = 0.0;
    for (o, t) in &valid {
        if o.concentration > max_c {
            max_c = o.concentration;
            tmax = *t;
        }
    }

    let mut res_abs = Vec::new();
    let mut res_elim = Vec::new();

    for (o, t) in &valid {
        let pred = fit.intercept + fit.slope * o.concentration;
        let residual = o.delta_qtc - pred;
        if *t <= tmax {
            res_abs.push(residual);
        } else {
            res_elim.push(residual);
        }
    }

    if res_abs.len() < 2 || res_elim.len() < 2 {
        return None;
    }

    let n1 = res_abs.len() as f64;
    let n2 = res_elim.len() as f64;
    let mean1: f64 = res_abs.iter().sum::<f64>() / n1;
    let mean2: f64 = res_elim.iter().sum::<f64>() / n2;
    let var1: f64 = res_abs.iter().map(|&r| (r - mean1).powi(2)).sum::<f64>() / (n1 - 1.0);
    let var2: f64 = res_elim.iter().map(|&r| (r - mean2).powi(2)).sum::<f64>() / (n2 - 1.0);

    let se_diff = (var1 / n1 + var2 / n2).sqrt();
    if se_diff < 1e-12 {
        return None;
    }

    let t_stat = (mean1 - mean2) / se_diff;
    let df = ((var1 / n1 + var2 / n2).powi(2)
        / ((var1 / n1).powi(2) / (n1 - 1.0) + (var2 / n2).powi(2) / (n2 - 1.0)))
        .round() as usize;

    let p_val = two_sided_t_p_value(t_stat.abs(), df.max(1));

    Some(HysteresisTestResult {
        mean_residual_absorption: mean1,
        mean_residual_elimination: mean2,
        residual_shift: mean1 - mean2,
        t_statistic: t_stat,
        p_value: p_val,
        hysteresis_detected: p_val < 0.05,
    })
}

/// Checks whether drug-free baseline QTc has zero correlation with RR interval (heart rate).
pub fn check_baseline_rate_correction(
    baseline_qtc_ms: &[f64],
    baseline_rr_ms: &[f64],
) -> Result<BaselineCorrectionCheckResult, String> {
    let n = baseline_qtc_ms.len();
    if n != baseline_rr_ms.len() {
        return Err("baseline QTc and RR arrays must have matching length".into());
    }
    let valid: Vec<(f64, f64)> = baseline_qtc_ms
        .iter()
        .zip(baseline_rr_ms.iter())
        .filter(|(&qtc, &rr)| qtc.is_finite() && rr.is_finite() && qtc > 0.0 && rr > 0.0)
        .map(|(&qtc, &rr)| (rr, qtc))
        .collect();

    let m = valid.len();
    if m < 4 {
        return Err("at least 4 valid baseline pairs required for check".into());
    }

    let mf = m as f64;
    let sum_x: f64 = valid.iter().map(|&(x, _)| x).sum();
    let sum_y: f64 = valid.iter().map(|&(_, y)| y).sum();
    let sum_xx: f64 = valid.iter().map(|&(x, _)| x * x).sum();
    let sum_xy: f64 = valid.iter().map(|&(x, y)| x * y).sum();

    let s_xx = sum_xx - sum_x * sum_x / mf;
    let s_xy = sum_xy - sum_x * sum_y / mf;

    if s_xx < 1e-12 {
        return Err("baseline RR variance near zero".into());
    }

    let slope = s_xy / s_xx;
    let intercept = (sum_y - slope * sum_x) / mf;

    let res_ss: f64 = valid
        .iter()
        .map(|&(x, y)| (y - (intercept + slope * x)).powi(2))
        .sum();
    let df = m - 2;
    let se_slope = (res_ss / (df as f64 * s_xx)).sqrt();

    let t_stat = if se_slope > 0.0 {
        slope / se_slope
    } else {
        0.0
    };
    let p_val = two_sided_t_p_value(t_stat.abs(), df);

    Ok(BaselineCorrectionCheckResult {
        slope_qtc_vs_rr: slope,
        se_slope,
        p_value: p_val,
        adequate_rate_correction: p_val >= 0.05,
    })
}

// ---------------------------------------------------------------------------
// Matrix and Distribution Math
// ---------------------------------------------------------------------------

#[allow(clippy::needless_range_loop)]
fn solve_3x3_linear_system(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], String> {
    for k in 0..3 {
        let mut max_row = k;
        let mut max_val = a[k][k].abs();
        for i in (k + 1)..3 {
            if a[i][k].abs() > max_val {
                max_val = a[i][k].abs();
                max_row = i;
            }
        }
        if max_val < 1e-14 {
            return Err("singular 3x3 normal matrix in polynomial fit".into());
        }
        if max_row != k {
            a.swap(k, max_row);
            b.swap(k, max_row);
        }

        let piv = a[k][k];
        for j in k..3 {
            a[k][j] /= piv;
        }
        b[k] /= piv;

        for i in 0..3 {
            if i != k {
                let factor = a[i][k];
                for j in k..3 {
                    a[i][j] -= factor * a[k][j];
                }
                b[i] -= factor * b[k];
            }
        }
    }
    Ok(b)
}

fn f_distribution_upper_tail(df1: f64, df2: f64, f: f64) -> f64 {
    if !f.is_finite() || f <= 0.0 {
        return 1.0;
    }
    let y = df1 * f / (df1 * f + df2);
    1.0 - regularized_incomplete_beta(0.5 * df1, 0.5 * df2, y)
}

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
    fn linearity_test_correctly_identifies_linear_and_quadratic_data() {
        // 1. Pure linear data
        let linear_obs: Vec<CqtObservation> = (0..10)
            .map(|i| {
                let c = (i as f64) * 10.0;
                CqtObservation {
                    subject_id: i % 2,
                    concentration: c,
                    delta_qtc: 2.0 + 0.08 * c,
                    time: None,
                }
            })
            .collect();
        let res_lin = test_cqt_linearity(&linear_obs).expect("linearity test succeeds");
        assert!(res_lin.is_linear);
        assert!(res_lin.p_value_curvature > 0.10);

        // 2. Strongly quadratic data
        let quad_obs: Vec<CqtObservation> = (0..10)
            .map(|i| {
                let c = (i as f64) * 10.0;
                CqtObservation {
                    subject_id: i % 2,
                    concentration: c,
                    delta_qtc: 2.0 + 0.08 * c + 0.005 * c * c,
                    time: None,
                }
            })
            .collect();
        let res_quad = test_cqt_linearity(&quad_obs).expect("linearity test succeeds");
        assert!(!res_quad.is_linear);
        assert!(res_quad.p_value_curvature < 0.01);
    }
}
