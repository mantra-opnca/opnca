//! Multi-dose local elasticity, non-proportionality onset detection, and dose-normalized ANOVA.
//!
//! Evaluates:
//! - Local elasticity profiles $\beta(D) = \frac{\Delta \ln \bar{Y}}{\Delta \ln D}$ across adjacent dose tiers.
//! - Non-proportionality onset detection (the dose tier where linear kinetics break down).
//! - Cohort-level one-way ANOVA on dose-normalized exposure ($Y / D$).

use serde::{Deserialize, Serialize};

use super::power_model::DoseObservation;

/// Summary statistics for a single dose cohort.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseCohortSummary {
    /// Nominal or actual dose amount.
    pub dose: f64,
    /// Number of subjects in this cohort.
    pub n_subjects: usize,
    /// Arithmetic mean of the raw metric value.
    pub mean_metric: f64,
    /// Geometric mean of the raw metric value.
    pub geometric_mean_metric: f64,
    /// Arithmetic mean of the dose-normalized metric ($Y / D$).
    pub mean_dose_normalized: f64,
    /// Standard deviation of the dose-normalized metric.
    pub sd_dose_normalized: f64,
    /// Coefficient of variation (% CV) of the dose-normalized metric.
    pub cv_dose_normalized: f64,
}

/// Local elasticity and power slope between two adjacent dose tiers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalElasticitySegment {
    /// Lower dose tier $D_k$.
    pub dose_start: f64,
    /// Upper dose tier $D_{k+1}$.
    pub dose_end: f64,
    /// Ratio between adjacent doses $D_{k+1} / D_k$.
    pub dose_ratio: f64,
    /// Pointwise power elasticity $\beta_k = \frac{\ln(\bar{Y}_{k+1}) - \ln(\bar{Y}_k)}{\ln(D_{k+1}) - \ln(D_k)}$.
    pub local_beta: f64,
    /// Whether local elasticity is within tolerance of 1.0 ($|\beta_k - 1.0| \le \text{tolerance}$).
    pub is_locally_proportional: bool,
}

/// Comprehensive report on dose curvature, elasticity, and cohort-level exposure normalization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseCurvatureReport {
    /// Cohort-level summary statistics.
    pub cohorts: Vec<DoseCohortSummary>,
    /// Stepwise local elasticity segments across consecutive dose tiers.
    pub elasticity_segments: Vec<LocalElasticitySegment>,
    /// One-way ANOVA F-statistic testing equality of dose-normalized means across cohorts.
    pub anova_f_stat: f64,
    /// One-way ANOVA p-value.
    pub anova_p_value: f64,
    /// Estimated dose tier where non-proportionality first manifests (if any).
    pub onset_dose_tier: Option<f64>,
}

/// Evaluates multi-dose curvature, elasticity segments, and dose-normalized ANOVA.
pub fn evaluate_dose_curvature(
    observations: &[DoseObservation],
    proportionality_tolerance: f64,
) -> Result<DoseCurvatureReport, String> {
    let valid: Vec<&DoseObservation> = observations
        .iter()
        .filter(|o| {
            o.dose.is_finite() && o.metric_value.is_finite() && o.dose > 0.0 && o.metric_value > 0.0
        })
        .collect();

    if valid.len() < 4 {
        return Err("at least 4 observations required for dose curvature analysis".into());
    }

    // Group observations by dose using bit representation for stable ordering
    let mut dose_map: std::collections::BTreeMap<u64, (f64, Vec<&DoseObservation>)> =
        std::collections::BTreeMap::new();
    for &o in &valid {
        dose_map
            .entry(o.dose.to_bits())
            .or_insert_with(|| (o.dose, Vec::new()))
            .1
            .push(o);
    }

    if dose_map.len() < 2 {
        return Err("at least 2 distinct dose cohorts required for curvature analysis".into());
    }

    let mut cohorts = Vec::new();
    let mut all_normalized_values: Vec<(usize, f64)> = Vec::new(); // (group_idx, norm_val)

    for (group_idx, &(dose, ref group_obs)) in dose_map.values().enumerate() {
        let n = group_obs.len();
        let sum_raw: f64 = group_obs.iter().map(|o| o.metric_value).sum();
        let sum_log: f64 = group_obs.iter().map(|o| o.metric_value.ln()).sum();
        let mean_raw = sum_raw / (n as f64);
        let geo_mean = (sum_log / (n as f64)).exp();

        let normalized: Vec<f64> = group_obs.iter().map(|o| o.metric_value / dose).collect();
        for &val in &normalized {
            all_normalized_values.push((group_idx, val));
        }

        let mean_norm = normalized.iter().sum::<f64>() / (n as f64);
        let var_norm = if n > 1 {
            normalized
                .iter()
                .map(|&v| (v - mean_norm).powi(2))
                .sum::<f64>()
                / ((n - 1) as f64)
        } else {
            0.0
        };
        let sd_norm = var_norm.sqrt();
        let cv_norm = if mean_norm > 1e-12 {
            (sd_norm / mean_norm) * 100.0
        } else {
            0.0
        };

        cohorts.push(DoseCohortSummary {
            dose,
            n_subjects: n,
            mean_metric: mean_raw,
            geometric_mean_metric: geo_mean,
            mean_dose_normalized: mean_norm,
            sd_dose_normalized: sd_norm,
            cv_dose_normalized: cv_norm,
        });
    }

    // Compute pairwise local elasticity across adjacent cohorts
    let mut elasticity_segments = Vec::new();
    let mut onset_dose_tier = None;

    for i in 0..(cohorts.len() - 1) {
        let c1 = &cohorts[i];
        let c2 = &cohorts[i + 1];

        let d1 = c1.dose;
        let d2 = c2.dose;
        let y1 = c1.geometric_mean_metric;
        let y2 = c2.geometric_mean_metric;

        let delta_ln_y = y2.ln() - y1.ln();
        let delta_ln_d = d2.ln() - d1.ln();

        let local_beta = if delta_ln_d.abs() > 1e-12 {
            delta_ln_y / delta_ln_d
        } else {
            1.0
        };

        let is_prop = (local_beta - 1.0).abs() <= proportionality_tolerance;
        if !is_prop && onset_dose_tier.is_none() {
            onset_dose_tier = Some(d1);
        }

        elasticity_segments.push(LocalElasticitySegment {
            dose_start: d1,
            dose_end: d2,
            dose_ratio: d2 / d1,
            local_beta,
            is_locally_proportional: is_prop,
        });
    }

    // One-way ANOVA on dose-normalized metric values across cohorts
    let k = cohorts.len() as f64;
    let n_total = all_normalized_values.len() as f64;
    let grand_mean = all_normalized_values.iter().map(|&(_, v)| v).sum::<f64>() / n_total;

    let mut ss_between = 0.0f64;
    let mut ss_within = 0.0f64;

    for c in &cohorts {
        ss_between += (c.n_subjects as f64) * (c.mean_dose_normalized - grand_mean).powi(2);
    }
    for &(grp_idx, val) in &all_normalized_values {
        let grp_mean = cohorts[grp_idx].mean_dose_normalized;
        ss_within += (val - grp_mean).powi(2);
    }

    let df_between = k - 1.0;
    let df_within = (n_total - k).max(1.0);

    let ms_between = ss_between / df_between;
    let anova_f_stat = if ss_within > 1e-12 {
        ms_between / (ss_within / df_within)
    } else if ss_between > 1e-6 {
        1e9
    } else {
        0.0
    };
    let anova_p_value = f_distribution_upper_tail(df_between, df_within, anova_f_stat);

    Ok(DoseCurvatureReport {
        cohorts,
        elasticity_segments,
        anova_f_stat,
        anova_p_value,
        onset_dose_tier,
    })
}

// ---------------------------------------------------------------------------
// Distribution helpers
// ---------------------------------------------------------------------------

fn f_distribution_upper_tail(df1: f64, df2: f64, f: f64) -> f64 {
    if !f.is_finite() || f <= 0.0 {
        return 1.0;
    }
    let y = df1 * f / (df1 * f + df2);
    1.0 - regularized_incomplete_beta(0.5 * df1, 0.5 * df2, y)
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
    fn curvature_identifies_constant_dose_normalized_metric() {
        let doses = vec![10.0, 20.0, 50.0, 100.0];
        let mut obs = Vec::new();
        for &d in &doses {
            for s in 0..4 {
                obs.push(DoseObservation {
                    subject_id: s,
                    dose: d,
                    metric_value: 3.5 * d,
                });
            }
        }

        let report = evaluate_dose_curvature(&obs, 0.05).expect("curvature evaluation succeeds");
        assert_eq!(report.cohorts.len(), 4);
        assert!(report.onset_dose_tier.is_none());
        assert!(report.anova_p_value > 0.99);
        for seg in &report.elasticity_segments {
            assert!((seg.local_beta - 1.0).abs() < 1e-10);
            assert!(seg.is_locally_proportional);
        }
    }
}
