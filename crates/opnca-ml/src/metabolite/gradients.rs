//! Analytical sensitivity gradients and Jacobians for multi-analyte and unbound exposure metrics.
//!
//! Evaluates:
//! 1. $\frac{\partial \text{MPR}}{\partial C_{M, t}}$ and $\frac{\partial \text{MPR}}{\partial C_{P, t}}$ (sensitivity of metabolite-to-parent ratio w.r.t. point concentrations).
//! 2. $\frac{\partial \text{AUC}_u}{\partial K_d}$ and $\frac{\partial \text{AUC}_u}{\partial B_{\max}}$ (sensitivity of saturable unbound exposure w.r.t. protein binding affinity and capacity).

use serde::{Deserialize, Serialize};

use super::unbound::{solve_langmuir_unbound_concentration, LangmuirBindingParameters};

/// Point-level analytical gradients of Metabolite-to-Parent exposure ratio.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MprSensitivity {
    /// Analytical derivatives w.r.t. parent concentration points $\frac{\partial \text{MPR}}{\partial C_{P, t}}$.
    pub d_mpr_d_parent_conc: Vec<f64>,
    /// Analytical derivatives w.r.t. metabolite concentration points $\frac{\partial \text{MPR}}{\partial C_{M, t}}$.
    pub d_mpr_d_metabolite_conc: Vec<f64>,
}

/// Analytical parameter sensitivities of saturable unbound exposure $\text{AUC}_u$.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SaturableUnboundSensitivity {
    /// Derivative w.r.t. dissociation constant $\frac{\partial \text{AUC}_u}{\partial K_d}$.
    pub d_auc_u_d_kd: f64,
    /// Derivative w.r.t. binding capacity $\frac{\partial \text{AUC}_u}{\partial B_{\max}}$.
    pub d_auc_u_d_bmax: f64,
}

/// Computes point-level sensitivity gradients for the molecular-weight adjusted MPR.
pub fn evaluate_mpr_sensitivity(
    times: &[f64],
    parent_concs: &[f64],
    metabolite_concs: &[f64],
    parent_mw: f64,
    metabolite_mw: f64,
) -> Result<MprSensitivity, String> {
    let n = times.len();
    if n != parent_concs.len() || n != metabolite_concs.len() {
        return Err("times, parent_concs, and metabolite_concs must have identical length".into());
    }
    if n < 2 {
        return Err("at least 2 points required for trapezoidal exposure sensitivity".into());
    }
    if parent_mw <= 0.0 || metabolite_mw <= 0.0 {
        return Err("molecular weights must be strictly positive".into());
    }

    // Compute linear trapezoidal AUC weights w_t where AUC = sum(w_t * C_t)
    let mut weights = vec![0.0f64; n];
    for i in 1..n {
        let dt = times[i] - times[i - 1];
        if dt > 0.0 {
            weights[i - 1] += 0.5 * dt;
            weights[i] += 0.5 * dt;
        }
    }

    let auc_p: f64 = weights
        .iter()
        .zip(parent_concs.iter())
        .map(|(&w, &c)| w * c)
        .sum();
    let auc_m: f64 = weights
        .iter()
        .zip(metabolite_concs.iter())
        .map(|(&w, &c)| w * c)
        .sum();

    if auc_p <= 1e-12 {
        return Err("parent AUC must be strictly positive".into());
    }

    let mw_scale = parent_mw / metabolite_mw;
    let mpr = (auc_m / auc_p) * mw_scale;

    let mut d_mpr_d_cp = Vec::with_capacity(n);
    let mut d_mpr_d_cm = Vec::with_capacity(n);

    for &w in &weights {
        // d(MPR)/d(C_m,t) = (w_t * MW_scale) / AUC_p
        let d_cm = (w * mw_scale) / auc_p;
        // d(MPR)/d(C_p,t) = - (MPR / AUC_p) * w_t
        let d_cp = -(mpr / auc_p) * w;

        d_mpr_d_cm.push(d_cm);
        d_mpr_d_cp.push(d_cp);
    }

    Ok(MprSensitivity {
        d_mpr_d_parent_conc: d_mpr_d_cp,
        d_mpr_d_metabolite_conc: d_mpr_d_cm,
    })
}

/// Computes analytical parameter sensitivities of saturable unbound exposure w.r.t. Kd and Bmax.
pub fn evaluate_saturable_unbound_sensitivity(
    times: &[f64],
    total_concs: &[f64],
    params: &LangmuirBindingParameters,
) -> Result<SaturableUnboundSensitivity, String> {
    let n = times.len();
    if n != total_concs.len() {
        return Err("times and total_concs must have identical length".into());
    }
    if n < 2 {
        return Err("at least 2 points required".into());
    }
    if params.kd <= 0.0 || params.bmax <= 0.0 {
        return Err("Kd and Bmax must be strictly positive".into());
    }

    let mut weights = vec![0.0f64; n];
    for i in 1..n {
        let dt = times[i] - times[i - 1];
        if dt > 0.0 {
            weights[i - 1] += 0.5 * dt;
            weights[i] += 0.5 * dt;
        }
    }

    let mut d_auc_d_kd = 0.0f64;
    let mut d_auc_d_bmax = 0.0f64;

    for (&w, &c_tot) in weights.iter().zip(total_concs.iter()) {
        let cu = solve_langmuir_unbound_concentration(c_tot, params.kd, params.bmax);
        if cu <= 1e-15 || c_tot <= 1e-15 {
            continue;
        }

        // Implicit differentiation of F(Cu) = Cu + Bmax*Cu / (Kd + Cu) - C_tot = 0
        let denom = params.kd + cu;
        let d_f_d_cu = 1.0 + (params.bmax * params.kd) / (denom * denom);

        // d(Cu)/d(Kd) = - (dF/dKd) / (dF/dCu) = (Bmax * Cu / (Kd + Cu)^2) / (dF/dCu)
        let d_cu_d_kd = ((params.bmax * cu) / (denom * denom)) / d_f_d_cu;

        // d(Cu)/d(Bmax) = - (dF/dBmax) / (dF/dCu) = - (Cu / (Kd + Cu)) / (dF/dCu)
        let d_cu_d_bmax = -(cu / denom) / d_f_d_cu;

        d_auc_d_kd += w * d_cu_d_kd;
        d_auc_d_bmax += w * d_cu_d_bmax;
    }

    Ok(SaturableUnboundSensitivity {
        d_auc_u_d_kd: d_auc_d_kd,
        d_auc_u_d_bmax: d_auc_d_bmax,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metabolite::unbound::compute_saturable_unbound_profile;

    #[test]
    fn mpr_sensitivities_match_central_finite_differences() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0];
        let p_concs = vec![0.0, 20.0, 15.0, 8.0, 2.0];
        let m_concs = vec![0.0, 5.0, 8.0, 6.0, 3.0];
        let p_mw = 300.0;
        let m_mw = 316.0;

        let sens = evaluate_mpr_sensitivity(&times, &p_concs, &m_concs, p_mw, m_mw)
            .expect("sens succeeds");

        let h = 1e-6;
        for i in 1..times.len() {
            // Check d(MPR)/d(C_m, i)
            let mut m_hi = m_concs.clone();
            let mut m_lo = m_concs.clone();
            m_hi[i] += h;
            m_lo[i] -= h;

            let mpr_hi = compute_simple_mpr(&times, &p_concs, &m_hi, p_mw, m_mw);
            let mpr_lo = compute_simple_mpr(&times, &p_concs, &m_lo, p_mw, m_mw);
            let fd_m = (mpr_hi - mpr_lo) / (2.0 * h);

            assert!(
                (sens.d_mpr_d_metabolite_conc[i] - fd_m).abs() < 1e-8,
                "FD mismatch for dMPR/dCm at {i}"
            );

            // Check d(MPR)/d(C_p, i)
            let mut p_hi = p_concs.clone();
            let mut p_lo = p_concs.clone();
            p_hi[i] += h;
            p_lo[i] -= h;

            let mpr_p_hi = compute_simple_mpr(&times, &p_hi, &m_concs, p_mw, m_mw);
            let mpr_p_lo = compute_simple_mpr(&times, &p_lo, &m_concs, p_mw, m_mw);
            let fd_p = (mpr_p_hi - mpr_p_lo) / (2.0 * h);

            assert!(
                (sens.d_mpr_d_parent_conc[i] - fd_p).abs() < 1e-8,
                "FD mismatch for dMPR/dCp at {i}"
            );
        }
    }

    #[test]
    fn saturable_unbound_sensitivities_match_finite_differences() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0];
        let concs = vec![0.0, 50.0, 35.0, 15.0, 4.0];
        let params = LangmuirBindingParameters {
            kd: 10.0,
            bmax: 40.0,
        };

        let sens =
            evaluate_saturable_unbound_sensitivity(&times, &concs, &params).expect("sens succeeds");

        let h = 1e-5;
        // Check d(AUC_u)/d(Kd)
        let p_kd_hi = LangmuirBindingParameters {
            kd: params.kd + h,
            bmax: params.bmax,
        };
        let p_kd_lo = LangmuirBindingParameters {
            kd: params.kd - h,
            bmax: params.bmax,
        };
        let auc_hi = compute_saturable_unbound_profile(&times, &concs, &p_kd_hi)
            .unwrap()
            .unbound_auc_last;
        let auc_lo = compute_saturable_unbound_profile(&times, &concs, &p_kd_lo)
            .unwrap()
            .unbound_auc_last;
        let fd_kd = (auc_hi - auc_lo) / (2.0 * h);
        assert!((sens.d_auc_u_d_kd - fd_kd).abs() < 1e-6);

        // Check d(AUC_u)/d(Bmax)
        let p_b_hi = LangmuirBindingParameters {
            kd: params.kd,
            bmax: params.bmax + h,
        };
        let p_b_lo = LangmuirBindingParameters {
            kd: params.kd,
            bmax: params.bmax - h,
        };
        let auc_b_hi = compute_saturable_unbound_profile(&times, &concs, &p_b_hi)
            .unwrap()
            .unbound_auc_last;
        let auc_b_lo = compute_saturable_unbound_profile(&times, &concs, &p_b_lo)
            .unwrap()
            .unbound_auc_last;
        let fd_b = (auc_b_hi - auc_b_lo) / (2.0 * h);
        assert!((sens.d_auc_u_d_bmax - fd_b).abs() < 1e-6);
    }

    fn compute_simple_mpr(
        times: &[f64],
        cp: &[f64],
        cm: &[f64],
        parent_mw: f64,
        metabolite_mw: f64,
    ) -> f64 {
        let mut auc_p = 0.0;
        let mut auc_m = 0.0;
        for i in 1..times.len() {
            let dt = times[i] - times[i - 1];
            auc_p += 0.5 * dt * (cp[i - 1] + cp[i]);
            auc_m += 0.5 * dt * (cm[i - 1] + cm[i]);
        }
        (auc_m / auc_p) * (parent_mw / metabolite_mw)
    }
}
