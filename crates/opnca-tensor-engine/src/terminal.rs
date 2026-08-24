//! Phase 4's terminal-slope/extrapolation surface (spec §7, §6.3, §11.4). Every
//! candidate suffix at every raw time position is scored by one whole-batch
//! [`opnca_backend_api::FusedNcaKernels::reverse_terminal_statistics`] call plus a
//! handful of elementwise transforms and [`opnca_backend_api::TensorNcaBackend`]
//! reductions — still no `for profile in ...` loop as the execution unit (spec
//! §10.1); the only raw index loops below iterate `(profile, position)` pairs to do
//! bounded elementwise bookkeeping, the same shape as
//! `opnca-backend-ndarray`'s own indexed loops.
//!
//! # Scope decisions
//!
//! - The eligibility mask `B` (spec §7.1) is `usable & concentration > 0`, optionally
//!   excluding `Tmax` and everything before it when `TerminalSelectionPolicy.exclude_tmax`
//!   is set. Manual override masks (spec §7.6), BLQ inclusion/exclusion rules, and a
//!   restricted manual terminal window are not implemented here — later-phase surface
//!   (Phase 6/7), not silently ignored.
//! - Time-origin centering (spec §7.3) is always applied, anchored at each profile's
//!   own last *eligible* time — matching `opnca-reference-engine::terminal`'s existing
//!   unconditional `anchor()` behavior. `NumericalPolicy.time_origin_centering` is not
//!   wired up to disable it, the same "documented, not wired" pattern as Phase 3's
//!   `IntervalPolicy.out_of_support`.
//! - Spec §7.4's lexicographic candidate selection (maximize point count, then
//!   adjusted R², then earliest start) is expressed as a single composite score —
//!   `n * 4.0 + normalize(adjusted_r2)`, with the `4.0` scale chosen so any difference
//!   in point count strictly dominates the score — reduced through the existing
//!   single-key [`opnca_backend_api::TensorNcaBackend::masked_argmax_time`] primitive.
//!   That primitive's own earliest-index tie-break supplies spec §7.4's tertiary rule
//!   for free, so no new backend primitive (a "masked argmax by two keys") is needed.
//! - `TerminalSelectionPolicy.min_adjusted_r2`, `.min_half_life_span`, and
//!   `.max_auc_extrapolated_pct` are now applied here (previously a documented gap in
//!   both engines, carried forward from Phase 2/3 per CLAUDE.md — closed in this
//!   phase now that half-life/AUC∞ context exists). `.min_half_life_span` is read as
//!   spec §6.3's "number of terminal half-lives" (`terminal span / half_life`), not a
//!   raw time span.
//! - Both the observed-Clast and fitted-line-predicted-Clast variants of AUC∞/AUMC∞
//!   are computed (spec §6.3's `_obs`/`_pred` metric pairs).

use ndarray::{Array2, Zip};
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalSelectionPolicy,
};
use opnca_types::BatchInput;

use crate::TensorEngine;

/// Selected terminal slope, half-life, and extrapolation diagnostics for every
/// profile in the batch (spec §6.3, §7.4). Every `f64` field is `NaN` (and
/// `start_index` is the backend's negative sentinel) at a profile where `selected` is
/// `false` — no candidate met policy.
#[derive(Debug, Clone)]
pub struct TerminalMetricsBatch {
    pub selected: Array2<bool>,
    pub start_index: Array2<i64>,
    pub n_points: Array2<f64>,
    pub lambda_z: Array2<f64>,
    pub intercept: Array2<f64>,
    pub adjusted_r2: Array2<f64>,
    pub half_life: Array2<f64>,
    pub start_time: Array2<f64>,
    pub terminal_span: Array2<f64>,
    pub n_half_lives: Array2<f64>,
    /// AUC-last/AUMC-last/Clast/Tlast are independent of terminal selection (spec
    /// §6.2-§6.3), so these are always populated, not gathered/NaN'd by `selected`.
    pub auc_last: Array2<f64>,
    pub aumc_last: Array2<f64>,
    pub clast: Array2<f64>,
    pub tlast: Array2<f64>,
    pub auc_inf_obs: Array2<f64>,
    pub auc_inf_pred: Array2<f64>,
    pub aumc_inf_obs: Array2<f64>,
    pub aumc_inf_pred: Array2<f64>,
    pub pct_auc_extrapolated_obs: Array2<f64>,
}

impl<B> TensorEngine<B>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    /// Compute a selected terminal slope and its half-life/AUC∞/AUMC∞/extrapolation
    /// diagnostics for every profile at once (spec §7, §6.3). `integration.method`
    /// picks the AUC/AUMC basis: `Linear` uses the linear variant, anything else uses
    /// the linear-up/log-down ("hybrid") variant — the same two variants
    /// [`crate::exposure`] exposes; a standalone `LogDown` basis isn't separately
    /// materialized (mirrors that module's own documented scope decision).
    pub fn compute_terminal_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        terminal: &TerminalSelectionPolicy,
    ) -> Result<TerminalMetricsBatch, B::Error> {
        let usable = crate::usable_mask(batch);
        let (n_profiles, t) = batch.concentration.dim();

        let cmax_index = self
            .backend
            .masked_argmax_time(&batch.concentration, &usable)?;
        let eligible_base = Zip::from(&usable)
            .and(&batch.concentration)
            .map_collect(|&u, &c| u && c > 0.0);
        let eligible = if terminal.exclude_tmax {
            let after_tmax =
                Array2::from_shape_fn((n_profiles, t), |(i, j)| (j as i64) > cmax_index[[i, 0]]);
            crate::elementwise_and(&eligible_base, &after_tmax)
        } else {
            eligible_base
        };

        let log_conc = Zip::from(&batch.concentration)
            .and(&eligible)
            .map_collect(|&c, &e| if e { c.ln() } else { 0.0 });

        // Anchor: each profile's own last eligible time (spec §7.3's recommended
        // centering anchor). Reuses the same "greatest usable position index" trick
        // as `exposure::compute_exposure_metrics`'s Clast/Tlast.
        let position_index = Array2::from_shape_fn((n_profiles, t), |(_, j)| j as f64);
        let last_eligible_index = self
            .backend
            .masked_argmax_time(&position_index, &eligible)?;
        let anchor = self
            .backend
            .gather_time(&batch.actual_time, &last_eligible_index)?;
        let anchor_b = self.backend.broadcast_over_time(&anchor, t)?;
        let centered_time = crate::elementwise_sub(&batch.actual_time, &anchor_b);

        let stats =
            self.backend
                .reverse_terminal_statistics(&centered_time, &log_conc, &eligible)?;

        let qxx = Zip::from(&stats.sxx)
            .and(&stats.sx)
            .and(&stats.n)
            .map_collect(|&sxx, &sx, &n| sxx - sx * sx / n);
        let qxy = Zip::from(&stats.sxy)
            .and(&stats.sx)
            .and(&stats.sy)
            .and(&stats.n)
            .map_collect(|&sxy, &sx, &sy, &n| sxy - sx * sy / n);
        let qyy = Zip::from(&stats.syy)
            .and(&stats.sy)
            .and(&stats.n)
            .map_collect(|&syy, &sy, &n| syy - sy * sy / n);

        let slope = Zip::from(&qxy).and(&qxx).map_collect(|&xy, &xx| xy / xx);
        let intercept = Zip::from(&stats.sy)
            .and(&slope)
            .and(&stats.sx)
            .and(&stats.n)
            .map_collect(|&sy, &sl, &sx, &n| (sy - sl * sx) / n);
        let sse = Zip::from(&qyy)
            .and(&qxy)
            .and(&qxx)
            .map_collect(|&yy, &xy, &xx| yy - xy * xy / xx);
        let r2 = Zip::from(&qyy)
            .and(&sse)
            .map_collect(|&yy, &s| 1.0 - s / yy);
        let adjusted_r2 = Zip::from(&r2).and(&stats.n).map_collect(|&r, &n| {
            if n > 2.0 {
                1.0 - (1.0 - r) * (n - 1.0) / (n - 2.0)
            } else {
                f64::NAN
            }
        });
        let lambda_z = slope.map(|&s| -s);

        // Basis exposure metrics (spec §6.3's AUC∞/AUMC∞ depend on the profile's own
        // AUC-last/AUMC-last/Clast/Tlast, independent of which candidate is selected).
        let exposure = self.compute_exposure_metrics(batch, integration)?;
        let (auc_last, aumc_last) = match integration.method {
            IntegrationMethod::Linear => (exposure.auc_last_linear, exposure.aumc_last_linear),
            _ => (exposure.auc_last_hybrid, exposure.aumc_last_hybrid),
        };
        let clast = exposure.clast;
        let tlast = exposure.tlast;
        let auc_last_b = self.backend.broadcast_over_time(&auc_last, t)?;
        let aumc_last_b = self.backend.broadcast_over_time(&aumc_last, t)?;
        let clast_b = self.backend.broadcast_over_time(&clast, t)?;
        let tlast_b = self.backend.broadcast_over_time(&tlast, t)?;

        let half_life = lambda_z.map(|&l| {
            if l > 0.0 {
                std::f64::consts::LN_2 / l
            } else {
                f64::NAN
            }
        });
        // Terminal span (spec §6.3) is measured to the profile's overall last usable
        // observation (`Tlast`), not the log-slope anchor — they coincide unless the
        // very last usable point is itself ineligible (e.g. nonpositive concentration,
        // a BLQ case out of this phase's scope).
        let terminal_span = Zip::from(&tlast_b)
            .and(&batch.actual_time)
            .map_collect(|&end, &start| end - start);
        let n_half_lives = Zip::from(&terminal_span)
            .and(&half_life)
            .map_collect(|&span, &hl| if hl > 0.0 { span / hl } else { f64::NAN });

        let auc_inf_obs = Zip::from(&auc_last_b)
            .and(&clast_b)
            .and(&lambda_z)
            .map_collect(|&a, &c, &l| if l > 0.0 { a + c / l } else { f64::NAN });
        let aumc_inf_obs = Zip::from(&aumc_last_b)
            .and(&tlast_b)
            .and(&clast_b)
            .and(&lambda_z)
            .map_collect(|&m, &tl, &c, &l| {
                if l > 0.0 {
                    m + tl * c / l + c / (l * l)
                } else {
                    f64::NAN
                }
            });
        let tlast_centered = Zip::from(&tlast_b)
            .and(&anchor_b)
            .map_collect(|&tl, &a| tl - a);
        let clast_pred = Zip::from(&intercept)
            .and(&slope)
            .and(&tlast_centered)
            .map_collect(|&b0, &b1, &xc| (b0 + b1 * xc).exp());
        let auc_inf_pred = Zip::from(&auc_last_b)
            .and(&clast_pred)
            .and(&lambda_z)
            .map_collect(|&a, &c, &l| if l > 0.0 { a + c / l } else { f64::NAN });
        let aumc_inf_pred = Zip::from(&aumc_last_b)
            .and(&tlast_b)
            .and(&clast_pred)
            .and(&lambda_z)
            .map_collect(|&m, &tl, &c, &l| {
                if l > 0.0 {
                    m + tl * c / l + c / (l * l)
                } else {
                    f64::NAN
                }
            });
        let pct_auc_extrapolated_obs =
            Zip::from(&auc_inf_obs)
                .and(&auc_last_b)
                .map_collect(|&inf, &last| {
                    if inf.is_finite() && inf > 0.0 {
                        100.0 * (inf - last) / inf
                    } else {
                        f64::NAN
                    }
                });

        // Eligibility mask F (spec §7.4): a statistically valid candidate, before the
        // elimination-slope sign rule.
        let min_points = terminal.min_points as f64;
        let mut f_mask = Zip::from(&eligible)
            .and(&stats.n)
            .and(&qxx)
            .and(&qyy)
            .map_collect(|&e, &n, &xx, &yy| e && n >= min_points && xx > 0.0 && yy > 0.0);
        if let Some(min_r2) = terminal.min_adjusted_r2 {
            f_mask = Zip::from(&f_mask)
                .and(&adjusted_r2)
                .map_collect(|&f, &r| f && r >= min_r2);
        }
        if let Some(min_span) = terminal.min_half_life_span {
            f_mask = Zip::from(&f_mask)
                .and(&n_half_lives)
                .map_collect(|&f, &nh| f && nh.is_finite() && nh >= min_span);
        }
        if let Some(max_pct) = terminal.max_auc_extrapolated_pct {
            f_mask = Zip::from(&f_mask)
                .and(&pct_auc_extrapolated_obs)
                .map_collect(|&f, &p| f && p.is_finite() && p <= max_pct);
        }

        let tol = terminal.adjusted_r2_tolerance;
        let h_mask = match terminal.compatibility {
            CompatibilityMode::Pknca => {
                // Best adjusted R^2 first, computed over F *before* the
                // decaying-slope filter (spec §7.4).
                let best_f_index = self.backend.masked_argmax_time(&adjusted_r2, &f_mask)?;
                let r_star = self.backend.gather_time(&adjusted_r2, &best_f_index)?;
                let r_star_b = self.backend.broadcast_over_time(&r_star, t)?;
                Zip::from(&f_mask)
                    .and(&slope)
                    .and(&adjusted_r2)
                    .and(&r_star_b)
                    .map_collect(|&f, &s, &r, &rs| {
                        f && (!terminal.require_positive_lambda || s < 0.0) && r >= rs - tol
                    })
            }
            CompatibilityMode::SignFirst => {
                // Require a decaying slope first, then compare adjusted R^2 only
                // among those (spec §7.4).
                let signed = Zip::from(&f_mask)
                    .and(&slope)
                    .map_collect(|&f, &s| f && (!terminal.require_positive_lambda || s < 0.0));
                let best_signed_index = self.backend.masked_argmax_time(&adjusted_r2, &signed)?;
                let r_star = self.backend.gather_time(&adjusted_r2, &best_signed_index)?;
                let r_star_b = self.backend.broadcast_over_time(&r_star, t)?;
                Zip::from(&signed)
                    .and(&adjusted_r2)
                    .and(&r_star_b)
                    .map_collect(|&s, &r, &rs| s && r >= rs - tol)
            }
        };

        // Composite score for spec §7.4's lexicographic reduction (see module doc):
        // `n` dominates by a margin (4.0) larger than adjusted R^2's clamped
        // contribution range (1.0), so any point-count difference wins outright.
        let composite = Zip::from(&stats.n)
            .and(&adjusted_r2)
            .map_collect(|&n, &r| n * 4.0 + (r.clamp(-1.0, 1.0) + 1.0) / 2.0);
        let best_index = self.backend.masked_argmax_time(&composite, &h_mask)?;

        let selected = crate::index_is_valid(&best_index);
        let n_points = self.backend.gather_time(&stats.n, &best_index)?;
        let lambda_z_sel = self.backend.gather_time(&lambda_z, &best_index)?;
        let intercept_sel = self.backend.gather_time(&intercept, &best_index)?;
        let adjusted_r2_sel = self.backend.gather_time(&adjusted_r2, &best_index)?;
        let half_life_sel = self.backend.gather_time(&half_life, &best_index)?;
        let start_time_sel = self.backend.gather_time(&batch.actual_time, &best_index)?;
        let terminal_span_sel = self.backend.gather_time(&terminal_span, &best_index)?;
        let n_half_lives_sel = self.backend.gather_time(&n_half_lives, &best_index)?;
        let auc_inf_obs_sel = self.backend.gather_time(&auc_inf_obs, &best_index)?;
        let auc_inf_pred_sel = self.backend.gather_time(&auc_inf_pred, &best_index)?;
        let aumc_inf_obs_sel = self.backend.gather_time(&aumc_inf_obs, &best_index)?;
        let aumc_inf_pred_sel = self.backend.gather_time(&aumc_inf_pred, &best_index)?;
        let pct_auc_extrapolated_obs_sel = self
            .backend
            .gather_time(&pct_auc_extrapolated_obs, &best_index)?;

        Ok(TerminalMetricsBatch {
            selected,
            start_index: best_index,
            n_points,
            lambda_z: lambda_z_sel,
            intercept: intercept_sel,
            adjusted_r2: adjusted_r2_sel,
            half_life: half_life_sel,
            start_time: start_time_sel,
            terminal_span: terminal_span_sel,
            n_half_lives: n_half_lives_sel,
            auc_last,
            aumc_last,
            clast,
            tlast,
            auc_inf_obs: auc_inf_obs_sel,
            auc_inf_pred: auc_inf_pred_sel,
            aumc_inf_obs: aumc_inf_obs_sel,
            aumc_inf_pred: aumc_inf_pred_sel,
            pct_auc_extrapolated_obs: pct_auc_extrapolated_obs_sel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::{IntegrationMethod, TerminalEstimator};
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    fn batch(times: &[f64], concentrations: &[f64]) -> BatchInput {
        let n = times.len();
        let mut actual_time = Array2::<f64>::zeros((1, n));
        let mut concentration = Array2::<f64>::zeros((1, n));
        for j in 0..n {
            actual_time[[0, j]] = times[j];
            concentration[[0, j]] = concentrations[j];
        }
        BatchInput {
            concentration,
            actual_time,
            nominal_time: None,
            observed: Array2::from_elem((1, n), true),
            blq: Array2::from_elem((1, n), false),
            missing: Array2::from_elem((1, n), false),
            excluded: Array2::from_elem((1, n), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("P0".into())],
                dose: Array2::from_elem((1, 1), 100.0),
                route: vec![Route::Extravascular],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "ng/mL".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    }

    fn integration_policy() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IntegrationMethod::LogDown,
            bridge_missing: true,
            actual_time_required: true,
        }
    }

    fn terminal_policy() -> TerminalSelectionPolicy {
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        }
    }

    #[test]
    fn recovers_known_lambda_z_and_exact_auc_infinity_on_a_monoexponential_decline() {
        let lambda_true = 0.25_f64;
        let c0 = 100.0_f64;
        let times: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let concentrations: Vec<f64> = times
            .iter()
            .map(|&t| c0 * (-lambda_true * t).exp())
            .collect();
        let b = batch(&times, &concentrations);

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_terminal_metrics(&b, &integration_policy(), &terminal_policy())
            .unwrap();

        assert!(out.selected[[0, 0]]);
        assert!((out.lambda_z[[0, 0]] - lambda_true).abs() < 1e-8);
        assert_eq!(out.n_points[[0, 0]], 8.0);
        // Exact identity for a pure monoexponential over any range:
        // AUC_last + Clast/lambda = C0/lambda.
        let expected_auc_inf = c0 / lambda_true;
        assert!((out.auc_inf_obs[[0, 0]] - expected_auc_inf).abs() < 1e-6);
        let expected_half_life = std::f64::consts::LN_2 / lambda_true;
        assert!((out.half_life[[0, 0]] - expected_half_life).abs() < 1e-8);
    }

    #[test]
    fn reports_not_selected_when_no_candidate_has_a_decaying_slope() {
        // Monotonically increasing log-concentration: no eligible candidate has a
        // decaying (negative) slope.
        let b = batch(&[0.0, 1.0, 2.0, 3.0], &[1.0, 2.0, 4.0, 8.0]);
        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_terminal_metrics(&b, &integration_policy(), &terminal_policy())
            .unwrap();
        assert!(!out.selected[[0, 0]]);
        assert!(out.lambda_z[[0, 0]].is_nan());
    }

    #[test]
    fn min_adjusted_r2_filter_rejects_an_otherwise_selectable_candidate() {
        let lambda_true = 0.25_f64;
        let c0 = 100.0_f64;
        let times: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let concentrations: Vec<f64> = times
            .iter()
            .map(|&t| c0 * (-lambda_true * t).exp())
            .collect();
        let b = batch(&times, &concentrations);
        let mut policy = terminal_policy();
        policy.min_adjusted_r2 = Some(1.1); // impossible to satisfy

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_terminal_metrics(&b, &integration_policy(), &policy)
            .unwrap();
        assert!(!out.selected[[0, 0]]);
    }
}
