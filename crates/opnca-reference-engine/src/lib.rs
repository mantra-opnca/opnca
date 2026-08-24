//! The independent profile-wise Rust reference engine (spec §11.5, §12.1).
//!
//! Every metric here is computed by an ordinary `for profile in ... { ... }` loop —
//! the reference engine's whole purpose is to be the naive, obviously-correct
//! implementation the tensor engine's batch-scan formulation is checked against.
//! Nothing in this crate is shared with `opnca-tensor-engine` beyond the plain data
//! types in `opnca-types`/`opnca-policy` (CLAUDE.md's non-negotiable constraint: the
//! two engines must not share algorithm code).

pub mod exposure;
pub mod terminal;

use opnca_policy::TerminalSelectionPolicy;
use opnca_types::BatchInput;
use terminal::{
    candidates_refit, candidates_rolling, select_terminal, EligiblePoint, TerminalCandidate,
};

pub use exposure::ExposureMetrics;

/// Which suffix-enumeration strategy the reference engine uses for terminal-slope
/// candidates (spec §11.5, §12.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceTerminalMode {
    RefitEachSuffix,
    RollingSufficientStatistics,
}

#[derive(Debug, Clone, Copy)]
pub struct ReferenceEngine {
    pub terminal_mode: ReferenceTerminalMode,
}

impl ReferenceEngine {
    pub fn new(terminal_mode: ReferenceTerminalMode) -> Self {
        Self { terminal_mode }
    }
}

/// Cmax/Tmax/linear-AUC-last for one profile (spec §6.2, §5.2) — the "simple metrics"
/// this crate cross-checks against the tensor engine for the Phase 2 gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimpleMetrics {
    pub cmax: Option<f64>,
    pub tmax: Option<f64>,
    pub auc_last_linear: Option<f64>,
}

/// A selected terminal slope for one profile, or `None` if no candidate met policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalResult {
    pub lambda_z: f64,
    pub intercept: f64,
    pub n_points: usize,
    pub adjusted_r2: f64,
}

impl ReferenceEngine {
    /// Compute Cmax, Tmax, and linear-trapezoidal AUC-last for every profile in the
    /// batch, one profile at a time. Concentrations are usable only where `observed`
    /// is true and neither `missing` nor `excluded` is set (spec §3.3); BLQ handling
    /// and non-linear integration are out of Phase 2 scope (Phase 7/3 respectively).
    pub fn compute_simple_metrics(&self, batch: &BatchInput) -> Vec<SimpleMetrics> {
        let (n_profiles, n_time) = batch.concentration.dim();
        let mut results = Vec::with_capacity(n_profiles);

        for i in 0..n_profiles {
            let mut cmax: Option<f64> = None;
            let mut cmax_time: Option<f64> = None;
            let mut auc = 0.0_f64;
            let mut has_segment = false;
            let mut previous: Option<(f64, f64)> = None; // (time, concentration)

            for t in 0..n_time {
                let usable =
                    batch.observed[[i, t]] && !batch.missing[[i, t]] && !batch.excluded[[i, t]];
                if !usable {
                    continue;
                }
                let time = batch.actual_time[[i, t]];
                let conc = batch.concentration[[i, t]];

                if cmax.map(|c| conc > c).unwrap_or(true) {
                    cmax = Some(conc);
                    cmax_time = Some(time);
                }

                if let Some((prev_time, prev_conc)) = previous {
                    let width = time - prev_time;
                    auc += width * (prev_conc + conc) / 2.0;
                    has_segment = true;
                }
                previous = Some((time, conc));
            }

            results.push(SimpleMetrics {
                cmax,
                tmax: cmax_time,
                auc_last_linear: if has_segment { Some(auc) } else { None },
            });
        }
        results
    }

    /// Build this profile's eligible terminal points: usable, strictly positive
    /// concentration, in ascending time order (spec §7.1). `exclude_tmax_index`, when
    /// given, drops that raw time-axis position and everything before it.
    fn eligible_points(
        &self,
        batch: &BatchInput,
        profile: usize,
        exclude_up_to_and_including: Option<usize>,
    ) -> Vec<EligiblePoint> {
        let n_time = batch.concentration.dim().1;
        let mut points = Vec::new();
        for t in 0..n_time {
            if let Some(cutoff) = exclude_up_to_and_including {
                if t <= cutoff {
                    continue;
                }
            }
            let usable = batch.observed[[profile, t]]
                && !batch.missing[[profile, t]]
                && !batch.excluded[[profile, t]];
            let conc = batch.concentration[[profile, t]];
            if usable && conc > 0.0 {
                points.push(EligiblePoint {
                    raw_index: t,
                    time: batch.actual_time[[profile, t]],
                    log_conc: conc.ln(),
                });
            }
        }
        points
    }

    fn candidates(&self, points: &[EligiblePoint]) -> Vec<TerminalCandidate> {
        match self.terminal_mode {
            ReferenceTerminalMode::RefitEachSuffix => candidates_refit(points),
            ReferenceTerminalMode::RollingSufficientStatistics => candidates_rolling(points),
        }
    }

    /// Select a terminal slope for every profile in the batch (spec §7.4), using
    /// whichever candidate-enumeration mode this engine was constructed with. Returns
    /// `None` per profile with no eligible candidate.
    pub fn compute_terminal(
        &self,
        batch: &BatchInput,
        policy: &TerminalSelectionPolicy,
    ) -> Vec<Option<TerminalResult>> {
        let n_profiles = batch.concentration.dim().0;
        let mut results = Vec::with_capacity(n_profiles);

        for i in 0..n_profiles {
            let cmax_index = if policy.exclude_tmax {
                self.simple_metrics_cmax_index(batch, i)
            } else {
                None
            };
            let points = self.eligible_points(batch, i, cmax_index);
            let candidates = self.candidates(&points);
            let selected = select_terminal(&candidates, policy).map(|c| TerminalResult {
                lambda_z: -c.slope,
                intercept: c.intercept,
                n_points: c.n,
                adjusted_r2: c.adjusted_r2,
            });
            results.push(selected);
        }
        results
    }

    fn simple_metrics_cmax_index(&self, batch: &BatchInput, profile: usize) -> Option<usize> {
        let n_time = batch.concentration.dim().1;
        let mut best: Option<(usize, f64)> = None;
        for t in 0..n_time {
            let usable = batch.observed[[profile, t]]
                && !batch.missing[[profile, t]]
                && !batch.excluded[[profile, t]];
            if !usable {
                continue;
            }
            let conc = batch.concentration[[profile, t]];
            if best.map(|(_, c)| conc > c).unwrap_or(true) {
                best = Some((t, conc));
            }
        }
        best.map(|(idx, _)| idx)
    }
}
