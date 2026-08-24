//! Terminal-slope candidate construction and selection (spec §7), implemented as an
//! ordinary per-profile Rust loop — this crate's entire reason to exist (spec §11.5:
//! "The reference engine is explicitly allowed to iterate over profiles; that is its
//! purpose.").
//!
//! Two independent ways to build the same candidate set are provided, matching spec
//! §12.3's first two benchmark conditions:
//!
//! - [`candidates_refit`]: naive mode — every suffix is refit from scratch,
//!   `O(m^2)` work per profile for `m` eligible points (spec §7.5).
//! - [`candidates_rolling`]: optimized mode — one backward pass accumulates the six
//!   reverse sufficient statistics incrementally, `O(m)` work per profile (spec §7.2,
//!   §7.5), still as a profile-wise Rust loop rather than a tensor-wide scan.
//!
//! They must select the same terminal candidate (up to floating-point tolerance),
//! since they compute the same mathematics by different means — that agreement is
//! this crate's own internal differential test.

use opnca_policy::{CompatibilityMode, TerminalSelectionPolicy};

/// One evaluated terminal-suffix candidate: eligible-list positions `[start, m)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalCandidate {
    /// Index into the eligible-point list (not the raw time axis) where this suffix
    /// starts.
    pub start: usize,
    pub n: usize,
    /// OLS slope of `log(concentration)` on actual time.
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
    pub adjusted_r2: f64,
}

/// One eligible terminal-phase point: actual time and log-concentration, plus which
/// raw time-axis position it came from (for diagnostics).
#[derive(Debug, Clone, Copy)]
pub struct EligiblePoint {
    pub raw_index: usize,
    pub time: f64,
    pub log_conc: f64,
}

/// Ordinary least squares from the six sufficient statistics (spec §7.2). Shared
/// between the two reference-engine modes — sharing this arithmetic is fine; what must
/// stay independent is the reference engine's algorithm versus the tensor engine's,
/// not the two reference modes' shared least-squares formula.
fn ols_from_sufficient_stats(
    n: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
) -> Option<(f64, f64, f64, f64)> {
    let qxx = sxx - sx * sx / n;
    let qxy = sxy - sx * sy / n;
    let qyy = syy - sy * sy / n;
    // Explicit NaN check alongside `<= 0.0`: a bare `!(x > 0.0)` also rejects NaN but
    // reads as a double negative to clippy's `neg_cmp_op_on_partial_ord` lint.
    if qxx.is_nan() || qxx <= 0.0 || qyy.is_nan() || qyy <= 0.0 {
        return None;
    }
    let slope = qxy / qxx;
    let intercept = (sy - slope * sx) / n;
    let sse = qyy - qxy * qxy / qxx;
    let r2 = 1.0 - sse / qyy;
    let adjusted_r2 = if n > 2.0 {
        1.0 - (1.0 - r2) * (n - 1.0) / (n - 2.0)
    } else {
        f64::NAN
    };
    Some((slope, intercept, r2, adjusted_r2))
}

/// Time-origin centering anchor (spec §7.3): the last eligible time, so accumulated
/// sums stay well-conditioned even for large absolute timestamps.
fn anchor(points: &[EligiblePoint]) -> f64 {
    points.last().map(|p| p.time).unwrap_or(0.0)
}

/// Naive mode: refit every suffix of length >= 3 from scratch (spec §7.5's
/// `O(m^2)` reference workload).
pub fn candidates_refit(points: &[EligiblePoint]) -> Vec<TerminalCandidate> {
    let m = points.len();
    let t0 = anchor(points);
    let mut out = Vec::new();
    for start in 0..m {
        let n = m - start;
        if n < 3 {
            continue;
        }
        let (mut sx, mut sy, mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for p in &points[start..] {
            let x = p.time - t0;
            let y = p.log_conc;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            syy += y * y;
        }
        if let Some((slope, intercept, r2, adjusted_r2)) =
            ols_from_sufficient_stats(n as f64, sx, sy, sxx, sxy, syy)
        {
            out.push(TerminalCandidate {
                start,
                n,
                slope,
                intercept,
                r2,
                adjusted_r2,
            });
        }
    }
    out
}

/// Optimized mode: one backward pass, accumulating sufficient statistics
/// incrementally (spec §7.2, §7.5's `O(m)` reference workload) — still a profile-wise
/// Rust loop, not a tensor-wide scan; the tensor engine's own reverse-scan version is
/// Phase 4 scope.
pub fn candidates_rolling(points: &[EligiblePoint]) -> Vec<TerminalCandidate> {
    let m = points.len();
    let t0 = anchor(points);
    let (mut sx, mut sy, mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut out = Vec::new();
    for start in (0..m).rev() {
        let p = &points[start];
        let x = p.time - t0;
        let y = p.log_conc;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        let n = m - start;
        if n < 3 {
            continue;
        }
        if let Some((slope, intercept, r2, adjusted_r2)) =
            ols_from_sufficient_stats(n as f64, sx, sy, sxx, sxy, syy)
        {
            out.push(TerminalCandidate {
                start,
                n,
                slope,
                intercept,
                r2,
                adjusted_r2,
            });
        }
    }
    out.reverse();
    out
}

/// Select one terminal candidate from a set already restricted to `n >=
/// policy.min_points`, using the lexicographic rule of spec §7.4: maximize point
/// count, then adjusted R^2, then prefer the earliest start as a final deterministic
/// tie-break (spec §14.3's "deterministic tie-breaking under candidate score ties").
///
/// `min_adjusted_r2`, `min_half_life_span`, and `max_auc_extrapolated_pct` from
/// [`TerminalSelectionPolicy`] are not yet applied — they need half-life/AUC context
/// this crate's simple-metrics scope doesn't have. Documented gap, not silent scope
/// creep: Phase 4 is where full terminal diagnostics land.
pub fn select_terminal(
    candidates: &[TerminalCandidate],
    policy: &TerminalSelectionPolicy,
) -> Option<TerminalCandidate> {
    let eligible: Vec<&TerminalCandidate> = candidates
        .iter()
        .filter(|c| c.n >= policy.min_points)
        .collect();
    if eligible.is_empty() {
        return None;
    }

    let harmonized = match policy.compatibility {
        CompatibilityMode::Pknca => {
            // Best adjusted R^2 first, computed *before* the decaying-slope filter
            // (spec §7.4).
            let r_star = eligible
                .iter()
                .map(|c| c.adjusted_r2)
                .fold(f64::NEG_INFINITY, f64::max);
            eligible
                .into_iter()
                .filter(|c| {
                    (!policy.require_positive_lambda || c.slope < 0.0)
                        && c.adjusted_r2 >= r_star - policy.adjusted_r2_tolerance
                })
                .collect::<Vec<_>>()
        }
        CompatibilityMode::SignFirst => {
            // Require a decaying slope first, then compare adjusted R^2 only among
            // those — a distinct, explicitly separate selection policy (spec §7.4).
            let signed: Vec<&TerminalCandidate> = eligible
                .into_iter()
                .filter(|c| !policy.require_positive_lambda || c.slope < 0.0)
                .collect();
            let r_star = signed
                .iter()
                .map(|c| c.adjusted_r2)
                .fold(f64::NEG_INFINITY, f64::max);
            signed
                .into_iter()
                .filter(|c| c.adjusted_r2 >= r_star - policy.adjusted_r2_tolerance)
                .collect()
        }
    };

    harmonized
        .into_iter()
        .max_by(|a, b| {
            a.n.cmp(&b.n)
                .then_with(|| a.adjusted_r2.partial_cmp(&b.adjusted_r2).unwrap())
                .then_with(|| b.start.cmp(&a.start))
        })
        .copied()
}
