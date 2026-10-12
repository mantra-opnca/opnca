//! Shared deterministic batch construction for the Phase 2 benchmark targets
//! (spec §12.5's suggested `N`/`T` scale, §12.2's fairness invariants).
//!
//! Fairness note (spec §12.2, §11.9): these benches run under Criterion's default
//! single-threaded harness and neither engine spawns worker threads, so this already
//! satisfies "the same thread count, primarily one" for both engines without any
//! explicit thread-pool configuration to disable.
//!
//! `synthetic_batch` itself moved to `opnca_io::input` in Phase 6, so `opnca-cli`'s
//! `benchmark` command can share the exact same batch construction rather than
//! duplicating it — re-exported here so the three `#[path = "common.rs"]`-included
//! bench targets don't need to change their call sites.

#[allow(unused_imports)]
pub use opnca_io::input::{realistic_batch, synthetic_batch};

use ndarray::Array2;
use opnca_reference_engine::{ExposureMetrics, TerminalResult};
use opnca_tensor_engine::{ExposureMetricsBatch, TerminalMetricsBatch};
use opnca_types::BatchInput;

/// Seed of every `realistic_batch` used by the benchmark harnesses.
#[allow(dead_code)]
pub const BENCH_SEED: u64 = 20_261_012;

/// Largest tolerated scaled difference between two implementations of one quantity.
#[allow(dead_code)]
pub const AGREEMENT_TOLERANCE: f64 = 1e-9;

/// `|a - b| / max(|a|, |b|, 1)`, with two NaNs equal and one NaN infinitely far apart.
/// The same scaled rule as the fixture runner, so values near zero are compared
/// absolutely.
#[allow(dead_code)]
pub fn scaled_diff(a: f64, b: f64) -> f64 {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => 0.0,
        (true, false) | (false, true) => f64::INFINITY,
        _ => (a - b).abs() / a.abs().max(b.abs()).max(1.0),
    }
}

/// The usable and barrier masks the engines derive from a batch under the default
/// policy (missing samples bridge): `usable = observed && !structural && !blq &&
/// !missing && !excluded`, `barrier = structural`.
#[allow(dead_code)]
pub fn usable_and_barrier(batch: &BatchInput) -> (Array2<bool>, Array2<bool>) {
    let usable = Array2::from_shape_fn(batch.concentration.dim(), |ix| {
        batch.observed[ix]
            && !batch.structural[ix]
            && !batch.blq[ix]
            && !batch.missing[ix]
            && !batch.excluded[ix]
    });
    (usable, batch.structural.clone())
}

/// Record (and print, so it reaches the Criterion log) the largest scaled difference
/// of one comparison; stop the benchmark if it exceeds [`AGREEMENT_TOLERANCE`].
#[allow(dead_code)]
pub fn report_agreement(harness: &str, n: usize, t: usize, what: &str, max_diff: f64) {
    println!("AGREEMENT {harness} N={n} T={t} {what} max_diff={max_diff:.3e}");
    assert!(
        max_diff <= AGREEMENT_TOLERANCE,
        "{harness} N={n} T={t}: {what} differ by {max_diff:e}, above {AGREEMENT_TOLERANCE:e}"
    );
}

/// Largest scaled difference between two `[profile, 1]` result arrays.
#[allow(dead_code)]
pub fn max_array_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| scaled_diff(*x, *y))
        .fold(0.0, f64::max)
}

#[allow(dead_code)]
fn opt(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

/// Largest scaled difference over the twelve exposure/extrema quantities (linear,
/// linear-up/log-down, and log-down AUC and AUMC, and the extrema) between the
/// profile-wise reference and a whole-batch result.
#[allow(dead_code)]
pub fn exposure_diff_reference(reference: &[ExposureMetrics], batch: &ExposureMetricsBatch) -> f64 {
    let mut worst = 0.0_f64;
    for (p, r) in reference.iter().enumerate() {
        for (a, b) in [
            (opt(r.cmax), batch.cmax[[p, 0]]),
            (opt(r.tmax), batch.tmax[[p, 0]]),
            (opt(r.cmin), batch.cmin[[p, 0]]),
            (opt(r.tmin), batch.tmin[[p, 0]]),
            (opt(r.clast), batch.clast[[p, 0]]),
            (opt(r.tlast), batch.tlast[[p, 0]]),
            (opt(r.auc_last_linear), batch.auc_last_linear[[p, 0]]),
            (opt(r.aumc_last_linear), batch.aumc_last_linear[[p, 0]]),
            (opt(r.auc_last_hybrid), batch.auc_last_hybrid[[p, 0]]),
            (opt(r.aumc_last_hybrid), batch.aumc_last_hybrid[[p, 0]]),
            (opt(r.auc_last_log), batch.auc_last_log[[p, 0]]),
            (opt(r.aumc_last_log), batch.aumc_last_log[[p, 0]]),
        ] {
            worst = worst.max(scaled_diff(a, b));
        }
    }
    worst
}

/// Largest scaled difference over the twelve quantities between two whole-batch results.
#[allow(dead_code)]
pub fn exposure_diff_batches(a: &ExposureMetricsBatch, b: &ExposureMetricsBatch) -> f64 {
    [
        max_array_diff(&a.cmax, &b.cmax),
        max_array_diff(&a.tmax, &b.tmax),
        max_array_diff(&a.cmin, &b.cmin),
        max_array_diff(&a.tmin, &b.tmin),
        max_array_diff(&a.clast, &b.clast),
        max_array_diff(&a.tlast, &b.tlast),
        max_array_diff(&a.auc_last_linear, &b.auc_last_linear),
        max_array_diff(&a.aumc_last_linear, &b.aumc_last_linear),
        max_array_diff(&a.auc_last_hybrid, &b.auc_last_hybrid),
        max_array_diff(&a.aumc_last_hybrid, &b.aumc_last_hybrid),
        max_array_diff(&a.auc_last_log, &b.auc_last_log),
        max_array_diff(&a.aumc_last_log, &b.aumc_last_log),
    ]
    .into_iter()
    .fold(0.0, f64::max)
}

/// Terminal-phase values compared across implementations, one row per profile:
/// whether a window was selected, its number of points, and the slope, half-life,
/// start time, adjusted R^2, and observed AUC to infinity (NaN when none selected).
#[allow(dead_code)]
pub type TerminalRows = Vec<[f64; 7]>;

#[allow(dead_code)]
pub fn terminal_rows_reference(results: &[Option<TerminalResult>]) -> TerminalRows {
    results
        .iter()
        .map(|r| match r {
            Some(r) => [
                1.0,
                r.n_points as f64,
                r.lambda_z,
                r.half_life,
                r.start_time,
                r.adjusted_r2,
                r.auc_inf_obs,
            ],
            None => [
                0.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        })
        .collect()
}

#[allow(dead_code)]
pub fn terminal_rows_tensor(batch: &TerminalMetricsBatch) -> TerminalRows {
    (0..batch.selected.dim().0)
        .map(|p| {
            if batch.selected[[p, 0]] {
                [
                    1.0,
                    batch.n_points[[p, 0]],
                    batch.lambda_z[[p, 0]],
                    batch.half_life[[p, 0]],
                    batch.start_time[[p, 0]],
                    batch.adjusted_r2[[p, 0]],
                    batch.auc_inf_obs[[p, 0]],
                ]
            } else {
                [
                    0.0,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                ]
            }
        })
        .collect()
}

/// Largest scaled difference between two terminal results; the selection flag and
/// the number of points must match exactly (a mismatch counts as infinitely far).
#[allow(dead_code)]
pub fn terminal_rows_diff(a: &TerminalRows, b: &TerminalRows) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        if x[0] != y[0] || (x[0] == 1.0 && x[1] != y[1]) {
            return f64::INFINITY;
        }
        for k in 2..7 {
            worst = worst.max(scaled_diff(x[k], y[k]));
        }
    }
    worst
}
