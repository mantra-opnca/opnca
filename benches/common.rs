//! Shared deterministic batch construction for the Phase 2 benchmark targets
//! (spec §12.5's suggested `N`/`T` scale, §12.2's fairness invariants).
//!
//! Fairness note (spec §12.2, §11.9): these benches run under Criterion's default
//! single-threaded harness and neither engine spawns worker threads, so this already
//! satisfies "the same thread count, primarily one" for both engines without any
//! explicit thread-pool configuration to disable.

use ndarray::Array2;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

/// A deterministic monoexponential-decline batch: `n_profiles` profiles, `n_time`
/// evenly spaced time points, no missingness. Deterministic (not randomized) so
/// benchmark numbers are reproducible run to run.
pub fn synthetic_batch(n_profiles: usize, n_time: usize) -> BatchInput {
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));

    for i in 0..n_profiles {
        // Vary the decay rate slightly per profile so profiles aren't bit-identical.
        let lambda = 0.15 + 0.01 * (i % 7) as f64;
        for t in 0..n_time {
            let time = t as f64 * 0.5;
            actual_time[[i, t]] = time;
            concentration[[i, t]] = 100.0 * (-lambda * time).exp();
        }
    }

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::Extravascular; n_profiles],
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
