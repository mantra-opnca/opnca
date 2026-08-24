//! The Phase 1 CPU tensor backend: `f64` dense `[profile, time]` arrays via `ndarray`
//! (spec §11.7's Phase 1 recommendation).
//!
//! Every primitive here is one call across the whole batch. Where a primitive has an
//! unavoidable sequential dependency along time (`previous_valid_index`,
//! `reverse_cumsum_time`), the loop is bounded by the number of time positions and
//! operates on the entire profile axis at each step via `ndarray::Zip` — not a loop
//! over profiles (spec §10.1).

pub mod error;
pub mod memory;

use error::NdarrayBackendError;
use ndarray::{Array1, Array2, Axis, Zip};
use opnca_backend_api::TensorNcaBackend;

/// The Phase 1 CPU backend. Stateless: all state lives in the tensors passed to each
/// call.
#[derive(Debug, Default, Clone, Copy)]
pub struct NdarrayBackend;

/// Sentinel written into an [`TensorNcaBackend::IndexTensor`] position with no valid
/// referent (spec §5.1's `J^-` sentinel).
pub const NO_INDEX: i64 = -1;

impl TensorNcaBackend for NdarrayBackend {
    type FloatTensor = Array2<f64>;
    type BoolTensor = Array2<bool>;
    type IndexTensor = Array2<i64>;
    type Error = NdarrayBackendError;

    fn broadcast_over_time(
        &self,
        per_profile: &Self::FloatTensor,
        time_len: usize,
    ) -> Result<Self::FloatTensor, Self::Error> {
        let (n, t) = per_profile.dim();
        if t != 1 {
            return Err(NdarrayBackendError::NotBroadcastable((n, t)));
        }
        per_profile
            .broadcast((n, time_len))
            .map(|view| view.to_owned())
            .ok_or(NdarrayBackendError::NotBroadcastable((n, t)))
    }

    fn diff_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error> {
        let (_, t) = values.dim();
        if t < 2 {
            return Err(NdarrayBackendError::TimeAxisTooShort { min: 2, actual: t });
        }
        let left = values.slice(ndarray::s![.., ..t - 1]);
        let right = values.slice(ndarray::s![.., 1..]);
        Ok((&right - &left).to_owned())
    }

    fn cumsum_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error> {
        let mut out = values.clone();
        out.accumulate_axis_inplace(Axis(1), |&prev, curr| *curr += prev);
        Ok(out)
    }

    fn reverse_cumsum_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        let mut out = values.clone();
        out.invert_axis(Axis(1));
        out.accumulate_axis_inplace(Axis(1), |&prev, curr| *curr += prev);
        out.invert_axis(Axis(1));
        Ok(out)
    }

    fn previous_valid_index(
        &self,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error> {
        let (n, t) = mask.dim();
        let mut out = Array2::<i64>::from_elem((n, t), NO_INDEX);
        let mut running = Array1::<i64>::from_elem(n, NO_INDEX);
        for j in 0..t {
            out.column_mut(j).assign(&running);
            let mask_col = mask.column(j);
            Zip::from(&mut running).and(&mask_col).for_each(|r, &m| {
                if m {
                    *r = j as i64;
                }
            });
        }
        Ok(out)
    }

    fn gather_time(
        &self,
        values: &Self::FloatTensor,
        index: &Self::IndexTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        let (n, t_values) = values.dim();
        let (n_index, t_out) = index.dim();
        if n != n_index {
            return Err(NdarrayBackendError::ProfileCountMismatch(n, n_index));
        }
        let mut out = Array2::<f64>::from_elem((n, t_out), f64::NAN);
        Zip::indexed(&mut out)
            .and(index)
            .for_each(|(p, _j), o, &idx| {
                if idx >= 0 && (idx as usize) < t_values {
                    *o = values[[p, idx as usize]];
                }
            });
        Ok(out)
    }

    fn masked_sum_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        check_same_shape(values, mask)?;
        let masked = Zip::from(values)
            .and(mask)
            .map_collect(|&v, &m| if m { v } else { 0.0 });
        let summed = masked.sum_axis(Axis(1));
        Ok(summed.insert_axis(Axis(1)))
    }

    fn masked_argmax_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error> {
        check_same_shape(values, mask)?;
        let (n, t) = values.dim();
        let mut best_val = Array1::<f64>::from_elem(n, f64::NEG_INFINITY);
        let mut best_idx = Array1::<i64>::from_elem(n, NO_INDEX);
        for j in 0..t {
            let value_col = values.column(j);
            let mask_col = mask.column(j);
            Zip::from(&mut best_val)
                .and(&mut best_idx)
                .and(&value_col)
                .and(&mask_col)
                .for_each(|bv, bi, &v, &m| {
                    if m && (*bi == NO_INDEX || v > *bv) {
                        *bv = v;
                        *bi = j as i64;
                    }
                });
        }
        Ok(best_idx.insert_axis(Axis(1)))
    }

    fn select(
        &self,
        mask: &Self::BoolTensor,
        when_true: &Self::FloatTensor,
        when_false: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        check_same_shape(when_true, mask)?;
        check_same_shape(when_false, mask)?;
        Ok(Zip::from(mask)
            .and(when_true)
            .and(when_false)
            .map_collect(|&m, &t, &f| if m { t } else { f }))
    }
}

fn check_same_shape(values: &Array2<f64>, mask: &Array2<bool>) -> Result<(), NdarrayBackendError> {
    if values.dim() != mask.dim() {
        return Err(NdarrayBackendError::ShapeMismatch {
            expected: values.dim(),
            got: mask.dim(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn diff_time_computes_forward_intervals() {
        let backend = NdarrayBackend;
        let time = array![[0.0, 1.0, 3.0, 6.0], [0.0, 2.0, 4.0, 8.0]];
        let diffs = backend.diff_time(&time).unwrap();
        assert_eq!(diffs, array![[1.0, 2.0, 3.0], [2.0, 2.0, 4.0]]);
    }

    #[test]
    fn diff_time_rejects_single_column() {
        let backend = NdarrayBackend;
        let time = array![[0.0], [0.0]];
        assert_eq!(
            backend.diff_time(&time),
            Err(NdarrayBackendError::TimeAxisTooShort { min: 2, actual: 1 })
        );
    }

    #[test]
    fn cumsum_and_reverse_cumsum_are_consistent() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 2.0, 3.0, 4.0]];
        let forward = backend.cumsum_time(&values).unwrap();
        assert_eq!(forward, array![[1.0, 3.0, 6.0, 10.0]]);
        let reverse = backend.reverse_cumsum_time(&values).unwrap();
        assert_eq!(reverse, array![[10.0, 9.0, 7.0, 4.0]]);
        // Reverse-cumsum at position 0 always equals the row total.
        assert_eq!(reverse[[0, 0]], forward[[0, 3]]);
    }

    #[test]
    fn previous_valid_index_is_exclusive_and_sentineled() {
        let backend = NdarrayBackend;
        // profile 0: valid at t=0,2; profile 1: never valid.
        let mask = array![[true, false, true, false], [false, false, false, false]];
        let prev = backend.previous_valid_index(&mask).unwrap();
        // t=0: no predecessor. t=1: nearest earlier valid is t=0. t=2: still t=0 (t=2
        // is valid *at* t=2, which doesn't change its own strictly-earlier
        // predecessor). t=3: nearest earlier valid is t=2.
        assert_eq!(
            prev,
            array![
                [NO_INDEX, 0, 0, 2],
                [NO_INDEX, NO_INDEX, NO_INDEX, NO_INDEX]
            ]
        );
    }

    #[test]
    fn gather_time_follows_previous_valid_index_and_nans_sentinel() {
        let backend = NdarrayBackend;
        let conc = array![[10.0, 20.0, 30.0, 40.0]];
        let mask = array![[true, false, true, false]];
        let prev = backend.previous_valid_index(&mask).unwrap();
        let gathered = backend.gather_time(&conc, &prev).unwrap();
        assert!(gathered[[0, 0]].is_nan());
        assert_eq!(gathered[[0, 1]], 10.0);
        assert_eq!(gathered[[0, 2]], 10.0);
        assert_eq!(gathered[[0, 3]], 30.0);
    }

    #[test]
    fn masked_sum_time_ignores_masked_out_positions() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let mask = array![[true, false, true], [true, true, true]];
        let sums = backend.masked_sum_time(&values, &mask).unwrap();
        assert_eq!(sums, array![[4.0], [15.0]]);
    }

    #[test]
    fn masked_argmax_time_breaks_ties_toward_earliest_index() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 5.0, 5.0, 2.0]];
        let mask = array![[true, true, true, true]];
        let idx = backend.masked_argmax_time(&values, &mask).unwrap();
        assert_eq!(idx, array![[1]]);
    }

    #[test]
    fn masked_argmax_time_returns_sentinel_when_nothing_eligible() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 2.0]];
        let mask = array![[false, false]];
        let idx = backend.masked_argmax_time(&values, &mask).unwrap();
        assert_eq!(idx, array![[NO_INDEX]]);
    }

    #[test]
    fn select_chooses_branch_per_element() {
        let backend = NdarrayBackend;
        let mask = array![[true, false], [false, true]];
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[10.0, 20.0], [30.0, 40.0]];
        let out = backend.select(&mask, &a, &b).unwrap();
        assert_eq!(out, array![[1.0, 20.0], [30.0, 4.0]]);
    }

    #[test]
    fn broadcast_over_time_repeats_per_profile_scalar() {
        let backend = NdarrayBackend;
        let anchor = array![[5.0], [7.0]];
        let broadcast = backend.broadcast_over_time(&anchor, 3).unwrap();
        assert_eq!(broadcast, array![[5.0, 5.0, 5.0], [7.0, 7.0, 7.0]]);
    }

    #[test]
    fn broadcast_over_time_rejects_non_scalar_input() {
        let backend = NdarrayBackend;
        let not_scalar = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(
            backend.broadcast_over_time(&not_scalar, 5),
            Err(NdarrayBackendError::NotBroadcastable((2, 2)))
        );
    }

    /// Layout test (Phase 1 deliverable, spec §3.4: "The time dimension should
    /// generally have unit stride for scan-heavy CPU execution"). `ndarray`'s default
    /// row-major layout already puts the trailing axis (time) at unit stride; this
    /// pins that assumption so a future layout change can't silently regress it.
    #[test]
    fn time_axis_has_unit_stride_in_default_layout() {
        let values = Array2::<f64>::zeros((4, 96));
        assert_eq!(values.strides()[1], 1, "time axis must be unit-stride");
        assert!(values.is_standard_layout());

        let backend = NdarrayBackend;
        let scanned = backend.cumsum_time(&values).unwrap();
        assert_eq!(scanned.strides()[1], 1, "scan output must stay unit-stride");
    }
}
