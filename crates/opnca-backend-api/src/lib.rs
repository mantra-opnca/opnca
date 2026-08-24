//! The backend-agnostic tensor-primitive contract (spec §11.3).
//!
//! This crate defines only the trait; it deliberately does not depend on `ndarray` or
//! any other concrete tensor library, so that a future backend does not have to route
//! through today's chosen representation. The `opnca-backend-ndarray` crate is the
//! Phase 1 implementation.
//!
//! # Shape convention
//!
//! Every associated tensor type here is a dense `[profile, time]` batch (spec §3.1's
//! minimal representation). Spec §11.3's own pseudocode keeps every primitive at a
//! uniform `Self::FloatTensor` type, including reductions; a concrete backend cannot
//! literally do that once ranks actually differ; instead this contract keeps every
//! primitive at the same *rank* by requiring reductions along time to return a
//! `[profile, 1]` tensor (a "keepdims" convention) rather than dropping to `[profile]`.
//! This is a deliberate, documented divergence from the spec's abstraction-level
//! pseudocode (which spec §11.2 itself calls "abstractions, not an assumption that an
//! arbitrary dynamic tensor library can always provide every required operation") —
//! not a change to any scientific formula.
//!
//! # What "primitive" means here
//!
//! Per spec §10.1: "Primitive implementations necessarily contain machine-level loops,
//! but their contract and optimization target are whole-array or whole-axis
//! operations." Nothing below is dispatched per profile by calling code; each method
//! is called once per batch. A conforming implementation must not internally recurse
//! into a separate "compute one profile" entry point either — a scan is allowed (and
//! for `previous_valid_index`/`reverse_cumsum_time` unavoidably has a data dependency
//! along time), but it must operate on the whole profile axis at every time step, not
//! iterate profiles one at a time.
pub trait TensorNcaBackend {
    /// Dense `f64` batch tensor, `[profile, time]`.
    type FloatTensor: Clone;
    /// Dense boolean batch tensor, `[profile, time]`.
    type BoolTensor: Clone;
    /// Dense `i64` batch index tensor, `[profile, time]`, with a negative sentinel for
    /// "no such position" (spec §5.1's `J^-` sentinel).
    type IndexTensor: Clone;
    type Error: std::fmt::Debug + std::fmt::Display;

    /// Broadcast a `[profile, 1]` per-profile scalar tensor to `[profile, time_len]`
    /// (spec §4's "Views and shape" primitive family; used, for example, to broadcast
    /// a per-profile time-origin anchor across the time axis per spec §7.3).
    fn broadcast_over_time(
        &self,
        per_profile: &Self::FloatTensor,
        time_len: usize,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Forward first difference along time: `[profile, time]` -> `[profile, time-1]`
    /// (spec §5.1's `H = A+ - A-`).
    fn diff_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error>;

    /// Inclusive prefix sum along time (spec §4's `cumsum`, spec §5.6's `P`).
    fn cumsum_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error>;

    /// Inclusive reverse (suffix) sum along time (spec §4's `reverse_cumsum`, the
    /// `R_t` operator of spec §7.2's sufficient-statistic scans).
    fn reverse_cumsum_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// For every time position, the index of the nearest earlier position where `mask`
    /// is true (strictly earlier; sentinel `-1` when no such position exists) — spec
    /// §5.1's `J^-_it = max{s<t : M^usable_is = 1}` exclusive masked prefix-max scan.
    fn previous_valid_index(
        &self,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;

    /// Gather along time: `output[p, j] = values[p, index[p, j]]`, or a not-a-number
    /// sentinel where `index[p, j]` is the negative "no such position" sentinel or out
    /// of range. Callers must combine the result with a validity mask before using it
    /// in a sum, log, or denominator (spec §3.2, §5.1's `V` mask).
    fn gather_time(
        &self,
        values: &Self::FloatTensor,
        index: &Self::IndexTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Sum of `values` where `mask` is true, reduced along time to `[profile, 1]`
    /// (spec §4's masked `sum` reduction).
    fn masked_sum_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Index of the maximum `values` entry among positions where `mask` is true,
    /// reduced along time to `[profile, 1]`; ties resolve to the earliest index (spec
    /// §6.2's `T_max` "usually earliest maximum" rule); sentinel `-1` when no position
    /// is eligible.
    fn masked_argmax_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;

    /// Elementwise `where(mask, when_true, when_false)` (spec §4's masked selection
    /// family; the branch that must not itself trigger a domain error on the
    /// not-taken side, per spec §5.4).
    fn select(
        &self,
        mask: &Self::BoolTensor,
        when_true: &Self::FloatTensor,
        when_false: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;
}
