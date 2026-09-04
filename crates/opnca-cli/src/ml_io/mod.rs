//! CSV I/O and presentation formatting for the `opnca-ml` research modules
//! (C-QTc, dose proportionality, metabolite/unbound) surfaced by the `cqt`,
//! `dose-proportionality`, and `metabolite` CLI subcommands.
//!
//! This lives in `opnca-cli` rather than `opnca-io` because `opnca-ml` itself already
//! depends on `opnca-io` (for `gather_tensor` and batch construction in its
//! reconstruction/evaluation/morphometry paths) -- `opnca-io` depending back on
//! `opnca-ml` would be a cyclic package dependency. `opnca-cli` already depends on
//! both, so it is the natural shared home for the CLI side; the R binding (which also
//! depends on both crates directly) implements the equivalent thin
//! columns-to-observations construction independently in `bindings/r/src/rust/src/lib.rs`,
//! matching this project's established precedent of independently duplicating small
//! glue code across the CLI/R FFI boundary rather than forcing an artificial shared
//! dependency edge.

pub mod cqt;
pub mod dose_proportionality;
pub mod fim;
pub mod metabolite;
pub mod sampling_design;
