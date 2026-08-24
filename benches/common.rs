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

pub use opnca_io::input::synthetic_batch;
