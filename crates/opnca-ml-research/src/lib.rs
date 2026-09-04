//! Burn/Flex-gated neural-reconstruction and tensor-backend research, split out of
//! `opnca-ml` so the default build graph (and default CI) never depends on `burn`.
//!
//! Every module here is feature-gated and the crate compiles to an empty stub with
//! `default-features = false` / no features enabled. Build with `--features training`
//! for real coverage. See `README.md` for the documented negative results (issues
//! #18/#19) this crate deliberately preserves rather than deletes.

#[cfg(feature = "burn-flex")]
pub mod burn_model;
#[cfg(feature = "burn-flex")]
pub mod empirical_ode_model;
#[cfg(feature = "flex-nca-experiments")]
pub mod flex_experiments;
#[cfg(feature = "burn-flex")]
pub mod pk_ode;
#[cfg(feature = "burn-flex")]
pub mod pk_ode_model;
