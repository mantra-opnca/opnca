//! Identity of the running build, recorded in plans, reviews and run bundles.
//!
//! A version string is not enough (release tags can be moved), so runs record the git
//! commit the binary was built from, whether the tree was dirty, and the SHA-256 of the
//! executable itself.

use std::sync::OnceLock;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Build identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BuildInfo {
    pub package_version: String,
    pub commit: String,
    pub dirty: bool,
    /// SHA-256 of the running executable (`unknown` if it cannot be read).
    pub executable_sha256: String,
    pub target_os: String,
    pub target_arch: String,
    pub precision: String,
    pub backend: String,
    pub threads: u32,
}

static BUILD: OnceLock<BuildInfo> = OnceLock::new();

/// The current build (computed once per process).
pub fn current() -> &'static BuildInfo {
    BUILD.get_or_init(|| BuildInfo {
        package_version: env!("CARGO_PKG_VERSION").into(),
        commit: env!("OPNCA_BUILD_COMMIT").into(),
        dirty: env!("OPNCA_BUILD_DIRTY") == "true",
        executable_sha256: std::env::current_exe()
            .ok()
            .and_then(|p| std::fs::read(p).ok())
            .map(|b| crate::store::sha256_hex(&b))
            .unwrap_or_else(|| "unknown".into()),
        target_os: std::env::consts::OS.into(),
        target_arch: std::env::consts::ARCH.into(),
        precision: "f64".into(),
        backend: "ndarray-cpu".into(),
        threads: 1,
    })
}
