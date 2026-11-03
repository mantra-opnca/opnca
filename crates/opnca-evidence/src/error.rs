//! Errors returned by corpus loading, retrieval and maintainer operations.

use std::path::PathBuf;

/// Result alias for this crate.
pub type Result<T, E = EvidenceError> = std::result::Result<T, E>;

/// An evidence-corpus error.
#[derive(Debug, thiserror::Error)]
pub enum EvidenceError {
    /// A file or directory could not be read or written.
    #[error("{}: {source}", path.display())]
    Io {
        /// The path involved.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A corpus file is not valid TOML/JSON or does not match the schema.
    #[error("{path}: {message}")]
    Parse {
        /// Corpus-relative path.
        path: String,
        /// Parser message.
        message: String,
    },
    /// The corpus failed validation; every problem found is listed.
    #[error("evidence corpus is invalid:\n  - {}", .0.join("\n  - "))]
    Invalid(Vec<String>),
    /// A requested claim id does not exist.
    #[error("unknown evidence claim {0:?}")]
    UnknownClaim(String),
    /// A requested bundle version does not exist.
    #[error("unknown evidence bundle {0:?}")]
    UnknownBundle(String),
    /// A bundle with this version was already published; bundles are immutable.
    #[error("evidence bundle {0:?} already exists; published bundles are immutable")]
    BundleExists(String),
    /// A maintainer operation was given invalid arguments.
    #[error("{0}")]
    InvalidArgument(String),
}

impl EvidenceError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}
