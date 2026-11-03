//! Curated, versioned evidence corpus for opnca, with deterministic retrieval.
//!
//! The corpus has typed **sources** (`corpus/sources/*.toml`: issuer, version, status,
//! URL, fetched-bytes SHA-256, redistribution disposition, adoptions) and **claims**
//! (`corpus/claims/**/*.toml`: an independently written statement, its type and
//! strength, an exact source locator, explicit applicability predicates, exceptions,
//! conflicts, and a review state with history). Published **bundles**
//! (`corpus/bundles/<version>.json`) pin the SHA-256 of every file so archived runs can
//! name the exact corpus they used. The corpus is compiled in ([`Corpus::embedded`]),
//! so retrieval needs no network access.
//!
//! [`Corpus::search`] ranks claims with lexical BM25 and then checks applicability
//! against the caller's [`Context`]. A consequential context value that is not given is
//! reported as missing, never matched as a wildcard, and every non-answer is explicit
//! ([`Outcome`]). By default only `verified_by_test`, `reviewed` and `published` claims
//! are served; drafts are served only on request and are labelled.
//!
//! What this crate guarantees is limited to provenance validation, reproducible
//! retrieval and explicit scope checks. It contains no language model and cannot
//! guarantee that a consuming agent will not misread or misapply a claim, and nothing
//! here is a regulatory certification.
//!
//! **Implementation facts** (`type = "implementation_fact"`) carry an
//! [`ImplementationCheck`]. This crate validates only the check's shape; the
//! `opnca-application` test suite executes every check against the real code, which is
//! what makes the `verified_by_test` state mechanical.

#![deny(clippy::print_stdout, clippy::print_stderr)]
#![warn(missing_docs)]

mod corpus;
mod error;
mod maintain;
mod model;
mod search;

pub use corpus::{
    file_sha256, files_digest, sha256_hex, BundleClaimState, BundleManifest, BundleVerification,
    Corpus, BUNDLE_SCHEMA, MAX_EXCERPT_CHARS, PRIVATE_PREFIX, REPOSITORY_SOURCE_ID,
    SOURCE_CORPUS_DIR,
};
pub use error::{EvidenceError, Result};
pub use maintain::{
    publish_bundle, review_claim, semantic_diff, ReviewDecision, RevisedClaim, SemanticDiff,
    StateChange,
};
pub use model::{
    Adoption, Applicability, Claim, ClaimSource, ClaimType, ImplementationCheck, Material,
    Redistribution, Review, ReviewEvent, ReviewState, Source, SourceStatus, Strength, DIMENSIONS,
};
pub use search::{
    applicability, normalize, tokenize, ApplicabilityStatus, ClaimView, Context, Hit, Locator,
    Outcome, SearchRequest, SearchResponse, BM25_B, BM25_K1, DEFAULT_LIMIT, MAX_LIMIT,
    MIN_COVERAGE, RELATIVE_CUTOFF,
};
