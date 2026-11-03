//! # opnca-application
//!
//! The protocol-independent application service of opnca (issue #66). The CLI and the
//! optional MCP adapter both call this crate; neither re-implements orchestration.
//!
//! It contains no scientific algorithm. Every number comes from the existing engines
//! (`opnca-tensor-engine`, `opnca-reference-engine`, `opnca-likelihood`) through
//! `opnca-io`'s gather layer. This crate adds: a single settings resolver
//! ([`resolve`]), an executable capability matrix, workspace-scoped immutable datasets
//! with lineage, frozen plans and review records, durable jobs, run diagnostics,
//! scenario comparison, run bundles with offline verification, and deterministic R and
//! ggplot2 code generation.
//!
//! It never writes to stdout or stderr: CLI and MCP adapters render its structured
//! results and notices.

#![deny(clippy::print_stdout, clippy::print_stderr)]

pub mod build_info;
pub mod capabilities;
pub mod config;
pub mod dataset;
pub mod diagnostics;
pub mod error;
pub mod evidence;
pub mod execute;
pub mod export;
pub mod jobs;
pub mod plan;
pub mod rcode;
pub mod resolve;
pub mod results;
pub mod review;
pub mod run;
pub mod scenario;
pub mod settings;
pub mod store;

pub use error::{AppError, AppResult, ErrorCode, Notice, NoticeCode, Stage};
