//! Structured application errors and notices with stable codes.
//!
//! The same [`AppError`] reaches the CLI (rendered as its `message`, so existing CLI
//! error text is unchanged) and the MCP adapter (rendered as a typed error object).
//! Domain non-estimability is never an `AppError`: it is a per-metric status.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Stable machine-readable error codes. Never rename a variant; add new ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// A setting value is malformed or out of range.
    InvalidSetting,
    /// A key is not part of the settings schema (typo or unsupported section).
    UnknownSetting,
    /// A setting was supplied that has no effect under the other settings.
    InertSetting,
    /// A CLI flag disagrees with the configuration file.
    ConfigConflict,
    /// The requested metric/engine/mode combination is not executable.
    UnsupportedCapability,
    /// The column mapping does not match the dataset.
    InvalidMapping,
    /// Units are missing or not one of the supported declared units.
    AmbiguousUnits,
    /// Per-profile metadata (dose, route, interval, infusion) disagree within a profile.
    InconsistentMetadata,
    /// Times are not numeric elapsed times from dose.
    UnsupportedTimeFormat,
    /// The input data could not be read or is invalid.
    InvalidInput,
    /// A dataset, plan, run, review or evidence digest does not match.
    PlanMismatch,
    /// Evidence claims conflict for the requested context.
    EvidenceConflict,
    /// A size, row, profile, time or output limit was exceeded.
    ResourceLimit,
    /// A path or handle outside the approved workspace.
    AccessDenied,
    /// The handle does not exist in this workspace.
    NotFound,
    /// The idempotency key was reused with a different request.
    IdempotencyConflict,
    /// The operation is not valid in the object's current state.
    InvalidState,
    /// Unexpected internal failure (engine or I/O).
    Internal,
}

impl ErrorCode {
    /// The snake_case token used in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidSetting => "invalid_setting",
            Self::UnknownSetting => "unknown_setting",
            Self::InertSetting => "inert_setting",
            Self::ConfigConflict => "config_conflict",
            Self::UnsupportedCapability => "unsupported_capability",
            Self::InvalidMapping => "invalid_mapping",
            Self::AmbiguousUnits => "ambiguous_units",
            Self::InconsistentMetadata => "inconsistent_metadata",
            Self::UnsupportedTimeFormat => "unsupported_time_format",
            Self::InvalidInput => "invalid_input",
            Self::PlanMismatch => "plan_mismatch",
            Self::EvidenceConflict => "evidence_conflict",
            Self::ResourceLimit => "resource_limit",
            Self::AccessDenied => "access_denied",
            Self::NotFound => "not_found",
            Self::IdempotencyConflict => "idempotency_conflict",
            Self::InvalidState => "invalid_state",
            Self::Internal => "internal",
        }
    }
}

/// Where in the workflow an error arose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Settings,
    Capabilities,
    Import,
    Mapping,
    Preparation,
    Plan,
    Review,
    Execution,
    Results,
    Diagnostics,
    Scenario,
    Export,
    Verify,
    Evidence,
    Workspace,
    Jobs,
    RCode,
}

/// A structured, user-correctable error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AppError {
    pub code: ErrorCode,
    pub stage: Stage,
    /// Human-readable message. For CLI paths this is the exact text the CLI prints.
    pub message: String,
    /// Affected settings keys or column names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<String>,
    /// Affected original (1-based) file rows, truncated to at most 50.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<usize>,
    /// An actionable correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Maximum number of row numbers carried in an error or issue.
pub const MAX_REPORTED_ROWS: usize = 50;

impl AppError {
    pub fn new(code: ErrorCode, stage: Stage, message: impl Into<String>) -> Self {
        Self {
            code,
            stage,
            message: message.into(),
            fields: Vec::new(),
            rows: Vec::new(),
            hint: None,
        }
    }

    pub fn field(mut self, field: impl Into<String>) -> Self {
        self.fields.push(field.into());
        self
    }

    pub fn rows(mut self, rows: impl IntoIterator<Item = usize>) -> Self {
        self.rows = rows.into_iter().take(MAX_REPORTED_ROWS).collect();
        self
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn internal(stage: Stage, message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Internal, stage, message)
    }
}

impl std::fmt::Display for AppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AppError {}

/// A non-fatal notice attached to a resolved plan, run or dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Notice {
    pub code: NoticeCode,
    /// Settings key or column the notice is about, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    pub message: String,
}

/// Stable notice codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NoticeCode {
    /// The setting has no effect (kept only for hash compatibility).
    InertSetting,
    /// A CLI flag repeats the config value.
    RedundantFlag,
    /// `schema_version = 1` configs keep legacy defaults; version 2 is recommended.
    ConfigV1Deprecated,
    /// IV-bolus profiles without a dose-time sample have no leading area.
    LeadingAreaMissing,
    /// Generic warning raised by execution.
    Warning,
}

pub type AppResult<T> = Result<T, AppError>;
