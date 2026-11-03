//! Typed source and claim records, exactly as they appear in the corpus TOML files.
//!
//! Every struct read from TOML uses `deny_unknown_fields`, so a misspelt key is a load
//! error rather than a silently ignored field.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Publication status of a source document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourceStatus {
    /// A final (adopted) version.
    Final,
    /// A draft or consultation version; claims citing it are served but labelled.
    Draft,
    /// Withdrawn by the issuer; claims citing it are stale.
    Withdrawn,
}

/// What may be redistributed from a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Redistribution {
    /// Store only the link and independently written statements; no excerpts.
    LinkOnly,
    /// Short excerpts (at most 300 characters per claim) may be stored.
    ExcerptsPermitted,
    /// The source may be redistributed (e.g. the opnca repository itself).
    Redistributable,
    /// Study-private material (private namespace only); never published in a bundle.
    Private,
}

/// A regional adoption of a source (e.g. EMA adoption of an ICH guideline).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Adoption {
    /// Jurisdiction token, e.g. `eu`.
    pub jurisdiction: String,
    /// Adopting body, e.g. `EMA`.
    pub body: String,
    /// Legal effective date (`YYYY-MM-DD`), or empty when unknown.
    #[serde(default)]
    pub effective_date: String,
    /// Official URL of the adoption record.
    #[serde(default)]
    pub url: String,
    /// What the adoption covers, in the drafter's words.
    #[serde(default)]
    pub scope_note: String,
}

/// A source manifest record (`corpus/sources/*.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Stable source id.
    pub id: String,
    /// Issuing body.
    pub issuer: String,
    /// Document title.
    pub title: String,
    /// Version as printed by the issuer.
    pub document_version: String,
    /// Final, draft or withdrawn.
    pub status: SourceStatus,
    /// Canonical official URL.
    pub url: String,
    /// Publication date (`YYYY-MM-DD`), or empty when the document carries none.
    #[serde(default)]
    pub publication_date: String,
    /// Jurisdiction token (`ich`, `eu`, `us`, …; `none` for the opnca repository).
    pub jurisdiction: String,
    /// Language code.
    pub language: String,
    /// Date the bytes were fetched.
    pub retrieved_at: String,
    /// Date the locators were last verified against the fetched bytes.
    pub verified_at: String,
    /// SHA-256 of the fetched bytes (64 lowercase hex). Empty only for the opnca
    /// repository source ([`crate::REPOSITORY_SOURCE_ID`]) and private sources.
    pub sha256: String,
    /// Size of the fetched bytes.
    #[serde(default)]
    pub bytes: u64,
    /// Media type of the fetched bytes.
    pub media_type: String,
    /// Tool and version used to extract text for locator verification.
    #[serde(default)]
    pub extraction_tool: String,
    /// Redistribution disposition.
    pub redistribution: Redistribution,
    /// Source ids this source supersedes.
    #[serde(default)]
    pub supersedes: Vec<String>,
    /// Source ids that supersede this one; non-empty makes every citing claim stale.
    #[serde(default)]
    pub superseded_by: Vec<String>,
    /// Free-text maintainer notes (not searched).
    #[serde(default)]
    pub notes: String,
    /// Regional adoptions.
    #[serde(default)]
    pub adoption: Vec<Adoption>,
}

/// Kind of statement a claim makes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ClaimType {
    /// What opnca's code does (mechanically verified by a test).
    ImplementationFact,
    /// A mathematical or methodological statement.
    MathematicalMethod,
    /// A statement from regulatory guidance, scoped by its applicability.
    RegulatoryGuidance,
    /// A study-specific protocol/SAP decision (private namespace only).
    StudyProtocol,
    /// A recommendation.
    Recommendation,
}

/// Normative strength of a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Strength {
    /// A requirement where the source applies.
    RequirementIfApplicable,
    /// A recommendation ("should").
    Recommendation,
    /// A definition.
    Definition,
    /// A statement of a document's scope.
    Scope,
    /// Legal or version status of a document.
    LegalStatus,
    /// A software default.
    SoftwareDefault,
    /// A description of a method or capability.
    Method,
}

/// Review state of a claim.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ReviewState {
    /// Drafted, not reviewed; served only when explicitly requested and then labelled.
    Proposed,
    /// An implementation fact whose `implementation_check` is executed by a test.
    VerifiedByTest,
    /// Scientifically reviewed by a named reviewer.
    Reviewed,
    /// Reviewed and included in a published bundle.
    Published,
    /// Replaced by a newer claim; reported only as stale.
    Superseded,
    /// Withdrawn; reported only as stale.
    Withdrawn,
}

impl ReviewState {
    /// Whether claims in this state are served by default.
    pub fn served_by_default(self) -> bool {
        matches!(
            self,
            Self::VerifiedByTest | Self::Reviewed | Self::Published
        )
    }

    /// The snake_case token.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::VerifiedByTest => "verified_by_test",
            Self::Reviewed => "reviewed",
            Self::Published => "published",
            Self::Superseded => "superseded",
            Self::Withdrawn => "withdrawn",
        }
    }
}

/// Repository-material tag (issue #60): what kind of repository material backs a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Material {
    /// Implemented and covered by tests.
    ImplementedTested,
    /// User documentation.
    UserDocs,
    /// A design proposal, not implemented.
    DesignProposal,
    /// A negative research result.
    ResearchNegative,
}

/// A machine-checkable predicate tying an implementation fact to the code.
///
/// This crate only defines and shape-validates the predicate. The executor lives in
/// `opnca-application`, which runs every check against the real settings registry,
/// resolver and metric table in a unit test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImplementationCheck {
    /// The registry default of `key` equals `value` (numbers compare numerically).
    SettingDefault {
        /// Dotted setting key, e.g. `terminal.adjusted_r2_tolerance`.
        key: String,
        /// Expected canonical default.
        value: serde_json::Value,
    },
    /// The registry's allowed canonical values of the enum setting `key` are exactly
    /// `values` (as a set).
    SettingValues {
        /// Dotted setting key.
        key: String,
        /// Expected canonical tokens.
        values: Vec<String>,
    },
    /// The metric token `metric` is recognised and `opnca_io::metric_id::is_supported`
    /// returns `supported`.
    MetricSupported {
        /// Metric token, e.g. `c0`.
        metric: String,
        /// Expected support.
        supported: bool,
    },
    /// Resolving a request layer containing exactly `settings` fails with `error_code`.
    CombinationRejected {
        /// Dotted key to JSON value.
        settings: BTreeMap<String, serde_json::Value>,
        /// Expected stable error code token, e.g. `unsupported_capability`.
        error_code: String,
    },
    /// The repository file at `path` (relative to the workspace root) contains `needle`.
    /// Used sparingly, for documented limits no other check kind can express.
    DocumentedLimit {
        /// Workspace-relative path with `/` separators.
        path: String,
        /// Exact substring expected in the file.
        needle: String,
    },
}

/// Where a claim's support is in its source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClaimSource {
    /// Source id (must exist).
    pub id: String,
    /// Section number or heading (for repository claims: the file path).
    pub section: String,
    /// Printed page (and PDF page), or empty.
    #[serde(default)]
    pub page: String,
    /// Paragraph ordinal within the section (for repository claims: the symbol).
    #[serde(default)]
    pub paragraph: String,
    /// Short excerpt; must be empty for `link_only` sources, at most 300 characters.
    #[serde(default)]
    pub excerpt: String,
}

/// Machine-readable applicability. Each dimension is optional: absent means the claim
/// does not restrict it. A restricted dimension that the query context leaves unset is
/// reported as missing context, never matched as a wildcard.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Applicability {
    /// Analysis purpose, e.g. `bioequivalence`, `bioanalysis`, `descriptive_nca`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<Vec<String>>,
    /// Dosage form, e.g. `oral_immediate_release`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dosage_form: Option<Vec<String>>,
    /// Route, e.g. `extravascular`, `iv_bolus`, `iv_infusion`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<Vec<String>>,
    /// Population or species, e.g. `human`, `nonclinical`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<Vec<String>>,
    /// Regimen, e.g. `single_dose`, `steady_state`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regimen: Option<Vec<String>>,
    /// Design, e.g. `crossover`, `parallel`, `replicate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design: Option<Vec<String>>,
    /// Jurisdiction, e.g. `ich`, `eu`, `us`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jurisdiction: Option<Vec<String>>,
    /// Matrix or analyte, e.g. `plasma`, `urine`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<Vec<String>>,
}

/// The applicability dimensions, in canonical order.
pub const DIMENSIONS: [&str; 8] = [
    "purpose",
    "dosage_form",
    "route",
    "population",
    "regimen",
    "design",
    "jurisdiction",
    "matrix",
];

impl Applicability {
    /// `(dimension, allowed values)` for every restricted dimension, in canonical order.
    pub fn restricted(&self) -> Vec<(&'static str, &[String])> {
        let all = [
            &self.purpose,
            &self.dosage_form,
            &self.route,
            &self.population,
            &self.regimen,
            &self.design,
            &self.jurisdiction,
            &self.matrix,
        ];
        DIMENSIONS
            .iter()
            .zip(all)
            .filter_map(|(dim, v)| v.as_deref().map(|v| (*dim, v)))
            .collect()
    }
}

/// One recorded review decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReviewEvent {
    /// The state decided.
    pub state: ReviewState,
    /// Who decided.
    pub reviewer: String,
    /// Decision date (`YYYY-MM-DD`).
    pub date: String,
    /// Claim revision the decision applies to.
    pub revision: u32,
    /// Free-text note.
    #[serde(default)]
    pub note: String,
}

/// Review record of a claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Review {
    /// Current state.
    pub state: ReviewState,
    /// Who drafted the claim.
    #[serde(default)]
    pub drafted_by: String,
    /// Drafting date.
    #[serde(default)]
    pub drafted_at: String,
    /// Named reviewer (required for `reviewed` and `published`).
    #[serde(default)]
    pub reviewer: String,
    /// Review date (required for `reviewed` and `published`).
    #[serde(default)]
    pub reviewed_at: String,
    /// Every recorded decision, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<ReviewEvent>,
}

/// A claim record (`corpus/claims/**/*.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Claim {
    /// Stable claim id.
    pub id: String,
    /// Revision, starting at 1; bump on any change of meaning.
    pub revision: u32,
    /// Claim type.
    #[serde(rename = "type")]
    pub claim_type: ClaimType,
    /// Normative strength.
    pub strength: Strength,
    /// Independently written statement (never a verbatim copy of a link-only source).
    pub statement: String,
    /// Search tags.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Explicit exceptions and scope limits.
    #[serde(default)]
    pub exceptions: Vec<String>,
    /// Claim ids this claim conflicts with (must be symmetric).
    #[serde(default)]
    pub conflicts: Vec<String>,
    /// Related claim ids.
    #[serde(default)]
    pub related: Vec<String>,
    /// Maintainer notes (not searched).
    #[serde(default)]
    pub notes: String,
    /// Repository-material tag; required for implementation facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<Material>,
    /// opnca setting keys this claim bears on (e.g. `blq.terminal`). "Bears on" is a
    /// relationship for discovery, not an equivalence between a guideline and a preset.
    #[serde(default)]
    pub settings: Vec<String>,
    /// Mechanical predicate; required for (and only allowed on) implementation facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implementation_check: Option<ImplementationCheck>,
    /// Source and locator.
    pub source: ClaimSource,
    /// Applicability predicates.
    #[serde(default)]
    pub applicability: Applicability,
    /// Review record.
    pub review: Review,
}
