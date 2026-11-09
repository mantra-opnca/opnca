//! Immutable datasets: import, column mapping, inspection, and declarative preparation
//! with row lineage.
//!
//! * **Import** copies the raw CSV bytes into the content-addressed object store and
//!   records the file digest, header and row count. The raw file is never modified.
//! * A **mapping** names the columns for each role, including a composite profile
//!   identity (study/subject/period/analyte/occasion), and *declares* units. Units are
//!   never inferred from magnitudes.
//! * **Inspection** reports issues with stable codes, severities and original
//!   (1-based data-row) numbers.
//! * **Preparation** applies a bounded vocabulary of declarative transforms. Every
//!   change is recorded (source row, rule and version, before, after, reason). The
//!   output is a new immutable dataset: a canonical CSV in canonical units (ng/mL, h,
//!   mg), a reversible profile map and a row-lineage table, with a parent link.
//!
//! Row loops here are input preparation, not scientific computation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use opnca_io::input::{CsvColumns, RawColumns};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{AppError, AppResult, ErrorCode, Stage, MAX_REPORTED_ROWS};
use crate::store::{
    now_rfc3339, read_json, sha256_hex, write_atomic, write_json, ObjectKind, Workspace,
};

/// Dataset record schema tag.
pub const DATASET_SCHEMA: &str = "opnca-dataset/v1";
/// Maximum issues returned by an inspection.
pub const MAX_ISSUES: usize = 200;

// ---------------------------------------------------------------------------------------
// Units
// ---------------------------------------------------------------------------------------

/// Declared concentration unit (mass per volume only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ConcentrationUnit {
    #[serde(rename = "ng/mL")]
    NgPerMl,
    #[serde(rename = "ug/mL", alias = "µg/mL")]
    UgPerMl,
    #[serde(rename = "mg/L")]
    MgPerL,
    #[serde(rename = "ng/L")]
    NgPerL,
    #[serde(rename = "pg/mL")]
    PgPerMl,
}

impl ConcentrationUnit {
    /// Multiply by this to obtain ng/mL.
    pub fn to_ng_per_ml(self) -> f64 {
        match self {
            Self::NgPerMl => 1.0,
            Self::UgPerMl | Self::MgPerL => 1000.0,
            Self::NgPerL | Self::PgPerMl => 0.001,
        }
    }
    pub fn token(self) -> &'static str {
        match self {
            Self::NgPerMl => "ng/mL",
            Self::UgPerMl => "ug/mL",
            Self::MgPerL => "mg/L",
            Self::NgPerL => "ng/L",
            Self::PgPerMl => "pg/mL",
        }
    }
}

/// Declared time unit (elapsed time since dose).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum TimeUnit {
    #[serde(rename = "h")]
    Hour,
    #[serde(rename = "min")]
    Minute,
    #[serde(rename = "d")]
    Day,
}

impl TimeUnit {
    /// Multiply by this to obtain hours.
    pub fn to_hours(self) -> f64 {
        match self {
            Self::Hour => 1.0,
            Self::Minute => 1.0 / 60.0,
            Self::Day => 24.0,
        }
    }
    pub fn token(self) -> &'static str {
        match self {
            Self::Hour => "h",
            Self::Minute => "min",
            Self::Day => "d",
        }
    }
}

/// Declared dose unit (mass only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum DoseUnit {
    #[serde(rename = "mg")]
    Mg,
    #[serde(rename = "ug", alias = "µg")]
    Ug,
    #[serde(rename = "ng")]
    Ng,
    #[serde(rename = "g")]
    G,
}

impl DoseUnit {
    /// Multiply by this to obtain mg.
    pub fn to_mg(self) -> f64 {
        match self {
            Self::Mg => 1.0,
            Self::Ug => 0.001,
            Self::Ng => 1e-6,
            Self::G => 1000.0,
        }
    }
    pub fn token(self) -> &'static str {
        match self {
            Self::Mg => "mg",
            Self::Ug => "ug",
            Self::Ng => "ng",
            Self::G => "g",
        }
    }
}

/// Declared units of the source columns.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Units {
    pub concentration: ConcentrationUnit,
    pub time: TimeUnit,
    pub dose: DoseUnit,
}

impl Units {
    /// The canonical units the application/MCP workflow converts every dataset to with the
    /// explicit `convert_units` transform before calculation, and so the labels its results
    /// carry. This is a verified conversion target from a closed vocabulary. It is separate
    /// from the free-text display labels a direct CLI/R caller may declare for
    /// already-scaled input (`opnca_types::UnitSpecification`), which are never converted.
    pub const CANONICAL: Units = Units {
        concentration: ConcentrationUnit::NgPerMl,
        time: TimeUnit::Hour,
        dose: DoseUnit::Mg,
    };
    pub fn is_canonical(&self) -> bool {
        *self == Self::CANONICAL
    }
}

/// Canonical route tokens.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub enum RouteToken {
    #[serde(rename = "extravascular")]
    Extravascular,
    #[serde(rename = "iv-bolus")]
    IvBolus,
    #[serde(rename = "iv-infusion")]
    IvInfusion,
}

impl RouteToken {
    pub fn token(self) -> &'static str {
        match self {
            Self::Extravascular => "extravascular",
            Self::IvBolus => "iv-bolus",
            Self::IvInfusion => "iv-infusion",
        }
    }
    fn from_raw(raw: &str) -> Option<Self> {
        match opnca_io::input::parse_route(raw)? {
            opnca_types::Route::Extravascular => Some(Self::Extravascular),
            opnca_types::Route::IntravenousBolus => Some(Self::IvBolus),
            opnca_types::Route::IntravenousInfusion => Some(Self::IvInfusion),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Mapping
// ---------------------------------------------------------------------------------------

/// Column roles. Identity columns together form the composite profile key; at least
/// `subject` is required. Units must be declared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub period: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyte: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion: Option<String>,
    /// Treatment label (crossover BE); not part of the profile key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub treatment: Option<String>,
    /// Sequence label (crossover BE); not part of the profile key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    /// Actual elapsed time since dose (numeric).
    pub time: String,
    pub concentration: String,
    /// Dose column; when absent, a `set_constant` transform must supply the dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose: Option<String>,
    /// Route column; when absent, a `set_constant` transform must supply the route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nominal_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infusion_duration: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blq: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<String>,
    /// Declared units of the time, concentration and dose columns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<Units>,
    /// Extra route spellings (raw value -> canonical route).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub route_values: BTreeMap<String, RouteToken>,
    /// Grouping columns (issue #68): profile metadata such as cohort, arm or dose, in
    /// summary order. Not part of the profile key and never inferred from it; each value
    /// must be constant within a profile, and a blank or `NA` value is kept as its own
    /// (missing) group. A grouping column may also carry a role (for example DOSE).
    /// Grouping never changes an estimate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<String>,
}

impl Mapping {
    fn identity_roles(&self) -> Vec<(&'static str, &str)> {
        let mut roles = Vec::new();
        if let Some(c) = &self.study {
            roles.push(("study", c.as_str()));
        }
        roles.push(("subject", self.subject.as_str()));
        for (role, col) in [
            ("period", &self.period),
            ("analyte", &self.analyte),
            ("occasion", &self.occasion),
        ] {
            if let Some(c) = col {
                roles.push((role, c.as_str()));
            }
        }
        roles
    }

    fn columns(&self) -> Vec<(&'static str, &str)> {
        let mut cols = self.identity_roles();
        cols.push(("time", &self.time));
        cols.push(("concentration", &self.concentration));
        for (role, col) in [
            ("treatment", &self.treatment),
            ("sequence", &self.sequence),
            ("dose", &self.dose),
            ("route", &self.route),
            ("nominal_time", &self.nominal_time),
            ("infusion_duration", &self.infusion_duration),
            ("lloq", &self.lloq),
            ("blq", &self.blq),
            ("missing", &self.missing),
            ("excluded", &self.excluded),
            ("interval", &self.interval),
        ] {
            if let Some(c) = col {
                cols.push((role, c.as_str()));
            }
        }
        cols
    }

    /// Header names of the grouping columns in the prepared files.
    pub fn group_headers(&self) -> Vec<String> {
        self.groups
            .iter()
            .map(|g| canonical::group_header(g))
            .collect()
    }

    /// SHA-256 of the mapping's canonical JSON.
    pub fn digest(&self) -> String {
        sha256_hex(serde_json::to_string(self).unwrap_or_default().as_bytes())
    }
}

// ---------------------------------------------------------------------------------------
// Transforms
// ---------------------------------------------------------------------------------------

/// Fields a `set_constant` transform may fill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConstantField {
    Dose,
    Route,
    Interval,
    InfusionDuration,
    Lloq,
}

/// Which duplicate to keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KeepRule {
    First,
    Last,
}

/// The bounded preparation vocabulary. Every transform carries a reason; exclusions
/// also carry the authority (protocol/SAP section or documented decision). Exclusions
/// set the row's `EXCLUDED` state: the observation is retained in the dataset and
/// lineage, and excluded from calculation by the engines' exclusion mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transform {
    /// Convert time, concentration and dose from the declared units to the canonical
    /// units (h, ng/mL, mg). Required whenever declared units are not canonical.
    ConvertUnits { reason: String },
    /// Fill a field with one value for every row (overwrites a mapped column).
    SetConstant {
        field: ConstantField,
        /// A number, or a route token for `route`.
        value: Value,
        reason: String,
    },
    /// Exclude specific source rows (1-based data-row numbers).
    ExcludeRows {
        rows: Vec<usize>,
        reason: String,
        authority: String,
    },
    /// Exclude every row of the named profiles (composite profile keys).
    ExcludeProfiles {
        profiles: Vec<String>,
        reason: String,
        authority: String,
    },
    /// Resolve duplicate (profile, time) samples by excluding all but one.
    ResolveDuplicateTimes {
        keep: KeepRule,
        reason: String,
        authority: String,
    },
    /// Map an extra raw route spelling to a canonical route.
    RecodeRoute {
        from: String,
        to: RouteToken,
        reason: String,
    },
    /// Treat non-finite concentration values (NaN, inf) as missing samples.
    DropNonfiniteAsMissing { reason: String },
}

impl Transform {
    fn rule(&self) -> &'static str {
        match self {
            Self::ConvertUnits { .. } => "convert_units/v1",
            Self::SetConstant { .. } => "set_constant/v1",
            Self::ExcludeRows { .. } => "exclude_rows/v1",
            Self::ExcludeProfiles { .. } => "exclude_profiles/v1",
            Self::ResolveDuplicateTimes { .. } => "resolve_duplicate_times/v1",
            Self::RecodeRoute { .. } => "recode_route/v1",
            Self::DropNonfiniteAsMissing { .. } => "drop_nonfinite_as_missing/v1",
        }
    }
    fn reason(&self) -> &str {
        match self {
            Self::ConvertUnits { reason }
            | Self::SetConstant { reason, .. }
            | Self::ExcludeRows { reason, .. }
            | Self::ExcludeProfiles { reason, .. }
            | Self::ResolveDuplicateTimes { reason, .. }
            | Self::RecodeRoute { reason, .. }
            | Self::DropNonfiniteAsMissing { reason } => reason,
        }
    }
    fn authority(&self) -> Option<&str> {
        match self {
            Self::ExcludeRows { authority, .. }
            | Self::ExcludeProfiles { authority, .. }
            | Self::ResolveDuplicateTimes { authority, .. } => Some(authority),
            _ => None,
        }
    }
    /// Whether the transform excludes observations.
    pub fn is_exclusion(&self) -> bool {
        self.authority().is_some()
    }
}

/// One recorded change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Change {
    pub transform: usize,
    pub rule: String,
    pub source_row: usize,
    pub field: String,
    pub before: String,
    pub after: String,
    pub reason: String,
}

// ---------------------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------------------

/// Identity of the original file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SourceFile {
    pub file_name: String,
    pub sha256: String,
    pub bytes: u64,
    pub header: Vec<String>,
    pub rows: usize,
}

/// Who asked for a preparation, and how (the mechanism is never treated as an
/// authenticated identity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Actor {
    pub label: String,
    pub mechanism: String,
    pub identity_verified: bool,
}

/// Preparation details of a prepared dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Prepared {
    pub mapping: Mapping,
    pub mapping_digest: String,
    pub transforms: Vec<Transform>,
    pub change_count: usize,
    pub canonical_sha256: String,
    pub profile_map_sha256: String,
    pub lineage_sha256: String,
    pub profiles: usize,
    pub rows: usize,
    pub excluded_rows: usize,
    /// Optional canonical columns present in `canonical.csv`.
    pub present: Vec<String>,
    /// Units of the canonical CSV (always the canonical units).
    pub units: Units,
    /// Declared units of the source.
    pub declared_units: Units,
    pub actor: Actor,
    /// Whether any transform excluded observations.
    pub has_exclusions: bool,
}

/// Dataset kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DatasetKind {
    Raw,
    Prepared,
}

/// The stored dataset record (`dataset.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DatasetRecord {
    pub schema_version: String,
    pub id: String,
    pub kind: DatasetKind,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub source: SourceFile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared: Option<Prepared>,
    /// Raw: the file SHA-256. Prepared: SHA-256 over the parent digest, mapping digest,
    /// transforms and the canonical/profile-map/lineage digests.
    pub digest: String,
}

// ---------------------------------------------------------------------------------------
// Issues
// ---------------------------------------------------------------------------------------

/// Issue severity. `error` blocks preparation until resolved.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// Stable issue codes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum IssueCode {
    InvalidMapping,
    AmbiguousUnits,
    InconsistentMetadata,
    DuplicateTime,
    NonMonotonicInputOrder,
    NonfiniteValue,
    InvalidNumber,
    NegativeTime,
    NegativeConcentration,
    BlqAndMissingConflict,
    ZeroVsBlq,
    IdCollisionAcrossPeriod,
    MissingDoseMetadata,
    ZeroDose,
    NominalOnlyTime,
    UnsupportedTimeFormat,
    UnknownRoute,
    BlankConcentration,
    InvalidFlag,
    BlankRequiredValue,
    /// A grouping column is blank or `NA` for a whole profile (kept as a missing group).
    MissingGroupValue,
}

/// One inspection finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Issue {
    pub code: IssueCode,
    pub severity: Severity,
    pub message: String,
    /// Original 1-based data-row numbers (at most 50).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<usize>,
    /// Total affected rows (may exceed `rows.len()`).
    pub row_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columns: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Bounded dataset summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Summary {
    pub rows: usize,
    pub columns: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profiles: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples_per_profile: Option<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_range: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blq_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub routes: BTreeMap<String, usize>,
    /// Column-name suggestions per role. Based on header names only (never on values).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub name_suggestions: BTreeMap<String, String>,
}

/// Result of [`inspect`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Inspection {
    pub dataset_id: String,
    pub summary: Summary,
    pub issues: Vec<Issue>,
    /// True when an `error` issue blocks preparation.
    pub blocking: bool,
    /// True when more than [`MAX_ISSUES`] issues were found.
    pub truncated: bool,
}

// ---------------------------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------------------------

/// Limits on imported data.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DataLimits {
    pub max_bytes: u64,
    pub max_rows: usize,
    pub max_profiles: usize,
}

impl Default for DataLimits {
    fn default() -> Self {
        Self {
            max_bytes: 256 * 1024 * 1024,
            max_rows: 5_000_000,
            max_profiles: 1_000_000,
        }
    }
}

fn limit(message: String) -> AppError {
    AppError::new(ErrorCode::ResourceLimit, Stage::Import, message)
}

/// Import a CSV file from inside the workspace as an immutable raw dataset.
pub fn import(ws: &Workspace, user_path: &str, limits: &DataLimits) -> AppResult<DatasetRecord> {
    let path = ws.resolve_input_file(user_path)?;
    let meta =
        std::fs::metadata(&path).map_err(|e| AppError::internal(Stage::Import, e.to_string()))?;
    if meta.len() > limits.max_bytes {
        return Err(limit(format!(
            "{user_path} is {} bytes; the limit is {}",
            meta.len(),
            limits.max_bytes
        )));
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if !(lower.ends_with(".csv") || lower.ends_with(".txt")) {
        return Err(AppError::new(
            ErrorCode::InvalidInput,
            Stage::Import,
            "only CSV files (.csv or .txt) can be imported; archives and other formats are not accepted",
        ));
    }
    let bytes =
        std::fs::read(&path).map_err(|e| AppError::internal(Stage::Import, e.to_string()))?;
    let (header, records) = parse_csv(&bytes)?;
    if records.is_empty() {
        return Err(AppError::new(
            ErrorCode::InvalidInput,
            Stage::Import,
            "the CSV has no data rows",
        ));
    }
    if records.len() > limits.max_rows {
        return Err(limit(format!(
            "{} rows exceed the limit of {}",
            records.len(),
            limits.max_rows
        )));
    }
    let digest = ws.put_object(&bytes)?;
    let (id, dir) = ws.create_object(ObjectKind::Dataset)?;
    let record = DatasetRecord {
        schema_version: DATASET_SCHEMA.into(),
        id: id.clone(),
        kind: DatasetKind::Raw,
        created_at: now_rfc3339(),
        parent: None,
        source: SourceFile {
            file_name: path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            sha256: digest.clone(),
            bytes: bytes.len() as u64,
            header,
            rows: records.len(),
        },
        prepared: None,
        digest,
    };
    write_json(&dir.join("dataset.json"), &record)?;
    ws.audit(
        "dataset.import",
        &[("dataset", &id), ("sha256", &record.digest)],
    );
    Ok(record)
}

/// Load a dataset record, verifying stored digests.
pub fn load(ws: &Workspace, id: &str) -> AppResult<DatasetRecord> {
    let dir = ws.object_dir(ObjectKind::Dataset, id)?;
    let record: DatasetRecord = read_json(&dir.join("dataset.json"))?;
    if record.id != id {
        return Err(AppError::new(
            ErrorCode::PlanMismatch,
            Stage::Workspace,
            "dataset record id mismatch",
        ));
    }
    ws.get_object(&record.source.sha256)?;
    if let Some(p) = &record.prepared {
        for (file, expected) in [
            ("canonical.csv", &p.canonical_sha256),
            ("profile_map.csv", &p.profile_map_sha256),
            ("row_lineage.csv", &p.lineage_sha256),
        ] {
            let got = crate::store::sha256_file(&dir.join(file))?;
            if &got != expected {
                return Err(AppError::new(
                    ErrorCode::PlanMismatch,
                    Stage::Workspace,
                    format!("{file} of dataset {id} has been altered"),
                ));
            }
        }
    }
    Ok(record)
}

/// Directory of a dataset.
pub fn dataset_dir(ws: &Workspace, id: &str) -> AppResult<PathBuf> {
    ws.object_dir(ObjectKind::Dataset, id)
}

fn parse_csv(bytes: &[u8]) -> AppResult<(Vec<String>, Vec<csv::StringRecord>)> {
    let mut reader = csv::ReaderBuilder::new().flexible(false).from_reader(bytes);
    let header: Vec<String> = reader
        .headers()
        .map_err(|e| {
            AppError::new(
                ErrorCode::InvalidInput,
                Stage::Import,
                format!("CSV header: {e}"),
            )
        })?
        .iter()
        .map(|h| h.trim().to_string())
        .collect();
    let mut seen = BTreeSet::new();
    for h in &header {
        if !seen.insert(h.clone()) {
            return Err(AppError::new(
                ErrorCode::InvalidInput,
                Stage::Import,
                format!("duplicate CSV column {h:?}"),
            ));
        }
    }
    let records = reader
        .records()
        .enumerate()
        .map(|(i, r)| {
            r.map_err(|e| {
                AppError::new(
                    ErrorCode::InvalidInput,
                    Stage::Import,
                    format!("CSV data row {}: {e}", i + 1),
                )
                .rows([i + 1])
            })
        })
        .collect::<AppResult<Vec<_>>>()?;
    Ok((header, records))
}

// ---------------------------------------------------------------------------------------
// Parsing rows under a mapping
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Row {
    source_row: usize,
    identity: Vec<String>,
    treatment: Option<String>,
    sequence: Option<String>,
    time: String,
    conc: String,
    dose: Option<String>,
    route: Option<String>,
    nominal_time: Option<String>,
    infusion_duration: Option<String>,
    lloq: Option<String>,
    blq: Option<String>,
    missing: Option<String>,
    excluded: Option<String>,
    interval: Option<String>,
    /// Raw (trimmed) values of the mapping's grouping columns, in order.
    groups: Vec<String>,
}

fn col_index(header: &[String], name: &str, role: &str) -> AppResult<usize> {
    header.iter().position(|h| h == name).ok_or_else(|| {
        AppError::new(
            ErrorCode::InvalidMapping,
            Stage::Mapping,
            format!(
                "mapping {role} = {name:?} is not a column of the dataset (columns: {})",
                header.join(", ")
            ),
        )
        .field(role)
    })
}

fn rows_under(
    mapping: &Mapping,
    header: &[String],
    records: &[csv::StringRecord],
) -> AppResult<Vec<Row>> {
    let mut seen_cols = BTreeMap::new();
    for (role, col) in mapping.columns() {
        if let Some(other) = seen_cols.insert(col.to_string(), role) {
            return Err(AppError::new(
                ErrorCode::InvalidMapping,
                Stage::Mapping,
                format!("column {col:?} is mapped to both {other} and {role}"),
            ));
        }
    }
    let identity: Vec<usize> = mapping
        .identity_roles()
        .iter()
        .map(|(role, col)| col_index(header, col, role))
        .collect::<AppResult<_>>()?;
    let idx = |c: &Option<String>, role: &str| -> AppResult<Option<usize>> {
        c.as_deref().map(|c| col_index(header, c, role)).transpose()
    };
    let time = col_index(header, &mapping.time, "time")?;
    let conc = col_index(header, &mapping.concentration, "concentration")?;
    let treatment = idx(&mapping.treatment, "treatment")?;
    let sequence = idx(&mapping.sequence, "sequence")?;
    let dose = idx(&mapping.dose, "dose")?;
    let route = idx(&mapping.route, "route")?;
    let nominal = idx(&mapping.nominal_time, "nominal_time")?;
    let infusion = idx(&mapping.infusion_duration, "infusion_duration")?;
    let lloq = idx(&mapping.lloq, "lloq")?;
    let blq = idx(&mapping.blq, "blq")?;
    let missing = idx(&mapping.missing, "missing")?;
    let excluded = idx(&mapping.excluded, "excluded")?;
    let interval = idx(&mapping.interval, "interval")?;
    opnca_io::grouping::check_group_column_names(&mapping.groups).map_err(|e| {
        AppError::new(ErrorCode::InvalidMapping, Stage::Mapping, e.to_string()).field("groups")
    })?;
    let groups: Vec<usize> = mapping
        .groups
        .iter()
        .map(|c| col_index(header, c, "groups"))
        .collect::<AppResult<_>>()?;
    let get = |r: &csv::StringRecord, i: usize| r.get(i).unwrap_or_default().trim().to_string();
    Ok(records
        .iter()
        .enumerate()
        .map(|(i, r)| Row {
            source_row: i + 1,
            identity: identity.iter().map(|&c| get(r, c)).collect(),
            treatment: treatment.map(|c| get(r, c)),
            sequence: sequence.map(|c| get(r, c)),
            time: get(r, time),
            conc: get(r, conc),
            dose: dose.map(|c| get(r, c)),
            route: route.map(|c| get(r, c)),
            nominal_time: nominal.map(|c| get(r, c)),
            infusion_duration: infusion.map(|c| get(r, c)),
            lloq: lloq.map(|c| get(r, c)),
            blq: blq.map(|c| get(r, c)),
            missing: missing.map(|c| get(r, c)),
            excluded: excluded.map(|c| get(r, c)),
            interval: interval.map(|c| get(r, c)),
            groups: groups.iter().map(|&c| get(r, c)).collect(),
        })
        .collect())
}

/// Composite profile key. Identity values are joined with `|`; a literal `|` or `\` in a
/// value is escaped with `\` (shared with the R interface's multi-column `id`).
fn profile_key(identity: &[String]) -> String {
    opnca_io::grouping::composite_profile_key(identity)
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "" => Some(false),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Num {
    Finite(f64),
    NonFinite,
    Blank,
    TimeLike,
    Invalid,
}

fn parse_num(raw: &str) -> Num {
    let t = raw.trim();
    if t.is_empty() {
        return Num::Blank;
    }
    match t.parse::<f64>() {
        Ok(x) if x.is_finite() => Num::Finite(x),
        Ok(_) => Num::NonFinite,
        Err(_) => {
            let looks_like_clock_or_date = t.contains(':')
                || (t.matches('-').count() >= 2 && t.chars().any(|c| c.is_ascii_digit()))
                || t.contains('T') && t.chars().filter(|c| c.is_ascii_digit()).count() >= 4;
            if looks_like_clock_or_date {
                Num::TimeLike
            } else {
                Num::Invalid
            }
        }
    }
}

struct IssueBuilder {
    issues: BTreeMap<(IssueCode, String), Issue>,
}

impl IssueBuilder {
    fn new() -> Self {
        Self {
            issues: BTreeMap::new(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        code: IssueCode,
        severity: Severity,
        column: &str,
        row: Option<usize>,
        profile: Option<&str>,
        message: impl FnOnce() -> String,
        hint: Option<&str>,
    ) {
        let entry = self
            .issues
            .entry((code, column.to_string()))
            .or_insert_with(|| Issue {
                code,
                severity,
                message: message(),
                rows: Vec::new(),
                row_count: 0,
                columns: if column.is_empty() {
                    vec![]
                } else {
                    vec![column.to_string()]
                },
                profiles: Vec::new(),
                hint: hint.map(str::to_string),
            });
        if let Some(r) = row {
            entry.row_count += 1;
            if entry.rows.len() < MAX_REPORTED_ROWS {
                entry.rows.push(r);
            }
        }
        if let Some(p) = profile {
            if entry.profiles.len() < 20 && !entry.profiles.iter().any(|x| x == p) {
                entry.profiles.push(p.to_string());
            }
        }
    }
    fn finish(self) -> (Vec<Issue>, bool) {
        let mut issues: Vec<Issue> = self.issues.into_values().collect();
        issues.sort_by(|a, b| b.severity.cmp(&a.severity).then(a.code.cmp(&b.code)));
        let truncated = issues.len() > MAX_ISSUES;
        issues.truncate(MAX_ISSUES);
        (issues, truncated)
    }
}

fn name_suggestions(header: &[String]) -> BTreeMap<String, String> {
    let candidates: &[(&str, &[&str])] = &[
        (
            "subject",
            &["USUBJID", "SUBJID", "SUBJECT", "ID", "SUBJECT_ID"],
        ),
        ("study", &["STUDYID", "STUDY"]),
        ("period", &["PERIOD", "APERIOD", "OCC"]),
        ("analyte", &["ANALYTE", "PARAM", "PCTEST", "PCTESTCD"]),
        ("treatment", &["TREATMENT", "TRT", "TRTA", "FORM"]),
        ("sequence", &["SEQUENCE", "SEQ", "TRTSEQA"]),
        (
            "time",
            &["ACTUAL_TIME", "AFRLT", "ARELTM", "TAFD", "TIME", "ATIME"],
        ),
        (
            "nominal_time",
            &["NOMINAL_TIME", "NFRLT", "NRELTM", "NTIME", "NOMTIME"],
        ),
        (
            "concentration",
            &["CONC", "AVAL", "PCSTRESN", "DV", "CONCENTRATION"],
        ),
        ("dose", &["DOSE", "DOSEA", "AMT", "EXDOSE"]),
        ("route", &["ROUTE", "EXROUTE"]),
        ("lloq", &["LLOQ", "PCLLOQ"]),
        ("blq", &["BLQ", "BLQFL"]),
        ("missing", &["MISSING", "MISSFL"]),
        ("excluded", &["EXCLUDED", "EXCLFL"]),
        ("interval", &["TAU", "II", "INTERVAL"]),
        ("infusion_duration", &["INFUSION_DURATION", "DUR", "TINF"]),
    ];
    let mut out = BTreeMap::new();
    for (role, names) in candidates {
        if let Some(h) = names
            .iter()
            .find_map(|n| header.iter().find(|h| h.eq_ignore_ascii_case(n)))
        {
            out.insert((*role).to_string(), h.clone());
        }
    }
    out
}

/// Inspect a dataset, optionally under a mapping. Without a mapping only a header
/// summary and name-based suggestions are returned.
pub fn inspect(ws: &Workspace, id: &str, mapping: Option<&Mapping>) -> AppResult<Inspection> {
    let record = load(ws, id)?;
    let bytes = ws.get_object(&record.source.sha256)?;
    let (header, records) = parse_csv(&bytes)?;
    let mut summary = Summary {
        rows: records.len(),
        columns: header.clone(),
        profiles: None,
        samples_per_profile: None,
        time_range: None,
        blq_rows: None,
        missing_rows: None,
        excluded_rows: None,
        routes: BTreeMap::new(),
        name_suggestions: name_suggestions(&header),
    };
    let Some(mapping) = mapping else {
        return Ok(Inspection {
            dataset_id: id.to_string(),
            summary,
            issues: Vec::new(),
            blocking: false,
            truncated: false,
        });
    };
    let rows = rows_under(mapping, &header, &records)?;
    let (issues, truncated, stats) = check_rows(mapping, &header, &rows, &[]);
    summary.profiles = Some(stats.profiles);
    summary.samples_per_profile = stats.samples;
    summary.time_range = stats.time_range;
    summary.blq_rows = Some(stats.blq);
    summary.missing_rows = Some(stats.missing);
    summary.excluded_rows = Some(stats.excluded);
    summary.routes = stats.routes;
    let blocking = issues.iter().any(|i| i.severity == Severity::Error);
    Ok(Inspection {
        dataset_id: id.to_string(),
        summary,
        issues,
        blocking,
        truncated,
    })
}

#[derive(Default)]
struct Stats {
    profiles: usize,
    samples: Option<(usize, usize)>,
    time_range: Option<(f64, f64)>,
    blq: usize,
    missing: usize,
    excluded: usize,
    routes: BTreeMap<String, usize>,
}

/// Validate parsed rows. `excluded_override` marks rows already excluded by transforms.
fn check_rows(
    mapping: &Mapping,
    header: &[String],
    rows: &[Row],
    extra_routes: &[(String, RouteToken)],
) -> (Vec<Issue>, bool, Stats) {
    let mut b = IssueBuilder::new();
    let mut stats = Stats::default();
    if let Some(units) = mapping.units.filter(|u| !u.is_canonical()) {
        b.add(
            IssueCode::AmbiguousUnits,
            Severity::Error,
            "",
            None,
            None,
            || {
                format!(
                    "declared units ({}, {}, {}) differ from the units results are labelled with (ng/mL, h, mg)",
                    units.concentration.token(),
                    units.time.token(),
                    units.dose.token()
                )
            },
            Some("add a {\"op\": \"convert_units\", \"reason\": …} transform when preparing"),
        );
    } else if mapping.units.is_none() {
        b.add(
            IssueCode::AmbiguousUnits,
            Severity::Error,
            "",
            None,
            None,
            || "units are not declared; opnca never infers units from values".into(),
            Some("add mapping.units = {concentration, time, dose}, e.g. {\"concentration\": \"ng/mL\", \"time\": \"h\", \"dose\": \"mg\"}"),
        );
    }
    if mapping.dose.is_none() {
        b.add(
            IssueCode::MissingDoseMetadata,
            Severity::Error,
            "dose",
            None,
            None,
            || "no dose column is mapped; a missing dose is not the same as zero".into(),
            Some("map the dose column or add {\"op\": \"set_constant\", \"field\": \"dose\", …}"),
        );
    }
    if mapping.route.is_none() {
        b.add(
            IssueCode::InvalidMapping,
            Severity::Error,
            "route",
            None,
            None,
            || "no route column is mapped; there is no default route".into(),
            Some("map the route column or add {\"op\": \"set_constant\", \"field\": \"route\", …}"),
        );
    }
    let lower = mapping.time.to_ascii_lowercase();
    if mapping.nominal_time.as_deref() == Some(mapping.time.as_str())
        || ["nom", "nfrlt", "nreltm", "ntime", "sched", "planned"]
            .iter()
            .any(|p| lower.contains(p))
    {
        b.add(IssueCode::NominalOnlyTime, Severity::Warning, &mapping.time, None, None,
            || format!("time column {:?} looks like nominal (scheduled) time; calculations use actual times", mapping.time),
            Some("map the actual elapsed-time column as `time`; nominal times are never substituted for actual times"));
    }

    let identity_names: Vec<&str> = mapping.identity_roles().iter().map(|(_, c)| *c).collect();
    let unmapped_identity_like: Vec<&String> = header
        .iter()
        .filter(|h| {
            let u = h.to_ascii_uppercase();
            [
                "PERIOD", "APERIOD", "OCC", "ANALYTE", "PCTEST", "PARAM", "VISIT",
            ]
            .iter()
            .any(|n| u == *n || u.starts_with(n))
                && !identity_names.contains(&h.as_str())
                && mapping.treatment.as_deref() != Some(h.as_str())
        })
        .collect();

    let route_of = |raw: &str| -> Option<RouteToken> {
        extra_routes
            .iter()
            .rev()
            .find(|(f, _)| f == raw)
            .map(|(_, t)| *t)
            .or_else(|| mapping.route_values.get(raw).copied())
            .or_else(|| RouteToken::from_raw(raw))
    };

    let mut by_profile: HashMap<String, Vec<&Row>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;

    for row in rows {
        let key = profile_key(&row.identity);
        if row.identity.iter().any(String::is_empty) {
            b.add(
                IssueCode::BlankRequiredValue,
                Severity::Error,
                &mapping.subject,
                Some(row.source_row),
                None,
                || "an identity value is blank".into(),
                None,
            );
        }
        let flag = |raw: &Option<String>, col: &Option<String>, b: &mut IssueBuilder| -> bool {
            match raw {
                None => false,
                Some(v) => parse_flag(v).unwrap_or_else(|| {
                    b.add(
                        IssueCode::InvalidFlag,
                        Severity::Error,
                        col.as_deref().unwrap_or(""),
                        Some(row.source_row),
                        Some(&key),
                        || "flag values must be true/false, 1/0, yes/no, t/f, y/n or blank".into(),
                        None,
                    );
                    false
                }),
            }
        };
        let is_blq = flag(&row.blq, &mapping.blq, &mut b);
        let is_missing = flag(&row.missing, &mapping.missing, &mut b);
        let is_excluded = flag(&row.excluded, &mapping.excluded, &mut b);
        stats.blq += usize::from(is_blq);
        stats.missing += usize::from(is_missing);
        stats.excluded += usize::from(is_excluded);
        if is_blq && is_missing {
            b.add(
                IssueCode::BlqAndMissingConflict,
                Severity::Error,
                "",
                Some(row.source_row),
                Some(&key),
                || "a sample is flagged both BLQ and missing".into(),
                Some(
                    "a sample is either below the quantification limit or not available, not both",
                ),
            );
        }
        match parse_num(&row.time) {
            Num::Finite(t) => {
                tmin = tmin.min(t);
                tmax = tmax.max(t);
                if t < 0.0 {
                    b.add(IssueCode::NegativeTime, Severity::Warning, &mapping.time, Some(row.source_row), Some(&key),
                        || "negative elapsed times (samples before the dose) are treated as pre-dose".into(), None);
                }
            }
            Num::TimeLike => b.add(IssueCode::UnsupportedTimeFormat, Severity::Error, &mapping.time, Some(row.source_row), Some(&key),
                || "time values look like clock times or dates; opnca needs numeric elapsed time since dose".into(),
                Some("derive elapsed time from dose outside opnca and map that column; timestamps and time zones are not interpreted")),
            Num::NonFinite => b.add(IssueCode::NonfiniteValue, Severity::Error, &mapping.time, Some(row.source_row), Some(&key),
                || "non-finite time".into(), None),
            Num::Blank => b.add(IssueCode::BlankRequiredValue, Severity::Error, &mapping.time, Some(row.source_row), Some(&key),
                || "blank time".into(), None),
            Num::Invalid => b.add(IssueCode::InvalidNumber, Severity::Error, &mapping.time, Some(row.source_row), Some(&key),
                || "time is not a number".into(), None),
        }
        match parse_num(&row.conc) {
            Num::Finite(c) => {
                if c < 0.0 {
                    b.add(IssueCode::NegativeConcentration, Severity::Error, &mapping.concentration, Some(row.source_row), Some(&key),
                        || "negative concentration".into(), Some("correct the source data, or exclude the rows with a documented reason"));
                }
                let t = match parse_num(&row.time) { Num::Finite(t) => t, _ => 0.0 };
                if c == 0.0 && !is_blq && t > 0.0 && !is_excluded {
                    b.add(IssueCode::ZeroVsBlq, Severity::Warning, &mapping.concentration, Some(row.source_row), Some(&key),
                        || "post-dose concentration recorded as 0 without a BLQ flag; an observed zero and a BLQ result are handled differently".into(),
                        Some("if these are below the quantification limit, map a BLQ flag column so the BLQ policy applies"));
                }
            }
            Num::Blank if is_blq || is_missing => {}
            Num::Blank => b.add(IssueCode::BlankConcentration, Severity::Error, &mapping.concentration, Some(row.source_row), Some(&key),
                || "blank concentration without a BLQ or missing flag".into(),
                Some("flag the sample as missing or BLQ; a blank is never read as zero")),
            Num::NonFinite => b.add(IssueCode::NonfiniteValue, Severity::Error, &mapping.concentration, Some(row.source_row), Some(&key),
                || "non-finite concentration (NaN or infinity)".into(),
                Some("use {\"op\": \"drop_nonfinite_as_missing\", \"reason\": …} to treat them as missing")),
            Num::TimeLike | Num::Invalid => b.add(IssueCode::InvalidNumber, Severity::Error, &mapping.concentration, Some(row.source_row), Some(&key),
                || "concentration is not a number".into(), None),
        }
        for (raw, col, code_blank, required) in [
            (
                &row.dose,
                &mapping.dose,
                IssueCode::MissingDoseMetadata,
                true,
            ),
            (
                &row.nominal_time,
                &mapping.nominal_time,
                IssueCode::BlankRequiredValue,
                true,
            ),
            (
                &row.infusion_duration,
                &mapping.infusion_duration,
                IssueCode::BlankRequiredValue,
                true,
            ),
            (
                &row.lloq,
                &mapping.lloq,
                IssueCode::BlankRequiredValue,
                true,
            ),
            (
                &row.interval,
                &mapping.interval,
                IssueCode::BlankRequiredValue,
                true,
            ),
        ] {
            let (Some(raw), Some(col)) = (raw, col) else {
                continue;
            };
            match parse_num(raw) {
                Num::Finite(x) => {
                    if col == mapping.dose.as_ref().unwrap_or(&String::new()) && x == 0.0 {
                        b.add(IssueCode::ZeroDose, Severity::Warning, col, Some(row.source_row), Some(&key),
                            || "dose recorded as 0; dose-normalised and clearance metrics will not be estimable".into(), None);
                    }
                }
                // An excluded row is out of the analysis, so a blank dose, duration, LLOQ or
                // interval on it blocks nothing; the engines read them from retained rows.
                Num::Blank if is_excluded => {}
                Num::Blank if required => b.add(
                    code_blank,
                    Severity::Error,
                    col,
                    Some(row.source_row),
                    Some(&key),
                    || format!("blank value in {col}"),
                    None,
                ),
                Num::Blank => {}
                _ => b.add(
                    IssueCode::InvalidNumber,
                    Severity::Error,
                    col,
                    Some(row.source_row),
                    Some(&key),
                    || format!("{col} is not a finite number"),
                    None,
                ),
            }
        }
        if let Some(raw) = &row.route {
            match route_of(raw) {
                // A route on an excluded row neither counts nor blocks (see above).
                _ if is_excluded => {}
                Some(t) => *stats.routes.entry(t.token().to_string()).or_default() += 1,
                None => b.add(
                    IssueCode::UnknownRoute,
                    Severity::Error,
                    mapping.route.as_deref().unwrap_or(""),
                    Some(row.source_row),
                    Some(&key),
                    || {
                        format!(
                            "route {raw:?} is not recognised (accepted: {})",
                            opnca_io::input::ACCEPTED_ROUTES
                        )
                    },
                    Some("add mapping.route_values or a recode_route transform"),
                ),
            }
        }
        if !by_profile.contains_key(&key) {
            order.push(key.clone());
        }
        by_profile.entry(key).or_default().push(row);
    }

    // Per-profile checks.
    let mut counts = Vec::new();
    for key in &order {
        let rows = &by_profile[key];
        counts.push(rows.len());
        // Metadata consistency is judged on the retained (non-excluded) rows only: an
        // excluded row (a predose record, a withdrawn sample, a profile left out of the
        // analysis) is allowed to carry blank or different metadata, and the engines read a
        // profile's dose and route from its retained rows. A fully excluded profile has no
        // metadata to agree.
        let retained: Vec<&Row> = rows
            .iter()
            .copied()
            .filter(|r| !r.excluded.as_deref().and_then(parse_flag).unwrap_or(false))
            .collect();
        let consistency_rows = &retained;
        // Metadata consistency.
        for (name, get) in [
            (
                "dose",
                (|r: &Row| r.dose.clone()) as fn(&Row) -> Option<String>,
            ),
            ("route", |r: &Row| r.route.clone()),
            ("interval", |r: &Row| r.interval.clone()),
            ("infusion_duration", |r: &Row| r.infusion_duration.clone()),
            ("treatment", |r: &Row| r.treatment.clone()),
            ("sequence", |r: &Row| r.sequence.clone()),
        ] {
            let normalise = |v: Option<String>| -> Option<String> {
                v.map(|s| match parse_num(&s) {
                    Num::Finite(x) => format!("{x}"),
                    _ if name == "route" => {
                        route_of(&s).map(|t| t.token().to_string()).unwrap_or(s)
                    }
                    _ => s,
                })
            };
            let distinct: BTreeSet<Option<String>> =
                consistency_rows.iter().map(|r| normalise(get(r))).collect();
            if distinct.len() > 1 {
                for r in consistency_rows.iter() {
                    b.add(IssueCode::InconsistentMetadata, Severity::Error, name, Some(r.source_row), Some(key),
                        || format!("{name} differs within a profile; per-profile metadata must be constant"),
                        Some("check the identity mapping (add period/analyte/occasion columns) or correct the source data"));
                }
            }
        }
        // Grouping columns: constant within the profile (after normalisation); a
        // profile whose value is missing everywhere is its own (missing) group.
        for (g, col) in mapping.groups.iter().enumerate() {
            let distinct: BTreeSet<Option<String>> = rows
                .iter()
                .map(|r| opnca_io::grouping::normalize_group_value(&r.groups[g]))
                .collect();
            if distinct.len() > 1 {
                for r in rows.iter() {
                    b.add(IssueCode::InconsistentMetadata, Severity::Error, col, Some(r.source_row), Some(key),
                        || format!("grouping column {col} differs within a profile; a grouping value must be constant within a profile"),
                        Some("check the identity mapping (add study/period/analyte/occasion columns) or correct the source data"));
                }
            } else if distinct.iter().all(Option::is_none) {
                b.add(IssueCode::MissingGroupValue, Severity::Warning, col, rows.first().map(|r| r.source_row), Some(key),
                    || format!("grouping column {col} is blank or NA for the profile; it is reported as its own (missing) group"),
                    None);
            }
        }
        // Duplicate times and input order.
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut last = f64::NEG_INFINITY;
        let mut non_monotonic = false;
        let mut duplicates = false;
        for r in rows.iter() {
            if let Num::Finite(t) = parse_num(&r.time) {
                if t < last {
                    non_monotonic = true;
                }
                last = t;
                let is_excluded = r.excluded.as_deref().and_then(parse_flag).unwrap_or(false);
                if is_excluded {
                    continue;
                }
                if seen.insert(format!("{t}"), r.source_row).is_some() {
                    duplicates = true;
                    b.add(IssueCode::DuplicateTime, Severity::Error, &mapping.time, Some(r.source_row), Some(key),
                        || "two non-excluded samples of one profile share a time".into(),
                        Some("map the identity columns that distinguish them (period, analyte, occasion), or use resolve_duplicate_times with a documented authority"));
                }
            }
        }
        if non_monotonic {
            b.add(IssueCode::NonMonotonicInputOrder, Severity::Info, &mapping.time, None, Some(key),
                || "rows are not in time order within a profile; they are sorted by actual time, and lineage keeps the original rows".into(), None);
        }
        if duplicates && !unmapped_identity_like.is_empty() {
            b.add(IssueCode::IdCollisionAcrossPeriod, Severity::Error, "", None, Some(key),
                || format!(
                    "duplicate times within a profile while identity-like columns are unmapped ({}); profiles from different periods/analytes may be merged",
                    unmapped_identity_like.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                ),
                Some("add the column(s) to the mapping (period, analyte or occasion)"));
        }
    }
    stats.profiles = order.len();
    stats.samples = counts
        .iter()
        .min()
        .zip(counts.iter().max())
        .map(|(a, b)| (*a, *b));
    stats.time_range = (tmin <= tmax).then_some((tmin, tmax));
    let (issues, truncated) = b.finish();
    (issues, truncated, stats)
}

// ---------------------------------------------------------------------------------------
// Preparation
// ---------------------------------------------------------------------------------------

/// Identity values, treatment, sequence, row count and normalised grouping values of one
/// profile.
type ProfileRowInfo = (
    Vec<String>,
    Option<String>,
    Option<String>,
    usize,
    Vec<Option<String>>,
);

/// Preview or result of a preparation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Preparation {
    /// `None` for a preview.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<DatasetRecord>,
    pub parent: String,
    /// Issues remaining after the transforms (an `error` blocks preparation).
    pub issues: Vec<Issue>,
    /// First changes (at most 200); all are stored with the dataset.
    pub changes: Vec<Change>,
    pub change_count: usize,
    pub profiles: usize,
    pub rows: usize,
    pub excluded_rows: usize,
    pub preview: bool,
}

/// The canonical columns written to `canonical.csv`.
pub mod canonical {
    pub const PROFILE_KEY: &str = "PROFILE_KEY";
    pub const STUDY: &str = "STUDY";
    pub const SUBJECT: &str = "SUBJECT";
    pub const PERIOD: &str = "PERIOD";
    pub const ANALYTE: &str = "ANALYTE";
    pub const OCCASION: &str = "OCCASION";
    pub const TREATMENT: &str = "TREATMENT";
    pub const SEQUENCE: &str = "SEQUENCE";
    pub const ACTUAL_TIME: &str = "ACTUAL_TIME";
    pub const NOMINAL_TIME: &str = "NOMINAL_TIME";
    pub const CONC: &str = "CONC";
    pub const DOSE: &str = "DOSE";
    pub const ROUTE: &str = "ROUTE";
    pub const INFUSION_DURATION: &str = "INFUSION_DURATION";
    pub const LLOQ: &str = "LLOQ";
    pub const BLQ: &str = "BLQ";
    pub const MISSING: &str = "MISSING";
    pub const EXCLUDED: &str = "EXCLUDED";
    pub const INTERVAL: &str = "INTERVAL";
    pub const SOURCE_ROW: &str = "SOURCE_ROW";
    /// Prefix of a grouping column in `canonical.csv` and `profile_map.csv`, so a
    /// grouping column never clashes with a canonical column (e.g. `GROUP:DOSE` keeps the
    /// source dose label beside the converted `DOSE`).
    pub const GROUP_PREFIX: &str = "GROUP:";

    pub fn group_header(column: &str) -> String {
        format!("{GROUP_PREFIX}{column}")
    }
}

fn require_text(value: &str, what: &str, index: usize) -> AppResult<()> {
    if value.trim().is_empty() {
        return Err(AppError::new(
            ErrorCode::InvalidSetting,
            Stage::Preparation,
            format!("transform {index} needs a non-empty {what}"),
        ));
    }
    Ok(())
}

fn fmt_num(x: f64) -> String {
    format!("{x}")
}

/// Prepare a dataset: apply `transforms` under `mapping`, validate, and (unless
/// `preview`) store a new immutable prepared dataset whose parent is `parent_id`.
pub fn prepare(
    ws: &Workspace,
    parent_id: &str,
    mapping: &Mapping,
    transforms: &[Transform],
    actor: Actor,
    preview: bool,
) -> AppResult<Preparation> {
    let parent = load(ws, parent_id)?;
    if parent.kind != DatasetKind::Raw {
        return Err(AppError::new(
            ErrorCode::InvalidState,
            Stage::Preparation,
            format!(
                "{parent_id} is already prepared; prepare from its raw parent {}",
                parent.parent.clone().unwrap_or_default()
            ),
        ));
    }
    let bytes = ws.get_object(&parent.source.sha256)?;
    let (header, records) = parse_csv(&bytes)?;
    let mut rows = rows_under(mapping, &header, &records)?;
    let mut changes: Vec<Change> = Vec::new();
    let mut extra_routes: Vec<(String, RouteToken)> = Vec::new();
    let mut working = mapping.clone();
    let mut converted = false;
    let mut excluded_by_transform: BTreeSet<usize> = BTreeSet::new();
    let mut set_fields: BTreeSet<&'static str> = BTreeSet::new();

    for (i, t) in transforms.iter().enumerate() {
        require_text(t.reason(), "reason", i)?;
        if let Some(a) = t.authority() {
            require_text(a, "authority", i)?;
        }
        let mut record = |row: usize, field: &str, before: String, after: String| {
            changes.push(Change {
                transform: i,
                rule: t.rule().into(),
                source_row: row,
                field: field.into(),
                before,
                after,
                reason: t.reason().into(),
            });
        };
        match t {
            Transform::ConvertUnits { .. } => {
                let units = working.units.ok_or_else(|| {
                    AppError::new(
                        ErrorCode::AmbiguousUnits,
                        Stage::Preparation,
                        "convert_units needs declared mapping.units",
                    )
                })?;
                if converted {
                    return Err(AppError::new(
                        ErrorCode::InvalidSetting,
                        Stage::Preparation,
                        "convert_units given twice",
                    ));
                }
                converted = true;
                let ft = units.time.to_hours();
                let fc = units.concentration.to_ng_per_ml();
                let fd = units.dose.to_mg();
                for r in rows.iter_mut() {
                    for (field, value, factor) in [
                        ("time", &mut r.time, ft),
                        ("concentration", &mut r.conc, fc),
                    ] {
                        if let Num::Finite(x) = parse_num(value) {
                            if factor != 1.0 {
                                let after = fmt_num(x * factor);
                                record(r.source_row, field, value.clone(), after.clone());
                                *value = after;
                            }
                        }
                    }
                    for (field, value, factor) in [
                        ("nominal_time", &mut r.nominal_time, ft),
                        ("infusion_duration", &mut r.infusion_duration, ft),
                        ("interval", &mut r.interval, ft),
                        ("lloq", &mut r.lloq, fc),
                        ("dose", &mut r.dose, fd),
                    ] {
                        if let Some(v) = value.as_mut() {
                            if let Num::Finite(x) = parse_num(v) {
                                if factor != 1.0 {
                                    let after = fmt_num(x * factor);
                                    record(r.source_row, field, v.clone(), after.clone());
                                    *v = after;
                                }
                            }
                        }
                    }
                }
                working.units = Some(Units::CANONICAL);
            }
            Transform::SetConstant { field, value, .. } => {
                let text = match (field, value) {
                    (ConstantField::Route, Value::String(s)) => RouteToken::from_raw(s)
                        .map(|t| t.token().to_string())
                        .ok_or_else(|| {
                            AppError::new(
                                ErrorCode::InvalidSetting,
                                Stage::Preparation,
                                format!("unknown route {s:?}"),
                            )
                        })?,
                    (ConstantField::Route, _) => {
                        return Err(AppError::new(
                            ErrorCode::InvalidSetting,
                            Stage::Preparation,
                            "route must be a route token",
                        ))
                    }
                    (_, v) => match v.as_f64().filter(|x| x.is_finite() && *x >= 0.0) {
                        Some(x) => fmt_num(x),
                        None => {
                            return Err(AppError::new(
                                ErrorCode::InvalidSetting,
                                Stage::Preparation,
                                format!(
                                    "set_constant {field:?} needs a finite, non-negative number"
                                ),
                            ))
                        }
                    },
                };
                let (name, slot): (&'static str, fn(&mut Row) -> &mut Option<String>) = match field
                {
                    ConstantField::Dose => ("dose", |r| &mut r.dose),
                    ConstantField::Route => ("route", |r| &mut r.route),
                    ConstantField::Interval => ("interval", |r| &mut r.interval),
                    ConstantField::InfusionDuration => {
                        ("infusion_duration", |r| &mut r.infusion_duration)
                    }
                    ConstantField::Lloq => ("lloq", |r| &mut r.lloq),
                };
                set_fields.insert(name);
                for r in rows.iter_mut() {
                    let row = r.source_row;
                    let slot = slot(r);
                    let before = slot.clone().unwrap_or_default();
                    if before != text {
                        record(row, name, before, text.clone());
                    }
                    *slot = Some(text.clone());
                }
                match field {
                    ConstantField::Dose => working.dose.get_or_insert_with(|| "<constant>".into()),
                    ConstantField::Route => {
                        working.route.get_or_insert_with(|| "<constant>".into())
                    }
                    ConstantField::Interval => {
                        working.interval.get_or_insert_with(|| "<constant>".into())
                    }
                    ConstantField::InfusionDuration => working
                        .infusion_duration
                        .get_or_insert_with(|| "<constant>".into()),
                    ConstantField::Lloq => working.lloq.get_or_insert_with(|| "<constant>".into()),
                };
            }
            Transform::ExcludeRows { rows: targets, .. } => {
                let max = rows.len();
                for &target in targets {
                    if target == 0 || target > max {
                        return Err(AppError::new(
                            ErrorCode::InvalidSetting,
                            Stage::Preparation,
                            format!(
                                "exclude_rows: row {target} does not exist (rows are 1..={max})"
                            ),
                        )
                        .rows([target]));
                    }
                    let r = &mut rows[target - 1];
                    let before = r.excluded.clone().unwrap_or_else(|| "false".into());
                    record(r.source_row, "excluded", before, "true".into());
                    r.excluded = Some("true".into());
                    excluded_by_transform.insert(r.source_row);
                }
            }
            Transform::ExcludeProfiles { profiles, .. } => {
                let keys: BTreeSet<String> =
                    rows.iter().map(|r| profile_key(&r.identity)).collect();
                for p in profiles {
                    if !keys.contains(p) {
                        return Err(AppError::new(
                            ErrorCode::InvalidSetting,
                            Stage::Preparation,
                            format!("exclude_profiles: no profile {p:?}"),
                        ));
                    }
                }
                for r in rows.iter_mut() {
                    if profiles.contains(&profile_key(&r.identity)) {
                        let before = r.excluded.clone().unwrap_or_else(|| "false".into());
                        record(r.source_row, "excluded", before, "true".into());
                        r.excluded = Some("true".into());
                        excluded_by_transform.insert(r.source_row);
                    }
                }
            }
            Transform::ResolveDuplicateTimes { keep, .. } => {
                let mut groups: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
                for (idx, r) in rows.iter().enumerate() {
                    let excluded = r.excluded.as_deref().and_then(parse_flag).unwrap_or(false);
                    if let (false, Num::Finite(t)) = (excluded, parse_num(&r.time)) {
                        groups
                            .entry((profile_key(&r.identity), fmt_num(t)))
                            .or_default()
                            .push(idx);
                    }
                }
                for idxs in groups.values().filter(|g| g.len() > 1) {
                    let keep_idx = match keep {
                        KeepRule::First => idxs[0],
                        KeepRule::Last => *idxs.last().unwrap(),
                    };
                    for &idx in idxs.iter().filter(|&&i| i != keep_idx) {
                        let r = &mut rows[idx];
                        let before = r.excluded.clone().unwrap_or_else(|| "false".into());
                        record(r.source_row, "excluded", before, "true".into());
                        r.excluded = Some("true".into());
                        excluded_by_transform.insert(r.source_row);
                    }
                }
            }
            Transform::RecodeRoute { from, to, .. } => {
                extra_routes.push((from.clone(), *to));
                for r in rows.iter_mut() {
                    if r.route.as_deref() == Some(from.as_str()) {
                        record(r.source_row, "route", from.clone(), to.token().into());
                        r.route = Some(to.token().into());
                    }
                }
            }
            Transform::DropNonfiniteAsMissing { .. } => {
                for r in rows.iter_mut() {
                    if parse_num(&r.conc) == Num::NonFinite {
                        record(r.source_row, "concentration", r.conc.clone(), String::new());
                        r.conc.clear();
                        let before = r.missing.clone().unwrap_or_else(|| "false".into());
                        record(r.source_row, "missing", before, "true".into());
                        r.missing = Some("true".into());
                    }
                }
                working.missing.get_or_insert_with(|| "<derived>".into());
            }
        }
    }

    let (issues, _truncated, stats) = check_rows(&working, &header, &rows, &extra_routes);
    let blocking: Vec<&Issue> = issues
        .iter()
        .filter(|i| i.severity == Severity::Error)
        .collect();
    let excluded_rows = rows
        .iter()
        .filter(|r| r.excluded.as_deref().and_then(parse_flag).unwrap_or(false))
        .count();
    let change_count = changes.len();
    let mut result = Preparation {
        dataset: None,
        parent: parent_id.to_string(),
        issues: issues.clone(),
        changes: changes.iter().take(200).cloned().collect(),
        change_count,
        profiles: stats.profiles,
        rows: rows.len(),
        excluded_rows,
        preview,
    };
    if preview {
        return Ok(result);
    }
    if !blocking.is_empty() {
        let codes: BTreeSet<String> = blocking
            .iter()
            .map(|i| {
                serde_json::to_value(i.code)
                    .ok()
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_default()
            })
            .collect();
        let first = blocking[0];
        let code = match first.code {
            IssueCode::AmbiguousUnits => ErrorCode::AmbiguousUnits,
            IssueCode::InconsistentMetadata => ErrorCode::InconsistentMetadata,
            IssueCode::UnsupportedTimeFormat => ErrorCode::UnsupportedTimeFormat,
            IssueCode::InvalidMapping | IssueCode::UnknownRoute => ErrorCode::InvalidMapping,
            _ => ErrorCode::InvalidInput,
        };
        return Err(AppError::new(
            code,
            Stage::Preparation,
            format!(
                "{} blocking issue(s) remain ({}); first: {}",
                blocking.len(),
                codes.into_iter().collect::<Vec<_>>().join(", "),
                first.message
            ),
        )
        .rows(first.rows.clone())
        .hint(first.hint.clone().unwrap_or_else(|| {
            "run inspect_dataset or prepare_dataset with preview = true to see all issues".into()
        })));
    }

    // Write the canonical dataset.
    let mut present: Vec<&'static str> = Vec::new();
    let identity_cols: Vec<&'static str> = mapping
        .identity_roles()
        .iter()
        .map(|(role, _)| match *role {
            "study" => canonical::STUDY,
            "subject" => canonical::SUBJECT,
            "period" => canonical::PERIOD,
            "analyte" => canonical::ANALYTE,
            _ => canonical::OCCASION,
        })
        .collect();
    let opt = |cond: bool, name: &'static str, present: &mut Vec<&'static str>| {
        if cond {
            present.push(name);
        }
    };
    opt(
        mapping.treatment.is_some(),
        canonical::TREATMENT,
        &mut present,
    );
    opt(
        mapping.sequence.is_some(),
        canonical::SEQUENCE,
        &mut present,
    );
    opt(
        working.nominal_time.is_some(),
        canonical::NOMINAL_TIME,
        &mut present,
    );
    opt(
        working.infusion_duration.is_some(),
        canonical::INFUSION_DURATION,
        &mut present,
    );
    opt(working.lloq.is_some(), canonical::LLOQ, &mut present);
    opt(
        working.interval.is_some(),
        canonical::INTERVAL,
        &mut present,
    );

    let mut header_out = vec![canonical::PROFILE_KEY];
    header_out.extend(&identity_cols);
    header_out.extend([
        canonical::ACTUAL_TIME,
        canonical::CONC,
        canonical::DOSE,
        canonical::ROUTE,
    ]);
    header_out.extend(&present);
    let group_headers = mapping.group_headers();
    header_out.extend(group_headers.iter().map(String::as_str));
    header_out.extend([
        canonical::BLQ,
        canonical::MISSING,
        canonical::EXCLUDED,
        canonical::SOURCE_ROW,
    ]);

    let mut csv_out = csv::Writer::from_writer(Vec::new());
    let w = |e: csv::Error| AppError::internal(Stage::Preparation, e.to_string());
    csv_out.write_record(&header_out).map_err(w)?;
    let route_of = |raw: &str| -> String {
        extra_routes
            .iter()
            .rev()
            .find(|(f, _)| f == raw)
            .map(|(_, t)| *t)
            .or_else(|| mapping.route_values.get(raw).copied())
            .or_else(|| RouteToken::from_raw(raw))
            .map(|t| t.token().to_string())
            .unwrap_or_else(|| raw.to_string())
    };
    let flag_text = |raw: &Option<String>| -> &'static str {
        if raw.as_deref().and_then(parse_flag).unwrap_or(false) {
            "true"
        } else {
            "false"
        }
    };
    let norm_num = |raw: &str| match parse_num(raw) {
        Num::Finite(x) => fmt_num(x),
        _ => String::new(),
    };
    let mut profile_rows: BTreeMap<String, ProfileRowInfo> = BTreeMap::new();
    let mut lineage = csv::Writer::from_writer(Vec::new());
    lineage
        .write_record([
            "CANONICAL_ROW",
            "SOURCE_ROW",
            "PROFILE_KEY",
            "EXCLUDED",
            "EXCLUDED_BY_TRANSFORM",
        ])
        .map_err(w)?;
    for (n, r) in rows.iter().enumerate() {
        let key = profile_key(&r.identity);
        let entry = profile_rows.entry(key.clone()).or_insert_with(|| {
            (
                r.identity.clone(),
                r.treatment.clone(),
                r.sequence.clone(),
                0,
                r.groups
                    .iter()
                    .map(|v| opnca_io::grouping::normalize_group_value(v))
                    .collect(),
            )
        });
        entry.3 += 1;
        let mut rec: Vec<String> = vec![key.clone()];
        rec.extend(r.identity.iter().cloned());
        rec.push(norm_num(&r.time));
        rec.push(norm_num(&r.conc));
        rec.push(norm_num(r.dose.as_deref().unwrap_or_default()));
        rec.push(route_of(r.route.as_deref().unwrap_or_default()));
        for p in &present {
            rec.push(match *p {
                canonical::TREATMENT => r.treatment.clone().unwrap_or_default(),
                canonical::SEQUENCE => r.sequence.clone().unwrap_or_default(),
                canonical::NOMINAL_TIME => norm_num(r.nominal_time.as_deref().unwrap_or_default()),
                canonical::INFUSION_DURATION => {
                    norm_num(r.infusion_duration.as_deref().unwrap_or_default())
                }
                canonical::LLOQ => norm_num(r.lloq.as_deref().unwrap_or_default()),
                _ => norm_num(r.interval.as_deref().unwrap_or_default()),
            });
        }
        for v in &r.groups {
            rec.push(opnca_io::grouping::normalize_group_value(v).unwrap_or_default());
        }
        rec.push(flag_text(&r.blq).into());
        rec.push(flag_text(&r.missing).into());
        rec.push(flag_text(&r.excluded).into());
        rec.push(r.source_row.to_string());
        csv_out.write_record(&rec).map_err(w)?;
        lineage
            .write_record([
                (n + 1).to_string(),
                r.source_row.to_string(),
                key,
                flag_text(&r.excluded).into(),
                excluded_by_transform.contains(&r.source_row).to_string(),
            ])
            .map_err(w)?;
    }
    let canonical_bytes = csv_out
        .into_inner()
        .map_err(|e| AppError::internal(Stage::Preparation, e.to_string()))?;
    let lineage_bytes = lineage
        .into_inner()
        .map_err(|e| AppError::internal(Stage::Preparation, e.to_string()))?;
    let mut pm = csv::Writer::from_writer(Vec::new());
    let mut pm_header = vec![canonical::PROFILE_KEY];
    pm_header.extend(&identity_cols);
    pm_header.extend([canonical::TREATMENT, canonical::SEQUENCE]);
    pm_header.extend(group_headers.iter().map(String::as_str));
    pm_header.push("ROWS");
    pm.write_record(&pm_header).map_err(w)?;
    for (key, (identity, trt, seq, n, groups)) in &profile_rows {
        let mut rec = vec![key.clone()];
        rec.extend(identity.iter().cloned());
        rec.push(trt.clone().unwrap_or_default());
        rec.push(seq.clone().unwrap_or_default());
        rec.extend(groups.iter().map(|v| v.clone().unwrap_or_default()));
        rec.push(n.to_string());
        pm.write_record(&rec).map_err(w)?;
    }
    let pm_bytes = pm
        .into_inner()
        .map_err(|e| AppError::internal(Stage::Preparation, e.to_string()))?;

    let canonical_sha = sha256_hex(&canonical_bytes);
    let pm_sha = sha256_hex(&pm_bytes);
    let lineage_sha = sha256_hex(&lineage_bytes);
    let digest = sha256_hex(
        json!({
            "parent": parent.digest,
            "mapping": mapping.digest(),
            "transforms": transforms,
            "canonical": canonical_sha,
            "profile_map": pm_sha,
            "lineage": lineage_sha,
        })
        .to_string()
        .as_bytes(),
    );
    let declared = mapping.units.unwrap_or(Units::CANONICAL);
    let (id, dir) = ws.create_object(ObjectKind::Dataset)?;
    write_atomic(&dir.join("canonical.csv"), &canonical_bytes)?;
    write_atomic(&dir.join("profile_map.csv"), &pm_bytes)?;
    write_atomic(&dir.join("row_lineage.csv"), &lineage_bytes)?;
    write_json(&dir.join("changes.json"), &changes)?;
    let record = DatasetRecord {
        schema_version: DATASET_SCHEMA.into(),
        id: id.clone(),
        kind: DatasetKind::Prepared,
        created_at: now_rfc3339(),
        parent: Some(parent_id.to_string()),
        source: parent.source.clone(),
        prepared: Some(Prepared {
            mapping: mapping.clone(),
            mapping_digest: mapping.digest(),
            transforms: transforms.to_vec(),
            change_count,
            canonical_sha256: canonical_sha,
            profile_map_sha256: pm_sha,
            lineage_sha256: lineage_sha,
            profiles: stats.profiles,
            rows: rows.len(),
            excluded_rows,
            present: present.iter().map(|s| s.to_string()).collect(),
            units: Units::CANONICAL,
            declared_units: declared,
            actor,
            has_exclusions: transforms.iter().any(Transform::is_exclusion),
        }),
        digest,
    };
    write_json(&dir.join("dataset.json"), &record)?;
    ws.audit(
        "dataset.prepare",
        &[
            ("dataset", &id),
            ("parent", parent_id),
            ("digest", &record.digest),
        ],
    );
    result.dataset = Some(record);
    Ok(result)
}

/// A prepared dataset loaded for execution.
#[derive(Debug, Clone)]
pub struct LoadedDataset {
    pub record: DatasetRecord,
    pub raw: RawColumns,
    pub canonical_csv: PathBuf,
}

/// Column names of `canonical.csv` as `opnca-io` CSV columns.
pub fn canonical_columns(prepared: &Prepared) -> CsvColumns {
    columns_for(&prepared.present)
}

/// Canonical CSV columns given the optional columns present.
pub fn columns_for(present: &[String]) -> CsvColumns {
    let has = |c: &str| present.iter().any(|p| p == c);
    CsvColumns {
        id: canonical::PROFILE_KEY.into(),
        actual_time: canonical::ACTUAL_TIME.into(),
        nominal_time: has(canonical::NOMINAL_TIME).then(|| canonical::NOMINAL_TIME.into()),
        concentration: canonical::CONC.into(),
        dose: canonical::DOSE.into(),
        route: canonical::ROUTE.into(),
        infusion_duration: has(canonical::INFUSION_DURATION)
            .then(|| canonical::INFUSION_DURATION.into()),
        lloq: has(canonical::LLOQ).then(|| canonical::LLOQ.into()),
        blq: Some(canonical::BLQ.into()),
        missing: Some(canonical::MISSING.into()),
        excluded: Some(canonical::EXCLUDED.into()),
        interval: has(canonical::INTERVAL).then(|| canonical::INTERVAL.into()),
    }
}

/// Load a prepared dataset (digest-verified) as engine input columns.
pub fn load_prepared(ws: &Workspace, id: &str) -> AppResult<LoadedDataset> {
    let record = load(ws, id)?;
    let prepared = record.prepared.as_ref().ok_or_else(|| {
        AppError::new(
            ErrorCode::InvalidState,
            Stage::Execution,
            format!("{id} is a raw dataset; prepare it with a mapping first"),
        )
    })?;
    let path = dataset_dir(ws, id)?.join("canonical.csv");
    let raw = opnca_io::input::read_csv(&path, &canonical_columns(prepared))
        .map_err(|e| AppError::new(ErrorCode::InvalidInput, Stage::Execution, e.to_string()))?;
    Ok(LoadedDataset {
        record,
        raw,
        canonical_csv: path,
    })
}

/// Read the profile map: composite key -> identity values by role, plus
/// treatment/sequence.
pub fn profile_map(ws: &Workspace, id: &str) -> AppResult<Vec<BTreeMap<String, String>>> {
    let path = dataset_dir(ws, id)?.join("profile_map.csv");
    let mut reader = csv::Reader::from_path(&path)
        .map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?;
    let header: Vec<String> = reader
        .headers()
        .map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?
        .iter()
        .map(str::to_string)
        .collect();
    reader
        .records()
        .map(|r| {
            let r = r.map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?;
            Ok(header
                .iter()
                .cloned()
                .zip(r.iter().map(str::to_string))
                .collect())
        })
        .collect()
}

/// Path of a prepared dataset file (`canonical.csv`, `profile_map.csv`,
/// `row_lineage.csv`, `changes.json`).
pub fn dataset_file(ws: &Workspace, id: &str, name: &str) -> AppResult<PathBuf> {
    if !matches!(
        name,
        "canonical.csv" | "profile_map.csv" | "row_lineage.csv" | "changes.json" | "dataset.json"
    ) {
        return Err(AppError::new(
            ErrorCode::NotFound,
            Stage::Workspace,
            format!("no dataset file {name:?}"),
        ));
    }
    let p = dataset_dir(ws, id)?.join(name);
    if !Path::new(&p).is_file() {
        return Err(AppError::new(
            ErrorCode::NotFound,
            Stage::Workspace,
            format!("{id} has no {name}"),
        ));
    }
    Ok(p)
}

#[cfg(test)]
mod tests;
