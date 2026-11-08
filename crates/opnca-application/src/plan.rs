//! Frozen analysis plans.
//!
//! A plan binds a prepared dataset (by digest) to a complete resolved settings set
//! (with the origin of every value), the analysis kind and its options, the study
//! context, capability checks, unresolved questions, evidence claim ids per setting and
//! the evidence bundle digest. Plans are immutable: an amendment or a sensitivity branch
//! is a new plan with a parent link and a reason.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::capabilities::{self, MetricCheck};
use crate::dataset::{self, canonical, RouteToken};
use crate::error::{AppError, AppResult, ErrorCode, Notice, Stage};
use crate::resolve::{resolve, Layer, LayerKind, Origin, ResolveInput, ResolvedPlan};
use crate::settings::AnalysisSettings;
use crate::store::{now_rfc3339, read_json, sha256_hex, write_json, ObjectKind, Workspace};

/// Plan schema tag.
pub const PLAN_SCHEMA: &str = "opnca-plan/v1";

/// What a plan computes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisKind {
    /// Noncompartmental metrics (`opnca calculate`).
    #[default]
    Calculate,
    /// Average bioequivalence (TOST) on a canonical design.
    Bioequivalence,
    /// Diagnostic outlier screening (never changes analysis membership).
    Outliers,
}

/// Canonical crossover/parallel designs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum BeDesign {
    #[default]
    #[serde(rename = "2x2")]
    TwoByTwo,
    #[serde(rename = "2x4")]
    ReplicatedTwoByFour,
    #[serde(rename = "parallel")]
    Parallel,
    #[serde(rename = "williams")]
    Williams,
}

impl BeDesign {
    pub fn to_type(self) -> opnca_types::CrossoverDesignType {
        match self {
            Self::TwoByTwo => opnca_types::CrossoverDesignType::TwoByTwo,
            Self::ReplicatedTwoByFour => opnca_types::CrossoverDesignType::ReplicatedTwoByFour,
            Self::Parallel => opnca_types::CrossoverDesignType::Parallel,
            Self::Williams => opnca_types::CrossoverDesignType::WilliamsFourByFour,
        }
    }
    pub fn token(self) -> &'static str {
        match self {
            Self::TwoByTwo => "2x2",
            Self::ReplicatedTwoByFour => "2x4",
            Self::Parallel => "parallel",
            Self::Williams => "williams",
        }
    }
}

fn d_alpha() -> f64 {
    0.05
}
fn d_lower() -> f64 {
    0.8
}
fn d_upper() -> f64 {
    1.25
}

/// Bioequivalence options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BeOptions {
    #[serde(default)]
    pub design: BeDesign,
    /// One-sided TOST level (the CI is 1 - 2*alpha).
    #[serde(default = "d_alpha")]
    pub alpha: f64,
    #[serde(default = "d_lower")]
    pub lower_limit: f64,
    #[serde(default = "d_upper")]
    pub upper_limit: f64,
    /// Two-sided level of the difference-from-zero (rBA) test.
    #[serde(default = "d_alpha")]
    pub rba_alpha: f64,
    /// Also compute the 2x2 decision sensitivity report (tensor engine only).
    #[serde(default)]
    pub decision_sensitivity: bool,
}

impl Default for BeOptions {
    fn default() -> Self {
        Self {
            design: BeDesign::TwoByTwo,
            alpha: 0.05,
            lower_limit: 0.8,
            upper_limit: 1.25,
            rba_alpha: 0.05,
            decision_sensitivity: false,
        }
    }
}

/// Outlier screening scale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutlierScaleChoice {
    #[default]
    Identity,
    Log,
}

fn d3() -> f64 {
    3.0
}
fn d_iqr() -> f64 {
    1.5
}
fn d_curv() -> f64 {
    50.0
}
fn d_q() -> f64 {
    0.9
}
fn d_true() -> bool {
    true
}

/// Outlier screening options (defaults equal `opnca outliers`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutlierOptions {
    #[serde(default)]
    pub scale: OutlierScaleChoice,
    #[serde(default = "d3")]
    pub zscore_threshold: f64,
    #[serde(default = "d3")]
    pub mad_threshold: f64,
    #[serde(default = "d_iqr")]
    pub iqr_multiplier: f64,
    #[serde(default = "d_alpha")]
    pub dixon_alpha: f64,
    #[serde(default = "d_alpha")]
    pub grubbs_alpha: f64,
    #[serde(default = "d_curv")]
    pub max_curvature: f64,
    #[serde(default = "d_q")]
    pub trajectory_quantile: f64,
    #[serde(default = "d_true")]
    pub loto_sensitivity: bool,
    #[serde(default = "d_true")]
    pub bias_sensitivity: bool,
    /// Also screen within-subject crossover deltas (needs period and treatment).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crossover_design: Option<BeDesign>,
    /// Compare within strata: columns from the dataset's declared grouping columns
    /// (`mapping.groups`; a dose-role column declared there is eligible). The cohort-relative
    /// checks (point fences, trajectory shape, parameter fences, cohort bias) are then fitted
    /// separately within each stratum; the tuple of values defines the stratum, and a missing
    /// value is its own stratum. Unset (the default) compares across the whole dataset.
    /// Kinetic curvature and leave-one-timepoint-out sensitivity are within-profile and
    /// unaffected. Not available together with `crossover_design`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_by: Option<Vec<String>>,
}

impl Default for OutlierOptions {
    fn default() -> Self {
        serde_json::from_value(json!({})).expect("defaults")
    }
}

/// Study context used for evidence applicability and review requirements. Every field
/// is optional; missing consequential context is reported, never assumed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StudyContext {
    /// `descriptive_nca`, `bioequivalence`, `relative_bioavailability` or `bioanalysis`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
    /// e.g. `oral_immediate_release`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dosage_form: Option<String>,
    /// `extravascular`, `intravenous_bolus`, `intravenous_infusion`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    /// `human` or `nonclinical`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<String>,
    /// `single_dose` or `steady_state`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regimen: Option<String>,
    /// `crossover`, `parallel`, ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design: Option<String>,
    /// e.g. `ich`, `eu`, `us`; omit for descriptive work without a jurisdiction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jurisdiction: Option<String>,
    /// `plasma`, `serum`, `blood`, `urine`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<String>,
}

/// Whether the plan is exploratory or a prespecified primary analysis.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanPurpose {
    #[default]
    Exploratory,
    Primary,
    /// A sensitivity branch (always linked to a primary or exploratory parent).
    Sensitivity,
}

/// Governance mode of the server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Governance {
    /// Ordinary calculations run without signoff; primary plans still require one.
    #[default]
    Exploration,
    /// Every plan requires a recorded review before its runs count as approved.
    Primary,
}

/// A plan request (MCP `create_plan` input).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    /// Prepared dataset handle (`ds_…`).
    pub dataset: String,
    #[serde(default)]
    pub analysis: AnalysisKind,
    /// Metric tokens. Required for `calculate`; defaults to `auclast, cmax` otherwise.
    #[serde(default)]
    pub metrics: Vec<String>,
    #[serde(default)]
    pub settings: AnalysisSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bioequivalence: Option<BeOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outliers: Option<OutlierOptions>,
    #[serde(default)]
    pub context: StudyContext,
    #[serde(default)]
    pub purpose: PlanPurpose,
    /// Protocol/SAP reference (e.g. "SAP v2.0 §6.3").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_reference: Option<String>,
}

/// Evidence claims bearing on settings (supplied by the evidence corpus).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceIndex {
    /// Digest of the evidence bundle in use.
    pub digest: String,
    /// Setting key -> claim ids.
    pub by_setting: BTreeMap<String, Vec<String>>,
}

/// Lineage of a plan.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Lineage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Set for sensitivity branches: a label and the primary plan they derive from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_plan: Option<String>,
}

/// R reproducibility of a plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RCompat {
    pub reproducible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A stored plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanRecord {
    pub schema_version: String,
    pub id: String,
    pub created_at: String,
    pub request: PlanRequest,
    pub dataset_digest: String,
    pub mapping_digest: String,
    /// The dataset's declared grouping columns (issue #68), shown for review. They are
    /// part of the mapping, so `mapping_digest` (and through it `digest`) binds them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_columns: Vec<String>,
    pub resolved: ResolvedPlan,
    pub resolved_digest: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metric_checks: Vec<MetricCheck>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unresolved: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<Notice>,
    /// Setting key -> evidence claim ids (from the bundle below).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub evidence: BTreeMap<String, Vec<String>>,
    pub evidence_digest: String,
    pub governance: Governance,
    pub review_required: bool,
    pub lineage: Lineage,
    /// Human-readable change summary (non-default settings, or the diff to the parent).
    pub change_summary: Vec<String>,
    pub r: RCompat,
    pub digest: String,
}

/// Settings each non-calculate analysis actually reads.
fn allowed_keys(kind: AnalysisKind) -> Option<&'static [&'static str]> {
    match kind {
        AnalysisKind::Calculate => None,
        AnalysisKind::Bioequivalence | AnalysisKind::Outliers => Some(&[
            "engine.name",
            "integration.method",
            "integration.iv_bolus_c0",
            "blq.predose",
            "blq.postdose",
            "blq.terminal",
            "missingness.policy",
        ]),
    }
}

fn plan_err(code: ErrorCode, message: impl Into<String>) -> AppError {
    AppError::new(code, Stage::Plan, message)
}

/// The settings layer of a request.
pub fn request_layer(settings: &AnalysisSettings) -> Layer {
    let mut l = Layer::new(LayerKind::Request, "request");
    for (k, v) in settings.to_flat() {
        l.set(&k, v);
    }
    l
}

fn describe(plan: &ResolvedPlan) -> Vec<String> {
    plan.settings
        .iter()
        .filter(|(_, s)| s.active && !matches!(s.origin, Origin::Default | Origin::Derived))
        .map(|(k, s)| {
            format!(
                "{k} = {} ({})",
                render(&s.value),
                serde_json::to_value(s.origin).unwrap().as_str().unwrap()
            )
        })
        .collect()
}

fn render(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "none".into(),
        other => other.to_string(),
    }
}

/// Human-readable differences between two resolved settings sets.
pub fn diff(parent: &ResolvedPlan, child: &ResolvedPlan) -> Vec<String> {
    let mut out = Vec::new();
    if parent.metrics != child.metrics {
        out.push(format!(
            "metrics: {} -> {}",
            parent.metrics.join(","),
            child.metrics.join(",")
        ));
    }
    for (k, s) in &child.settings {
        let before = parent.settings.get(k);
        let changed = before.map(|b| (&b.value, b.active)) != Some((&s.value, s.active));
        if changed && (s.active || before.is_some_and(|b| b.active)) {
            out.push(format!(
                "{k}: {} -> {}",
                before
                    .filter(|b| b.active)
                    .map(|b| render(&b.value))
                    .unwrap_or_else(|| "(inactive)".into()),
                if s.active {
                    render(&s.value)
                } else {
                    "(inactive)".into()
                }
            ));
        }
    }
    out
}

/// Create (and store) a plan.
pub fn create(
    ws: &Workspace,
    req: &PlanRequest,
    governance: Governance,
    evidence: &EvidenceIndex,
    lineage: Lineage,
    store: bool,
) -> AppResult<PlanRecord> {
    let ds = dataset::load(ws, &req.dataset)?;
    let prepared = ds.prepared.as_ref().ok_or_else(|| {
        plan_err(
            ErrorCode::InvalidState,
            format!(
                "{} is a raw dataset; plans need a prepared dataset (prepare_dataset)",
                req.dataset
            ),
        )
    })?;

    // Analysis-specific checks.
    let metrics: Vec<String> = match req.analysis {
        AnalysisKind::Calculate => {
            if req.metrics.is_empty() {
                return Err(
                    plan_err(ErrorCode::InvalidSetting, "metrics must not be empty")
                        .field("metrics"),
                );
            }
            if req.bioequivalence.is_some() || req.outliers.is_some() {
                return Err(plan_err(
                    ErrorCode::InertSetting,
                    "bioequivalence/outliers options only apply to those analyses",
                ));
            }
            req.metrics.clone()
        }
        AnalysisKind::Bioequivalence | AnalysisKind::Outliers => {
            let m = if req.metrics.is_empty() {
                vec!["auclast".to_string(), "cmax".to_string()]
            } else {
                req.metrics.clone()
            };
            let allowed: &[&str] = if req.analysis == AnalysisKind::Bioequivalence {
                &["auclast", "cmax"]
            } else {
                &["auclast", "cmax", "clast", "tmax"]
            };
            if let Some(bad) = m.iter().find(|t| !allowed.contains(&t.as_str())) {
                return Err(plan_err(
                    ErrorCode::UnsupportedCapability,
                    format!(
                        "{bad} is not available for {:?} (allowed: {})",
                        req.analysis,
                        allowed.join(", ")
                    ),
                )
                .field("metrics"));
            }
            let keys = allowed_keys(req.analysis).unwrap();
            if let Some(k) = req
                .settings
                .to_flat()
                .keys()
                .find(|k| !keys.contains(&k.as_str()))
            {
                return Err(plan_err(
                    ErrorCode::InertSetting,
                    format!(
                        "{k} has no effect on a {:?} analysis (it reads only {})",
                        req.analysis,
                        keys.join(", ")
                    ),
                )
                .field(k.clone()));
            }
            let has = |c: &str| prepared.present.iter().any(|p| p == c);
            if req.analysis == AnalysisKind::Bioequivalence {
                if req.outliers.is_some() {
                    return Err(plan_err(
                        ErrorCode::InertSetting,
                        "outliers options only apply to outlier screening",
                    ));
                }
                let design = req.bioequivalence.clone().unwrap_or_default().design;
                let needs_period = design != BeDesign::Parallel;
                if !has(canonical::TREATMENT) || (needs_period && prepared.mapping.period.is_none())
                {
                    return Err(plan_err(
                        ErrorCode::InvalidMapping,
                        "bioequivalence needs treatment and (except parallel designs) period columns in the dataset mapping",
                    ));
                }
                let be = req.bioequivalence.clone().unwrap_or_default();
                if !(be.alpha > 0.0
                    && be.alpha < 0.5
                    && be.lower_limit > 0.0
                    && be.lower_limit < 1.0
                    && be.upper_limit > 1.0
                    && be.rba_alpha > 0.0
                    && be.rba_alpha < 1.0)
                {
                    return Err(plan_err(ErrorCode::InvalidSetting, "bioequivalence alpha must be in (0, 0.5), limits must bracket 1, rba_alpha in (0, 1)"));
                }
                if be.decision_sensitivity && be.design != BeDesign::TwoByTwo {
                    return Err(plan_err(
                        ErrorCode::UnsupportedCapability,
                        "decision sensitivity is implemented for 2x2 designs only",
                    ));
                }
            } else {
                if req.bioequivalence.is_some() {
                    return Err(plan_err(
                        ErrorCode::InertSetting,
                        "bioequivalence options only apply to bioequivalence analyses",
                    ));
                }
                if let Some(d) = req.outliers.as_ref().and_then(|o| o.crossover_design) {
                    if !has(canonical::TREATMENT)
                        || (d != BeDesign::Parallel && prepared.mapping.period.is_none())
                    {
                        return Err(plan_err(
                            ErrorCode::InvalidMapping,
                            "crossover delta screening needs treatment and period columns",
                        ));
                    }
                }
                let o = req.outliers.clone().unwrap_or_default();
                if let Some(group_by) = &o.group_by {
                    let declared = &prepared.mapping.groups;
                    if group_by.is_empty() {
                        return Err(plan_err(
                            ErrorCode::InvalidSetting,
                            "group_by must name at least one declared grouping column; omit it to \
                             compare across the whole dataset",
                        )
                        .field("outliers.group_by"));
                    }
                    let mut seen = BTreeSet::new();
                    for column in group_by {
                        if !seen.insert(column.as_str()) {
                            return Err(plan_err(
                                ErrorCode::InvalidSetting,
                                format!("group_by lists {column:?} more than once"),
                            )
                            .field("outliers.group_by"));
                        }
                        if !declared.contains(column) {
                            return Err(plan_err(
                                ErrorCode::InvalidMapping,
                                format!(
                                    "group_by column {column:?} is not a declared grouping column \
                                     (declared in mapping.groups: {})",
                                    if declared.is_empty() {
                                        "none".to_string()
                                    } else {
                                        declared.join(", ")
                                    }
                                ),
                            )
                            .field("outliers.group_by"));
                        }
                    }
                    if o.crossover_design.is_some() {
                        return Err(plan_err(
                            ErrorCode::UnsupportedCapability,
                            "group_by cannot be combined with crossover_design: crossover-delta \
                             screening compares each subject across periods and has no grouped form",
                        )
                        .field("outliers.group_by"));
                    }
                }
                if !(o.trajectory_quantile > 0.0 && o.trajectory_quantile < 1.0) {
                    return Err(plan_err(
                        ErrorCode::InvalidSetting,
                        "trajectory_quantile must be in (0, 1)",
                    ));
                }
            }
            m
        }
    };

    let resolved = resolve(&ResolveInput {
        metrics: metrics.clone(),
        config: None,
        cli: None,
        request: Some(request_layer(&req.settings)),
    })?;
    if req.analysis != AnalysisKind::Calculate
        && resolved.value("missingness.policy").and_then(Value::as_str)
            == Some("multiple-imputation")
    {
        return Err(plan_err(
            ErrorCode::UnsupportedCapability,
            "multiple imputation is a model-assisted estimand and is only available for calculate",
        ));
    }
    let effective = resolved.effective()?;

    let loaded = dataset::load_prepared(ws, &req.dataset)?;
    let routes: BTreeSet<RouteToken> = loaded
        .raw
        .route
        .iter()
        .filter_map(|r| serde_json::from_value(json!(r)).ok())
        .collect();
    let mut metric_checks = Vec::new();
    let mut unresolved = Vec::new();
    if req.analysis == AnalysisKind::Calculate {
        let (checks, error) = capabilities::check_metrics(&effective.metrics, prepared, &routes);
        if let Some((code, message)) = error {
            return Err(plan_err(code, message).field("metrics"));
        }
        if let Some(message) = capabilities::check_mode(&effective.metrics, &resolved, prepared) {
            return Err(plan_err(ErrorCode::UnsupportedCapability, message));
        }
        if let Some(message) = capabilities::model_mode_data_problem(&loaded.raw, &resolved) {
            return Err(plan_err(ErrorCode::InvalidInput, message).hint(
                "prepare a dataset that flags below-LLOQ zeros as BLQ, or choose another BLQ rule",
            ));
        }
        for c in &checks {
            if let Some(note) = &c.note {
                unresolved.push(format!("{}: {note}", c.metric));
            }
        }
        metric_checks = checks;
    }

    // Context and governance questions.
    if req.context.purpose.is_none() {
        unresolved.push(
            "analysis purpose not stated (context.purpose); evidence lookups will ask for it and no regulatory guidance is assumed".into(),
        );
    }
    if matches!(
        req.context.purpose.as_deref(),
        Some("bioequivalence" | "relative_bioavailability")
    ) && req.context.jurisdiction.is_none()
    {
        unresolved.push(
            "no jurisdiction given (context.jurisdiction); regional guidance cannot be selected"
                .into(),
        );
    }
    if req.purpose == PlanPurpose::Primary && req.protocol_reference.is_none() {
        unresolved
            .push("primary analysis without a protocol/SAP reference (protocol_reference)".into());
    }
    if prepared.has_exclusions && req.purpose == PlanPurpose::Primary {
        unresolved.push("the dataset contains exclusions; confirm they are prespecified (protocol/SAP) and documented".into());
    }
    if lineage.branch_label.is_some() && req.purpose != PlanPurpose::Sensitivity {
        return Err(plan_err(
            ErrorCode::InvalidState,
            "a branch plan must have purpose = sensitivity",
        ));
    }
    if req.purpose == PlanPurpose::Sensitivity && lineage.primary_plan.is_none() {
        return Err(plan_err(
            ErrorCode::InvalidState,
            "sensitivity plans are created with create_branch from a primary or exploratory plan",
        ));
    }

    let mut evidence_map = BTreeMap::new();
    for (k, s) in &resolved.settings {
        if s.active {
            if let Some(ids) = evidence.by_setting.get(k) {
                evidence_map.insert(k.clone(), ids.clone());
            }
        }
    }

    let mut change_summary = describe(&resolved);
    if change_summary.is_empty() {
        change_summary.push("all settings at their canonical defaults".into());
    }
    if let Some(parent) = &lineage.parent {
        let p = load(ws, parent)?;
        change_summary = diff(&p.resolved, &resolved);
        if p.request.dataset != req.dataset {
            change_summary.push(format!("dataset: {} -> {}", p.request.dataset, req.dataset));
        }
        if p.request.analysis != req.analysis {
            return Err(plan_err(
                ErrorCode::InvalidState,
                "an amendment or branch keeps the analysis kind of its parent",
            ));
        }
        if serde_json::to_value(&p.request.bioequivalence).ok()
            != serde_json::to_value(&req.bioequivalence).ok()
            || serde_json::to_value(&p.request.outliers).ok()
                != serde_json::to_value(&req.outliers).ok()
        {
            change_summary.push("analysis options changed".into());
        }
        if change_summary.is_empty() {
            return Err(plan_err(
                ErrorCode::InvalidSetting,
                "the new plan does not differ from its parent",
            ));
        }
    }

    let r = match capabilities::r_reproducible(&resolved) {
        Ok(()) => RCompat {
            reproducible: true,
            reason: None,
        },
        Err(reason) => RCompat {
            reproducible: false,
            reason: Some(reason),
        },
    };
    let resolved_digest = resolved.digest();
    let review_required = governance == Governance::Primary || req.purpose == PlanPurpose::Primary;
    let digest = sha256_hex(
        json!({
            "schema": PLAN_SCHEMA,
            "dataset": ds.digest,
            "mapping": prepared.mapping_digest,
            "resolved": resolved_digest,
            "analysis": req.analysis,
            "bioequivalence": req.bioequivalence,
            "outliers": req.outliers,
            "context": req.context,
            "purpose": req.purpose,
            "protocol_reference": req.protocol_reference,
            "evidence": evidence.digest,
            "lineage": lineage,
        })
        .to_string()
        .as_bytes(),
    );
    let mut record = PlanRecord {
        schema_version: PLAN_SCHEMA.into(),
        id: String::new(),
        created_at: now_rfc3339(),
        request: req.clone(),
        dataset_digest: ds.digest.clone(),
        mapping_digest: prepared.mapping_digest.clone(),
        group_columns: prepared.mapping.groups.clone(),
        notices: resolved.notices.clone(),
        resolved,
        resolved_digest,
        metric_checks,
        unresolved,
        evidence: evidence_map,
        evidence_digest: evidence.digest.clone(),
        governance,
        review_required,
        lineage,
        change_summary,
        r,
        digest,
    };
    if store {
        let (id, dir) = ws.create_object(ObjectKind::Plan)?;
        record.id = id.clone();
        write_json(&dir.join("plan.json"), &record)?;
        ws.audit(
            "plan.create",
            &[
                ("plan", &id),
                ("digest", &record.digest),
                ("dataset", &req.dataset),
            ],
        );
    }
    Ok(record)
}

/// Load a plan and verify it against its dataset.
pub fn load(ws: &Workspace, id: &str) -> AppResult<PlanRecord> {
    let dir = ws.object_dir(ObjectKind::Plan, id)?;
    let plan: PlanRecord = read_json(&dir.join("plan.json"))?;
    if plan.id != id {
        return Err(plan_err(ErrorCode::PlanMismatch, "plan record id mismatch"));
    }
    if plan.resolved.digest() != plan.resolved_digest {
        return Err(plan_err(
            ErrorCode::PlanMismatch,
            format!("plan {id}: resolved settings were altered"),
        ));
    }
    let ds = dataset::load(ws, &plan.request.dataset)?;
    if ds.digest != plan.dataset_digest {
        return Err(plan_err(
            ErrorCode::PlanMismatch,
            format!("plan {id}: dataset digest does not match"),
        ));
    }
    Ok(plan)
}

/// Directory of a plan.
pub fn plan_dir(ws: &Workspace, id: &str) -> AppResult<std::path::PathBuf> {
    ws.object_dir(ObjectKind::Plan, id)
}

#[cfg(test)]
mod tests;
