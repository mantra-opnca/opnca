//! The MCP tool surface.
//!
//! Every tool returns `{schema_version, result, warnings, next_actions}`. Domain errors
//! are returned as tool errors whose structured content is the application error
//! (`code`, `stage`, `message`, `fields`, `rows`, `hint`), so the calling agent can
//! correct its request. Blocking work runs on the blocking thread pool, never on the
//! async reactor.

use std::sync::Arc;
use std::time::Duration;

use opnca_application::dataset::{
    self, Actor, DatasetRecord, Inspection, Mapping, Preparation, Transform,
};
use opnca_application::error::{AppError, AppResult, ErrorCode, Stage};
use opnca_application::evidence::{self, Corpus};
use opnca_application::export::{self, VerifyReport};
use opnca_application::plan::{
    self, EvidenceIndex, Lineage, OutlierOptions, PlanRecord, PlanRequest, StudyContext,
};
use opnca_application::results::{self, paginate, Page, ResultRow, RowFilter};
use opnca_application::review::{self, ReviewRequest, Signoff};
use opnca_application::run::{RunOptions, RunRecord};
use opnca_application::scenario::{self, Branch, BranchRequest, Comparison};
use opnca_application::settings::{self, AnalysisSettings, Kind, Scope};
use opnca_application::store::{ObjectKind, Workspace};
use opnca_application::{build_info, capabilities, jobs};
use rmcp::handler::server::router::prompt::PromptRouter;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ServerCapabilities, ServerConfig};
use rmcp::{tool, tool_handler, tool_router, Json, ServerHandler};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::supervisor::Supervisor;
use crate::{ServerOptions, SCHEMA_VERSION};

/// Response envelope of every tool.
#[derive(Debug, Serialize, JsonSchema)]
pub struct Envelope<T> {
    /// `opnca-mcp/v1`.
    pub schema_version: String,
    /// The tool's result.
    pub result: T,
    /// Non-fatal warnings and notices.
    pub warnings: Vec<String>,
    /// Suggested next tools.
    pub next_actions: Vec<String>,
}

fn ok<T>(
    result: T,
    warnings: Vec<String>,
    next: &[&str],
) -> Result<Json<Envelope<T>>, CallToolResult> {
    Ok(Json(Envelope {
        schema_version: SCHEMA_VERSION.into(),
        result,
        warnings,
        next_actions: next.iter().map(|s| s.to_string()).collect(),
    }))
}

fn tool_error(e: AppError) -> CallToolResult {
    CallToolResult::structured_error(json!({"schema_version": SCHEMA_VERSION, "error": e}))
}

pub(crate) struct Inner {
    pub(crate) ws: Workspace,
    pub(crate) options: ServerOptions,
    pub(crate) corpus: Corpus,
    pub(crate) evidence: EvidenceIndex,
    pub(crate) supervisor: Supervisor,
}

/// The opnca MCP server.
#[derive(Clone)]
pub struct OpncaServer {
    pub(crate) inner: Arc<Inner>,
    tool_router: ToolRouter<Self>,
    prompt_router: PromptRouter<Self>,
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> AppResult<T> + Send + 'static,
) -> Result<T, CallToolResult> {
    match tokio::task::spawn_blocking(f).await {
        Ok(r) => r.map_err(tool_error),
        Err(e) => Err(tool_error(AppError::internal(
            Stage::Execution,
            e.to_string(),
        ))),
    }
}

fn mcp_actor(label: Option<String>) -> Actor {
    Actor {
        label: label.unwrap_or_else(|| "agent via MCP".into()),
        mechanism: "mcp_request".into(),
        identity_verified: false,
    }
}

// ----------------------------------------------------------------------------- inputs

/// `capabilities` input.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CapabilitiesInput {
    /// Include the full metric x engine x mode x exposure matrix (large).
    #[serde(default)]
    pub include_matrix: bool,
}

/// `explain_setting` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExplainSettingInput {
    /// Setting key, e.g. `blq.terminal` (see `capabilities`).
    pub key: String,
}

/// `get_evidence` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetEvidenceInput {
    /// Claim ids from `search_evidence` or a plan.
    pub claim_ids: Vec<String>,
}

/// `import_dataset` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportInput {
    /// CSV path inside the workspace (relative to the workspace root).
    pub path: String,
}

/// `inspect_dataset` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectInput {
    /// Dataset handle (`ds_…`).
    pub dataset: String,
    /// Column mapping; without it only a header summary is returned.
    #[serde(default)]
    pub mapping: Option<Mapping>,
}

/// `prepare_dataset` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrepareInput {
    /// Raw dataset handle (`ds_…` from import_dataset).
    pub dataset: String,
    /// Column mapping with declared units.
    pub mapping: Mapping,
    /// Declarative transforms, applied in order.
    #[serde(default)]
    pub transforms: Vec<Transform>,
    /// Preview the changes and remaining issues without creating a dataset.
    #[serde(default)]
    pub preview: bool,
}

/// `create_plan` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CreatePlanInput {
    /// The plan request.
    pub plan: PlanRequest,
    /// Validate and return the resolved plan without storing it.
    #[serde(default)]
    pub dry_run: bool,
}

/// `amend_plan` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmendPlanInput {
    /// The plan being amended.
    pub parent: String,
    /// The complete new plan request.
    pub plan: PlanRequest,
    /// Why the plan changes (recorded with the amendment).
    pub reason: String,
}

/// `request_review` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequestReviewInput {
    /// Plan handle.
    pub plan: String,
    /// What the reviewer should look at.
    pub note: String,
}

/// `start_run` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartRunInput {
    /// Plan handle.
    pub plan: String,
    /// Retrying with the same key returns the same run; a different request with the
    /// same key is rejected.
    #[serde(default)]
    pub idempotency_key: Option<String>,
    /// Run options.
    #[serde(default)]
    pub options: RunOptions,
    /// Wait up to this many seconds (max 120) for the run to finish.
    #[serde(default)]
    pub wait_seconds: u64,
}

/// A run handle with an optional wait.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunInput {
    /// Run handle (`run_…`).
    pub run: String,
    /// Wait up to this many seconds (max 120) for the run to finish.
    #[serde(default)]
    pub wait_seconds: u64,
}

/// Kinds of run output.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    /// Metric rows (filterable).
    Results,
    /// Selected terminal fits.
    Terminal,
    /// Per-cell observation states.
    Observations,
    /// Review warnings.
    Warnings,
    /// The secondary reference candidate table, if requested.
    Secondary,
    /// Bioequivalence document.
    Bioequivalence,
    /// Outlier screen.
    Outliers,
    /// Model details of model-assisted runs.
    Model,
    /// Grouped descriptive summary by the dataset's declared grouping columns (the
    /// full tuple, or the `group_by` subset): profile counts, status counts and
    /// statistics per group, metric, estimand, sensitivity variant and unit.
    Groups,
}

/// `get_output` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetOutputInput {
    /// Run handle.
    pub run: String,
    /// What to return.
    pub kind: OutputKind,
    /// Row filter (results and groups; for groups it selects the rows summarised).
    #[serde(default)]
    pub filter: RowFilter,
    /// Groups only: a subset of the run's declared grouping columns, in summary order
    /// (default: all of them). Undeclared columns are rejected; groups are never
    /// inferred from profile ids.
    #[serde(default)]
    pub group_by: Option<Vec<String>>,
    /// Page offset.
    #[serde(default)]
    pub offset: usize,
    /// Page size (1..500, default 100).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// `screen_outliers` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScreenOutliersInput {
    /// Prepared dataset handle.
    pub dataset: String,
    /// Metrics (auclast, cmax, clast, tmax; default auclast, cmax).
    #[serde(default)]
    pub metrics: Vec<String>,
    /// Exposure settings (integration, BLQ, missingness, engine).
    #[serde(default)]
    pub settings: AnalysisSettings,
    /// Screening options.
    #[serde(default)]
    pub outliers: OutlierOptions,
    /// Study context.
    #[serde(default)]
    pub context: StudyContext,
    /// Wait up to this many seconds (max 120).
    #[serde(default = "default_wait")]
    pub wait_seconds: u64,
}

fn default_wait() -> u64 {
    60
}

/// `compare_scenarios` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompareInput {
    /// Completed run of the primary plan.
    pub primary_run: String,
    /// Completed run of a sensitivity branch of that plan.
    pub branch_run: String,
}

/// `export_run` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportInput {
    /// Completed run handle.
    pub run: String,
    /// Bundle directory inside the workspace (default `exports/<run>`).
    #[serde(default)]
    pub destination: Option<String>,
}

fn default_true() -> bool {
    true
}
fn default_tol() -> f64 {
    1e-12
}

/// `verify_run` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VerifyInput {
    /// Bundle directory inside the workspace.
    pub bundle: String,
    /// Replay the run offline and compare results.
    #[serde(default = "default_true")]
    pub replay: bool,
    /// Relative tolerance for replayed values.
    #[serde(default = "default_tol")]
    pub tolerance: f64,
}

/// `read_artifact` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadArtifactInput {
    /// `opnca://runs/{run}/artifacts/{name}`, `opnca://comparisons/{id}/artifacts/{name}`
    /// or `opnca://datasets/{dataset}/{file}`.
    pub uri: String,
    /// Byte offset.
    #[serde(default)]
    pub offset: u64,
    /// Maximum bytes (default 65536, max 1048576).
    #[serde(default)]
    pub max_bytes: Option<u64>,
}

/// Kinds of R code.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RCodeKind {
    /// The R script that reproduces the run with the opnca R package (checks plan_hash
    /// and values against the run).
    Script,
    /// A ggplot2 recipe over the run's artifacts.
    Ggplot,
}

/// `r_code` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RCodeInput {
    /// Completed run handle.
    pub run: String,
    /// Script or ggplot recipe.
    pub kind: RCodeKind,
    /// Recipe (required for ggplot).
    #[serde(default)]
    pub recipe: Option<opnca_application::rcode::Recipe>,
    /// Recipe options.
    #[serde(default)]
    pub options: Option<opnca_application::rcode::RecipeOptions>,
}

/// `r_api` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RApiInput {
    /// An R function name (e.g. `opnca`, `terminal_rules`); omit for the whole catalogue.
    #[serde(default)]
    pub function: Option<String>,
}

/// `r_code` output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct RCodeOutput {
    /// R code (deterministic template; no language model generated it).
    pub code: String,
    /// Artifacts the code reads from its working directory, with their URIs.
    pub inputs: Vec<Value>,
    /// What the code shows or checks.
    pub shows: String,
    /// What it does not show or prove.
    pub does_not_show: String,
    /// How to run it.
    pub how_to_run: String,
}

/// Workspace object kinds.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ListKind {
    /// Datasets.
    Datasets,
    /// Plans.
    Plans,
    /// Runs.
    Runs,
    /// Comparisons.
    Comparisons,
}

/// `list_workspace` input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListInput {
    /// What to list.
    pub kind: ListKind,
}

// ---------------------------------------------------------------------------- outputs

/// `capabilities` output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct CapabilitiesOutput {
    /// Server, schema and protocol versions.
    pub versions: Value,
    /// Build identity.
    pub build: build_info::BuildInfo,
    /// Workspace and governance.
    pub workspace: Value,
    /// Settings: key, default, allowed values, scope.
    pub settings: Vec<Value>,
    /// Metric availability summary.
    pub metrics: Value,
    /// Analyses, units and limits.
    pub analyses: Value,
    /// Evidence corpus status.
    pub evidence: Value,
    /// The full matrix, when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matrix: Option<Vec<capabilities::Cell>>,
}

/// `explain_setting` output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ExplainSettingOutput {
    /// Setting key.
    pub key: String,
    /// What it does (implementation fact).
    pub description: String,
    /// Canonical default.
    pub default: Value,
    /// Allowed values or range.
    pub values: Value,
    /// When the setting is active.
    pub active_when: String,
    /// The `opnca calculate` flag.
    pub cli_flag: Option<String>,
    /// Accepted by TOML schema 1 / 2 and MCP requests.
    pub accepted_in: Vec<String>,
    /// Estimands the setting can change.
    pub affects: Vec<String>,
    /// Served evidence claims mapped to this setting (implementation facts and reviewed
    /// guidance), with statements and locators.
    pub claims: Vec<Value>,
    /// Number of unreviewed (proposed) claims mapped to this setting; read them with
    /// search_evidence include_unreviewed = true.
    pub unreviewed_claims: usize,
    /// What the study team must decide; opnca does not choose for you.
    pub decision_note: String,
}

/// A run with its signoff.
#[derive(Debug, Serialize, JsonSchema)]
pub struct RunOutput {
    /// The run record.
    pub run: RunRecord,
}

/// `request_review` output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ReviewOutput {
    /// The recorded request.
    pub request: ReviewRequest,
    /// Current signoff state.
    pub signoff: Signoff,
    /// How a human records the decision.
    pub how_to_decide: String,
}

/// Paginated output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct OutputPage {
    /// Run handle.
    pub run: String,
    /// Output kind.
    pub kind: String,
    /// Items (rows or a document).
    pub page: Page<Value>,
}

/// `export_run` output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ExportOutput {
    /// Bundle directory relative to the workspace root.
    pub bundle: String,
    /// Bundle digest.
    pub bundle_digest: String,
    /// Files and digests.
    pub files: std::collections::BTreeMap<String, String>,
}

/// `read_artifact` output.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ArtifactChunk {
    /// The URI read.
    pub uri: String,
    /// MIME type.
    pub mime_type: String,
    /// SHA-256 of the whole artifact.
    pub sha256: String,
    /// Total bytes.
    pub total_bytes: u64,
    /// Offset of this chunk.
    pub offset: u64,
    /// Next offset, if more remains.
    pub next_offset: Option<u64>,
    /// Text of this chunk (UTF-8).
    pub text: String,
}

// ------------------------------------------------------------------------------ server

fn served(state: opnca_evidence::ReviewState) -> bool {
    use opnca_evidence::ReviewState::*;
    matches!(state, VerifiedByTest | Reviewed | Published)
}

fn wait_cap(s: u64) -> Duration {
    Duration::from_secs(s.min(120))
}

impl OpncaServer {
    /// Open the workspace, load the evidence corpus, recover interrupted runs.
    pub fn new(options: ServerOptions) -> AppResult<Self> {
        let ws = Workspace::open(&options.workspace)?;
        let recovered = jobs::recover(&ws);
        if !recovered.is_empty() {
            tracing::warn!(
                count = recovered.len(),
                "marked runs interrupted after restart"
            );
        }
        let corpus = evidence::load(Some(&ws.state_dir().join("evidence/private")))?;
        let evidence = evidence::index(&corpus);
        let supervisor = Supervisor::new(
            ws.clone(),
            options.worker.clone(),
            options.max_concurrent_runs,
            options.run_timeout,
        );
        Ok(Self {
            inner: Arc::new(Inner {
                ws,
                options,
                corpus,
                evidence,
                supervisor,
            }),
            tool_router: Self::tool_router(),
            prompt_router: Self::prompt_router(),
        })
    }

    fn ws(&self) -> Workspace {
        self.inner.ws.clone()
    }

    async fn wait_for(&self, run_id: &str, wait: Duration) -> Result<RunRecord, CallToolResult> {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let ws = self.ws();
            let id = run_id.to_string();
            let r = blocking(move || jobs::load(&ws, &id)).await?;
            if r.state.is_terminal() || tokio::time::Instant::now() >= deadline {
                return Ok(r);
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
    }

    fn run_next(r: &RunRecord) -> &'static [&'static str] {
        use opnca_application::run::RunState::*;
        match r.state {
            Queued | Running => &["get_run (with wait_seconds)", "cancel_run"],
            Completed => &["get_output", "r_code", "export_run", "create_branch"],
            _ => &["get_run", "create_plan"],
        }
    }

    fn run_warnings(r: &RunRecord) -> Vec<String> {
        let mut w: Vec<String> = r.warnings.iter().map(|n| n.message.clone()).collect();
        if r.signoff.required && r.signoff.status != "approved" {
            w.push(format!(
                "signoff {} for a plan that requires review: these results are not approved",
                r.signoff.status
            ));
        }
        if r.label == "sensitivity" {
            w.push("this is a sensitivity run; it never replaces the primary results".into());
        }
        if let Some(e) = &r.error {
            w.push(format!("{}: {}", e.code.as_str(), e.message));
        }
        w
    }
}

#[tool_router]
impl OpncaServer {
    /// What this server can execute: settings with defaults and allowed values, metric
    /// availability by engine and mode, analyses, units, limits, versions and evidence
    /// status. Start here.
    #[tool(annotations(read_only_hint = true))]
    async fn capabilities(
        &self,
        Parameters(input): Parameters<CapabilitiesInput>,
    ) -> Result<Json<Envelope<CapabilitiesOutput>>, CallToolResult> {
        let inner = self.inner.clone();
        let out = blocking(move || {
            let settings: Vec<Value> = settings::REGISTRY
                .iter()
                .filter(|s| s.in_v2)
                .map(|s| {
                    json!({
                        "key": s.key, "default": (s.default)(), "values": kind_values(s.kind),
                        "active_when": scope_text(s.scope), "cli_flag": s.cli_flag,
                    })
                })
                .collect();
            Ok(CapabilitiesOutput {
                versions: json!({
                    "server": SCHEMA_VERSION,
                    "results_schema": opnca_application::results::RESULTS_SCHEMA,
                    "plan_schema": plan::PLAN_SCHEMA,
                    "protocol_versions": ["2026-07-28", "2025-11-25"],
                    "sdk": "rmcp 3.8.0",
                }),
                build: build_info::current().clone(),
                workspace: json!({
                    "root": inner.ws.root(),
                    "governance": inner.options.governance,
                    "max_input_bytes": inner.options.limits.max_bytes,
                    "max_rows": inner.options.limits.max_rows,
                    "run_timeout_s": inner.options.run_timeout.as_secs(),
                    "max_concurrent_runs": inner.options.max_concurrent_runs,
                }),
                settings,
                metrics: serde_json::to_value(capabilities::summary()).unwrap_or_default(),
                analyses: json!({
                    "calculate": "noncompartmental metrics (tensor production engine or independent reference engine)",
                    "bioequivalence": "average BE by TOST on canonical 2x2, 2x4, parallel and Williams designs (auclast, cmax)",
                    "outliers": "diagnostic-only screening: observation (tier 1), trajectory (tier 2), metric (tier 3), crossover deltas, LOTO and cohort-bias sensitivity",
                    "units": "inputs declare units (ng/mL, ug/mL, mg/L, ng/L, pg/mL; h, min, d; mg, ug, ng, g) and are converted to ng/mL, h, mg by an explicit convert_units transform; units are never inferred",
                    "time": "numeric elapsed time since dose; clock times, dates and time zones are rejected",
                    "grouping": "declare any number of grouping columns (cohort, arm, dose, ...) in mapping.groups; they are profile metadata, validated constant within each profile (a blank or NA value is its own missing group), carried on every result row and summarised by get_output kind groups (full tuple or a group_by subset); they never change an estimate",
                    "not_available": ["c0", "tlag", "aucpartial", "urine metrics from CSV", "racc_auc from CSV", "continuous multi-dose segmentation", "manual terminal windows", "multi-analyte joins", "RSABE/joint BE/bootstrap", "custom crossover designs"],
                }),
                evidence: json!({
                    "digest": inner.corpus.current_digest(),
                    "claims": inner.corpus.claims().count(),
                    "served_by_default": inner.corpus.claims().filter(|c| served(c.review.state)).count(),
                    "unreviewed": inner.corpus.claims().filter(|c| c.review.state == opnca_evidence::ReviewState::Proposed).count(),
                    "note": "only verified_by_test, reviewed and published claims are served by default; proposed (unreviewed) claims are returned only with include_unreviewed, and labelled",
                }),
                matrix: input.include_matrix.then(capabilities::matrix),
            })
        })
        .await?;
        ok(
            out,
            vec![],
            &["explain_setting", "import_dataset", "search_evidence"],
        )
    }

    /// Explain one analysis setting: what it does, its default and allowed values, when
    /// it is active, which estimands it affects, and the served evidence claims mapped
    /// to it. Distinguishes what opnca implements from what a study should choose.
    #[tool(annotations(read_only_hint = true))]
    async fn explain_setting(
        &self,
        Parameters(input): Parameters<ExplainSettingInput>,
    ) -> Result<Json<Envelope<ExplainSettingOutput>>, CallToolResult> {
        let Some(spec) = settings::spec(&input.key) else {
            let keys: Vec<&str> = settings::REGISTRY
                .iter()
                .filter(|s| s.in_v2)
                .map(|s| s.key)
                .collect();
            return Err(tool_error(
                AppError::new(
                    ErrorCode::UnknownSetting,
                    Stage::Settings,
                    format!("unknown setting {:?}", input.key),
                )
                .hint(format!("known settings: {}", keys.join(", "))),
            ));
        };
        let mapped = self.inner.corpus.claims_for_setting(spec.key);
        let claims: Vec<Value> = mapped
            .iter()
            .filter(|c| served(c.review.state))
            .map(|c| json!({"claim_id": c.id, "type": c.claim_type, "review_state": c.review.state, "statement": c.statement, "source": c.source.id, "section": c.source.section}))
            .collect();
        let unreviewed = mapped
            .iter()
            .filter(|c| c.review.state == opnca_evidence::ReviewState::Proposed)
            .count();
        let decision_note = if spec.affects == ["none"] {
            "execution-only: it does not change any value".to_string()
        } else {
            "a scientific choice for the study team (protocol/SAP); opnca reports the consequences and the evidence it has, it does not choose. Applicable regulatory guidance depends on purpose, dosage form, population and jurisdiction".to_string()
        };
        ok(
            ExplainSettingOutput {
                key: spec.key.into(),
                description: spec.description.into(),
                default: (spec.default)(),
                values: kind_values(spec.kind),
                active_when: scope_text(spec.scope).into(),
                cli_flag: spec.cli_flag.map(String::from),
                accepted_in: [
                    (spec.in_v1, "toml schema_version 1"),
                    (spec.in_v2, "toml schema_version 2"),
                    (spec.in_v2, "mcp requests"),
                ]
                .iter()
                .filter(|(b, _)| *b)
                .map(|(_, s)| s.to_string())
                .collect(),
                affects: spec.affects.iter().map(|s| s.to_string()).collect(),
                claims,
                unreviewed_claims: unreviewed,
                decision_note,
            },
            vec![],
            &["search_evidence", "create_plan"],
        )
    }

    /// Search the curated evidence corpus. Context filters run before ranking; missing
    /// consequential context yields `context_needed`, never a wildcard match. Outcomes:
    /// supported, context_needed, conflict, out_of_scope, no_supported_answer,
    /// stale_review. Unreviewed (proposed) claims are excluded unless requested and are
    /// labelled when included. Cite claim ids, not the corpus as a whole.
    #[tool(annotations(read_only_hint = true))]
    async fn search_evidence(
        &self,
        Parameters(input): Parameters<opnca_evidence::SearchRequest>,
    ) -> Result<Json<Envelope<opnca_evidence::SearchResponse>>, CallToolResult> {
        let r = self.inner.corpus.search(&input);
        let mut w = Vec::new();
        if input.include_unreviewed {
            w.push("unreviewed (proposed) claims may be included; they are drafts awaiting scientific review and must not be presented as established guidance".into());
        }
        ok(r, w, &["get_evidence", "explain_setting"])
    }

    /// Get evidence claims by id, with their source records, URLs and exact locators.
    /// Unknown ids fail.
    #[tool(annotations(read_only_hint = true))]
    async fn get_evidence(
        &self,
        Parameters(input): Parameters<GetEvidenceInput>,
    ) -> Result<Json<Envelope<Vec<opnca_evidence::ClaimView>>>, CallToolResult> {
        match self.inner.corpus.get(&input.claim_ids) {
            Ok(v) => ok(v, vec![], &[]),
            Err(e) => Err(tool_error(AppError::new(
                ErrorCode::NotFound,
                Stage::Evidence,
                e.to_string(),
            ))),
        }
    }

    /// Import a CSV file from inside the workspace as an immutable raw dataset (bytes are
    /// copied and hashed; the file is never modified). Returns the header and
    /// name-based mapping suggestions (values are never used to guess roles or units).
    #[tool]
    async fn import_dataset(
        &self,
        Parameters(input): Parameters<ImportInput>,
    ) -> Result<Json<Envelope<Inspection>>, CallToolResult> {
        let ws = self.ws();
        let limits = self.inner.options.limits;
        let out = blocking(move || {
            let rec = dataset::import(&ws, &input.path, &limits)?;
            dataset::inspect(&ws, &rec.id, None)
        })
        .await?;
        ok(
            out,
            vec!["declare units in the mapping; opnca never infers them".into()],
            &[
                "inspect_dataset (with a mapping)",
                "prepare_dataset (preview = true)",
            ],
        )
    }

    /// Inspect a dataset under a column mapping: profiles, time range, BLQ/missing
    /// counts, routes, and issues with stable codes, severities and original row
    /// numbers (duplicate times, cross-period ID collisions, inconsistent dose/route,
    /// undeclared units, BLQ vs zero vs missing, non-finite values, clock/date times).
    #[tool(annotations(read_only_hint = true))]
    async fn inspect_dataset(
        &self,
        Parameters(input): Parameters<InspectInput>,
    ) -> Result<Json<Envelope<Inspection>>, CallToolResult> {
        let ws = self.ws();
        let out =
            blocking(move || dataset::inspect(&ws, &input.dataset, input.mapping.as_ref())).await?;
        let next: &[&str] = if out.blocking {
            &["prepare_dataset (preview = true) with transforms that resolve the errors"]
        } else {
            &["prepare_dataset"]
        };
        ok(out, vec![], next)
    }

    /// Prepare a raw dataset: apply the mapping and declarative transforms
    /// (convert_units, set_constant, exclude_rows/exclude_profiles with reason and
    /// authority, resolve_duplicate_times, recode_route, drop_nonfinite_as_missing).
    /// With preview = true nothing is stored. Otherwise a new immutable dataset with row
    /// lineage is created; blocking issues must be resolved first.
    #[tool]
    async fn prepare_dataset(
        &self,
        Parameters(input): Parameters<PrepareInput>,
    ) -> Result<Json<Envelope<Preparation>>, CallToolResult> {
        let ws = self.ws();
        let out = blocking(move || {
            dataset::prepare(
                &ws,
                &input.dataset,
                &input.mapping,
                &input.transforms,
                mcp_actor(None),
                input.preview,
            )
        })
        .await?;
        let next: &[&str] = if out.preview {
            &["prepare_dataset (preview = false)"]
        } else {
            &["create_plan"]
        };
        ok(out, vec![], next)
    }

    /// Create a frozen analysis plan (calculate, bioequivalence or outliers) on a
    /// prepared dataset: every effective setting with its origin, capability checks,
    /// unresolved questions, evidence claim ids per setting, change summary, R
    /// reproducibility and a digest. dry_run validates without storing. There is no way
    /// to mark a plan approved here (see request_review).
    #[tool]
    async fn create_plan(
        &self,
        Parameters(input): Parameters<CreatePlanInput>,
    ) -> Result<Json<Envelope<PlanRecord>>, CallToolResult> {
        let ws = self.ws();
        let gov = self.inner.options.governance;
        let ev = self.inner.evidence.clone();
        let p = blocking(move || {
            plan::create(
                &ws,
                &input.plan,
                gov,
                &ev,
                Lineage::default(),
                !input.dry_run,
            )
        })
        .await?;
        let mut w: Vec<String> = p.notices.iter().map(|n| n.message.clone()).collect();
        w.extend(p.unresolved.iter().map(|u| format!("unresolved: {u}")));
        if p.review_required {
            w.push("this plan requires a recorded review before its runs count as approved (request_review)".into());
        }
        ok(p, w, &["start_run", "request_review", "explain_setting"])
    }

    /// Amend a plan: create a new plan with a parent link, a reason and a diff. The
    /// parent and its runs are unchanged; earlier approvals do not carry over.
    #[tool]
    async fn amend_plan(
        &self,
        Parameters(input): Parameters<AmendPlanInput>,
    ) -> Result<Json<Envelope<PlanRecord>>, CallToolResult> {
        if input.reason.trim().is_empty() {
            return Err(tool_error(AppError::new(
                ErrorCode::InvalidSetting,
                Stage::Plan,
                "an amendment needs a reason",
            )));
        }
        let ws = self.ws();
        let gov = self.inner.options.governance;
        let ev = self.inner.evidence.clone();
        let lineage = Lineage {
            parent: Some(input.parent),
            reason: Some(input.reason),
            ..Default::default()
        };
        let p = blocking(move || plan::create(&ws, &input.plan, gov, &ev, lineage, true)).await?;
        ok(
            p,
            vec!["approvals of the parent plan do not apply to this amendment".into()],
            &["start_run", "request_review"],
        )
    }

    /// Request scientific review of a plan. This records a request only; a human
    /// records the decision outside the agent with `opnca review approve|reject` in a
    /// terminal. Tool authorization is not scientific signoff.
    #[tool]
    async fn request_review(
        &self,
        Parameters(input): Parameters<RequestReviewInput>,
    ) -> Result<Json<Envelope<ReviewOutput>>, CallToolResult> {
        let ws = self.ws();
        let root = ws.root().display().to_string();
        let plan_id = input.plan.clone();
        let (req, signoff) = blocking(move || {
            let r = review::request(&ws, &input.plan, "agent via MCP (unverified)", &input.note)?;
            let p = plan::load(&ws, &input.plan)?;
            Ok((r, review::signoff(&ws, &p, build_info::current())))
        })
        .await?;
        ok(
            ReviewOutput {
                request: req,
                signoff,
                how_to_decide: format!("a reviewer runs: opnca review approve --workspace {root} --plan {plan_id} --note \"…\" (interactive terminal only; recorded with identity_verified = false)"),
            },
            vec![],
            &["get_run", "start_run"],
        )
    }

    /// Start a run of a plan in a separate worker process. Returns the durable run
    /// handle (independent of this connection). Use wait_seconds to wait for small runs,
    /// or poll get_run.
    #[tool]
    async fn start_run(
        &self,
        Parameters(input): Parameters<StartRunInput>,
    ) -> Result<Json<Envelope<RunOutput>>, CallToolResult> {
        let ws = self.ws();
        let key = input.idempotency_key.clone();
        let (r, reused) =
            blocking(move || jobs::submit(&ws, &input.plan, key.as_deref(), input.options)).await?;
        if !reused && r.state == opnca_application::run::RunState::Queued {
            self.inner.supervisor.start(r.id.clone());
        }
        let r = if input.wait_seconds > 0 {
            self.wait_for(&r.id, wait_cap(input.wait_seconds)).await?
        } else {
            r
        };
        let mut w = Self::run_warnings(&r);
        if reused {
            w.push("an existing run was returned for this idempotency key".into());
        }
        let next = Self::run_next(&r);
        ok(RunOutput { run: r }, w, next)
    }

    /// Get a run's state, stage, signoff, warnings, artifacts and summary; optionally
    /// wait for it to finish.
    #[tool(annotations(read_only_hint = true))]
    async fn get_run(
        &self,
        Parameters(input): Parameters<RunInput>,
    ) -> Result<Json<Envelope<RunOutput>>, CallToolResult> {
        let r = self
            .wait_for(&input.run, wait_cap(input.wait_seconds))
            .await?;
        let w = Self::run_warnings(&r);
        let next = Self::run_next(&r);
        ok(RunOutput { run: r }, w, next)
    }

    /// Cancel a queued or running run: the worker process is terminated and no partial
    /// artifacts are kept. Completed runs are not affected.
    #[tool]
    async fn cancel_run(
        &self,
        Parameters(input): Parameters<RunInput>,
    ) -> Result<Json<Envelope<RunOutput>>, CallToolResult> {
        let signalled = self.inner.supervisor.cancel(&input.run);
        let ws = self.ws();
        let id = input.run.clone();
        if !signalled {
            let _ = blocking(move || jobs::mark_cancelled(&ws, &id)).await?;
        }
        let r = self.wait_for(&input.run, Duration::from_secs(10)).await?;
        ok(RunOutput { run: r }, vec![], &["start_run"])
    }

    /// Delete a finished run and its artifacts (retention control).
    #[tool(annotations(destructive_hint = true))]
    async fn delete_run(
        &self,
        Parameters(input): Parameters<RunInput>,
    ) -> Result<Json<Envelope<String>>, CallToolResult> {
        let ws = self.ws();
        let id = input.run.clone();
        blocking(move || jobs::delete(&ws, &id)).await?;
        ok(format!("deleted {}", input.run), vec![], &[])
    }

    /// Read run output, paginated: results (filter by profile, metric, estimand,
    /// status, flag or declared group values), grouped summaries by the declared
    /// grouping columns, terminal fits, observation states, warnings, the secondary
    /// reference table, the BE document, the outlier screen or model details. Statuses,
    /// flags and estimands are always kept; grouped summaries never pool estimands or
    /// statuses.
    #[tool(annotations(read_only_hint = true))]
    async fn get_output(
        &self,
        Parameters(input): Parameters<GetOutputInput>,
    ) -> Result<Json<Envelope<OutputPage>>, CallToolResult> {
        let ws = self.ws();
        let kind = input.kind;
        let run_id = input.run.clone();
        let page = blocking(move || {
            let limit = input.limit.unwrap_or(100);
            let read = |name: &str| -> AppResult<Value> {
                let p = jobs::artifact_path(&ws, &input.run, name)?;
                serde_json::from_slice(&std::fs::read(p).map_err(|e| AppError::internal(Stage::Results, e.to_string()))?)
                    .map_err(|e| AppError::internal(Stage::Results, e.to_string()))
            };
            if input.group_by.is_some() && kind != OutputKind::Groups {
                return Err(AppError::new(ErrorCode::InvalidInput, Stage::Results, "group_by applies to kind groups only").field("group_by"));
            }
            let results_doc = || -> AppResult<(Vec<String>, Vec<ResultRow>)> {
                let doc = read("results.json")?;
                let columns: Vec<String> = serde_json::from_value(doc.get("group_columns").cloned().unwrap_or(json!([]))).map_err(|e| AppError::internal(Stage::Results, e.to_string()))?;
                let rows: Vec<ResultRow> = serde_json::from_value(doc["rows"].clone()).map_err(|e| AppError::internal(Stage::Results, e.to_string()))?;
                input.filter.check_groups(&columns)?;
                Ok((columns, rows))
            };
            let items: Vec<Value> = match kind {
                OutputKind::Results => {
                    let (_, rows) = results_doc()?;
                    rows.into_iter().filter(|r| input.filter.matches(r)).map(|r| serde_json::to_value(r).unwrap()).collect()
                }
                OutputKind::Groups => {
                    let (columns, rows) = results_doc()?;
                    let rows: Vec<ResultRow> = rows.into_iter().filter(|r| input.filter.matches(r)).collect();
                    let summary = results::group_summary(&rows, &columns, input.group_by.as_deref())?;
                    summary.rows.iter().map(|r| serde_json::to_value(r).unwrap()).collect()
                }
                OutputKind::Terminal => read("diagnostics.json")?["terminal"].as_array().cloned().unwrap_or_default(),
                OutputKind::Observations => read("diagnostics.json")?["observations"].as_array().cloned().unwrap_or_default(),
                OutputKind::Warnings => read("diagnostics.json")?["warnings"].as_array().cloned().unwrap_or_default(),
                OutputKind::Secondary => match read("diagnostics.json")?.get("secondary") {
                    Some(Value::Object(s)) => s.get("profiles").and_then(Value::as_array).cloned().unwrap_or_default(),
                    _ => return Err(AppError::new(ErrorCode::NotFound, Stage::Diagnostics, "this run has no secondary reference table; start a run with options.secondary_reference_profiles")),
                },
                OutputKind::Model => match read("diagnostics.json")?.get("model") {
                    Some(Value::Array(a)) => a.clone(),
                    _ => return Err(AppError::new(ErrorCode::NotFound, Stage::Diagnostics, "this run is not model-assisted")),
                },
                OutputKind::Bioequivalence => vec![read("be.json")?],
                OutputKind::Outliers => vec![read("outliers.json")?],
            };
            paginate(&items, input.offset, limit)
        })
        .await?;
        ok(
            OutputPage {
                run: run_id,
                kind: format!("{kind:?}").to_lowercase(),
                page,
            },
            vec![],
            &["r_code", "export_run"],
        )
    }

    /// Diagnostic-only outlier screening of a prepared dataset (creates an outlier plan
    /// and runs it). Flags never change analysis membership; an exclusion requires
    /// create_branch with a documented reason and authority.
    #[tool]
    async fn screen_outliers(
        &self,
        Parameters(input): Parameters<ScreenOutliersInput>,
    ) -> Result<Json<Envelope<RunOutput>>, CallToolResult> {
        let ws = self.ws();
        let gov = self.inner.options.governance;
        let ev = self.inner.evidence.clone();
        let req = PlanRequest {
            dataset: input.dataset,
            analysis: plan::AnalysisKind::Outliers,
            metrics: input.metrics,
            settings: input.settings,
            bioequivalence: None,
            outliers: Some(input.outliers),
            context: input.context,
            purpose: plan::PlanPurpose::Exploratory,
            protocol_reference: None,
        };
        let r = blocking(move || {
            let p = plan::create(&ws, &req, gov, &ev, Lineage::default(), true)?;
            jobs::submit(&ws, &p.id, None, RunOptions::default()).map(|(r, _)| r)
        })
        .await?;
        self.inner.supervisor.start(r.id.clone());
        let r = self.wait_for(&r.id, wait_cap(input.wait_seconds)).await?;
        let mut w = Self::run_warnings(&r);
        w.push("outlier flags are diagnostic: they are not evidence of a data error and do not justify exclusion by themselves".into());
        let next = Self::run_next(&r);
        ok(RunOutput { run: r }, w, next)
    }

    /// Create a labelled sensitivity branch of a plan: documented exclusions (each with
    /// reason and authority) and/or explicit setting changes. The primary dataset, plan
    /// and results are never modified, and a branch is never promoted to primary.
    #[tool]
    async fn create_branch(
        &self,
        Parameters(input): Parameters<BranchRequest>,
    ) -> Result<Json<Envelope<Branch>>, CallToolResult> {
        let ws = self.ws();
        let gov = self.inner.options.governance;
        let ev = self.inner.evidence.clone();
        let b = blocking(move || scenario::create_branch(&ws, &input, gov, &ev, mcp_actor(None)))
            .await?;
        ok(b, vec!["sensitivity branch: report it as a sensitivity analysis alongside, never instead of, the primary result".into()], &["start_run", "compare_scenarios"])
    }

    /// Compare a primary run with a run of one of its sensitivity branches: setting
    /// differences, analysis-population changes (including the BE evaluable-subject
    /// set), paired deltas on (profile, metric, estimand), status flips and BE
    /// conclusion changes.
    #[tool(annotations(read_only_hint = true))]
    async fn compare_scenarios(
        &self,
        Parameters(input): Parameters<CompareInput>,
    ) -> Result<Json<Envelope<Comparison>>, CallToolResult> {
        let ws = self.ws();
        let c =
            blocking(move || scenario::compare(&ws, &input.primary_run, &input.branch_run)).await?;
        ok(
            c,
            vec![],
            &["read_artifact (comparison.csv)", "r_code (scenario_deltas)"],
        )
    }

    /// Export a completed run as a reproducibility bundle inside the workspace (raw
    /// source, lineage, artifacts, plan, dataset chain, reviews, build and evidence
    /// digests). An audit manifest, not an electronic signature or GxP validation.
    #[tool]
    async fn export_run(
        &self,
        Parameters(input): Parameters<ExportInput>,
    ) -> Result<Json<Envelope<ExportOutput>>, CallToolResult> {
        let ws = self.ws();
        let (dir, m) =
            blocking(move || export::export_run(&ws, &input.run, input.destination.as_deref()))
                .await?;
        let rel = dir
            .strip_prefix(self.inner.ws.root())
            .unwrap_or(&dir)
            .display()
            .to_string();
        ok(
            ExportOutput {
                bundle: rel,
                bundle_digest: m.bundle_digest,
                files: m.files,
            },
            vec![],
            &["verify_run"],
        )
    }

    /// Verify a run bundle: file digests, hash bindings (raw file, dataset chain, plan,
    /// settings, mapping, artifacts, reviews), build and evidence, and an offline replay
    /// that re-imports, re-prepares and re-executes the run and compares results.
    #[tool(annotations(read_only_hint = true))]
    async fn verify_run(
        &self,
        Parameters(input): Parameters<VerifyInput>,
    ) -> Result<Json<Envelope<VerifyReport>>, CallToolResult> {
        let ws = self.ws();
        let r = blocking(move || {
            let p = std::path::Path::new(&input.bundle);
            let dir = if p.is_absolute() {
                p.to_path_buf()
            } else {
                ws.root().join(p)
            };
            let dir = dir
                .canonicalize()
                .map_err(|e| AppError::new(ErrorCode::NotFound, Stage::Verify, e.to_string()))?;
            if !dir.starts_with(ws.root()) {
                return Err(AppError::new(
                    ErrorCode::AccessDenied,
                    Stage::Verify,
                    "the bundle must be inside the workspace",
                ));
            }
            if !(input.tolerance >= 0.0 && input.tolerance < 1e-3) {
                return Err(AppError::new(
                    ErrorCode::InvalidSetting,
                    Stage::Verify,
                    "tolerance must be in [0, 1e-3)",
                ));
            }
            export::verify_bundle(&dir, input.tolerance, input.replay)
        })
        .await?;
        ok(r, vec![], &[])
    }

    /// Read part of a run, comparison or dataset artifact by its opnca:// URI (for
    /// clients without resource support). Bounded: at most 1 MiB per call.
    #[tool(annotations(read_only_hint = true))]
    async fn read_artifact(
        &self,
        Parameters(input): Parameters<ReadArtifactInput>,
    ) -> Result<Json<Envelope<ArtifactChunk>>, CallToolResult> {
        let ws = self.ws();
        let c = blocking(move || {
            let (path, mime, sha) = crate::resources::resolve_file_uri(&ws, &input.uri)?;
            let bytes = std::fs::read(&path)
                .map_err(|e| AppError::internal(Stage::Results, e.to_string()))?;
            let max = input.max_bytes.unwrap_or(65_536).clamp(1, 1_048_576);
            let total = bytes.len() as u64;
            let mut start = input.offset.min(total) as usize;
            while start < bytes.len() && (bytes[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let mut end = (start + max as usize).min(bytes.len());
            while end < bytes.len() && (bytes[end] & 0xC0) == 0x80 {
                end -= 1;
            }
            Ok(ArtifactChunk {
                uri: input.uri,
                mime_type: mime,
                sha256: sha,
                total_bytes: total,
                offset: start as u64,
                next_offset: ((end as u64) < total).then_some(end as u64),
                text: String::from_utf8_lossy(&bytes[start..end]).into_owned(),
            })
        })
        .await?;
        ok(c, vec![], &[])
    }

    /// R code for a completed run: the reproducing R script for the opnca R package
    /// (every resolved setting written out; it checks plan_hash, input_hash and values
    /// against the run), or a ggplot2 recipe (conc_time, terminal_fit, spaghetti,
    /// metric_distribution, be_forest, outlier_flags, scenario_deltas) over the run's
    /// artifacts. Templates are deterministic and tested by running them.
    #[tool(annotations(read_only_hint = true))]
    async fn r_code(
        &self,
        Parameters(input): Parameters<RCodeInput>,
    ) -> Result<Json<Envelope<RCodeOutput>>, CallToolResult> {
        let ws = self.ws();
        let out = blocking(move || {
            let run = jobs::load(&ws, &input.run)?;
            if run.state != opnca_application::run::RunState::Completed {
                return Err(AppError::new(ErrorCode::InvalidState, Stage::RCode, "R code is generated for completed runs"));
            }
            let uri = |name: &str| format!("opnca://runs/{}/artifacts/{name}", run.id);
            let how = format!(
                "save the listed artifacts into one directory (read_artifact, or export_run for the whole bundle under exports/{}) and run the code there with Rscript; it needs the opnca R package{}",
                run.id,
                ", ggplot2 and jsonlite"
            );
            match input.kind {
                RCodeKind::Script => {
                    let path = match jobs::artifact_path(&ws, &run.id, "analysis.R") {
                        Ok(p) => p,
                        Err(_) => {
                            let plan = plan::load(&ws, &run.plan_id)?;
                            let ds = dataset::load(&ws, &plan.request.dataset)?;
                            let reason = opnca_application::rcode::script(&plan, &ds, None)
                                .err()
                                .unwrap_or_else(|| "the run did not produce an R script".into());
                            return Err(AppError::new(ErrorCode::UnsupportedCapability, Stage::RCode, format!("this run cannot be reproduced exactly in R: {reason}")));
                        }
                    };
                    let code = std::fs::read_to_string(path).map_err(|e| AppError::internal(Stage::RCode, e.to_string()))?;
                    let mut inputs = vec![json!({"name": "data.csv", "uri": uri("data.csv")})];
                    for n in ["results.csv", "be_summary.csv", "outliers.json"] {
                        if run.artifacts.iter().any(|a| a.name == n) {
                            inputs.push(json!({"name": n, "uri": uri(n)}));
                        }
                    }
                    Ok(RCodeOutput {
                        code,
                        inputs,
                        shows: "reruns the analysis with the opnca R package using every setting of the frozen plan, then compares plan_hash, input_hash, values, statuses, estimands and flags with this run and prints PASS or FAIL".into(),
                        does_not_show: "it does not validate the scientific choices in the plan; it only shows that R reproduces the same computation".into(),
                        how_to_run: how,
                    })
                }
                RCodeKind::Ggplot => {
                    let recipe = input.recipe.ok_or_else(|| {
                        AppError::new(ErrorCode::InvalidSetting, Stage::RCode, "a ggplot request needs a recipe")
                            .hint("conc_time, terminal_fit, spaghetti, metric_distribution, be_forest, outlier_flags, scenario_deltas")
                    })?;
                    let plan = plan::load(&ws, &run.plan_id)?;
                    let r = opnca_application::rcode::ggplot(recipe, &plan, &input.options.unwrap_or_default())
                        .map_err(|e| AppError::new(ErrorCode::UnsupportedCapability, Stage::RCode, e))?;
                    let inputs = r
                        .inputs
                        .iter()
                        .map(|n| {
                            if run.artifacts.iter().any(|a| &a.name == n) {
                                json!({"name": n, "uri": uri(n)})
                            } else {
                                json!({"name": n, "note": "not an artifact of this run (comparison.csv comes from compare_scenarios: opnca://comparisons/{id}/artifacts/comparison.csv)"})
                            }
                        })
                        .collect();
                    Ok(RCodeOutput { code: r.code, inputs, shows: r.shows, does_not_show: r.does_not_show, how_to_run: how })
                }
            }
        })
        .await?;
        ok(out, vec![], &["read_artifact", "export_run"])
    }

    /// The opnca R package API reference: signatures, every argument with its default
    /// and meaning, return values, the opnca_fit result columns and how MCP settings
    /// keys map to R arguments.
    #[tool(annotations(read_only_hint = true))]
    async fn r_api(
        &self,
        Parameters(input): Parameters<RApiInput>,
    ) -> Result<Json<Envelope<Value>>, CallToolResult> {
        match opnca_application::rcode::r_api(input.function.as_deref()) {
            Ok(v) => ok(v, vec![], &["r_code"]),
            Err(e) => Err(tool_error(AppError::new(
                ErrorCode::NotFound,
                Stage::RCode,
                e,
            ))),
        }
    }

    /// List workspace objects (datasets, plans, runs, comparisons) with brief details.
    #[tool(annotations(read_only_hint = true))]
    async fn list_workspace(
        &self,
        Parameters(input): Parameters<ListInput>,
    ) -> Result<Json<Envelope<Vec<Value>>>, CallToolResult> {
        let ws = self.ws();
        let items = blocking(move || {
            Ok(match input.kind {
                ListKind::Datasets => ws
                    .list(ObjectKind::Dataset)
                    .iter()
                    .filter_map(|id| dataset::load(&ws, id).ok())
                    .map(|d: DatasetRecord| json!({"id": d.id, "kind": d.kind, "file": d.source.file_name, "rows": d.source.rows, "parent": d.parent, "created_at": d.created_at, "has_exclusions": d.prepared.as_ref().map(|p| p.has_exclusions)}))
                    .collect(),
                ListKind::Plans => ws
                    .list(ObjectKind::Plan)
                    .iter()
                    .filter_map(|id| plan::load(&ws, id).ok())
                    .map(|p| json!({"id": p.id, "analysis": p.request.analysis, "purpose": p.request.purpose, "dataset": p.request.dataset, "metrics": p.resolved.metrics, "parent": p.lineage.parent, "branch_label": p.lineage.branch_label, "created_at": p.created_at}))
                    .collect(),
                ListKind::Runs => jobs::list(&ws)
                    .into_iter()
                    .map(|r| json!({"id": r.id, "plan": r.plan_id, "state": r.state, "label": r.label, "analysis": r.analysis, "signoff": r.signoff.status, "created_at": r.created_at}))
                    .collect(),
                ListKind::Comparisons => ws
                    .list(ObjectKind::Comparison)
                    .iter()
                    .filter_map(|id| scenario::load(&ws, id).ok())
                    .map(|c| json!({"id": c.id, "primary_run": c.primary_run, "branch_run": c.branch_run, "branch_label": c.branch_label}))
                    .collect(),
            })
        })
        .await?;
        ok(items, vec![], &[])
    }
}

fn kind_values(kind: Kind) -> Value {
    match kind {
        Kind::Enum { values, .. } => json!(values),
        Kind::Bool => json!("true | false"),
        Kind::UInt { min } => json!(format!("integer >= {min}")),
        Kind::OptUInt { min } => json!(format!("null or integer >= {min}")),
        Kind::Float { min, max } => json!(format!(
            "number in [{min}, {}]",
            max.map(|m| m.to_string()).unwrap_or("inf".into())
        )),
        Kind::OptFloat { min, max } => json!(format!(
            "null or number in [{min}, {}]",
            max.map(|m| m.to_string()).unwrap_or("inf".into())
        )),
        Kind::FloatList => json!("non-empty list of numbers"),
        Kind::MemoryMb => json!("megabytes (0 = unlimited)"),
    }
}

fn scope_text(scope: Scope) -> &'static str {
    match scope {
        Scope::Always => "always",
        Scope::ReferenceEngine => "engine.name = reference",
        Scope::Censored => "blq.analysis = censored-lognormal without multiple imputation",
        Scope::Imputation => "missingness.policy = multiple-imputation",
        Scope::InertV1 => "never (TOML v1 compatibility only)",
    }
}

#[tool_handler(router = self.tool_router)]
#[rmcp::prompt_handler(router = self.prompt_router)]
impl ServerHandler for OpncaServer {
    fn get_info(&self) -> ServerConfig {
        let mut info = ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .enable_prompts()
                .build(),
        );
        info.server_info = rmcp::model::Implementation::new("opnca", env!("CARGO_PKG_VERSION"))
            .with_title("opnca noncompartmental analysis");
        info.instructions = Some(INSTRUCTIONS.into());
        info
    }

    async fn list_resources(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::ListResourcesResult, rmcp::ErrorData> {
        Ok(crate::resources::list(&self.inner))
    }

    async fn list_resource_templates(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::ListResourceTemplatesResult, rmcp::ErrorData> {
        Ok(crate::resources::templates())
    }

    async fn read_resource(
        &self,
        request: rmcp::model::ReadResourceRequestParams,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::ReadResourceResponse, rmcp::ErrorData> {
        let inner = self.inner.clone();
        let uri = request.uri.clone();
        match tokio::task::spawn_blocking(move || crate::resources::read(&inner, &uri)).await {
            Ok(Ok(r)) => Ok(rmcp::model::ReadResourceResponse::Complete(r)),
            Ok(Err(e)) => Err(rmcp::ErrorData::invalid_params(
                e.message.clone(),
                Some(json!({"error": e})),
            )),
            Err(e) => Err(rmcp::ErrorData::internal_error(e.to_string(), None)),
        }
    }
}

/// Server instructions sent to clients.
pub const INSTRUCTIONS: &str = "opnca: evidence-grounded, auditable noncompartmental analysis. \
Workflow: capabilities -> import_dataset -> inspect_dataset (mapping with declared units) -> prepare_dataset (preview first) -> create_plan -> start_run -> get_run/get_output -> (screen_outliers, create_branch + compare_scenarios for sensitivity) -> export_run/verify_run; r_code gives a reproducing R script and ggplot2 recipes. \
Rules: every number comes from the opnca engines, never compute or alter values yourself; report statuses, flags and estimands with every value; unavailable metrics have a status and reason, never substitute zero; model-assisted and multiple-imputation rows are separate estimands; outlier flags are diagnostic only; grouping (cohort, arm, dose, ...) comes only from columns declared in mapping.groups: never infer a group from a profile id or subject code, and report grouped summaries per estimand and status without pooling them; exclusions require create_branch with a reason and authority; never search settings or exclusions for a desired bioequivalence outcome; plans cannot be approved through this server (request_review; a human decides with `opnca review`). \
Evidence: cite claim ids from search_evidence/get_evidence; abstentions (context_needed, out_of_scope, no_supported_answer) are valid answers; unreviewed claims are drafts.";
