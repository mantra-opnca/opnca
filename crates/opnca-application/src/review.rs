//! Review requests and recorded scientific signoff.
//!
//! Authorization to *use* a tool is not scientific signoff. The MCP adapter can only
//! **request** a review; a decision is recorded by a separate local command
//! (`opnca review approve|reject`, which refuses to run without an interactive
//! terminal). A decision records the local OS user and git `user.name` with
//! `identity_verified: false` — it is not an authenticated electronic signature.
//!
//! A decision binds the plan digest, dataset and mapping digests, resolved-settings
//! digest, evidence bundle digest and the build (commit, dirty flag, executable
//! SHA-256). If any of these differ when a run starts, the approval does not apply to
//! that run (`signoff: unverified`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::build_info::BuildInfo;
use crate::error::{AppError, AppResult, ErrorCode, Stage};
use crate::plan::{self, PlanRecord};
use crate::store::{now_rfc3339, read_json, write_json, ObjectKind, Workspace};

/// Review schema tag.
pub const REVIEW_SCHEMA: &str = "opnca-review/v1";

/// What a decision is bound to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Binding {
    pub plan_id: String,
    pub plan_digest: String,
    pub dataset_digest: String,
    pub mapping_digest: String,
    pub resolved_digest: String,
    pub evidence_digest: String,
    pub build_commit: String,
    pub build_dirty: bool,
    pub executable_sha256: String,
    pub package_version: String,
}

impl Binding {
    pub fn of(plan: &PlanRecord, build: &BuildInfo) -> Self {
        Self {
            plan_id: plan.id.clone(),
            plan_digest: plan.digest.clone(),
            dataset_digest: plan.dataset_digest.clone(),
            mapping_digest: plan.mapping_digest.clone(),
            resolved_digest: plan.resolved_digest.clone(),
            evidence_digest: plan.evidence_digest.clone(),
            build_commit: build.commit.clone(),
            build_dirty: build.dirty,
            executable_sha256: build.executable_sha256.clone(),
            package_version: build.package_version.clone(),
        }
    }

    /// Fields that differ, by name.
    pub fn mismatches(&self, other: &Binding) -> Vec<String> {
        let a = serde_json::to_value(self).unwrap();
        let b = serde_json::to_value(other).unwrap();
        a.as_object()
            .unwrap()
            .iter()
            .filter(|(k, v)| b.get(k.as_str()) != Some(v))
            .map(|(k, _)| k.clone())
            .collect()
    }
}

/// The local actor of a decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ReviewActor {
    pub os_user: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_user_name: Option<String>,
    /// How the decision was captured (`local_cli_tty`).
    pub mechanism: String,
    /// Always false: a local user name is not an authenticated identity.
    pub identity_verified: bool,
}

/// Decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Approved,
    Rejected,
}

/// A recorded decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReviewRecord {
    pub schema_version: String,
    pub id: String,
    pub created_at: String,
    pub decision: Decision,
    pub binding: Binding,
    pub actor: ReviewActor,
    pub note: String,
}

/// A pending request (from the MCP adapter or CLI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReviewRequest {
    pub plan_id: String,
    pub plan_digest: String,
    pub requested_at: String,
    /// Free-text label of who asked (e.g. "agent via MCP"); never treated as identity.
    pub requested_by: String,
    pub note: String,
}

/// Signoff state of a plan for the current build.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Signoff {
    /// `approved`, `rejected`, `unverified` (a decision exists but does not bind to this
    /// plan/build/evidence), `pending` (requested, no decision) or `absent`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mismatches: Vec<String>,
    pub required: bool,
    /// Always false (see module docs).
    pub identity_verified: bool,
}

/// Record a review request.
pub fn request(
    ws: &Workspace,
    plan_id: &str,
    requested_by: &str,
    note: &str,
) -> AppResult<ReviewRequest> {
    let plan = plan::load(ws, plan_id)?;
    let req = ReviewRequest {
        plan_id: plan.id.clone(),
        plan_digest: plan.digest.clone(),
        requested_at: now_rfc3339(),
        requested_by: requested_by.into(),
        note: note.into(),
    };
    write_json(
        &plan::plan_dir(ws, plan_id)?.join("review_request.json"),
        &req,
    )?;
    ws.audit("review.request", &[("plan", plan_id)]);
    Ok(req)
}

/// Record a decision. The caller (CLI) must ensure a human at an interactive terminal.
pub fn decide(
    ws: &Workspace,
    plan_id: &str,
    decision: Decision,
    actor: ReviewActor,
    note: &str,
    build: &BuildInfo,
) -> AppResult<ReviewRecord> {
    if note.trim().is_empty() {
        return Err(AppError::new(
            ErrorCode::InvalidSetting,
            Stage::Review,
            "a review needs a note (what was reviewed and why)",
        ));
    }
    let plan = plan::load(ws, plan_id)?;
    let (id, dir) = ws.create_object(ObjectKind::Review)?;
    let record = ReviewRecord {
        schema_version: REVIEW_SCHEMA.into(),
        id: id.clone(),
        created_at: now_rfc3339(),
        decision,
        binding: Binding::of(&plan, build),
        actor,
        note: note.into(),
    };
    write_json(&dir.join("review.json"), &record)?;
    ws.audit("review.decide", &[("plan", plan_id), ("review", &id)]);
    Ok(record)
}

/// All decisions for a plan, oldest first.
pub fn decisions(ws: &Workspace, plan_id: &str) -> Vec<ReviewRecord> {
    let mut out: Vec<ReviewRecord> = ws
        .list(ObjectKind::Review)
        .into_iter()
        .filter_map(|h| ws.object_dir(ObjectKind::Review, &h).ok())
        .filter_map(|d| read_json::<ReviewRecord>(&d.join("review.json")).ok())
        .filter(|r| r.binding.plan_id == plan_id)
        .collect();
    out.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
    out
}

/// Signoff state of a plan for `build`.
pub fn signoff(ws: &Workspace, plan: &PlanRecord, build: &BuildInfo) -> Signoff {
    let current = Binding::of(plan, build);
    let all = decisions(ws, &plan.id);
    let base = Signoff {
        status: "absent".into(),
        review_id: None,
        mismatches: vec![],
        required: plan.review_required,
        identity_verified: false,
    };
    if let Some(latest) = all.last() {
        let mismatches = latest.binding.mismatches(&current);
        let status = match (latest.decision, mismatches.is_empty()) {
            (_, false) => "unverified",
            (Decision::Approved, true) => "approved",
            (Decision::Rejected, true) => "rejected",
        };
        return Signoff {
            status: status.into(),
            review_id: Some(latest.id.clone()),
            mismatches,
            ..base
        };
    }
    let pending = plan::plan_dir(ws, &plan.id)
        .map(|d| d.join("review_request.json").is_file())
        .unwrap_or(false);
    Signoff {
        status: if pending {
            "pending".into()
        } else {
            "absent".into()
        },
        ..base
    }
}

/// The local actor (OS user and git user name).
pub fn local_actor() -> ReviewActor {
    let os_user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_else(|_| "unknown".into());
    let git_user_name = std::process::Command::new("git")
        .args(["config", "user.name"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    ReviewActor {
        os_user,
        git_user_name,
        mechanism: "local_cli_tty".into(),
        identity_verified: false,
    }
}
