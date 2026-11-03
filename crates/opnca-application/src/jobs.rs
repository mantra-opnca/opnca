//! Durable runs: submission with idempotency, the worker entry point, cancellation
//! bookkeeping and restart recovery.
//!
//! * A run is a directory `<ws>/.opnca/runs/<run_id>/` with `run.json` (the record),
//!   `tmp/` while computing, `artifacts/` once complete, and `lock`, which the worker
//!   holds with an OS file lock for its whole lifetime.
//! * The idempotency key is recorded (bound to the workspace and the semantic request
//!   digest) before the submission is acknowledged; reusing a key with a different
//!   request is an `idempotency_conflict`.
//! * Computation runs in a separate worker process (see `opnca-mcp`), so cancelling or
//!   timing out a run terminates real work. Artifacts move from `tmp/` to `artifacts/`
//!   by one rename after success; a cancelled, failed or interrupted run leaves no
//!   partial artifacts.
//! * On server start, [`recover`] marks runs that are `queued`/`running` but whose lock
//!   is free (no live worker) as `interrupted`. Nothing is resumed.

use std::fs::{self, File, OpenOptions};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::build_info::{self, BuildInfo};
use crate::error::{AppError, AppResult, ErrorCode, Stage};
use crate::plan;
use crate::review;
use crate::run::{self, RunOptions, RunRecord, RunState, RUN_SCHEMA};
use crate::store::{now_rfc3339, read_json, sha256_hex, ObjectKind, Workspace};

fn jobs_err(code: ErrorCode, message: impl Into<String>) -> AppError {
    AppError::new(code, Stage::Jobs, message)
}

#[derive(Debug, Serialize, Deserialize)]
struct IdempotencyRecord {
    key_sha256: String,
    request_digest: String,
    run_id: String,
    created_at: String,
}

/// Load a run record.
pub fn load(ws: &Workspace, run_id: &str) -> AppResult<RunRecord> {
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    let r: RunRecord = read_json(&dir.join("run.json"))?;
    if r.id != run_id {
        return Err(jobs_err(ErrorCode::PlanMismatch, "run record id mismatch"));
    }
    Ok(r)
}

/// All runs, newest first.
pub fn list(ws: &Workspace) -> Vec<RunRecord> {
    let mut runs: Vec<RunRecord> = ws
        .list(ObjectKind::Run)
        .iter()
        .filter_map(|id| load(ws, id).ok())
        .collect();
    runs.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(b.id.cmp(&a.id)));
    runs
}

/// Submit a plan for execution. Returns the run record and whether an existing run was
/// returned for a repeated idempotency key. The caller starts the worker for a new run.
pub fn submit(
    ws: &Workspace,
    plan_id: &str,
    idempotency_key: Option<&str>,
    options: RunOptions,
) -> AppResult<(RunRecord, bool)> {
    if options
        .secondary_reference_profiles
        .is_some_and(|n| n == 0 || n > 200)
    {
        return Err(jobs_err(
            ErrorCode::InvalidSetting,
            "secondary_reference_profiles must be between 1 and 200",
        ));
    }
    let plan = plan::load(ws, plan_id)?;
    let build = build_info::current();
    let request_digest = sha256_hex(
        json!({"plan": plan.digest, "options": options, "commit": build.commit, "executable": build.executable_sha256})
            .to_string()
            .as_bytes(),
    );
    let idem_path = idempotency_key.map(|k| {
        let key_sha = sha256_hex(format!("{}\u{0}{k}", ws.root().display()).as_bytes());
        (
            ws.state_dir()
                .join("idempotency")
                .join(format!("{key_sha}.json")),
            key_sha,
        )
    });
    if let Some((path, _)) = &idem_path {
        if path.is_file() {
            let rec: IdempotencyRecord = read_json(path)?;
            if rec.request_digest != request_digest {
                return Err(jobs_err(
                    ErrorCode::IdempotencyConflict,
                    "this idempotency key was already used for a different request (plan, options or build)",
                )
                .hint("use a new idempotency key for a different request"));
            }
            return Ok((load(ws, &rec.run_id)?, true));
        }
    }

    let signoff = review::signoff(ws, &plan, build);
    let (id, dir) = ws.create_object(ObjectKind::Run)?;
    let record = RunRecord {
        schema_version: RUN_SCHEMA.into(),
        id: id.clone(),
        created_at: now_rfc3339(),
        plan_id: plan.id.clone(),
        plan_digest: plan.digest.clone(),
        dataset_id: plan.request.dataset.clone(),
        dataset_digest: plan.dataset_digest.clone(),
        analysis: plan.request.analysis,
        label: run::label_of(&plan).into(),
        state: RunState::Queued,
        stage: "queued".into(),
        started_at: None,
        finished_at: None,
        idempotency_key: idempotency_key.map(str::to_string),
        request_digest: request_digest.clone(),
        options,
        signoff,
        build: build.clone(),
        error: None,
        artifacts: vec![],
        summary: None,
        warnings: vec![],
    };
    run::save(&dir, &record)?;
    if let Some((path, key_sha)) = idem_path {
        // Recorded before acknowledging; `create_new` makes concurrent submissions with
        // the same key resolve to one run.
        let rec = IdempotencyRecord {
            key_sha256: key_sha,
            request_digest,
            run_id: id.clone(),
            created_at: now_rfc3339(),
        };
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                use std::io::Write;
                f.write_all(serde_json::to_vec_pretty(&rec).unwrap().as_slice())
                    .map_err(|e| jobs_err(ErrorCode::Internal, e.to_string()))?;
                f.sync_all().ok();
            }
            Err(_) => {
                let _ = fs::remove_dir_all(&dir);
                let existing: IdempotencyRecord = read_json(&path)?;
                if existing.request_digest != rec.request_digest {
                    return Err(jobs_err(
                        ErrorCode::IdempotencyConflict,
                        "this idempotency key was already used for a different request",
                    ));
                }
                return Ok((load(ws, &existing.run_id)?, true));
            }
        }
    }
    ws.audit("run.submit", &[("run", &id), ("plan", plan_id)]);
    Ok((record, false))
}

fn update(ws: &Workspace, run_id: &str, f: impl FnOnce(&mut RunRecord)) -> AppResult<RunRecord> {
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    let mut r = load(ws, run_id)?;
    f(&mut r);
    run::save(&dir, &r)?;
    Ok(r)
}

/// Try to take the run's worker lock. `Some(file)` holds it until dropped.
pub fn try_lock(ws: &Workspace, run_id: &str) -> AppResult<Option<File>> {
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("lock"))
        .map_err(|e| jobs_err(ErrorCode::Internal, e.to_string()))?;
    match f.try_lock() {
        Ok(()) => Ok(Some(f)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) => Err(jobs_err(ErrorCode::Internal, e.to_string())),
    }
}

/// Execute a queued run in the current process (the worker body). Returns the final
/// state. Holds the run lock for its duration.
pub fn execute(ws: &Workspace, run_id: &str) -> AppResult<RunState> {
    let Some(_lock) = try_lock(ws, run_id)? else {
        return Err(jobs_err(
            ErrorCode::InvalidState,
            "another worker holds this run",
        ));
    };
    let r = load(ws, run_id)?;
    if r.state != RunState::Queued {
        return Err(jobs_err(
            ErrorCode::InvalidState,
            format!("run {run_id} is {:?}, not queued", r.state),
        ));
    }
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    let tmp = dir.join("tmp");
    let _ = fs::remove_dir_all(&tmp);
    let r = update(ws, run_id, |r| {
        r.state = RunState::Running;
        r.stage = "executing".into();
        r.started_at = Some(now_rfc3339());
    })?;
    let outcome = (|| {
        let plan = plan::load(ws, &r.plan_id)?;
        if plan.digest != r.plan_digest {
            return Err(jobs_err(
                ErrorCode::PlanMismatch,
                "the plan changed after submission",
            ));
        }
        run::execute_into(ws, run_id, &plan, &r.options, &r.signoff, &r.build, &tmp)
    })();
    match outcome {
        Ok(out) => {
            fs::rename(&tmp, dir.join("artifacts"))
                .map_err(|e| jobs_err(ErrorCode::Internal, e.to_string()))?;
            update(ws, run_id, |r| {
                r.state = RunState::Completed;
                r.stage = "completed".into();
                r.finished_at = Some(now_rfc3339());
                r.artifacts = out.artifacts;
                r.summary = Some(out.summary);
                r.warnings = out.warnings;
            })?;
            ws.audit("run.complete", &[("run", run_id)]);
            Ok(RunState::Completed)
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp);
            update(ws, run_id, |r| {
                r.state = RunState::Failed;
                r.stage = "failed".into();
                r.finished_at = Some(now_rfc3339());
                r.error = Some(e.clone());
            })?;
            ws.audit("run.fail", &[("run", run_id), ("code", e.code.as_str())]);
            Ok(RunState::Failed)
        }
    }
}

/// Worker process entry point (`opnca mcp-worker` / `opnca-mcp worker`). Returns the
/// process exit code. Diagnostics go to stderr only.
pub fn worker_main(workspace_root: &Path, run_id: &str) -> i32 {
    let ws = match Workspace::open(workspace_root) {
        Ok(ws) => ws,
        Err(e) => {
            #[allow(clippy::print_stderr)]
            {
                eprintln!("opnca worker: {e}");
            }
            return 2;
        }
    };
    match execute(&ws, run_id) {
        Ok(RunState::Completed) => 0,
        Ok(_) => 1,
        Err(e) => {
            #[allow(clippy::print_stderr)]
            {
                eprintln!("opnca worker: {e}");
            }
            2
        }
    }
}

/// Record a cancellation after the worker has been terminated. Completed runs stay
/// completed.
pub fn mark_cancelled(ws: &Workspace, run_id: &str) -> AppResult<RunRecord> {
    let r = load(ws, run_id)?;
    if r.state.is_terminal() {
        return Ok(r);
    }
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    let _ = fs::remove_dir_all(dir.join("tmp"));
    let r = update(ws, run_id, |r| {
        r.state = RunState::Cancelled;
        r.stage = "cancelled".into();
        r.finished_at = Some(now_rfc3339());
    })?;
    ws.audit("run.cancel", &[("run", run_id)]);
    Ok(r)
}

/// Record a failure detected by the supervisor (e.g. a timeout or a worker crash).
pub fn mark_failed(ws: &Workspace, run_id: &str, error: AppError) -> AppResult<RunRecord> {
    let r = load(ws, run_id)?;
    if r.state.is_terminal() {
        return Ok(r);
    }
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    let _ = fs::remove_dir_all(dir.join("tmp"));
    update(ws, run_id, |r| {
        r.state = RunState::Failed;
        r.stage = "failed".into();
        r.finished_at = Some(now_rfc3339());
        r.error = Some(error);
    })
}

/// Mark in-flight runs without a live worker as interrupted (server start).
pub fn recover(ws: &Workspace) -> Vec<String> {
    let mut out = Vec::new();
    for id in ws.list(ObjectKind::Run) {
        let Ok(r) = load(ws, &id) else { continue };
        if r.state.is_terminal() {
            continue;
        }
        if let Ok(Some(_lock)) = try_lock(ws, &id) {
            if let Ok(dir) = ws.object_dir(ObjectKind::Run, &id) {
                let _ = fs::remove_dir_all(dir.join("tmp"));
            }
            if update(ws, &id, |r| {
                r.state = RunState::Interrupted;
                r.stage = "interrupted".into();
                r.finished_at = Some(now_rfc3339());
            })
            .is_ok()
            {
                ws.audit("run.interrupted", &[("run", &id)]);
                out.push(id);
            }
        }
    }
    out
}

/// Delete a finished run (retention control). Running runs must be cancelled first.
pub fn delete(ws: &Workspace, run_id: &str) -> AppResult<()> {
    let r = load(ws, run_id)?;
    if !r.state.is_terminal() {
        return Err(jobs_err(
            ErrorCode::InvalidState,
            "cancel the run before deleting it",
        ));
    }
    let dir = ws.object_dir(ObjectKind::Run, run_id)?;
    fs::remove_dir_all(&dir).map_err(|e| jobs_err(ErrorCode::Internal, e.to_string()))?;
    ws.audit("run.delete", &[("run", run_id)]);
    Ok(())
}

/// Path of a completed run's artifact, by name (never a user-supplied path).
pub fn artifact_path(ws: &Workspace, run_id: &str, name: &str) -> AppResult<std::path::PathBuf> {
    let r = load(ws, run_id)?;
    let a = r.artifacts.iter().find(|a| a.name == name).ok_or_else(|| {
        jobs_err(
            ErrorCode::NotFound,
            format!(
                "run {run_id} has no artifact {name:?} (available: {})",
                r.artifacts
                    .iter()
                    .map(|a| a.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    })?;
    let p = ws
        .object_dir(ObjectKind::Run, run_id)?
        .join("artifacts")
        .join(&a.name);
    let bytes = fs::read(&p).map_err(|e| jobs_err(ErrorCode::Internal, e.to_string()))?;
    if sha256_hex(&bytes) != a.sha256 {
        return Err(jobs_err(
            ErrorCode::PlanMismatch,
            format!("artifact {name} of run {run_id} has been altered"),
        ));
    }
    Ok(p)
}

/// Build identity of this process (for callers that need it with a run).
pub fn build() -> &'static BuildInfo {
    build_info::current()
}

#[cfg(test)]
pub(crate) mod tests;
