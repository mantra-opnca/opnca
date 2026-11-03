//! Run bundles and offline verification.
//!
//! `export_run` writes a self-contained bundle directory:
//!
//! * `manifest.json` — the run record, the frozen plan, the dataset chain (raw and
//!   prepared records with mapping and transforms), review records, build identity
//!   (commit, dirty flag, executable SHA-256), engine/backend/precision/threads,
//!   evidence bundle digest, environment, and the SHA-256 of every file;
//! * `source/<file>` — the original raw bytes;
//! * `lineage/changes.json`, `lineage/row_lineage.csv`;
//! * `artifacts/…` — the run's artifacts.
//!
//! `verify_bundle` checks every digest and the consistency of the recorded hashes, then
//! **replays** the run offline: it re-imports the raw file into a scratch workspace,
//! re-prepares it with the recorded mapping and transforms, re-resolves the plan,
//! re-executes it and compares values (relative tolerance), statuses, flags and
//! estimands with the recorded results. Timestamps are not compared.
//!
//! A bundle is an audit manifest. It is not an electronic signature and not a Part 11 /
//! GxP validation.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::build_info::{self, BuildInfo};
use crate::dataset::{self, DatasetRecord};
use crate::error::{AppError, AppResult, ErrorCode, Stage};
use crate::jobs;
use crate::plan::{self, EvidenceIndex, Lineage, PlanRecord};
use crate::review::{self, ReviewRecord};
use crate::run::{RunOptions, RunRecord, RunState};
use crate::store::{read_json, sha256_hex, write_atomic, write_json, Workspace};

/// Bundle schema tag.
pub const BUNDLE_SCHEMA: &str = "opnca-run-bundle/v1";

/// The bundle manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BundleManifest {
    pub schema_version: String,
    pub run: RunRecord,
    pub plan: PlanRecord,
    /// Raw dataset first, then the prepared dataset.
    pub datasets: Vec<DatasetRecord>,
    pub reviews: Vec<ReviewRecord>,
    pub build: BuildInfo,
    pub evidence_digest: String,
    pub environment: Value,
    /// Bundle-relative path -> SHA-256 of every other file in the bundle.
    pub files: BTreeMap<String, String>,
    /// SHA-256 over the canonical JSON of `files` and the run/plan/dataset digests.
    pub bundle_digest: String,
}

fn ex_err(code: ErrorCode, message: impl Into<String>) -> AppError {
    AppError::new(code, Stage::Export, message)
}

fn bundle_digest(
    files: &BTreeMap<String, String>,
    run: &RunRecord,
    plan: &PlanRecord,
    datasets: &[DatasetRecord],
) -> String {
    sha256_hex(
        json!({
            "files": files,
            "run": run.id,
            "plan_digest": plan.digest,
            "datasets": datasets.iter().map(|d| &d.digest).collect::<Vec<_>>(),
        })
        .to_string()
        .as_bytes(),
    )
}

/// Export a completed run to `<workspace>/exports/<run_id>/` (or `dest`, which must be
/// inside the workspace). Returns the bundle directory and manifest.
pub fn export_run(
    ws: &Workspace,
    run_id: &str,
    dest: Option<&str>,
) -> AppResult<(PathBuf, BundleManifest)> {
    let run = jobs::load(ws, run_id)?;
    if run.state != RunState::Completed {
        return Err(ex_err(
            ErrorCode::InvalidState,
            format!(
                "run {run_id} is {:?}; only completed runs can be exported",
                run.state
            ),
        ));
    }
    let plan = plan::load(ws, &run.plan_id)?;
    if plan.digest != run.plan_digest {
        return Err(ex_err(
            ErrorCode::PlanMismatch,
            "the plan no longer matches the run",
        ));
    }
    let prepared = dataset::load(ws, &plan.request.dataset)?;
    let raw = dataset::load(ws, prepared.parent.as_deref().unwrap_or_default())?;
    let dir = match dest {
        Some(d) => {
            let p = Path::new(d);
            let target = if p.is_absolute() {
                p.to_path_buf()
            } else {
                ws.root().join(p)
            };
            let denied = || {
                AppError::new(
                    ErrorCode::AccessDenied,
                    Stage::Export,
                    "the bundle destination must be inside the workspace (and outside .opnca)",
                )
            };
            let parent_raw = target.parent().unwrap_or(ws.root());
            // A destination outside the workspace is refused whether or not it exists
            // (on Windows, "/tmp/x" is drive-relative and its parent may be missing).
            let parent = match parent_raw.canonicalize() {
                Ok(p) => p,
                Err(_)
                    if !parent_raw.starts_with(ws.root())
                        || parent_raw
                            .components()
                            .any(|c| matches!(c, std::path::Component::ParentDir)) =>
                {
                    return Err(denied());
                }
                Err(e) => return Err(ex_err(ErrorCode::NotFound, e.to_string())),
            };
            if !parent.starts_with(ws.root()) || parent.starts_with(ws.state_dir()) {
                return Err(denied());
            }
            parent.join(target.file_name().unwrap_or_default())
        }
        None => ws.root().join("exports").join(run_id),
    };
    if dir.exists() {
        return Err(ex_err(
            ErrorCode::InvalidState,
            format!(
                "{} already exists; bundles are never overwritten",
                dir.display()
            ),
        ));
    }
    let mut files = BTreeMap::new();
    let mut put = |rel: String, bytes: &[u8]| -> AppResult<()> {
        write_atomic(&dir.join(&rel), bytes)?;
        files.insert(rel, sha256_hex(bytes));
        Ok(())
    };
    put(
        format!("source/{}", raw.source.file_name),
        &ws.get_object(&raw.source.sha256)?,
    )?;
    for name in ["changes.json", "row_lineage.csv"] {
        let p = dataset::dataset_file(ws, &prepared.id, name)?;
        put(
            format!("lineage/{name}"),
            &std::fs::read(p).map_err(|e| ex_err(ErrorCode::Internal, e.to_string()))?,
        )?;
    }
    for a in &run.artifacts {
        let p = jobs::artifact_path(ws, run_id, &a.name)?;
        put(
            format!("artifacts/{}", a.name),
            &std::fs::read(p).map_err(|e| ex_err(ErrorCode::Internal, e.to_string()))?,
        )?;
    }
    let reviews = review::decisions(ws, &plan.id);
    let datasets = vec![raw, prepared];
    let digest = bundle_digest(&files, &run, &plan, &datasets);
    let manifest = BundleManifest {
        schema_version: BUNDLE_SCHEMA.into(),
        evidence_digest: plan.evidence_digest.clone(),
        build: run.build.clone(),
        environment: json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "logical_cores": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            "threads_used": 1,
            "precision": "f64",
            "backend": "ndarray-cpu",
        }),
        run,
        plan,
        datasets,
        reviews,
        files,
        bundle_digest: digest,
    };
    write_json(&dir.join("manifest.json"), &manifest)?;
    ws.audit(
        "run.export",
        &[("run", run_id), ("bundle_digest", &manifest.bundle_digest)],
    );
    Ok((dir, manifest))
}

/// One verification check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Check {
    pub name: String,
    /// `pass`, `fail` or `warn`.
    pub status: String,
    pub detail: String,
}

/// Verification report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VerifyReport {
    pub bundle: String,
    pub ok: bool,
    pub checks: Vec<Check>,
    /// Relative tolerance used for replayed values.
    pub tolerance: f64,
}

fn check(checks: &mut Vec<Check>, name: &str, ok: bool, detail: impl Into<String>) -> bool {
    checks.push(Check {
        name: name.into(),
        status: if ok { "pass" } else { "fail" }.into(),
        detail: detail.into(),
    });
    ok
}

fn warn(checks: &mut Vec<Check>, name: &str, detail: impl Into<String>) {
    checks.push(Check {
        name: name.into(),
        status: "warn".into(),
        detail: detail.into(),
    });
}

fn values_equal(a: &Value, b: &Value, tol: f64, path: &str, diffs: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (
                x.as_f64().unwrap_or(f64::NAN),
                y.as_f64().unwrap_or(f64::NAN),
            );
            if (x - y).abs() > tol * x.abs().max(y.abs()).max(1e-300) && x != y {
                diffs.push(format!("{path}: {x} vs {y}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for (k, v) in x {
                if matches!(
                    k.as_str(),
                    "created_at"
                        | "started_at"
                        | "finished_at"
                        | "run_id"
                        | "plan_id"
                        | "dataset_digest"
                ) {
                    continue;
                }
                match y.get(k) {
                    Some(w) => values_equal(v, w, tol, &format!("{path}.{k}"), diffs),
                    None => diffs.push(format!("{path}.{k}: missing in replay")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                diffs.push(format!("{path}: length {} vs {}", x.len(), y.len()));
            } else {
                for (i, (v, w)) in x.iter().zip(y).enumerate() {
                    values_equal(v, w, tol, &format!("{path}[{i}]"), diffs);
                }
            }
        }
        _ => {
            if a != b {
                diffs.push(format!("{path}: {a} vs {b}"));
            }
        }
    }
}

/// Verify a bundle directory. `replay` re-executes the run offline.
pub fn verify_bundle(bundle_dir: &Path, tolerance: f64, replay: bool) -> AppResult<VerifyReport> {
    let mut checks = Vec::new();
    let manifest: BundleManifest = read_json(&bundle_dir.join("manifest.json")).map_err(|e| {
        ex_err(
            ErrorCode::InvalidInput,
            format!("not an opnca run bundle: {}", e.message),
        )
    })?;
    let report = |checks: Vec<Check>| VerifyReport {
        bundle: bundle_dir.display().to_string(),
        ok: checks.iter().all(|c| c.status != "fail"),
        checks,
        tolerance,
    };
    if manifest.schema_version != BUNDLE_SCHEMA {
        check(
            &mut checks,
            "schema",
            false,
            format!("unknown bundle schema {}", manifest.schema_version),
        );
        return Ok(report(checks));
    }

    // 1. File integrity.
    let mut bad = Vec::new();
    for (rel, digest) in &manifest.files {
        if rel.contains("..") || Path::new(rel).is_absolute() {
            bad.push(format!("{rel}: invalid path"));
            continue;
        }
        match std::fs::read(bundle_dir.join(rel)) {
            Ok(bytes) if &sha256_hex(&bytes) == digest => {}
            Ok(_) => bad.push(format!("{rel}: digest mismatch")),
            Err(_) => bad.push(format!("{rel}: missing")),
        }
    }
    check(
        &mut checks,
        "file_digests",
        bad.is_empty(),
        if bad.is_empty() {
            format!("{} files match", manifest.files.len())
        } else {
            bad.join("; ")
        },
    );
    let recomputed = bundle_digest(
        &manifest.files,
        &manifest.run,
        &manifest.plan,
        &manifest.datasets,
    );
    check(
        &mut checks,
        "bundle_digest",
        recomputed == manifest.bundle_digest,
        "bundle digest over files, run, plan and datasets",
    );

    // 2. Internal consistency of recorded hashes.
    let raw = manifest.datasets.first();
    let prepared = manifest.datasets.get(1);
    let consistent = match (raw, prepared) {
        (Some(raw), Some(prepared)) => {
            let source_ok = manifest
                .files
                .get(&format!("source/{}", raw.source.file_name))
                .is_some_and(|d| d == &raw.source.sha256 && raw.digest == raw.source.sha256);
            let chain_ok = prepared.parent.as_deref() == Some(raw.id.as_str());
            let plan_ok = manifest.plan.dataset_digest == prepared.digest
                && manifest.run.plan_digest == manifest.plan.digest
                && manifest.run.dataset_digest == prepared.digest
                && manifest.plan.resolved.digest() == manifest.plan.resolved_digest
                && prepared.prepared.as_ref().is_some_and(|p| {
                    p.mapping.digest() == p.mapping_digest
                        && p.mapping_digest == manifest.plan.mapping_digest
                });
            let artifacts_ok =
                manifest.run.artifacts.iter().all(|a| {
                    manifest.files.get(&format!("artifacts/{}", a.name)) == Some(&a.sha256)
                });
            check(
                &mut checks,
                "raw_file",
                source_ok,
                "raw file bytes match the dataset's recorded SHA-256",
            );
            check(
                &mut checks,
                "dataset_chain",
                chain_ok,
                "prepared dataset derives from the recorded raw dataset",
            );
            check(
                &mut checks,
                "plan_binding",
                plan_ok,
                "run, plan, settings, mapping and dataset digests are consistent",
            );
            check(
                &mut checks,
                "artifact_digests",
                artifacts_ok,
                "artifact digests match the run record",
            );
            source_ok && chain_ok && plan_ok && artifacts_ok
        }
        _ => check(
            &mut checks,
            "dataset_chain",
            false,
            "manifest lacks the raw and prepared dataset records",
        ),
    };
    for r in &manifest.reviews {
        let binds = r.binding.plan_digest == manifest.plan.digest
            && r.binding.dataset_digest == manifest.plan.dataset_digest;
        check(
            &mut checks,
            "review_binding",
            binds,
            format!("review {} binds to this plan and dataset", r.id),
        );
    }

    let current = build_info::current();
    if current.commit != manifest.build.commit
        || current.executable_sha256 != manifest.build.executable_sha256
    {
        warn(&mut checks, "build", format!(
            "verifying with build {} (executable {}), the run used {} (executable {}); replayed values are compared under the tolerance",
            short(&current.commit), short(&current.executable_sha256), short(&manifest.build.commit), short(&manifest.build.executable_sha256)
        ));
    } else {
        check(&mut checks, "build", true, "same build as the run");
    }
    if let Ok(corpus) = crate::evidence::load(None) {
        if corpus.current_digest() != manifest.evidence_digest {
            warn(&mut checks, "evidence", "the evidence corpus differs from the one recorded with the plan (recorded bundles are kept for replay)");
        }
    }

    // 3. Offline replay.
    if replay && consistent {
        match replay_run(bundle_dir, &manifest, tolerance) {
            Ok(diffs) if diffs.is_empty() => {
                check(&mut checks, "replay", true, format!("re-imported, re-prepared and re-executed; all recorded results reproduced (relative tolerance {tolerance})"));
            }
            Ok(diffs) => {
                let n = diffs.len();
                check(
                    &mut checks,
                    "replay",
                    false,
                    format!(
                        "{n} difference(s): {}",
                        diffs.into_iter().take(10).collect::<Vec<_>>().join("; ")
                    ),
                );
            }
            Err(e) => {
                check(
                    &mut checks,
                    "replay",
                    false,
                    format!("replay failed: {}", e.message),
                );
            }
        }
    } else if replay {
        warn(
            &mut checks,
            "replay",
            "skipped because the bundle is not internally consistent",
        );
    }
    Ok(report(checks))
}

fn short(s: &str) -> &str {
    &s[..s.len().min(12)]
}

fn replay_run(bundle_dir: &Path, m: &BundleManifest, tolerance: f64) -> AppResult<Vec<String>> {
    let scratch = tempdir_in_system()?;
    let raw = &m.datasets[0];
    let prepared = m.datasets[1].prepared.as_ref().expect("checked");
    let src = bundle_dir.join("source").join(&raw.source.file_name);
    std::fs::copy(&src, scratch.join(&raw.source.file_name))
        .map_err(|e| ex_err(ErrorCode::Internal, e.to_string()))?;
    let ws = Workspace::open(&scratch)?;
    let mut diffs = Vec::new();
    let imported = dataset::import(&ws, &raw.source.file_name, &dataset::DataLimits::default())?;
    if imported.digest != raw.digest {
        diffs.push("raw dataset digest differs on re-import".into());
    }
    let prep = dataset::prepare(
        &ws,
        &imported.id,
        &prepared.mapping,
        &prepared.transforms,
        prepared.actor.clone(),
        false,
    )?;
    let ds = prep.dataset.expect("not a preview");
    if ds.prepared.as_ref().map(|p| &p.canonical_sha256) != Some(&prepared.canonical_sha256) {
        diffs.push("re-prepared canonical dataset differs".into());
    }
    let mut request = m.plan.request.clone();
    request.dataset = ds.id.clone();
    // Lineage handles refer to the original workspace; the replayed plan is standalone.
    let lineage = Lineage {
        parent: None,
        reason: m.plan.lineage.reason.clone(),
        branch_label: m.plan.lineage.branch_label.clone(),
        primary_plan: m
            .plan
            .lineage
            .primary_plan
            .as_ref()
            .map(|_| "replay".into()),
    };
    let evidence = EvidenceIndex {
        digest: m.plan.evidence_digest.clone(),
        by_setting: m.plan.evidence.clone(),
    };
    let p = plan::create(&ws, &request, m.plan.governance, &evidence, lineage, true)?;
    if p.resolved_digest != m.plan.resolved_digest {
        diffs.push("re-resolved settings differ from the recorded plan".into());
    }
    let (run, _) = jobs::submit(
        &ws,
        &p.id,
        None,
        RunOptions {
            ..m.run.options.clone()
        },
    )?;
    jobs::execute(&ws, &run.id)?;
    let replayed = jobs::load(&ws, &run.id)?;
    if replayed.state != RunState::Completed {
        diffs.push(format!(
            "replayed run {:?}: {:?}",
            replayed.state,
            replayed.error.map(|e| e.message)
        ));
        return Ok(diffs);
    }
    for name in [
        "results.json",
        "group_summary.json",
        "be.json",
        "outliers.json",
        "diagnostics.json",
    ] {
        let recorded = bundle_dir.join("artifacts").join(name);
        if !recorded.is_file() {
            continue;
        }
        let a: Value = read_json(&recorded)?;
        let b: Value = read_json(&jobs::artifact_path(&ws, &run.id, name)?)?;
        values_equal(&a, &b, tolerance, name, &mut diffs);
    }
    let _ = std::fs::remove_dir_all(&scratch);
    Ok(diffs)
}

fn tempdir_in_system() -> AppResult<PathBuf> {
    let mut b = [0u8; 8];
    getrandom::fill(&mut b).expect("randomness");
    let p = std::env::temp_dir().join(format!(
        "opnca-replay-{}",
        b.iter().map(|x| format!("{x:02x}")).collect::<String>()
    ));
    std::fs::create_dir_all(&p).map_err(|e| ex_err(ErrorCode::Internal, e.to_string()))?;
    Ok(p.canonicalize().unwrap_or(p))
}

#[cfg(test)]
mod tests;
