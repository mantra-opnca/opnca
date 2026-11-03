//! MCP resources: authorised, bounded reads of workspace objects by `opnca://` URI.
//!
//! URIs are parsed strictly; handles are validated by the application store (they are
//! never paths) and artifact digests are re-checked on read. Only the `opnca` scheme
//! is accepted, and a URI is never treated as a fetch instruction.

use std::path::PathBuf;

use opnca_application::error::{AppError, AppResult, ErrorCode, Stage};
use opnca_application::store::{sha256_hex, ObjectKind};
use opnca_application::{dataset, jobs, plan, scenario};
use rmcp::model::{
    ListResourceTemplatesResult, ListResourcesResult, ReadResourceResult, Resource,
    ResourceContents, ResourceTemplate,
};

use crate::server::Inner;

/// Maximum bytes returned by one resource read (use `read_artifact` for paging).
pub const MAX_RESOURCE_BYTES: usize = 8 * 1024 * 1024;

fn bad(uri: &str) -> AppError {
    AppError::new(ErrorCode::NotFound, Stage::Workspace, format!("unknown or malformed resource URI {uri:?}"))
        .hint("URIs look like opnca://runs/{run}/artifacts/{name}, opnca://plans/{plan}, opnca://runs/{run}, opnca://datasets/{dataset}, opnca://evidence/current/{claim}, opnca://r/api")
}

fn mime_of(name: &str) -> &'static str {
    match name.rsplit('.').next() {
        Some("json") => "application/json",
        Some("csv") => "text/csv",
        Some("md") => "text/markdown",
        Some("R") => "text/x-r",
        _ => "text/plain",
    }
}

/// Resolve a file-like URI to a path, MIME type and digest.
pub fn resolve_file_uri(
    ws: &opnca_application::store::Workspace,
    uri: &str,
) -> AppResult<(PathBuf, String, String)> {
    let rest = uri.strip_prefix("opnca://").ok_or_else(|| bad(uri))?;
    let parts: Vec<&str> = rest.split('/').collect();
    let (path, name) = match parts.as_slice() {
        ["runs", run, "artifacts", name] => (jobs::artifact_path(ws, run, name)?, name.to_string()),
        ["comparisons", id, "artifacts", name] if *name == "comparison.csv" => {
            let c = scenario::load(ws, id)?;
            let p = ws.object_dir(ObjectKind::Comparison, id)?.join(name);
            let bytes = std::fs::read(&p)
                .map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?;
            if c.artifacts
                .iter()
                .find(|a| a.name == *name)
                .map(|a| &a.sha256)
                != Some(&sha256_hex(&bytes))
            {
                return Err(AppError::new(
                    ErrorCode::PlanMismatch,
                    Stage::Workspace,
                    "comparison artifact altered",
                ));
            }
            (p, name.to_string())
        }
        ["datasets", id, name] => {
            dataset::load(ws, id)?; // verifies digests
            (dataset::dataset_file(ws, id, name)?, name.to_string())
        }
        _ => return Err(bad(uri)),
    };
    let bytes =
        std::fs::read(&path).map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?;
    Ok((path, mime_of(&name).into(), sha256_hex(&bytes)))
}

fn text(uri: &str, mime: &str, body: String) -> AppResult<ReadResourceResult> {
    if body.len() > MAX_RESOURCE_BYTES {
        return Err(AppError::new(
            ErrorCode::ResourceLimit,
            Stage::Workspace,
            format!(
                "{uri} is {} bytes; read it in pages with read_artifact",
                body.len()
            ),
        ));
    }
    Ok(ReadResourceResult::new(vec![
        ResourceContents::TextResourceContents {
            uri: uri.into(),
            mime_type: Some(mime.into()),
            text: body,
            meta: None,
        },
    ]))
}

fn pretty<T: serde::Serialize>(v: &T) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

/// Read a resource.
pub(crate) fn read(inner: &Inner, uri: &str) -> AppResult<ReadResourceResult> {
    let ws = &inner.ws;
    let rest = uri.strip_prefix("opnca://").ok_or_else(|| bad(uri))?;
    let parts: Vec<&str> = rest.split('/').collect();
    match parts.as_slice() {
        ["plans", id] => text(uri, "application/json", pretty(&plan::load(ws, id)?)),
        ["runs", id] => text(uri, "application/json", pretty(&jobs::load(ws, id)?)),
        ["datasets", id] => text(uri, "application/json", pretty(&dataset::load(ws, id)?)),
        ["comparisons", id] => text(uri, "application/json", pretty(&scenario::load(ws, id)?)),
        ["evidence", bundle, claim] => {
            if *bundle != "current" {
                return Err(AppError::new(
                    ErrorCode::NotFound,
                    Stage::Evidence,
                    "only the current evidence bundle is served (opnca://evidence/current/{claim})",
                ));
            }
            let views = inner
                .corpus
                .get(&[claim.to_string()])
                .map_err(|e| AppError::new(ErrorCode::NotFound, Stage::Evidence, e.to_string()))?;
            text(uri, "application/json", pretty(&views))
        }
        ["r", "api"] => Err(AppError::new(
            ErrorCode::NotFound,
            Stage::RCode,
            "the R API reference is not available yet",
        )),
        _ => {
            let (path, mime, _) = resolve_file_uri(ws, uri)?;
            let body = std::fs::read_to_string(&path)
                .map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?;
            text(uri, &mime, body)
        }
    }
}

/// Concrete resources: the R API reference plus recent runs and plans (at most 100).
pub(crate) fn list(inner: &Inner) -> ListResourcesResult {
    let ws = &inner.ws;
    let mut out = vec![Resource::new("opnca://r/api", "r_api")
        .with_title("opnca R package API reference")
        .with_mime_type("application/json")];
    for r in jobs::list(ws).into_iter().take(50) {
        out.push(
            Resource::new(format!("opnca://runs/{}", r.id), format!("run {}", r.id))
                .with_description(format!(
                    "{:?} {:?} run ({}) of plan {}",
                    r.state, r.analysis, r.label, r.plan_id
                ))
                .with_mime_type("application/json"),
        );
        for a in r.artifacts.iter().take(20) {
            out.push(
                Resource::new(a.uri.clone(), a.name.clone())
                    .with_description(a.description.clone())
                    .with_mime_type(a.mime_type.clone())
                    .with_size(a.bytes),
            );
        }
    }
    for id in ws.list(ObjectKind::Plan).into_iter().take(50) {
        out.push(
            Resource::new(format!("opnca://plans/{id}"), format!("plan {id}"))
                .with_mime_type("application/json"),
        );
    }
    ListResourcesResult::with_all_items(out)
}

/// Resource templates.
pub fn templates() -> ListResourceTemplatesResult {
    let t = |uri: &str, name: &str, desc: &str| {
        let mut r = ResourceTemplate::new(uri, name);
        r.description = Some(desc.into());
        r
    };
    ListResourceTemplatesResult::with_all_items(vec![
        t(
            "opnca://runs/{run}/artifacts/{name}",
            "run_artifact",
            "A run artifact (results, diagnostics, data, R script, methods)",
        ),
        t("opnca://runs/{run}", "run", "A run record"),
        t("opnca://plans/{plan}", "plan", "A frozen plan"),
        t("opnca://datasets/{dataset}", "dataset", "A dataset record"),
        t(
            "opnca://datasets/{dataset}/{file}",
            "dataset_file",
            "canonical.csv, profile_map.csv, row_lineage.csv or changes.json of a prepared dataset",
        ),
        t(
            "opnca://comparisons/{comparison}",
            "comparison",
            "A scenario comparison",
        ),
        t(
            "opnca://comparisons/{comparison}/artifacts/comparison.csv",
            "comparison_rows",
            "Paired rows of a comparison",
        ),
        t(
            "opnca://evidence/current/{claim}",
            "evidence_claim",
            "An evidence claim with its source and locator",
        ),
    ])
}
