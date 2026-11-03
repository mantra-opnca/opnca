//! Shared helpers: spawn the real `opnca-mcp` binary over stdio with the rmcp client.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use rmcp::model::CallToolRequestParams;
use rmcp::service::RunningService;
use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
use rmcp::{RoleClient, ServiceExt};
use serde_json::Value;

pub type Client = RunningService<RoleClient, ()>;

pub fn repo(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(p)
}

/// A workspace with the given repository files copied to its root.
pub fn workspace(files: &[(&str, &str)]) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    for (src, dst) in files {
        std::fs::copy(repo(src), d.path().join(dst)).unwrap();
    }
    d
}

pub async fn start(ws: &Path, extra: &[&str]) -> Client {
    let extra: Vec<String> = extra.iter().map(|s| s.to_string()).collect();
    let ws = ws.to_path_buf();
    let cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_opnca-mcp")).configure(|c| {
        c.arg("serve").arg("--workspace").arg(&ws).args(&extra);
    });
    ().serve(TokioChildProcess::new(cmd).unwrap())
        .await
        .unwrap()
}

/// Call a tool; returns (structured content, is_error).
pub async fn call(c: &Client, name: &str, args: Value) -> (Value, bool) {
    let r = c
        .call_tool(
            CallToolRequestParams::new(name.to_string())
                .with_arguments(args.as_object().cloned().unwrap_or_default()),
        )
        .await
        .unwrap_or_else(|e| panic!("{name}: protocol error {e}"));
    (
        r.structured_content.unwrap_or(Value::Null),
        r.is_error.unwrap_or(false),
    )
}

/// Call and require success; returns `result`.
pub async fn ok(c: &Client, name: &str, args: Value) -> Value {
    let (v, err) = call(c, name, args).await;
    assert!(!err, "{name} failed: {v:#}");
    assert_eq!(v["schema_version"], "opnca-mcp/v1");
    v["result"].clone()
}

/// Call and require a tool error with `code`; returns the error object.
pub async fn fails(c: &Client, name: &str, args: Value, code: &str) -> Value {
    let (v, err) = call(c, name, args).await;
    assert!(err, "{name} unexpectedly succeeded: {v:#}");
    assert_eq!(v["error"]["code"], code, "{v:#}");
    v["error"].clone()
}

pub fn theoph_mapping() -> Value {
    serde_json::json!({
        "subject": "USUBJID", "time": "ACTUAL_TIME", "concentration": "CONC", "dose": "DOSE", "route": "ROUTE",
        "units": {"concentration": "ng/mL", "time": "h", "dose": "mg"}
    })
}

/// Import + prepare a file with a mapping; returns the prepared dataset id.
pub async fn prepared(c: &Client, path: &str, mapping: Value) -> String {
    let imp = ok(c, "import_dataset", serde_json::json!({"path": path})).await;
    let raw = imp["dataset_id"].as_str().unwrap().to_string();
    let p = ok(
        c,
        "prepare_dataset",
        serde_json::json!({"dataset": raw, "mapping": mapping}),
    )
    .await;
    p["dataset"]["id"].as_str().unwrap().to_string()
}

/// Create a plan and run it to completion; returns (plan id, run record).
pub async fn plan_and_run(c: &Client, plan: Value) -> (String, Value) {
    let p = ok(c, "create_plan", serde_json::json!({"plan": plan})).await;
    let pid = p["id"].as_str().unwrap().to_string();
    let r = ok(
        c,
        "start_run",
        serde_json::json!({"plan": pid, "wait_seconds": 60}),
    )
    .await;
    assert_eq!(r["run"]["state"], "completed", "{r:#}");
    (pid, r["run"].clone())
}
