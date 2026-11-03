//! `opnca mcp` smoke test (feature `mcp`): the CLI serves the same MCP server.
#![cfg(feature = "mcp")]

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn opnca_mcp_serves_tools_and_runs_through_its_own_worker() {
    let ws = tempfile::tempdir().unwrap();
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/assets/data/theoph_sample.csv"),
        ws.path().join("t.csv"),
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(["mcp", "--workspace"])
        .arg(ws.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut send = |v: serde_json::Value| writeln!(stdin, "{v}").unwrap();
    let mut recv = |id: i64| loop {
        let v: serde_json::Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
        if v["id"] == id {
            return v;
        }
    };
    send(
        serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}),
    );
    assert_eq!(recv(1)["result"]["protocolVersion"], "2025-11-25");
    send(serde_json::json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    let call = |id: i64, name: &str, args: serde_json::Value| serde_json::json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}});
    send(call(
        2,
        "import_dataset",
        serde_json::json!({"path": "t.csv"}),
    ));
    let raw = recv(2)["result"]["structuredContent"]["result"]["dataset_id"].clone();
    let mapping = serde_json::json!({"subject": "USUBJID", "time": "ACTUAL_TIME", "concentration": "CONC", "dose": "DOSE", "route": "ROUTE", "units": {"concentration": "ng/mL", "time": "h", "dose": "mg"}});
    send(call(
        3,
        "prepare_dataset",
        serde_json::json!({"dataset": raw, "mapping": mapping}),
    ));
    let ds = recv(3)["result"]["structuredContent"]["result"]["dataset"]["id"].clone();
    send(call(
        4,
        "create_plan",
        serde_json::json!({"plan": {"dataset": ds, "metrics": ["cmax"]}}),
    ));
    let plan = recv(4)["result"]["structuredContent"]["result"]["id"].clone();
    send(call(
        5,
        "start_run",
        serde_json::json!({"plan": plan, "wait_seconds": 60}),
    ));
    let run = recv(5);
    assert_eq!(
        run["result"]["structuredContent"]["result"]["run"]["state"], "completed",
        "{run}"
    );
    drop(stdin);
    assert!(child.wait().unwrap().success());
}
