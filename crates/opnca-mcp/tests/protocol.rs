//! Raw stdio protocol behaviour: stdout purity, the 2025-11-25 handshake, the
//! 2026-07-28 per-request (`_meta`) path, request cancellation and EOF shutdown.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

struct Proc {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: mpsc::Receiver<String>,
    _ws: tempfile::TempDir,
}

fn spawn() -> Proc {
    let ws = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_opnca-mcp"))
        .args(["serve", "--workspace"])
        .arg(ws.path())
        .env("OPNCA_LOG", "info")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stdin = child.stdin.take();
    Proc {
        child,
        stdin,
        lines: rx,
        _ws: ws,
    }
}

impl Proc {
    fn send(&mut self, v: Value) {
        let s = self.stdin.as_mut().unwrap();
        writeln!(s, "{v}").unwrap();
        s.flush().unwrap();
    }
    /// Next stdout line, which must be a JSON-RPC 2.0 message.
    fn recv(&self, timeout: Duration) -> Option<Value> {
        let line = self.lines.recv_timeout(timeout).ok()?;
        let v: Value = serde_json::from_str(&line)
            .unwrap_or_else(|_| panic!("stdout carried a non-JSON line: {line:?}"));
        assert_eq!(v["jsonrpc"], "2.0", "{line}");
        Some(v)
    }
    fn response(&self, id: i64, timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let v = self
                .recv(left)
                .unwrap_or_else(|| panic!("no response to request {id}"));
            if v["id"] == json!(id) {
                return v;
            }
        }
    }
}

fn meta_2026() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "protocol-test", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

#[test]
fn handshake_2025_11_25_tools_and_eof_shutdown() {
    let mut p = spawn();
    p.send(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));
    let init = p.response(1, Duration::from_secs(10));
    assert_eq!(init["result"]["protocolVersion"], "2025-11-25");
    assert!(init["result"]["instructions"]
        .as_str()
        .unwrap()
        .contains("never compute or alter values"));
    p.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    p.send(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}));
    let tools = p.response(2, Duration::from_secs(10));
    let list = tools["result"]["tools"].as_array().unwrap();
    assert!(list.len() >= 20);
    for t in list {
        assert!(t["inputSchema"]["type"] == "object", "{t}");
        assert!(
            t["outputSchema"].is_object(),
            "every tool declares an output schema: {}",
            t["name"]
        );
    }
    p.send(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "capabilities", "arguments": {}}}));
    let cap = p.response(3, Duration::from_secs(10));
    assert_eq!(
        cap["result"]["structuredContent"]["schema_version"],
        "opnca-mcp/v1"
    );
    // Unknown argument fields are rejected.
    p.send(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "capabilities", "arguments": {"bogus": 1}}}));
    let bad = p.response(4, Duration::from_secs(10));
    assert!(
        bad.get("error").is_some() || bad["result"]["isError"] == true,
        "{bad}"
    );
    // EOF on stdin shuts the server down.
    drop(p.stdin.take());
    let start = Instant::now();
    loop {
        if let Some(status) = p.child.try_wait().unwrap() {
            assert!(status.success(), "{status}");
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "server did not exit on EOF"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn per_request_2026_07_28_without_initialize() {
    let mut p = spawn();
    p.send(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": meta_2026()}}));
    let tools = p.response(1, Duration::from_secs(10));
    assert!(
        tools["result"]["tools"]
            .as_array()
            .map(|a| a.len() >= 20)
            .unwrap_or(false),
        "{tools}"
    );
    p.send(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"_meta": meta_2026(), "name": "explain_setting", "arguments": {"key": "blq.terminal"}}}));
    let r = p.response(2, Duration::from_secs(10));
    assert_eq!(
        r["result"]["structuredContent"]["result"]["default"], "exclude",
        "{r}"
    );
    drop(p.stdin.take());
    let _ = p.child.wait();
}

fn tool(p: &mut Proc, id: i64, name: &str, args: Value) -> Value {
    p.send(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}}));
    let r = p.response(id, Duration::from_secs(60));
    assert_ne!(r["result"]["isError"], true, "{name}: {r}");
    r["result"]["structuredContent"]["result"].clone()
}

#[test]
fn cancelled_requests_get_no_response_and_server_stays_responsive() {
    let mut p = spawn();
    // A dataset whose multiple-imputation run takes many seconds.
    let mut csv = String::from("ID,TIME,NOM,CONC,DOSE,ROUTE,MISSING\n");
    for i in 0..3000 {
        for (j, t) in [0.5f64, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0].iter().enumerate() {
            let miss = (i + j) % 7 == 0;
            let c = if miss {
                String::new()
            } else {
                format!(
                    "{:.4}",
                    100.0 * (-0.1 * t).exp() * (1.0 + 0.01 * ((i + j) % 5) as f64)
                )
            };
            csv.push_str(&format!("P{i},{t},{t},{c},100,iv,{miss}\n"));
        }
    }
    std::fs::write(p._ws.path().join("big.csv"), csv).unwrap();
    p.send(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));
    p.response(1, Duration::from_secs(10));
    p.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    let raw = tool(&mut p, 2, "import_dataset", json!({"path": "big.csv"}))["dataset_id"].clone();
    let mapping = json!({"subject": "ID", "time": "TIME", "nominal_time": "NOM", "concentration": "CONC", "dose": "DOSE", "route": "ROUTE", "missing": "MISSING", "units": {"concentration": "ng/mL", "time": "h", "dose": "mg"}});
    let ds = tool(
        &mut p,
        3,
        "prepare_dataset",
        json!({"dataset": raw, "mapping": mapping}),
    )["dataset"]["id"]
        .clone();
    let plan = tool(&mut p, 4, "create_plan", json!({"plan": {"dataset": ds, "metrics": ["auclast"], "settings": {"missingness": {"policy": "multiple-imputation"}, "imputation": {"replicates": 400}}}}))["id"].clone();
    let run = tool(&mut p, 5, "start_run", json!({"plan": plan}))["run"]["id"].clone();
    // A long wait, cancelled by the client.
    p.send(json!({"jsonrpc": "2.0", "id": 50, "method": "tools/call", "params": {"name": "get_run", "arguments": {"run": run, "wait_seconds": 90}}}));
    std::thread::sleep(Duration::from_millis(300));
    p.send(json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 50, "reason": "test"}}));
    p.send(json!({"jsonrpc": "2.0", "id": 51, "method": "ping"}));
    let start = Instant::now();
    let pong = p.response(51, Duration::from_secs(5));
    assert!(pong.get("result").is_some());
    assert!(start.elapsed() < Duration::from_secs(5));
    // No response for the cancelled request arrives.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if let Some(v) = p.recv(Duration::from_millis(250)) {
            assert_ne!(v["id"], json!(50), "a cancelled request was answered: {v}");
        }
    }
    // Transport cancellation does not cancel the durable run; cancel_run does.
    let state = tool(&mut p, 52, "get_run", json!({"run": run}))["run"]["state"].clone();
    assert!(state == "running" || state == "queued", "{state}");
    let c = tool(&mut p, 53, "cancel_run", json!({"run": run}));
    assert_eq!(c["run"]["state"], "cancelled");
    drop(p.stdin.take());
    let _ = p.child.wait();
}
