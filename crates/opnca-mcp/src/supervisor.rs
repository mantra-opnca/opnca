//! Worker-process supervision.
//!
//! Each run executes in a separate worker process (`opnca mcp-worker` or
//! `opnca-mcp worker`), so cancellation and timeouts terminate real computation rather
//! than an async future. Concurrency is bounded by a semaphore; the worker's stdout is
//! discarded (stdout belongs to the MCP protocol) and its stderr goes to
//! `runs/<id>/worker.log`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use opnca_application::error::{AppError, ErrorCode, Stage};
use opnca_application::jobs;
use opnca_application::store::{ObjectKind, Workspace};
use tokio::sync::{oneshot, Semaphore};

/// How to start a worker: the program and the arguments before `--workspace … --run …`.
#[derive(Debug, Clone)]
pub struct WorkerCommand {
    /// Executable.
    pub program: PathBuf,
    /// Arguments placed before `--workspace … --run …`.
    pub prefix: Vec<String>,
}

/// Spawns and tracks workers.
#[derive(Clone)]
pub struct Supervisor {
    ws: Workspace,
    worker: WorkerCommand,
    permits: Arc<Semaphore>,
    timeout: Duration,
    cancels: Arc<Mutex<HashMap<String, oneshot::Sender<()>>>>,
}

impl Supervisor {
    /// A supervisor for `ws`.
    pub fn new(
        ws: Workspace,
        worker: WorkerCommand,
        max_concurrent: usize,
        timeout: Duration,
    ) -> Self {
        Self {
            ws,
            worker,
            permits: Arc::new(Semaphore::new(max_concurrent.max(1))),
            timeout,
            cancels: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Start a queued run in the background.
    pub fn start(&self, run_id: String) {
        let (tx, rx) = oneshot::channel();
        self.cancels.lock().unwrap().insert(run_id.clone(), tx);
        let this = self.clone();
        tokio::spawn(async move {
            this.drive(run_id.clone(), rx).await;
            this.cancels.lock().unwrap().remove(&run_id);
        });
    }

    async fn drive(&self, run_id: String, mut cancel: oneshot::Receiver<()>) {
        // Wait for a slot, or a cancellation while queued.
        let permit = tokio::select! {
            p = self.permits.clone().acquire_owned() => p,
            _ = &mut cancel => {
                let _ = jobs::mark_cancelled(&self.ws, &run_id);
                return;
            }
        };
        let Ok(_permit) = permit else { return };
        let log = self
            .ws
            .object_dir(ObjectKind::Run, &run_id)
            .ok()
            .and_then(|d| std::fs::File::create(d.join("worker.log")).ok());
        let mut cmd = tokio::process::Command::new(&self.worker.program);
        cmd.args(&self.worker.prefix)
            .arg("--workspace")
            .arg(self.ws.root())
            .arg("--run")
            .arg(&run_id)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log.map(Stdio::from).unwrap_or_else(Stdio::null))
            .kill_on_drop(true);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = jobs::mark_failed(
                    &self.ws,
                    &run_id,
                    AppError::new(
                        ErrorCode::Internal,
                        Stage::Jobs,
                        format!("could not start the worker: {e}"),
                    ),
                );
                return;
            }
        };
        tracing::info!(run = %run_id, "worker started");
        tokio::select! {
            status = child.wait() => {
                let ws = self.ws.clone();
                let id = run_id.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    // A worker that exits without recording a final state crashed.
                    if let Ok(r) = jobs::load(&ws, &id) {
                        if !r.state.is_terminal() {
                            let code = status.map(|s| s.to_string()).unwrap_or_else(|e| e.to_string());
                            let _ = jobs::mark_failed(&ws, &id, AppError::new(ErrorCode::Internal, Stage::Jobs, format!("the worker exited without finishing ({code})")));
                        }
                    }
                }).await;
            }
            _ = tokio::time::sleep(self.timeout) => {
                let _ = child.kill().await;
                let _ = jobs::mark_failed(&self.ws, &run_id, AppError::new(ErrorCode::ResourceLimit, Stage::Jobs, format!("the run exceeded the {} s time limit and was stopped", self.timeout.as_secs())));
            }
            _ = &mut cancel => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                let _ = jobs::mark_cancelled(&self.ws, &run_id);
            }
        }
        tracing::info!(run = %run_id, "worker finished");
    }

    /// Request cancellation. Returns false if no worker is tracked for the run.
    pub fn cancel(&self, run_id: &str) -> bool {
        match self.cancels.lock().unwrap().remove(run_id) {
            Some(tx) => tx.send(()).is_ok(),
            None => false,
        }
    }

    /// Whether the supervisor is tracking the run.
    pub fn is_active(&self, run_id: &str) -> bool {
        self.cancels.lock().unwrap().contains_key(run_id)
    }
}
