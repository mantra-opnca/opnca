//! # opnca-mcp
//!
//! Optional Model Context Protocol adapter for opnca (issue #66): a local **stdio**
//! server that exposes the `opnca-application` service as typed tools, resources and
//! prompts. The scientific executor contains no language model. Datasets, plans, runs
//! and reviews are workspace objects independent of protocol sessions.
//!
//! * stdout carries protocol messages only; logs go to stderr (`OPNCA_LOG`).
//! * Every path is confined to the approved workspace root; there are no shell, code,
//!   network or arbitrary file-read tools.
//! * Computation runs in worker processes (see [`supervisor`]) so cancellation and time
//!   limits stop real work.
//! * Closing the connection (EOF) does **not** cancel durable runs; only `cancel_run`
//!   does. Runs left in flight when the server stops are marked `interrupted` at the
//!   next start.

#![deny(clippy::print_stdout)]
#![warn(missing_docs)]

pub mod prompts;
pub mod resources;
pub mod server;
pub mod supervisor;

use std::path::PathBuf;
use std::time::Duration;

use clap::Args;
use opnca_application::dataset::DataLimits;
use opnca_application::plan::Governance;

/// Server schema tag carried in every tool response.
pub const SCHEMA_VERSION: &str = "opnca-mcp/v1";

/// Governance mode flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum GovernanceArg {
    /// Ordinary calculations without signoff; plans marked primary still need review.
    Exploration,
    /// Every plan needs a recorded review before its runs count as approved.
    Primary,
}

/// Command-line options of the server (shared by `opnca mcp` and `opnca-mcp serve`).
#[derive(Debug, Clone, Args)]
pub struct ServerArgs {
    /// Transport. Only `stdio` is available (HTTP is a later milestone).
    #[arg(long, default_value = "stdio", value_parser = ["stdio"])]
    pub transport: String,
    /// Approved workspace root. Every input and output path must be inside it.
    #[arg(long)]
    pub workspace: PathBuf,
    /// Governance mode.
    #[arg(long, value_enum, default_value = "exploration")]
    pub governance: GovernanceArg,
    /// Maximum import size in megabytes.
    #[arg(long, default_value_t = 256)]
    pub max_input_mb: u64,
    /// Maximum rows per imported dataset.
    #[arg(long, default_value_t = 5_000_000)]
    pub max_rows: usize,
    /// Maximum wall time of one run, in seconds.
    #[arg(long, default_value_t = 900)]
    pub run_timeout_s: u64,
    /// Maximum concurrently executing runs.
    #[arg(long, default_value_t = 1)]
    pub max_concurrent_runs: usize,
}

/// Resolved server options.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Approved workspace root.
    pub workspace: PathBuf,
    /// Governance mode.
    pub governance: Governance,
    /// Import limits.
    pub limits: DataLimits,
    /// Wall-time limit of one run.
    pub run_timeout: Duration,
    /// Concurrent runs.
    pub max_concurrent_runs: usize,
    /// How to start worker processes.
    pub worker: supervisor::WorkerCommand,
}

impl ServerArgs {
    /// Options with the given worker command.
    pub fn into_options(self, worker: supervisor::WorkerCommand) -> ServerOptions {
        ServerOptions {
            workspace: self.workspace,
            governance: match self.governance {
                GovernanceArg::Exploration => Governance::Exploration,
                GovernanceArg::Primary => Governance::Primary,
            },
            limits: DataLimits {
                max_bytes: self.max_input_mb * 1024 * 1024,
                max_rows: self.max_rows,
                ..DataLimits::default()
            },
            run_timeout: Duration::from_secs(self.run_timeout_s.max(1)),
            max_concurrent_runs: self.max_concurrent_runs.max(1),
            worker,
        }
    }
}

/// Worker-process options.
#[derive(Debug, Clone, Args)]
pub struct WorkerArgs {
    /// Workspace root.
    #[arg(long)]
    pub workspace: PathBuf,
    /// Run handle.
    #[arg(long)]
    pub run: String,
}

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_env("OPNCA_LOG")
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init();
}

/// Run the stdio server until the client closes stdin.
pub fn run_stdio(options: ServerOptions) -> Result<(), String> {
    init_logging();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async move {
        use rmcp::ServiceExt;
        let server = server::OpncaServer::new(options).map_err(|e| e.to_string())?;
        let service = server
            .serve(rmcp::transport::stdio())
            .await
            .map_err(|e| e.to_string())?;
        service.waiting().await.map_err(|e| e.to_string())?;
        Ok::<(), String>(())
    })
}

/// Worker entry point; returns the process exit code.
pub fn run_worker(args: &WorkerArgs) -> i32 {
    init_logging();
    opnca_application::jobs::worker_main(&args.workspace, &args.run)
}
