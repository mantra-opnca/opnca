//! `opnca-mcp`: the companion MCP server binary (same server as `opnca mcp`).

use clap::{Parser, Subcommand};
use opnca_mcp::{ServerArgs, WorkerArgs};

#[derive(Parser)]
#[command(
    name = "opnca-mcp",
    version,
    about = "opnca Model Context Protocol server (stdio)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve MCP over stdio for one client.
    Serve(ServerArgs),
    /// Execute one queued run (started by the server; not for direct use).
    #[command(hide = true)]
    Worker(WorkerArgs),
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.command {
        Command::Serve(args) => {
            let exe = std::env::current_exe().unwrap_or_else(|_| "opnca-mcp".into());
            let options = args.into_options(opnca_mcp::supervisor::WorkerCommand {
                program: exe,
                prefix: vec!["worker".into()],
            });
            match opnca_mcp::run_stdio(options) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        Command::Worker(args) => opnca_mcp::run_worker(&args),
    };
    std::process::exit(code);
}
