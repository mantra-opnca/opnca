//! `opnca mcp` (feature `mcp`): the Model Context Protocol server over stdio.

pub fn serve(args: opnca_mcp::ServerArgs) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let options = args.into_options(opnca_mcp::supervisor::WorkerCommand {
        program: exe,
        prefix: vec!["mcp-worker".into()],
    });
    opnca_mcp::run_stdio(options)
}

pub fn worker(args: opnca_mcp::WorkerArgs) -> i32 {
    opnca_mcp::run_worker(&args)
}
