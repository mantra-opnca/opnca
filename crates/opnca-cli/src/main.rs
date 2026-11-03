mod cli;
mod commands;
mod ml_io;

use clap::{CommandFactory, FromArgMatches};

fn main() {
    let matches = cli::Cli::command().get_matches();
    let cli = cli::Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let result = match cli.command {
        cli::Command::Calculate(args) => {
            commands::calculate::run_with_matches(args, matches.subcommand_matches("calculate"))
        }
        cli::Command::Tensors(args) => commands::tensors::run(args),
        cli::Command::Validate(args) => commands::validate::run(args),
        cli::Command::Benchmark(args) => commands::benchmark::run(args),
        cli::Command::Explain(args) => commands::explain::run(args),
        cli::Command::Bundle(args) => commands::bundle::run(args),
        cli::Command::Bioequivalence(args) => commands::bioequivalence::run(args),
        cli::Command::Outliers(args) => commands::outliers::run(args),
        cli::Command::Morphometry(args) => commands::morphometry::run(args),
        cli::Command::Cqt(args) => commands::cqt::run(args),
        cli::Command::DoseProportionality(args) => commands::dose_proportionality::run(args),
        cli::Command::Metabolite(args) => commands::metabolite::run(args),
        cli::Command::Fim(args) => commands::fim::run(args),
        cli::Command::SamplingDesign(args) => commands::sampling_design::run(args),
        cli::Command::Review(args) => commands::review::run(args),
        cli::Command::Evidence(args) => commands::evidence::run(args),
        cli::Command::Run(args) => commands::run_bundle::run(args),
        #[cfg(feature = "mcp")]
        cli::Command::Mcp(args) => commands::mcp::serve(args),
        #[cfg(feature = "mcp")]
        cli::Command::McpWorker(args) => std::process::exit(commands::mcp::worker(args)),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
