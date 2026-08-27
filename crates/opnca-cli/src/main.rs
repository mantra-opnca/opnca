mod cli;
mod commands;

use clap::Parser;

fn main() {
    let cli = cli::Cli::parse();
    let result = match cli.command {
        cli::Command::Calculate(args) => commands::calculate::run(args),
        cli::Command::Validate(args) => commands::validate::run(args),
        cli::Command::Benchmark(args) => commands::benchmark::run(args),
        cli::Command::Explain(args) => commands::explain::run(args),
        cli::Command::Bundle(args) => commands::bundle::run(args),
        cli::Command::Bioequivalence(args) => commands::bioequivalence::run(args),
        cli::Command::Outliers(args) => commands::outliers::run(args),
        cli::Command::Morphometry(args) => commands::morphometry::run(args),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
