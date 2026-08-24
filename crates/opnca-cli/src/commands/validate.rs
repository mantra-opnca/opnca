use opnca_io::validate::{run_builtin_battery, run_fixture_dir, AgreementReport};
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, RoutePolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};

use crate::cli::ValidateArgs;

fn default_integration() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
    }
}

fn default_terminal() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: true,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

fn default_route() -> RoutePolicy {
    RoutePolicy {
        require_identifiable_systemic_volume: true,
    }
}

pub fn run(args: ValidateArgs) -> Result<(), String> {
    let mut report = run_builtin_battery(
        &default_integration(),
        &default_terminal(),
        &default_route(),
    );

    if let Some(dir) = &args.fixtures {
        let fixture_report = run_fixture_dir(dir).map_err(|e| e.to_string())?;
        report.cases.extend(fixture_report.cases);
    }

    print_report(&report);

    if let Some(path) = &args.report {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())?;
        println!("wrote report to {}", path.display());
    }

    if report.all_agree() {
        Ok(())
    } else {
        Err(format!(
            "{} of {} case(s) disagreed",
            report.cases.iter().filter(|c| !c.agree).count(),
            report.cases.len()
        ))
    }
}

fn print_report(report: &AgreementReport) {
    for case in &report.cases {
        if case.agree {
            println!("ok    {}", case.description);
        } else {
            println!(
                "FAIL  {} ({} disagreement(s))",
                case.description,
                case.disagreements.len()
            );
            for d in &case.disagreements {
                println!(
                    "        profile {} metric {}: tensor={:?} reference={:?}",
                    d.profile, d.metric, d.tensor, d.reference
                );
            }
        }
    }
    println!(
        "{}/{} case(s) agree",
        report.cases.iter().filter(|c| c.agree).count(),
        report.cases.len()
    );
}
