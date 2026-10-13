use opnca_io::validate::{run_builtin_battery, run_fixture_dir, AgreementReport};
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, RoutePolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};

use crate::cli::ValidateArgs;
use opnca_ml::morphometry::{
    run_morphometry_calibration, MorphometryCalibrationConfig, MorphometryCalibrationReport,
};
use opnca_ml::{
    run_sampling_design_calibration, SamplingDesignCalibrationConfig,
    SamplingDesignCalibrationReport,
};
use opnca_validation::censoring::{
    run_censoring_simulation, CensoringSimulationConfig, CensoringSimulationReport,
};
use opnca_validation::imputation::{
    run_imputation_assessment, ImputationAssessmentConfig, ImputationAssessmentReport,
};

fn default_integration() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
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

    if args.censoring_simulation || args.censoring_report.is_some() {
        let simulation = run_censoring_simulation(&CensoringSimulationConfig {
            replications: args.simulation_replicates,
            seed: args.simulation_seed,
            ..CensoringSimulationConfig::default()
        })
        .map_err(|error| error.to_string())?;
        print_censoring_report(&simulation);
        if let Some(path) = &args.censoring_report {
            let json = serde_json::to_string_pretty(&simulation).map_err(|e| e.to_string())?;
            std::fs::write(path, json).map_err(|e| e.to_string())?;
            println!("wrote censoring simulation report to {}", path.display());
        }
    }

    if args.imputation_simulation || args.imputation_report.is_some() {
        let assessment = run_imputation_assessment(ImputationAssessmentConfig {
            profiles: args.imputation_simulation_profiles,
            imputation_replicates: args.imputation_simulation_replicates,
            seed: args.imputation_simulation_seed,
        })?;
        print_imputation_report(&assessment);
        if let Some(path) = &args.imputation_report {
            let json = serde_json::to_string_pretty(&assessment).map_err(|e| e.to_string())?;
            std::fs::write(path, json).map_err(|e| e.to_string())?;
            println!("wrote imputation assessment report to {}", path.display());
        }
    }

    if args.morphometry_simulation || args.morphometry_report.is_some() {
        let assessment = run_morphometry_calibration(&MorphometryCalibrationConfig {
            cohort_size: args.morphometry_simulation_cohort_size,
            draws: args.morphometry_simulation_draws,
            seed: args.morphometry_simulation_seed,
            ..MorphometryCalibrationConfig::default()
        })
        .map_err(|error| error.to_string())?;
        print_morphometry_report(&assessment);
        if let Some(path) = &args.morphometry_report {
            let json = serde_json::to_string_pretty(&assessment).map_err(|e| e.to_string())?;
            std::fs::write(path, json).map_err(|e| e.to_string())?;
            println!("wrote morphometry calibration report to {}", path.display());
        }
    }

    if args.sampling_design_simulation || args.sampling_design_report.is_some() {
        let assessment = run_sampling_design_calibration(&SamplingDesignCalibrationConfig {
            replicates: args.sampling_design_simulation_replicates,
            seed: args.sampling_design_simulation_seed,
            n_samples_values: args.sampling_design_simulation_n_samples.clone(),
            ..SamplingDesignCalibrationConfig::default()
        })
        .map_err(|error| error.to_string())?;
        print_sampling_design_report(&assessment);
        if let Some(path) = &args.sampling_design_report {
            let json = serde_json::to_string_pretty(&assessment).map_err(|e| e.to_string())?;
            std::fs::write(path, json).map_err(|e| e.to_string())?;
            println!(
                "wrote sampling-design calibration report to {}",
                path.display()
            );
        }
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

fn print_imputation_report(report: &ImputationAssessmentReport) {
    println!(
        "multiple-imputation robustness assessment (profiles={}, R={}, tile={})",
        report.profiles, report.imputation_replicates, report.replicate_tile_size
    );
    println!(
        "  {:>18} {:>8} {:>7} {:>11} {:>11} {:>11}",
        "mechanism", "missing", "shift", "MI bias", "MI RMSE", "B coverage"
    );
    for mechanism in &report.mechanisms {
        for scenario in &mechanism.sensitivity {
            println!(
                "  {:>18} {:>7.1}% {:>7.2} {:>11.4} {:>11.4} {:>10.1}%",
                mechanism.mechanism,
                100.0 * mechanism.missing_rate,
                scenario.shift_log,
                scenario.bias,
                scenario.rmse,
                100.0 * scenario.between_dispersion_conditional_coverage,
            );
        }
    }
    println!("  uncertainty: {}", report.uncertainty_note);
}

fn print_censoring_report(report: &CensoringSimulationReport) {
    println!(
        "assay-censoring simulation (true lambda_z={:.6})",
        report.config.lambda_z
    );
    println!(
        "  {:>8} {:>9} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "LLOQ", "censored", "OLS bias", "OLS RMSE", "MLE bias", "MLE RMSE", "selected"
    );
    for scenario in &report.scenarios {
        println!(
            "  {:>8.3} {:>8.1}% {:>10.5} {:>10.5} {:>10.5} {:>10.5} {:>9.1}%",
            scenario.lloq,
            100.0 * scenario.censored_fraction,
            scenario.ols.bias.unwrap_or(f64::NAN),
            scenario.ols.rmse.unwrap_or(f64::NAN),
            scenario.censored_mle.bias.unwrap_or(f64::NAN),
            scenario.censored_mle.rmse.unwrap_or(f64::NAN),
            100.0 * scenario.selection_rate,
        );
    }
    println!("  coverage: {}", report.coverage_definition);
    println!("  complexity: {}", report.complexity);
}

fn print_morphometry_report(report: &MorphometryCalibrationReport) {
    println!(
        "cohort morphometry MCMC calibration assessment (cohort_size={}, draws={})",
        report.config.cohort_size, report.config.draws
    );
    println!(
        "  {:>28} {:>6} {:>6} {:>8} {:>8}  {:>7} {:>7} {:>7}",
        "scenario", "cv", "N", "pt@90%", "pt@95%", "Cmax", "Tmax", "AUClast"
    );
    for scenario in &report.scenarios {
        let point_at = |target: f64| {
            scenario
                .point_coverage
                .iter()
                .find(|p| (p.interval_probability - target).abs() < 1e-9)
                .map(|p| p.coverage_rate)
                .unwrap_or(f64::NAN)
        };
        let exposure_at = |metric: opnca_types::MetricId| {
            scenario
                .exposure_coverage
                .iter()
                .find(|e| e.metric == metric)
                .map(|e| e.coverage_rate)
                .unwrap_or(f64::NAN)
        };
        println!(
            "  {:>28} {:>5.0}% {:>6} {:>7.1}% {:>7.1}%  {:>6.1}% {:>6.1}% {:>6.1}%",
            scenario.label,
            100.0 * scenario.assay_cv,
            scenario.sample_count,
            100.0 * point_at(0.90),
            100.0 * point_at(0.95),
            100.0 * exposure_at(opnca_types::MetricId::Cmax),
            100.0 * exposure_at(opnca_types::MetricId::Tmax),
            100.0 * exposure_at(opnca_types::MetricId::AucLast),
        );
    }
    println!("  coverage: {}", report.coverage_definition);
}

fn print_sampling_design_report(report: &SamplingDesignCalibrationReport) {
    println!(
        "sampling-design self-simulation NCA-recovery calibration (replicates={}, n_samples={:?})",
        report.config.replicates, report.config.n_samples_values
    );
    println!(
        "  {:>9} {:>18} {:>3} {:>11} {:>10} {:>10} {:>11} {:>11} {:>10}",
        "route",
        "weights",
        "N",
        "design",
        "auc_bias",
        "auc_rmse",
        "cmax_bias",
        "cmax_rmse",
        "lz_valid"
    );
    for cell in &report.cells {
        println!(
            "  {:>9} {:>18} {:>3} {:>11} {:>10.4} {:>10.4} {:>11.4} {:>11.4} {:>6}/{}",
            cell.route,
            cell.weight_preset,
            cell.n_samples,
            cell.design_kind,
            cell.auc_bias,
            cell.auc_rmse,
            cell.cmax_bias,
            cell.cmax_rmse,
            cell.lambda_z_n_valid,
            cell.replicates,
        );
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
