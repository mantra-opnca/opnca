//! `opnca calculate`. Settings are resolved by the shared `opnca-application` resolver
//! (the same one the MCP adapter uses); this module only maps command-line flags to
//! settings, reads the CSV, and writes the outputs.

use clap::parser::ValueSource;
use clap::{ArgMatches, Parser, ValueEnum};
use opnca_application::config::load_config_layer;
use opnca_application::execute::{legacy_diagnostics, run_calculation_with_units};
use opnca_application::resolve::{parse_metrics, resolve, Layer, LayerKind, ResolveInput};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, ExposureSpec, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy,
};
use serde_json::{json, Value};

use opnca_io::grouping;
use opnca_io::input::{self, CsvColumns};
use opnca_io::output;

use crate::cli::{BlqChoice, CalculateArgs, IntegrationChoice, MissingnessChoice};

fn tok<T: ValueEnum>(v: T) -> Value {
    json!(v
        .to_possible_value()
        .expect("value enums have no skipped variants")
        .get_name())
}

/// The command-line flags of `calculate` as a settings layer. Only flags for which
/// `explicit(arg_id)` is true are included; unset flags fall back to the canonical
/// defaults (identical to the clap defaults, see the `cli_defaults_are_canonical` test).
pub(crate) fn cli_layer(args: &CalculateArgs, explicit: &dyn Fn(&str) -> bool) -> Layer {
    let mut l = Layer::new(LayerKind::Cli, "the command line");
    macro_rules! put {
        ($id:literal, $key:literal, $flag:literal, $val:expr) => {
            if explicit($id) {
                l.set_flag($key, $val, $flag);
            }
        };
    }
    put!("engine", "engine.name", "--engine", tok(args.engine));
    put!(
        "reference_terminal",
        "engine.reference_terminal",
        "--reference-terminal",
        tok(args.reference_terminal)
    );
    put!(
        "exposure_engine",
        "engine.exposure",
        "--exposure-engine",
        tok(args.exposure_engine)
    );
    put!(
        "integration",
        "integration.method",
        "--integration",
        tok(args.integration)
    );
    put!(
        "aumc_linear_rule",
        "integration.aumc_linear_rule",
        "--aumc-linear-rule",
        tok(args.aumc_linear_rule)
    );
    put!(
        "iv_bolus_c0",
        "integration.iv_bolus_c0",
        "--iv-bolus-c0",
        tok(args.iv_bolus_c0)
    );
    put!(
        "terminal_min_points",
        "terminal.min_points",
        "--terminal-min-points",
        json!(args.terminal_min_points)
    );
    put!(
        "terminal_adjusted_r2_tolerance",
        "terminal.adjusted_r2_tolerance",
        "--terminal-adjusted-r2-tolerance",
        json!(args.terminal_adjusted_r2_tolerance)
    );
    put!(
        "terminal_exclude_tmax",
        "terminal.exclude_tmax",
        "--terminal-exclude-tmax",
        json!(args.terminal_exclude_tmax)
    );
    put!(
        "terminal_require_positive_lambda",
        "terminal.require_positive_lambda",
        "--terminal-require-positive-lambda",
        json!(args.terminal_require_positive_lambda)
    );
    put!(
        "terminal_min_r2_adjusted",
        "terminal.min_adjusted_r2",
        "--terminal-min-r2-adjusted",
        json!(args.terminal_min_r2_adjusted)
    );
    put!(
        "terminal_min_half_life_span",
        "terminal.min_half_life_span",
        "--terminal-min-half-life-span",
        json!(args.terminal_min_half_life_span)
    );
    put!(
        "terminal_max_auc_extrapolated_pct",
        "terminal.max_auc_extrapolated_pct",
        "--terminal-max-auc-extrapolated-pct",
        json!(args.terminal_max_auc_extrapolated_pct)
    );
    put!(
        "terminal_compatibility",
        "terminal.compatibility",
        "--terminal-compatibility",
        tok(args.terminal_compatibility)
    );
    put!(
        "route_require_identifiable_systemic_volume",
        "route.require_identifiable_systemic_volume",
        "--route-require-identifiable-systemic-volume",
        json!(args.route_require_identifiable_systemic_volume)
    );
    put!(
        "blq_policy",
        "blq.analysis",
        "--blq-policy",
        tok(args.blq_policy)
    );
    put!(
        "blq_predose",
        "blq.predose",
        "--blq-predose",
        tok(args.blq_predose)
    );
    put!(
        "blq_postdose",
        "blq.postdose",
        "--blq-postdose",
        tok(args.blq_postdose)
    );
    put!(
        "blq_terminal",
        "blq.terminal",
        "--blq-terminal",
        tok(args.blq_terminal)
    );
    put!(
        "missingness",
        "missingness.policy",
        "--missing-policy",
        tok(args.missingness)
    );
    // One flag feeds both model-assisted comparators.
    put!(
        "include_observed_only",
        "censored.include_observed_only",
        "--include-observed-only",
        json!(args.include_observed_only)
    );
    put!(
        "include_observed_only",
        "imputation.include_observed_only",
        "--include-observed-only",
        json!(args.include_observed_only)
    );
    put!(
        "censored_shortlist_size",
        "censored.shortlist_size",
        "--censored-shortlist-size",
        json!(args.censored_shortlist_size)
    );
    put!(
        "censored_tile_size",
        "censored.tile_size",
        "--censored-tile-size",
        json!(args.censored_tile_size)
    );
    put!(
        "censored_min_observed",
        "censored.min_observed",
        "--censored-min-observed",
        json!(args.censored_min_observed)
    );
    put!(
        "censored_criterion",
        "censored.criterion",
        "--censored-criterion",
        tok(args.censored_criterion)
    );
    put!(
        "censored_max_iterations",
        "censored.max_iterations",
        "--censored-max-iterations",
        json!(args.censored_max_iterations)
    );
    put!(
        "imputation_replicates",
        "imputation.replicates",
        "--imputation-replicates",
        json!(args.imputation_replicates)
    );
    put!(
        "imputation_seed",
        "imputation.seed",
        "--imputation-seed",
        json!(args.imputation_seed)
    );
    put!(
        "imputation_tile_size",
        "imputation.replicate_tile_size",
        "--imputation-tile-size",
        json!(args.imputation_tile_size)
    );
    put!(
        "imputation_sensitivity_shifts",
        "imputation.sensitivity_shifts",
        "--imputation-sensitivity-shifts",
        json!(args.imputation_sensitivity_shifts)
    );
    put!(
        "imputation_max_iterations",
        "imputation.max_iterations",
        "--imputation-max-iterations",
        json!(args.imputation_max_iterations)
    );
    if let Some(mb) = args.max_memory_mb {
        put!(
            "max_memory_mb",
            "memory.max_memory_mb",
            "--max-memory-mb",
            json!(mb)
        );
    }
    if let Some(n) = args.chunk_size {
        put!("chunk_size", "memory.chunk_size", "--chunk-size", json!(n));
    }
    l
}

fn default_args() -> CalculateArgs {
    CalculateArgs::try_parse_from([
        "calculate",
        "--input",
        "_",
        "--metrics",
        "_",
        "--output",
        "_",
    ])
    .expect("default calculate arguments parse")
}

/// Explicitness predicate: from clap's value sources when available, otherwise (library
/// callers that construct `CalculateArgs` directly) every value that differs from its
/// clap default.
fn explicit_flags(args: &CalculateArgs, matches: Option<&ArgMatches>) -> Layer {
    match matches {
        Some(m) => cli_layer(args, &|id| {
            m.value_source(id) == Some(ValueSource::CommandLine)
        }),
        None => {
            let all = cli_layer(args, &|_| true);
            let defaults = cli_layer(&default_args(), &|_| true);
            let mut l = Layer::new(LayerKind::Cli, "the command line");
            for (key, entry) in all.entries {
                if defaults.entries.get(&key).map(|d| &d.value) != Some(&entry.value) {
                    l.entries.insert(key, entry);
                }
            }
            l
        }
    }
}

/// Library entry point (the binary passes clap matches via [`run_with_matches`]).
#[allow(dead_code)]
pub fn run(args: CalculateArgs) -> Result<(), String> {
    run_with_matches(args, None)
}

pub fn run_with_matches(args: CalculateArgs, matches: Option<&ArgMatches>) -> Result<(), String> {
    // Unit labels are input metadata: validated once, before any work, and never part of
    // the analysis settings (so they cannot move `plan_hash`).
    let units = args.units.to_spec()?;

    parse_metrics(&args.metrics).map_err(|e| e.to_string())?;
    let config = args
        .config
        .as_deref()
        .map(load_config_layer)
        .transpose()
        .map_err(|e| e.to_string())?;
    let plan = resolve(&ResolveInput {
        metrics: args.metrics.clone(),
        config,
        cli: Some(explicit_flags(&args, matches)),
        request: None,
    })
    .map_err(|e| e.to_string())?;
    for line in plan.notice_lines() {
        eprintln!("{line}");
    }
    let analysis = plan.effective().map_err(|e| e.to_string())?;

    let columns = CsvColumns {
        id: args.id_col.clone(),
        actual_time: args.time_col.clone(),
        nominal_time: args.nominal_time_col.clone(),
        concentration: args.conc_col.clone(),
        dose: args.dose_col.clone(),
        route: args.route_col.clone(),
        infusion_duration: None,
        lloq: args.lloq_col.clone(),
        blq: args.blq_col.clone(),
        missing: args.missing_col.clone(),
        excluded: args.excluded_col.clone(),
        interval: args.interval_col.clone(),
    };
    let mut raw = input::read_csv(&args.input, &columns).map_err(|e| e.to_string())?;
    if let Some(tau) = args.tau {
        if !(tau.is_finite() && tau > 0.0) {
            return Err("--tau must be a positive, finite dosing interval".into());
        }
        raw.interval = Some(vec![tau; raw.ids.len()]);
    }

    // Grouping metadata is read on its own and never enters the batch, so it cannot
    // change an estimate, `input_hash` or `plan_hash` (issue #68).
    let groups = grouping::read_profile_groups(&args.input, &args.id_col, &args.group_cols)
        .map_err(|e| e.to_string())?;
    for line in groups.missing_notes() {
        eprintln!("{line}");
    }

    let out = run_calculation_with_units(&raw, &analysis, &units).map_err(|e| e.to_string())?;
    let envelope = output::to_envelope(&out.profile_ids, &out.results, &out.engine_label)
        .with_groups(&groups)
        .map_err(|e| e.to_string())?;

    let format = match &args.format {
        Some(f) => f.clone(),
        None => output::infer_format(&args.output)
            .map_err(|e| e.to_string())?
            .to_string(),
    };
    match format.as_str() {
        "csv" => output::write_csv(&args.output, &envelope).map_err(|e| e.to_string())?,
        "json" => output::write_json(&args.output, &envelope).map_err(|e| e.to_string())?,
        other => {
            return Err(format!(
                "unrecognized --format {other:?} (expected csv or json)"
            ))
        }
    }

    if let Some(diag_path) = &args.diagnostics {
        let diag_batch =
            input::batch_from_columns_with_units(&raw, &units).map_err(|e| e.to_string())?;
        let entries = legacy_diagnostics(&diag_batch, &analysis).map_err(|e| e.to_string())?;
        let json = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
        std::fs::write(diag_path, json).map_err(|e| e.to_string())?;
    }

    if let Some(warning) = out.leading_area_warning() {
        eprintln!("warning: {warning}");
    }

    let summary_path = match &args.group_summary {
        Some(path) => {
            let inputs = grouping::summary_inputs(&out.profile_ids, &out.results);
            let summary = grouping::summarize(&inputs, &groups, None).map_err(|e| e.to_string())?;
            grouping::write_group_summary(path, &summary).map_err(|e| e.to_string())?;
            Some((path, summary.rows.len()))
        }
        None => None,
    };

    println!(
        "wrote {} profile(s), {} requested metric(s), {} result variant row(s) to {}",
        out.profile_ids.len(),
        analysis.metrics.len(),
        out.row_count(),
        args.output.display()
    );
    if let Some((path, rows)) = summary_path {
        println!("wrote {rows} group summary row(s) to {}", path.display());
    }
    Ok(())
}

pub(crate) fn blq_choice(choice: BlqChoice) -> BlqSubstitution {
    match choice {
        BlqChoice::Exclude => BlqSubstitution::Exclude,
        BlqChoice::Zero => BlqSubstitution::Zero,
        BlqChoice::HalfLloq => BlqSubstitution::HalfLloq,
        BlqChoice::LloqOverSqrt2 => BlqSubstitution::LloqOverSqrt2,
    }
}

/// Builds the exposure policy bundle for analyses that share `calculate`'s exposure path
/// (`bioequivalence`, `outliers`). Multiple imputation is a model-assisted estimand and is
/// not available there.
pub(crate) fn exposure_spec(opts: &crate::cli::ExposureOptions) -> Result<ExposureSpec, String> {
    let missingness = match opts.missingness {
        MissingnessChoice::ExcludeAndBridge => MissingnessPolicy::ExcludeAndBridge,
        MissingnessChoice::ExcludeNoBridge => MissingnessPolicy::ExcludeNoBridge,
        MissingnessChoice::MultipleImputation => {
            return Err(
                "--missing-policy multiple-imputation is a model-assisted estimand and \
                        is only available for `calculate`"
                    .into(),
            )
        }
    };
    Ok(ExposureSpec {
        integration: IntegrationPolicy {
            method: match opts.integration {
                IntegrationChoice::Linear => IntegrationMethod::Linear,
                IntegrationChoice::LogDown => IntegrationMethod::LogDown,
                IntegrationChoice::LinearUpLogDown => IntegrationMethod::LinearUpLogDown,
            },
            iv_bolus_c0: opts.iv_bolus_c0.to_policy(),
            ..IntegrationPolicy::default()
        },
        blq: BlqPolicy {
            predose: blq_choice(opts.blq_predose),
            postdose: blq_choice(opts.blq_postdose),
            terminal: blq_choice(opts.blq_terminal),
        },
        missingness,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_application::settings::REGISTRY;

    /// Every clap default of `calculate` equals the canonical registry default, so an
    /// omitted flag and an omitted MCP/TOML-v2 field mean the same thing.
    #[test]
    fn cli_defaults_are_canonical() {
        let layer = cli_layer(&default_args(), &|_| true);
        for (key, entry) in &layer.entries {
            let spec = REGISTRY.iter().find(|s| s.key == key).unwrap();
            let default = match spec.default_rule {
                opnca_application::settings::DefaultRule::Fixed => (spec.default)(),
                // Derived defaults: the CLI's values equal them with default inputs.
                _ => continue,
            };
            let canonical = opnca_application::settings::canonicalize(spec, &entry.value).unwrap();
            assert_eq!(
                canonical, default,
                "clap default for {key} differs from the registry"
            );
        }
    }

    #[test]
    fn library_callers_get_only_changed_flags() {
        let mut args = default_args();
        args.integration = IntegrationChoice::Linear;
        let layer = explicit_flags(&args, None);
        assert_eq!(
            layer.entries.keys().collect::<Vec<_>>(),
            ["integration.method"]
        );
    }
}
