//! `opnca explain` (spec §13.4): the terminal-phase candidate table and selection rules
//! for one profile.
//!
//! It reads the same columns and accepts the same BLQ, missingness, integration and
//! terminal settings as `calculate`, and resolves them with the shared resolver.
//!
//! * The **production selection** is the tensor engine's, computed on the same prepared
//!   batch as `calculate` (`opnca_application::diagnostics`).
//! * The **candidate table** is a labelled secondary diagnostic from the independently
//!   implemented reference engine: the tensor engine's linear suffix scan never
//!   materializes candidates. Every candidate carries the rules it failed
//!   (`evaluate_terminal_candidates`), and the output states whether the reference
//!   selection agrees with the production selection.

use clap::ValueEnum;
use opnca_application::diagnostics;
use opnca_application::resolve::{resolve, Layer, LayerKind, ResolveInput};
use opnca_io::input::{self, CsvColumns};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use serde_json::{json, Value};

use crate::cli::{ExplainArgs, ReferenceTerminalChoice};

fn tok<T: ValueEnum>(v: T) -> Value {
    json!(v
        .to_possible_value()
        .expect("no skipped variants")
        .get_name())
}

pub fn run(args: ExplainArgs) -> Result<(), String> {
    // Input metadata, validated before any file is read. `explain` prints no unit text, but
    // it accepts the same labels as `calculate`/`tensors` so one command line works for all.
    let units = args.units.to_spec()?;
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
        interval: None,
    };
    let raw = input::read_csv(&args.input, &columns).map_err(|e| e.to_string())?;

    let mut l = Layer::new(LayerKind::Cli, "the command line");
    l.set_flag("integration.method", tok(args.integration), "--integration")
        .set_flag(
            "terminal.min_points",
            json!(args.terminal_min_points),
            "--terminal-min-points",
        )
        .set_flag(
            "terminal.adjusted_r2_tolerance",
            json!(args.terminal_adjusted_r2_tolerance),
            "--terminal-adjusted-r2-tolerance",
        )
        .set_flag(
            "terminal.exclude_tmax",
            json!(args.terminal_exclude_tmax),
            "--terminal-exclude-tmax",
        )
        .set_flag(
            "terminal.require_positive_lambda",
            json!(args.terminal_require_positive_lambda),
            "--terminal-require-positive-lambda",
        )
        .set_flag(
            "terminal.min_adjusted_r2",
            json!(args.terminal_min_r2_adjusted),
            "--terminal-min-r2-adjusted",
        )
        .set_flag(
            "terminal.min_half_life_span",
            json!(args.terminal_min_half_life_span),
            "--terminal-min-half-life-span",
        )
        .set_flag(
            "terminal.max_auc_extrapolated_pct",
            json!(args.terminal_max_auc_extrapolated_pct),
            "--terminal-max-auc-extrapolated-pct",
        )
        .set_flag(
            "terminal.compatibility",
            tok(args.terminal_compatibility),
            "--terminal-compatibility",
        )
        .set_flag("blq.predose", tok(args.blq_predose), "--blq-predose")
        .set_flag("blq.postdose", tok(args.blq_postdose), "--blq-postdose")
        .set_flag("blq.terminal", tok(args.blq_terminal), "--blq-terminal")
        .set_flag(
            "missingness.policy",
            tok(args.missingness),
            "--missing-policy",
        );
    let plan = resolve(&ResolveInput {
        metrics: vec!["lambda_z".into()],
        cli: Some(l),
        ..Default::default()
    })
    .map_err(|e| e.to_string())?;
    let a = plan.effective().map_err(|e| e.to_string())?;
    if a.imputation.is_some() {
        return Err("explain covers the conventional (observed-only) terminal fit; multiple imputation is not supported here".into());
    }

    let batch = input::batch_from_columns_with_units(&raw, &units).map_err(|e| e.to_string())?;
    let profile_index = batch
        .metadata
        .profile_ids
        .iter()
        .position(|p| p.0 == args.profile)
        .ok_or_else(|| {
            format!(
                "profile {:?} not found in {}",
                args.profile,
                args.input.display()
            )
        })?;

    // Production selection (tensor engine, same prepared batch as `calculate`).
    let source_rows: Vec<usize> = (1..=raw.ids.len()).collect();
    let diag = diagnostics::compute(&raw, &source_rows, &a, None).map_err(|e| e.to_string())?;
    let production = &diag.terminal[profile_index];

    // Secondary reference candidate table on the reference engine's own preparation.
    let mode = match args.reference_terminal {
        ReferenceTerminalChoice::Refit => ReferenceTerminalMode::RefitEachSuffix,
        ReferenceTerminalChoice::Rolling => ReferenceTerminalMode::RollingSufficientStatistics,
    };
    let engine = ReferenceEngine::new(mode);
    let prepared = engine
        .apply_conventional_policies(&batch, &a.blq, a.missingness)
        .map_err(|e| e.to_string())?;
    let mut integration = a.integration;
    integration.bridge_missing = a.missingness == opnca_policy::MissingnessPolicy::ExcludeAndBridge;
    let evals = engine.terminal_candidate_evaluations(
        &prepared.batch,
        &integration,
        &a.terminal,
        &[profile_index],
    );
    let e = &evals[0];
    let selected = e.evaluations.iter().find(|c| c.selected);
    let agrees = match (selected, production.selected) {
        (None, false) => true,
        (Some(c), true) => {
            let close = |x: f64, y: f64| {
                (x - y).abs() <= diagnostics::SECONDARY_TOLERANCE * x.abs().max(y.abs()).max(1.0)
            };
            Some(e.points[c.candidate.start].time) == production.start_time
                && Some(c.candidate.n as f64) == production.n_points
                && production
                    .lambda_z
                    .is_some_and(|l| close(l, -c.candidate.slope))
        }
        _ => false,
    };
    let reasons = |c: &opnca_reference_engine::terminal::CandidateEvaluation| -> Vec<String> {
        use opnca_reference_engine::terminal::CandidateRejection as R;
        c.rejections
            .iter()
            .map(|r| match r {
                R::TooFewPoints { n, min } => format!("n={n} < min_points={min}"),
                R::AdjustedR2BelowMinimum { adjusted_r2, min } => format!("adjusted_r2={adjusted_r2:.6} < min_adjusted_r2={min}"),
                R::HalfLifeSpanTooShort { n_half_lives, min } => format!("span={n_half_lives:.4} half-lives < min_half_life_span={min}"),
                R::ExtrapolationTooHigh { pct, max } => format!("pct_auc_extrapolated={pct:.4} > {max}"),
                R::NonDecayingSlope => "lambda_z <= 0".into(),
                R::OutsideAdjustedR2Tolerance { adjusted_r2, best, tolerance } => {
                    format!("adjusted_r2={adjusted_r2:.6} more than {tolerance} below the best ({best:.6})")
                }
                R::NotSelectedByTieBreak => "within tolerance; a candidate with more points (then higher adjusted_r2) was selected".into(),
            })
            .collect()
    };

    if args.format == "json" {
        let out = json!({
            "profile": args.profile,
            "metric": args.metric,
            "production_selection": {"origin": diag.origin, "fit": production},
            "candidate_table": {
                "origin": "reference_engine_secondary",
                "mode": format!("{mode:?}"),
                "eligible_points": e.points.len(),
                "candidates": e.evaluations.iter().map(|c| json!({
                    "start_time": e.points[c.candidate.start].time,
                    "n": c.candidate.n,
                    "lambda_z": -c.candidate.slope,
                    "adjusted_r2": c.candidate.adjusted_r2,
                    "r2": c.candidate.r2,
                    "selected": c.selected,
                    "rejections": reasons(c),
                })).collect::<Vec<_>>(),
                "agrees_with_production": agrees,
            },
            "settings": plan.settings.iter().filter(|(_, s)| s.active).map(|(k, s)| (k.clone(), s.value.clone())).collect::<serde_json::Map<_, _>>(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    println!(
        "explain: profile={} metric={} (production selection from the tensor engine; candidate table from the reference engine ({mode:?}) on its own preparation of the same data, shown as a secondary diagnostic)",
        args.profile, args.metric
    );

    if args.show.iter().any(|s| s == "candidate-table") {
        println!(
            "\ncandidate-table ({} eligible point(s), {} candidate(s)):",
            e.points.len(),
            e.evaluations.len()
        );
        println!(
            "  {:<8} {:>6} {:>10} {:>10} {:>8} {:>10}",
            "start_t", "n", "lambda_z", "adj_r2", "r2", "selected"
        );
        for c in &e.evaluations {
            println!(
                "  {:<8.4} {:>6} {:>10.6} {:>10.6} {:>8.6} {:>10}",
                e.points[c.candidate.start].time,
                c.candidate.n,
                -c.candidate.slope,
                c.candidate.adjusted_r2,
                c.candidate.r2,
                if c.selected { "<--" } else { "" }
            );
        }
    }

    if args.show.iter().any(|s| s == "selection-rules") {
        println!(
            "\nselection-rules (compatibility={:?}):",
            a.terminal.compatibility
        );
        println!("  min_points = {}", a.terminal.min_points);
        println!(
            "  adjusted_r2_tolerance = {}",
            a.terminal.adjusted_r2_tolerance
        );
        println!("  min_adjusted_r2 = {:?}", a.terminal.min_adjusted_r2);
        println!("  min_half_life_span = {:?}", a.terminal.min_half_life_span);
        println!(
            "  max_auc_extrapolated_pct = {:?}",
            a.terminal.max_auc_extrapolated_pct
        );
        println!(
            "  require_positive_lambda = {}",
            a.terminal.require_positive_lambda
        );
        println!("  exclude_tmax = {}", a.terminal.exclude_tmax);
        for c in &e.evaluations {
            let verdict = if c.selected {
                "selected".to_string()
            } else {
                reasons(c).join("; ")
            };
            println!(
                "  start_t={:<8.4} n={:<4} -> {}",
                e.points[c.candidate.start].time, c.candidate.n, verdict
            );
        }
    }

    if args.show.iter().any(|s| s == "quality-flags") {
        println!("\nquality-flags:");
        if production.selected {
            println!(
                "  production selection (tensor engine): start_t={:.4} n={} lambda_z={:.6}",
                production.start_time.unwrap_or(f64::NAN),
                production.n_points.unwrap_or(f64::NAN),
                production.lambda_z.unwrap_or(f64::NAN)
            );
            println!(
                "  half_life={:.6} pct_auc_extrapolated_obs={:.4}",
                production.half_life.unwrap_or(f64::NAN),
                production.pct_auc_extrapolated_obs.unwrap_or(f64::NAN)
            );
        } else {
            println!("  TerminalInsufficientPoints: no eligible candidate selected");
        }
        println!(
            "  reference candidate table agrees with the production selection: {}",
            if agrees { "yes" } else { "NO" }
        );
        for w in diag
            .warnings
            .iter()
            .filter(|w| w.profile_key == args.profile)
        {
            println!("  warning {}: {}", w.code, w.message);
        }
    }
    Ok(())
}
