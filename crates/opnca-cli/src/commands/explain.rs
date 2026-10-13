//! `opnca explain` (spec §13.4), scoped to terminal-slope metrics (lambda_z,
//! half_life, aucinf_obs/_pred, pct_auc_extrapolated) — the only area with a real
//! candidate-frontier/rejection-reason story built so far.
//!
//! The candidate frontier shown here comes from the **reference engine** (rolling
//! mode, matching production numbers), not the tensor engine: the tensor engine has
//! no public per-candidate-frontier type yet (only the final selected
//! `TerminalMetricsBatch`), so there is nothing on the tensor side to enumerate from.
//! This is a deliberate, labeled deviation from spec §13.7's literal "generated from
//! tensor results" preference, forced by that gap in the tensor engine's public
//! surface — `calculate`'s production numbers always come from the tensor engine
//! regardless.

use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::terminal::{select_terminal, terminal_diagnostics};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};

use opnca_io::input::{self, CsvColumns};

use crate::cli::{ExplainArgs, ReferenceTerminalChoice};

pub fn run(args: ExplainArgs) -> Result<(), String> {
    let columns = CsvColumns {
        id: args.id_col.clone(),
        actual_time: args.time_col.clone(),
        nominal_time: None,
        concentration: args.conc_col.clone(),
        dose: args.dose_col.clone(),
        route: args.route_col.clone(),
        infusion_duration: None,
        lloq: None,
        blq: None,
        missing: None,
        excluded: None,
        interval: None,
    };
    let raw = input::read_csv(&args.input, &columns).map_err(|e| e.to_string())?;
    let batch = input::batch_from_columns(&raw).map_err(|e| e.to_string())?;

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

    let mode = match args.reference_terminal {
        ReferenceTerminalChoice::Refit => ReferenceTerminalMode::RefitEachSuffix,
        ReferenceTerminalChoice::Rolling => ReferenceTerminalMode::RollingSufficientStatistics,
    };
    let engine = ReferenceEngine::new(mode);

    let integration = IntegrationPolicy {
        // `calculate`'s default rule (this used to say `LogDown`, which was an alias for it).
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let policy = TerminalSelectionPolicy {
        min_points: args.terminal_min_points,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: args.terminal_exclude_tmax,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };

    let (points, candidates) =
        engine.terminal_candidate_frontier(&batch, profile_index, args.terminal_exclude_tmax);

    let exposure = engine.compute_exposure_metrics(&batch);
    let e = &exposure[profile_index];
    let auc_last = e.auc_last_for(integration.method);
    let aumc_last = e.aumc_last_for(integration.method);

    println!(
        "explain: profile={} metric={} (candidate frontier via reference-engine {:?} \
         enumeration for display; `calculate`'s production numbers always come from \
         the tensor engine)",
        args.profile, args.metric, mode
    );

    let selected = match (auc_last, aumc_last, e.clast, e.tlast) {
        (Some(auc_last), Some(aumc_last), Some(clast), Some(tlast)) => select_terminal(
            &candidates,
            &points,
            auc_last,
            aumc_last,
            clast,
            tlast,
            &policy,
        )
        .map(|c| {
            (
                c,
                terminal_diagnostics(&c, &points, auc_last, aumc_last, clast, tlast),
            )
        }),
        _ => None,
    };

    if args.show.iter().any(|s| s == "candidate-table") {
        println!(
            "\ncandidate-table ({} eligible point(s), {} candidate(s)):",
            points.len(),
            candidates.len()
        );
        println!(
            "  {:<8} {:>6} {:>10} {:>10} {:>8} {:>10}",
            "start_t", "n", "lambda_z", "adj_r2", "r2", "selected"
        );
        for c in &candidates {
            let is_selected = selected.as_ref().map(|(s, _)| *s == *c).unwrap_or(false);
            println!(
                "  {:<8.4} {:>6} {:>10.6} {:>10.6} {:>8.6} {:>10}",
                points[c.start].time,
                c.n,
                -c.slope,
                c.adjusted_r2,
                c.r2,
                if is_selected { "<--" } else { "" }
            );
        }
    }

    if args.show.iter().any(|s| s == "selection-rules") {
        println!(
            "\nselection-rules (compatibility={:?}):",
            policy.compatibility
        );
        println!("  min_points = {}", policy.min_points);
        println!("  min_adjusted_r2 = {:?}", policy.min_adjusted_r2);
        println!("  min_half_life_span = {:?}", policy.min_half_life_span);
        println!(
            "  max_auc_extrapolated_pct = {:?}",
            policy.max_auc_extrapolated_pct
        );
        println!(
            "  require_positive_lambda = {}",
            policy.require_positive_lambda
        );
        for c in &candidates {
            let mut reasons = Vec::new();
            if c.n < policy.min_points {
                reasons.push(format!("n={} < min_points={}", c.n, policy.min_points));
            }
            if let Some(min_r2) = policy.min_adjusted_r2 {
                if c.adjusted_r2.is_nan() || c.adjusted_r2 < min_r2 {
                    reasons.push(format!(
                        "adjusted_r2={:.6} < min_adjusted_r2={min_r2}",
                        c.adjusted_r2
                    ));
                }
            }
            if policy.require_positive_lambda && -c.slope <= 0.0 {
                reasons.push("lambda_z <= 0".to_string());
            }
            let verdict = if reasons.is_empty() {
                "eligible".to_string()
            } else {
                reasons.join("; ")
            };
            println!(
                "  start_t={:<8.4} n={:<4} -> {}",
                points[c.start].time, c.n, verdict
            );
        }
    }

    if args.show.iter().any(|s| s == "quality-flags") {
        println!("\nquality-flags:");
        match &selected {
            Some((c, diag)) => {
                println!("  selected candidate: n={} lambda_z={:.6}", c.n, -c.slope);
                println!(
                    "  half_life={:.6} pct_auc_extrapolated_obs={:.4}",
                    diag.half_life, diag.pct_auc_extrapolated_obs
                );
            }
            None => println!("  TerminalInsufficientPoints: no eligible candidate selected"),
        }
    }

    Ok(())
}
