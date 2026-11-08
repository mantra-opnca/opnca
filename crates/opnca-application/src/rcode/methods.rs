//! The deterministic methods document (`methods.md`).

use std::fmt::Write as _;

use serde_json::Value;

use crate::build_info::BuildInfo;
use crate::dataset::{DatasetRecord, Transform};
use crate::plan::{AnalysisKind, PlanRecord};
use crate::resolve::Origin;
use crate::review::Signoff;

/// Fixed limitations paragraph (identical in every methods document).
pub(crate) const LIMITATIONS: &str = "This document and the run's audit manifest record what was computed, from which data, with which settings and by which build. They are not an electronic signature and do not by themselves constitute 21 CFR Part 11 or GxP validation of the software or of this analysis; any recorded review identifies a local user that was not authenticated. Outlier flags, where present, are statistical diagnostics: they are not evidence of a data error and do not justify excluding data. Every number in the run's outputs was computed by the opnca engines from the stated data and settings; no language model produced, edited or interpreted any number, setting or sentence of this document, which is filled from a fixed template.";

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace(['\n', '\r'], " ")
}

fn render(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "none".into(),
        other => other.to_string(),
    }
}

fn origin_text(o: Origin) -> &'static str {
    match o {
        Origin::Default => "default",
        Origin::Derived => "derived",
        Origin::ConfigV1Default => "config v1 default",
        Origin::Config => "config",
        Origin::Cli => "command line",
        Origin::Request => "request",
    }
}

fn yes_no(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

/// Deterministic methods text for a run of `plan` on `dataset`. It contains no
/// timestamps other than those already recorded in the plan and dataset records, so
/// the same plan, dataset, signoff and build always give the same text.
pub fn methods_markdown(
    plan: &PlanRecord,
    dataset: &DatasetRecord,
    signoff: &Signoff,
    build: &BuildInfo,
) -> String {
    let mut o = String::new();
    let s = &plan.resolved.settings;
    let str_of = |k: &str| {
        s.get(k)
            .and_then(|x| x.value.as_str())
            .unwrap_or_default()
            .to_string()
    };
    let kind = match plan.request.analysis {
        AnalysisKind::Calculate => "noncompartmental metrics (calculate)",
        AnalysisKind::Bioequivalence => "average bioequivalence (TOST)",
        AnalysisKind::Outliers => "diagnostic outlier screening",
    };
    let _ = writeln!(o, "# Methods\n");
    let _ = writeln!(
        o,
        "Plan `{}` ({kind}). This document was generated deterministically from the frozen plan, the dataset record, the review state and the build identity, using a fixed template; no language model wrote or edited it.\n",
        plan.id
    );

    // Software.
    let engine = match str_of("engine.name").as_str() {
        "reference" => format!("reference ({})", str_of("engine.reference_terminal")),
        _ => format!("tensor (exposure: {})", str_of("engine.exposure")),
    };
    let _ = writeln!(o, "## Software and build\n");
    let _ = writeln!(o, "| Item | Value |\n|---|---|");
    for (k, v) in [
        ("opnca version", build.package_version.clone()),
        ("Commit", build.commit.clone()),
        ("Working tree dirty", yes_no(build.dirty).to_string()),
        ("Executable SHA-256", build.executable_sha256.clone()),
        (
            "Target",
            format!("{}/{}", build.target_os, build.target_arch),
        ),
        ("Engine", engine),
        ("Backend", build.backend.clone()),
        ("Precision", build.precision.clone()),
        ("Threads", build.threads.to_string()),
    ] {
        let _ = writeln!(o, "| {k} | {} |", md_cell(&v));
    }

    // Data.
    let _ = writeln!(o, "\n## Data\n");
    let _ = writeln!(
        o,
        "- Source file: `{}` (SHA-256 `{}`, {} bytes, {} data rows).",
        md_cell(&dataset.source.file_name),
        dataset.source.sha256,
        dataset.source.bytes,
        dataset.source.rows
    );
    let _ = writeln!(
        o,
        "- Prepared dataset: `{}` (digest `{}`, created {}).",
        dataset.id, dataset.digest, dataset.created_at
    );
    if let Some(p) = &dataset.prepared {
        let _ = writeln!(o, "- Column mapping digest: `{}`.", p.mapping_digest);
        let m = &p.mapping;
        let mut roles: Vec<(&str, Option<&String>)> = vec![
            ("subject", Some(&m.subject)),
            ("study", m.study.as_ref()),
            ("period", m.period.as_ref()),
            ("analyte", m.analyte.as_ref()),
            ("occasion", m.occasion.as_ref()),
            ("treatment", m.treatment.as_ref()),
            ("sequence", m.sequence.as_ref()),
            ("time (actual)", Some(&m.time)),
            ("concentration", Some(&m.concentration)),
        ];
        roles.extend([
            ("dose", m.dose.as_ref()),
            ("route", m.route.as_ref()),
            ("nominal time", m.nominal_time.as_ref()),
            ("infusion duration", m.infusion_duration.as_ref()),
            ("LLOQ", m.lloq.as_ref()),
            ("BLQ flag", m.blq.as_ref()),
            ("missing flag", m.missing.as_ref()),
            ("excluded flag", m.excluded.as_ref()),
            ("dosing interval", m.interval.as_ref()),
        ]);
        let mapped: Vec<String> = roles
            .iter()
            .filter_map(|(r, c)| c.map(|c| format!("{r} = `{}`", md_cell(c))))
            .collect();
        let _ = writeln!(o, "- Columns: {}.", mapped.join(", "));
        if !m.groups.is_empty() {
            let cols: Vec<String> = m
                .groups
                .iter()
                .map(|g| format!("`{}`", md_cell(g)))
                .collect();
            let _ = writeln!(
                o,
                "- Grouping columns (profile metadata, not part of the profile key): {}. Summaries use the full tuple; a blank or NA value is its own (missing) group. Grouping does not change any estimate.",
                cols.join(", ")
            );
        }
        let d = p.declared_units;
        let _ = writeln!(
            o,
            "- Declared units: concentration {}, time {}, dose {}. Analysis units: ng/mL, h, mg (multipliers: concentration {}, time {}, dose {}).",
            d.concentration.token(),
            d.time.token(),
            d.dose.token(),
            d.concentration.to_ng_per_ml(),
            d.time.to_hours(),
            d.dose.to_mg()
        );
        let _ = writeln!(
            o,
            "- Profiles: {}; rows: {}; excluded rows: {}; recorded changes: {}.",
            p.profiles, p.rows, p.excluded_rows, p.change_count
        );
        if p.transforms.is_empty() {
            let _ = writeln!(o, "- Transforms: none.");
        } else {
            let _ = writeln!(o, "- Transforms (in order):");
            for (i, t) in p.transforms.iter().enumerate() {
                let (what, reason, authority) = describe_transform(t);
                let _ = writeln!(
                    o,
                    "  {}. {what}. Reason: {}.{}",
                    i + 1,
                    md_cell(reason),
                    authority
                        .map(|a| format!(" Authority: {}.", md_cell(a)))
                        .unwrap_or_default()
                );
            }
        }
        let _ = writeln!(
            o,
            "- Preparation requested by `{}` via {} (identity verified: {}).",
            md_cell(&p.actor.label),
            md_cell(&p.actor.mechanism),
            p.actor.identity_verified
        );
    }

    // Analysis.
    let _ = writeln!(o, "\n## Analysis\n");
    let _ = writeln!(o, "- Metrics: {}.", plan.resolved.metrics.join(", "));
    let _ = writeln!(
        o,
        "- Plan digest `{}`; resolved-settings digest `{}`; plan created {}.",
        plan.digest, plan.resolved_digest, plan.created_at
    );
    let _ = writeln!(
        o,
        "- Purpose: {}; governance: {}.",
        serde_json::to_value(plan.request.purpose)
            .ok()
            .as_ref()
            .map(render)
            .unwrap_or_default(),
        serde_json::to_value(plan.governance)
            .ok()
            .as_ref()
            .map(render)
            .unwrap_or_default()
    );
    if let Some(r) = &plan.request.protocol_reference {
        let _ = writeln!(o, "- Protocol/SAP reference: {}.", md_cell(r));
    }
    if let Some(be) = &plan.request.bioequivalence {
        let _ = writeln!(
            o,
            "- Bioequivalence: design {}, TOST alpha {} ({}% confidence interval), limits {} to {}, difference test alpha {}{}.",
            be.design.token(),
            be.alpha,
            ((1.0 - 2.0 * be.alpha) * 100.0 * 1e9).round() / 1e9,
            be.lower_limit,
            be.upper_limit,
            be.rba_alpha,
            if be.decision_sensitivity { ", with decision sensitivity" } else { "" }
        );
        let _ = writeln!(o, "- Bioequivalence analysis population: profiles whose rows are all excluded are dropped; for complete-block designs (2x2, Williams) subjects without every period are reported as non-evaluable and dropped.");
    }
    if let Some(x) = &plan.request.outliers {
        let _ = writeln!(
            o,
            "- Outlier screening: scale {}, z-score {}, MAD {}, IQR multiplier {}, Dixon alpha {}, Grubbs alpha {}, maximum curvature {}, trajectory quantile {}{}{}. Screening never changes analysis membership.",
            serde_json::to_value(x.scale).ok().as_ref().map(render).unwrap_or_default(),
            x.zscore_threshold,
            x.mad_threshold,
            x.iqr_multiplier,
            x.dixon_alpha,
            x.grubbs_alpha,
            x.max_curvature,
            x.trajectory_quantile,
            x.crossover_design
                .map(|d| format!(", crossover deltas ({})", d.token()))
                .unwrap_or_default(),
            x.group_by
                .as_ref()
                .filter(|g| !g.is_empty())
                .map(|g| format!(
                    ", cohort-relative checks fitted within strata defined by {} (kinetic curvature and leave-one-timepoint-out sensitivity are within-profile and not stratified)",
                    g.join(", ")
                ))
                .unwrap_or_default()
        );
    }
    if let Some(parent) = &plan.lineage.parent {
        let _ = writeln!(
            o,
            "- Derived from plan `{parent}`{}.",
            plan.lineage
                .reason
                .as_deref()
                .map(|r| format!(" ({})", md_cell(r)))
                .unwrap_or_default()
        );
    }
    if let Some(label) = &plan.lineage.branch_label {
        let _ = writeln!(
            o,
            "- Sensitivity branch \"{}\" of primary plan `{}`.",
            md_cell(label),
            plan.lineage.primary_plan.as_deref().unwrap_or("unknown")
        );
    }
    if !plan.change_summary.is_empty() {
        let _ = writeln!(o, "- Changes from the defaults or the parent plan:");
        for c in &plan.change_summary {
            let _ = writeln!(o, "  - {}", md_cell(c));
        }
    }

    // Settings.
    let _ = writeln!(o, "\n## Settings\n");
    let _ = writeln!(
        o,
        "Active settings only (inactive settings have no effect under the others).\n"
    );
    let _ = writeln!(o, "| Setting | Effective value | Origin |\n|---|---|---|");
    for spec in crate::settings::REGISTRY {
        if let Some(v) = s.get(spec.key).filter(|v| v.active) {
            let _ = writeln!(
                o,
                "| `{}` | {} | {} |",
                spec.key,
                md_cell(&render(&v.value)),
                origin_text(v.origin)
            );
        }
    }

    // Estimands.
    let mi = str_of("missingness.policy") == "multiple-imputation";
    let censored = str_of("blq.analysis") == "censored-lognormal" && !mi;
    let _ = writeln!(o, "\n## Estimands\n");
    match plan.request.analysis {
        AnalysisKind::Calculate => {
            let _ = writeln!(o, "- Observed-only estimates (`observed_only`): computed from the observed concentrations with the conventional BLQ and missing-sample rules above.");
            if censored {
                let _ = writeln!(o, "- Model-assisted estimates (`model_assisted`): the terminal phase is fitted by a left-censored lognormal (Tobit) likelihood at the reported LLOQ. These are a separate estimand, labelled in every result row (estimand column and quality flags); they are not observed-only values and are never blended into them.");
            }
            if mi {
                let _ = writeln!(o, "- Multiple-imputation estimates (`multiple_imputation`): missing (and, if configured, BLQ) concentrations are drawn from an occasion-lognormal model and combined by Rubin's rules, under a missing-at-random assumption with the stated MNAR shifts as sensitivity scenarios. These are a separate estimand, labelled in every result row; they are not observed-only values and are never blended into them.");
            }
        }
        AnalysisKind::Bioequivalence => {
            let _ = writeln!(o, "- Geometric mean ratios (test/reference) with confidence intervals from per-profile observed-only exposure (AUClast/Cmax) on the log scale.");
        }
        AnalysisKind::Outliers => {
            let _ = writeln!(o, "- Diagnostic flags only; no estimand is changed.");
        }
    }

    // Evidence.
    let _ = writeln!(o, "\n## Evidence\n");
    if plan.evidence_digest.is_empty() {
        let _ = writeln!(o, "- No evidence bundle was in use for this plan.");
    } else {
        let _ = writeln!(o, "- Evidence bundle digest: `{}`.", plan.evidence_digest);
    }
    if plan.evidence.is_empty() {
        let _ = writeln!(o, "- No evidence claims are linked to the active settings.");
    } else {
        let _ = writeln!(o, "\n| Setting | Claim ids |\n|---|---|");
        for (k, ids) in &plan.evidence {
            let _ = writeln!(o, "| `{k}` | {} |", md_cell(&ids.join(", ")));
        }
    }

    // Review.
    let _ = writeln!(o, "\n## Review and signoff\n");
    let _ = writeln!(
        o,
        "- Signoff status: {} (review required: {}).",
        signoff.status,
        yes_no(signoff.required)
    );
    if let Some(id) = &signoff.review_id {
        let _ = writeln!(o, "- Review record: `{id}`.");
    }
    if !signoff.mismatches.is_empty() {
        let _ = writeln!(
            o,
            "- The latest decision does not apply to this run; it was bound to different: {}.",
            signoff.mismatches.join(", ")
        );
    }
    let _ = writeln!(o, "- identity_verified: {}. A recorded decision names the local operating-system and git user; it is not an authenticated identity or an electronic signature.", signoff.identity_verified);

    // Unresolved.
    let _ = writeln!(o, "\n## Unresolved questions\n");
    if plan.unresolved.is_empty() {
        let _ = writeln!(o, "None recorded.");
    } else {
        for u in &plan.unresolved {
            let _ = writeln!(o, "- {}", md_cell(u));
        }
    }

    // R.
    let _ = writeln!(o, "\n## Reproduction in R\n");
    if plan.r.reproducible {
        let _ = writeln!(o, "The run includes `analysis.R`, which reruns this analysis with the opnca R package from `data.csv` and checks the result against the run's outputs.");
    } else {
        let _ = writeln!(
            o,
            "Not reproducible with the opnca R package: {}.",
            md_cell(plan.r.reason.as_deref().unwrap_or("no reason recorded"))
        );
    }

    let _ = writeln!(o, "\n## Limitations\n\n{LIMITATIONS}");
    o
}

fn describe_transform(t: &Transform) -> (String, &str, Option<&str>) {
    match t {
        Transform::ConvertUnits { reason } => (
            "Convert declared units to ng/mL, h, mg".into(),
            reason,
            None,
        ),
        Transform::SetConstant {
            field,
            value,
            reason,
        } => (
            format!(
                "Set {} = {} for every row",
                serde_json::to_value(field)
                    .ok()
                    .as_ref()
                    .map(render)
                    .unwrap_or_default(),
                render(value)
            ),
            reason,
            None,
        ),
        Transform::ExcludeRows {
            rows,
            reason,
            authority,
        } => (
            format!(
                "Exclude source row(s) {}",
                rows.iter()
                    .map(|r| r.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            reason,
            Some(authority),
        ),
        Transform::ExcludeProfiles {
            profiles,
            reason,
            authority,
        } => (
            format!("Exclude profile(s) {}", profiles.join(", ")),
            reason,
            Some(authority),
        ),
        Transform::ResolveDuplicateTimes {
            keep,
            reason,
            authority,
        } => (
            format!(
                "Resolve duplicate sample times, keeping the {} sample",
                serde_json::to_value(keep)
                    .ok()
                    .as_ref()
                    .map(render)
                    .unwrap_or_default()
            ),
            reason,
            Some(authority),
        ),
        Transform::RecodeRoute { from, to, reason } => (
            format!("Recode route {from:?} as {}", to.token()),
            reason,
            None,
        ),
        Transform::DropNonfiniteAsMissing { reason } => (
            "Treat non-finite concentrations as missing samples".into(),
            reason,
            None,
        ),
    }
}
