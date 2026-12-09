//! The executable capability matrix.
//!
//! Engine combinations are derived by running the real resolver, so the matrix cannot
//! drift from what executes. Data requirements (dosing interval, route, infusion
//! duration, urine collections) come from the engine contracts and are checked against
//! a prepared dataset when a plan is created. A metric that the engines know about but
//! that is not reachable through this interface (e.g. `c0`, `tlag`, `aucpartial`,
//! urine metrics from CSV) is reported as unavailable, never silently supplied.

use std::collections::{BTreeMap, BTreeSet};

use opnca_types::MetricId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::dataset::{canonical, Prepared, RouteToken};
use crate::error::ErrorCode;
use crate::resolve::{resolve, Layer, LayerKind, ResolveInput, ResolvedPlan};

/// Availability of one cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Availability {
    Available,
    /// Executable, but only with additional data (see `requires`).
    RequiresData,
    Unavailable,
}

/// Analysis mode.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Conventional,
    CensoredLognormal,
    MultipleImputation,
}

/// One matrix cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Cell {
    pub metric: String,
    pub engine: String,
    pub mode: Mode,
    pub exposure: String,
    pub availability: Availability,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
    /// Estimand of the metric's rows in this mode.
    pub estimands: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Every metric token the engines define.
pub fn all_metrics() -> Vec<MetricId> {
    use MetricId::*;
    vec![
        Cmax,
        Tmax,
        Cmin,
        Tmin,
        Clast,
        Tlast,
        C0,
        Tlag,
        AucLast,
        AucPartial,
        AucTau,
        AumcLast,
        LambdaZ,
        HalfLife,
        AucInfObs,
        AucInfPred,
        PctAucExtrapolated,
        AumcInfObs,
        AumcInfPred,
        TerminalSpan,
        NumberTerminalHalfLives,
        Cl,
        Vz,
        ClOverF,
        VzOverF,
        MrtInf,
        Vss,
        MrtSystem,
        Cavgss,
        FluctuationPct,
        SwingPct,
        PeakTroughRatio,
        RaccAuc,
        AmountExcreted,
        FractionExcreted,
        RenalClearance,
        CmaxDoseNormalized,
        AucLastDoseNormalized,
    ]
}

/// Metrics replaced by censored-lognormal estimates (others stay observed-only).
const CENSORED_TERMINAL: &[MetricId] = &[
    MetricId::LambdaZ,
    MetricId::HalfLife,
    MetricId::AucInfObs,
    MetricId::AucInfPred,
    MetricId::PctAucExtrapolated,
    MetricId::AumcInfObs,
    MetricId::AumcInfPred,
    MetricId::TerminalSpan,
    MetricId::NumberTerminalHalfLives,
];

/// Data a metric needs beyond times and concentrations, and whether it can never be
/// computed through the CSV/MCP path.
pub fn data_requirements(metric: MetricId) -> (Vec<&'static str>, Option<&'static str>) {
    use MetricId::*;
    match metric {
        C0 | Tlag => (vec![], Some("not computed by either engine yet")),
        AucPartial => (vec![], Some("partial-interval AUC needs per-profile interval bounds, which this interface does not accept yet")),
        RaccAuc => (vec!["interval"], Some("needs a first-dose/steady-state profile join, which CSV input cannot express yet")),
        AmountExcreted | FractionExcreted | RenalClearance => (vec![], Some("urine collections cannot be supplied through CSV input yet")),
        AucTau | Cavgss | FluctuationPct | SwingPct | PeakTroughRatio => (vec!["interval"], None),
        Cl | Vz => (vec!["route:iv"], None),
        ClOverF | VzOverF => (vec!["route:extravascular"], None),
        Vss | MrtSystem => (vec!["route:iv", "infusion_duration (IV infusion only)"], None),
        _ => (vec![], None),
    }
}

fn layer(pairs: &[(&str, serde_json::Value)]) -> Layer {
    let mut l = Layer::new(LayerKind::Request, "capability probe");
    for (k, v) in pairs {
        l.set(k, v.clone());
    }
    l
}

/// Text of the censored-mode request requirement (the gather layer's contract).
pub const CENSORED_NEEDS_TERMINAL: &str =
    "at least one censored terminal metric (lambda_z, half_life, aucinf_obs, aucinf_pred, pct_auc_extrapolated, aumcinf_obs, aumcinf_pred, terminal_span, number_terminal_half_lives) in the same request";

/// Additional requirements of a mode, for one metric.
pub fn mode_requirements(mode: Mode, metric: MetricId) -> Vec<&'static str> {
    match mode {
        Mode::Conventional => vec![],
        Mode::CensoredLognormal if CENSORED_TERMINAL.contains(&metric) => vec!["lloq"],
        Mode::CensoredLognormal => vec!["lloq", CENSORED_NEEDS_TERMINAL],
        Mode::MultipleImputation => {
            vec!["nominal_time (one shared nominal schedule across profiles)"]
        }
    }
}

/// Whether a metric is replaced by a censored-lognormal estimate in censored mode.
pub fn is_censored_terminal(metric: MetricId) -> bool {
    CENSORED_TERMINAL.contains(&metric)
}

/// The full matrix: metric × engine × mode × exposure strategy.
pub fn matrix() -> Vec<Cell> {
    let mut out = Vec::new();
    for metric in all_metrics() {
        let token = opnca_io::metric_id::token(metric);
        let (requires, never) = data_requirements(metric);
        for engine in ["tensor", "reference"] {
            for mode in [
                Mode::Conventional,
                Mode::CensoredLognormal,
                Mode::MultipleImputation,
            ] {
                for exposure in ["fused", "apso", "blocked"] {
                    let mut pairs = vec![("engine.name", json!(engine))];
                    if engine == "tensor" {
                        pairs.push(("engine.exposure", json!(exposure)));
                    } else if exposure != "fused" {
                        continue; // the exposure strategy is a tensor-engine option
                    }
                    match mode {
                        Mode::Conventional => {}
                        Mode::CensoredLognormal => {
                            pairs.push(("blq.analysis", json!("censored-lognormal")))
                        }
                        Mode::MultipleImputation => {
                            pairs.push(("missingness.policy", json!("multiple-imputation")))
                        }
                    }
                    let probe = resolve(&ResolveInput {
                        metrics: vec![token.to_string()],
                        request: Some(layer(&pairs)),
                        ..Default::default()
                    });
                    let estimands = match mode {
                        Mode::Conventional => vec!["observed_only".to_string()],
                        Mode::CensoredLognormal if CENSORED_TERMINAL.contains(&metric) => {
                            vec!["model_assisted".into(), "observed_only".into()]
                        }
                        Mode::CensoredLognormal => vec!["observed_only".into()],
                        Mode::MultipleImputation => {
                            vec!["multiple_imputation".into(), "observed_only".into()]
                        }
                    };
                    let mut requires: Vec<&str> = requires.clone();
                    requires.extend(mode_requirements(mode, metric));
                    let (availability, reason) = match (&probe, never) {
                        (Err(e), _) => (Availability::Unavailable, Some(e.message.clone())),
                        (Ok(_), Some(why)) => (Availability::Unavailable, Some(why.to_string())),
                        (Ok(_), None) if !requires.is_empty() => (Availability::RequiresData, None),
                        (Ok(_), None) => (Availability::Available, None),
                    };
                    out.push(Cell {
                        metric: token.into(),
                        engine: engine.into(),
                        mode,
                        exposure: if engine == "tensor" {
                            exposure.into()
                        } else {
                            "n/a".into()
                        },
                        availability,
                        requires: requires.iter().map(|s| s.to_string()).collect(),
                        estimands,
                        reason,
                    });
                }
            }
        }
    }
    out
}

/// Whether an R script can reproduce a resolved plan exactly with the opnca R package.
pub fn r_reproducible(plan: &ResolvedPlan) -> Result<(), String> {
    let s = |k: &str| plan.value(k).cloned().unwrap_or_default();
    if s("engine.exposure") == json!("apso") && plan.settings["engine.exposure"].active {
        return Err("the R package has no apso exposure engine (use fused or blocked)".into());
    }
    let censored = plan.settings["censored.exclude_tmax"].active;
    if censored && s("censored.exclude_tmax") != s("terminal.exclude_tmax") {
        return Err(
            "the R package sets censored exclude_tmax from terminal exclude_tmax; they differ here"
                .into(),
        );
    }
    if censored && s("censored.require_negative_ols_slope") != json!(true) {
        return Err("the R package always requires a negative OLS prescreen slope".into());
    }
    if plan.settings["imputation.seed"].active
        && s("imputation.seed").as_u64().unwrap_or(0) > (1u64 << 53)
    {
        return Err(
            "R stores the seed as a double; seeds above 2^53 cannot be passed exactly".into(),
        );
    }
    // imputation.impute_blq is an explicit R argument, so every value is expressible.
    Ok(())
}

/// Result of checking a plan's metrics against a prepared dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricCheck {
    pub metric: String,
    pub availability: Availability,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Check a resolved plan's mode requirements against a prepared dataset. Returns an
/// error message when the mode cannot run on it.
pub fn check_mode(
    metrics: &[MetricId],
    plan: &ResolvedPlan,
    prepared: &Prepared,
) -> Option<String> {
    let has = |c: &str| prepared.present.iter().any(|p| p == c);
    let str_of = |k: &str| {
        plan.value(k)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string()
    };
    let mi = str_of("missingness.policy") == "multiple-imputation";
    let censored = str_of("blq.analysis") == "censored-lognormal" && !mi;
    if censored && !metrics.iter().copied().any(is_censored_terminal) {
        return Some(format!(
            "censored-lognormal mode requires {CENSORED_NEEDS_TERMINAL}"
        ));
    }
    if censored && !has(canonical::LLOQ) {
        return Some("censored-lognormal mode requires an LLOQ column (map lloq or add a set_constant lloq transform)".into());
    }
    if mi && !has(canonical::NOMINAL_TIME) {
        return Some("multiple imputation requires nominal times (map nominal_time); the occasion model aligns profiles on one nominal schedule".into());
    }
    None
}

/// Data-level contract of the model-assisted modes: the censored terminal model and
/// the occasion imputation model work on log concentration, so every value that is
/// still *observed* after conventional BLQ handling must be positive. (Censored mode
/// models BLQ cells as censored; multiple imputation without `impute_blq` first applies
/// the conventional BLQ rules, so a BLQ cell substituted by zero becomes an observed
/// zero.) Returns a message naming up to 20 offending profiles.
pub fn model_mode_data_problem(
    raw: &opnca_io::input::RawColumns,
    plan: &ResolvedPlan,
) -> Option<String> {
    let str_of = |k: &str| {
        plan.value(k)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string()
    };
    let mi = str_of("missingness.policy") == "multiple-imputation";
    let censored = str_of("blq.analysis") == "censored-lognormal" && !mi;
    if !mi && !censored {
        return None;
    }
    let impute_blq = plan
        .value("imputation.impute_blq")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let flag = |v: &Option<Vec<bool>>, i: usize| v.as_ref().is_some_and(|f| f[i]);
    // Index rows by profile to classify BLQ cells as the engine does.
    let mut by_profile: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, id) in raw.ids.iter().enumerate() {
        by_profile.entry(id.as_str()).or_default().push(i);
    }
    let mut bad: Vec<&str> = Vec::new();
    for (id, mut rows) in by_profile {
        rows.sort_by(|&a, &b| raw.actual_time[a].total_cmp(&raw.actual_time[b]));
        let quantifiable = |i: usize| {
            !flag(&raw.blq, i)
                && !flag(&raw.missing, i)
                && !flag(&raw.excluded, i)
                && raw.concentration[i] > 0.0
        };
        let last_q = rows.iter().rposition(|&i| quantifiable(i));
        let problem = rows.iter().enumerate().any(|(pos, &i)| {
            if flag(&raw.missing, i) || flag(&raw.excluded, i) {
                return false;
            }
            if !flag(&raw.blq, i) {
                return raw.concentration[i] <= 0.0;
            }
            if censored || impute_blq {
                return false; // modelled as censored
            }
            let rule = if raw.actual_time[i] <= 0.0 {
                "blq.predose"
            } else if last_q.is_none_or(|q| pos > q) {
                "blq.terminal"
            } else {
                "blq.postdose"
            };
            str_of(rule) == "zero"
        });
        if problem {
            bad.push(id);
            if bad.len() == 20 {
                break;
            }
        }
    }
    (!bad.is_empty()).then(|| {
        format!(
            "{} needs positive observed concentrations, but these profiles have zero or negative observed values{}: {}. Flag below-LLOQ zeros as BLQ{}.",
            if mi { "multiple imputation" } else { "censored-lognormal mode" },
            if mi && !impute_blq { " after the conventional BLQ rules" } else { "" },
            bad.join(", "),
            if mi && !impute_blq { " and use a BLQ rule other than zero (e.g. blq.predose = exclude), or set imputation.impute_blq = true" } else { "" }
        )
    })
}

/// Check requested metrics against dataset contents. Unavailable metrics yield an
/// error code; data requirements that are not met become notes (the engine will report
/// the metric with a non-ok status and a reason).
pub fn check_metrics(
    metrics: &[MetricId],
    prepared: &Prepared,
    routes: &BTreeSet<RouteToken>,
) -> (Vec<MetricCheck>, Option<(ErrorCode, String)>) {
    let has = |c: &str| prepared.present.iter().any(|p| p == c);
    let mut out = Vec::new();
    let mut error = None;
    for &m in metrics {
        let token = opnca_io::metric_id::token(m).to_string();
        let (requires, never) = data_requirements(m);
        if let Some(why) = never {
            error.get_or_insert((ErrorCode::UnsupportedCapability, format!("{token}: {why}")));
            out.push(MetricCheck {
                metric: token,
                availability: Availability::Unavailable,
                note: Some(why.into()),
            });
            continue;
        }
        let mut notes = Vec::new();
        for r in &requires {
            match *r {
                "interval" if !has(canonical::INTERVAL) => notes.push("no dosing interval (tau) in the dataset: the metric will be insufficient_data; add an interval column or a set_constant interval transform".to_string()),
                "route:iv" if !routes.iter().any(|r| matches!(r, RouteToken::IvBolus | RouteToken::IvInfusion)) => {
                    notes.push("only extravascular profiles: the metric will be not_identifiable (use cl_f / vz_f)".into())
                }
                "route:extravascular" if !routes.contains(&RouteToken::Extravascular) => {
                    notes.push("no extravascular profiles: the metric will be not_identifiable (use cl / vz)".into())
                }
                "infusion_duration (IV infusion only)" if routes.contains(&RouteToken::IvInfusion) && !has(canonical::INFUSION_DURATION) => {
                    notes.push("IV-infusion profiles without infusion duration: Vss/MRT will be not_identifiable".into())
                }
                _ => {}
            }
        }
        out.push(MetricCheck {
            metric: token,
            availability: if notes.is_empty() {
                Availability::Available
            } else {
                Availability::RequiresData
            },
            note: (!notes.is_empty()).then(|| notes.join("; ")),
        });
    }
    (out, error)
}

/// A compact summary for discovery: per metric, which engines/modes run it.
pub fn summary() -> BTreeMap<String, BTreeMap<String, String>> {
    let mut out: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for c in matrix() {
        let key = format!(
            "{}/{}{}",
            c.engine,
            serde_json::to_value(c.mode).unwrap().as_str().unwrap(),
            if c.engine == "tensor" {
                format!("/{}", c.exposure)
            } else {
                String::new()
            }
        );
        let v = match c.availability {
            Availability::Available => "available".to_string(),
            Availability::RequiresData => format!("requires: {}", c.requires.join(", ")),
            Availability::Unavailable => "unavailable".to_string(),
        };
        out.entry(c.metric).or_default().insert(key, v);
    }
    out
}

#[cfg(test)]
mod tests;
