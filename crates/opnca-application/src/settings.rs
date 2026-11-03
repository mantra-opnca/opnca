//! The single settings registry and the typed request schema.
//!
//! Every calculation setting has exactly one definition here: its key, value kind,
//! canonical default, description, CLI flag, whether TOML `schema_version = 1` knows it,
//! and which estimands it affects. CLI flags, TOML configs (v1 and v2) and MCP requests
//! are all expressed as *layers* over these keys and resolved by [`crate::resolve`], so
//! defaults cannot change merely because the transport changes.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Value kind of a setting, used to canonicalize and validate values from any source.
#[derive(Debug, Clone, Copy)]
pub enum Kind {
    /// One of the listed canonical tokens. Aliases map to canonical tokens.
    Enum {
        values: &'static [&'static str],
        aliases: &'static [(&'static str, &'static str)],
    },
    Bool,
    /// Unsigned integer with an inclusive minimum.
    UInt {
        min: u64,
    },
    /// Finite float with an inclusive minimum (and optional inclusive maximum).
    Float {
        min: f64,
        max: Option<f64>,
    },
    /// Optional finite float; `null` means "not applied".
    OptFloat {
        min: f64,
        max: Option<f64>,
    },
    /// Optional unsigned integer; `null` means "not set".
    OptUInt {
        min: u64,
    },
    /// Non-empty list of finite floats.
    FloatList,
    /// Memory budget in MB: positive finite number, or `null` for unlimited.
    /// `0`, negative or non-finite inputs normalise to `null` (the CLI's convention).
    MemoryMb,
}

/// How a setting's default is obtained when no layer sets it.
#[derive(Debug, Clone, Copy)]
pub enum DefaultRule {
    /// A fixed canonical value.
    Fixed,
    /// `censored.exclude_tmax` follows `terminal.exclude_tmax` (CLI behaviour).
    FollowsTerminalExcludeTmax,
    /// `imputation.impute_blq` is true when `blq.analysis = censored-lognormal`.
    ImputeBlqFromBlqAnalysis,
}

/// Which analyses a setting is active in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// Always active.
    Always,
    /// Only with `engine.name = reference`.
    ReferenceEngine,
    /// Only with `blq.analysis = censored-lognormal` and no multiple imputation.
    Censored,
    /// Only with `missingness.policy = multiple-imputation`.
    Imputation,
    /// Accepted for `plan_hash` compatibility (TOML v1 only), never read by any engine.
    InertV1,
}

/// One registry entry.
#[derive(Debug, Clone, Copy)]
pub struct SettingSpec {
    pub key: &'static str,
    pub kind: Kind,
    pub default: fn() -> Value,
    pub default_rule: DefaultRule,
    pub scope: Scope,
    /// The `opnca calculate` flag, if any.
    pub cli_flag: Option<&'static str>,
    /// Whether TOML `schema_version = 1` accepts this key.
    pub in_v1: bool,
    /// Whether TOML `schema_version = 2` / MCP requests accept this key.
    pub in_v2: bool,
    pub description: &'static str,
    /// Estimand(s) the setting can change: `observed_only`, `model_assisted`,
    /// `multiple_imputation`, or `none` (execution-only, numerically neutral).
    pub affects: &'static [&'static str],
}

const BLQ_RULES: &[&str] = &["exclude", "zero", "half-lloq", "lloq-over-sqrt2"];
const BLQ_ALIASES: &[(&str, &str)] = &[("lloq/2", "half-lloq"), ("lloq/sqrt2", "lloq-over-sqrt2")];
const MISSING_ALIASES: &[(&str, &str)] = &[
    ("bridge", "exclude-and-bridge"),
    ("no-bridge", "exclude-no-bridge"),
];
const OBS: &[&str] = &["observed_only"];
const ALL_ESTIMANDS: &[&str] = &["observed_only", "model_assisted", "multiple_imputation"];
const MODEL: &[&str] = &["model_assisted"];
const MI: &[&str] = &["multiple_imputation"];
const NONE: &[&str] = &["none"];

macro_rules! spec {
    ($key:expr, $kind:expr, $default:expr, $rule:expr, $scope:expr, $flag:expr, $v1:expr, $v2:expr, $desc:expr, $affects:expr) => {
        SettingSpec {
            key: $key,
            kind: $kind,
            default: || $default,
            default_rule: $rule,
            scope: $scope,
            cli_flag: $flag,
            in_v1: $v1,
            in_v2: $v2,
            description: $desc,
            affects: $affects,
        }
    };
}

use DefaultRule::*;
use Scope::*;

/// The registry. Order is the display order.
pub static REGISTRY: &[SettingSpec] = &[
    spec!("engine.name", Kind::Enum { values: &["tensor", "reference"], aliases: &[] }, json!("tensor"), Fixed, Always, Some("--engine"), true, true,
        "Calculation engine. `tensor` is the production whole-batch engine; `reference` is the independently implemented profile-wise comparison engine used for verification and benchmarking.", ALL_ESTIMANDS),
    spec!("engine.reference_terminal", Kind::Enum { values: &["rolling", "refit"], aliases: &[] }, json!("rolling"), Fixed, ReferenceEngine, Some("--reference-terminal"), true, true,
        "Reference-engine terminal-slope mode: `rolling` (rolling sufficient statistics, linear time) or `refit` (refit every suffix, quadratic time). Both select the same suffix.", OBS),
    spec!("engine.exposure", Kind::Enum { values: &["fused", "apso", "blocked"], aliases: &[] }, json!("fused"), Fixed, Always, Some("--exposure-engine"), false, true,
        "Tensor exposure-metric strategy: `fused` batch kernel (default), `apso` associative summary operators, or `blocked` layout. Results agree to rounding; tensor engine and conventional analyses only.", NONE),
    spec!("engine.threads", Kind::UInt { min: 1 }, json!(1), Fixed, Always, None, true, true,
        "Thread count. Only 1 is executable; other values are rejected rather than ignored.", NONE),
    spec!("engine.backend", Kind::Enum { values: &["ndarray-cpu"], aliases: &[] }, json!("ndarray-cpu"), Fixed, Always, None, true, true,
        "Tensor backend. Only the f64 CPU ndarray backend is supported.", NONE),
    spec!("engine.precision", Kind::Enum { values: &["f64"], aliases: &[] }, json!("f64"), Fixed, Always, None, true, true,
        "Floating-point precision. Only f64 is supported.", NONE),
    spec!("integration.method", Kind::Enum { values: &["linear-up-log-down", "linear", "log-down"], aliases: &[] }, json!("linear-up-log-down"), Fixed, Always, Some("--integration"), true, true,
        "AUC/AUMC integration rule: `linear-up-log-down` (linear on rising, log on falling segments), `linear` trapezoid, or `log-down` (log on every positive unequal segment).", ALL_ESTIMANDS),
    spec!("integration.aumc_linear_rule", Kind::Enum { values: &["trapezoid-on-moment", "exact-piecewise-linear"], aliases: &[] }, json!("trapezoid-on-moment"), Fixed, Always, Some("--aumc-linear-rule"), true, true,
        "AUMC formula on linear segments: trapezoid applied to t*C (Phoenix WinNonlin / PKNCA convention) or the exact integral of t*C(t) for linearly interpolated C.", ALL_ESTIMANDS),
    spec!("integration.iv_bolus_c0", Kind::Enum { values: &["back-extrapolate", "none"], aliases: &[] }, json!("back-extrapolate"), Fixed, Always, Some("--iv-bolus-c0"), true, true,
        "IV-bolus profiles with no dose-time sample: add the dose-to-first-sample area from a log-linear back-extrapolated C0 (flag c0_back_extrapolated) or integrate from the first sample (flag leading_area_missing).", ALL_ESTIMANDS),
    spec!("integration.bridge_missing", Kind::Bool, json!(true), Fixed, InertV1, None, true, false,
        "TOML v1 only. Never read: bridging is derived from missingness.policy. Kept so existing plan hashes do not change.", NONE),
    spec!("integration.actual_time_required", Kind::Bool, json!(true), Fixed, InertV1, None, true, false,
        "TOML v1 only. Never read: calculations always use actual times. Kept so existing plan hashes do not change.", NONE),
    spec!("terminal.min_points", Kind::UInt { min: 2 }, json!(3), Fixed, Always, Some("--terminal-min-points"), true, true,
        "Minimum number of points in a terminal-phase regression candidate.", ALL_ESTIMANDS),
    spec!("terminal.adjusted_r2_tolerance", Kind::Float { min: 0.0, max: Some(1.0) }, json!(0.0001), Fixed, Always, Some("--terminal-adjusted-r2-tolerance"), true, true,
        "Candidates within this adjusted R^2 of the best are considered tied; the longest tied suffix is selected (PKNCA-compatible rule).", ALL_ESTIMANDS),
    spec!("terminal.exclude_tmax", Kind::Bool, json!(false), Fixed, Always, Some("--terminal-exclude-tmax"), true, true,
        "Exclude the Tmax point from terminal-phase candidates.", ALL_ESTIMANDS),
    spec!("terminal.require_positive_lambda", Kind::Bool, json!(true), Fixed, Always, Some("--terminal-require-positive-lambda"), true, true,
        "Reject terminal candidates whose fitted elimination rate is not positive.", ALL_ESTIMANDS),
    spec!("terminal.min_adjusted_r2", Kind::OptFloat { min: 0.0, max: Some(1.0) }, Value::Null, Fixed, Always, Some("--terminal-min-r2-adjusted"), true, true,
        "Optional minimum adjusted R^2 for an acceptable terminal fit.", ALL_ESTIMANDS),
    spec!("terminal.min_half_life_span", Kind::OptFloat { min: 0.0, max: None }, Value::Null, Fixed, Always, Some("--terminal-min-half-life-span"), true, true,
        "Optional minimum span of the terminal suffix in half-lives.", ALL_ESTIMANDS),
    spec!("terminal.max_auc_extrapolated_pct", Kind::OptFloat { min: 0.0, max: Some(100.0) }, Value::Null, Fixed, Always, Some("--terminal-max-auc-extrapolated-pct"), true, true,
        "Optional maximum percentage of AUCinf extrapolated beyond Tlast for an acceptable terminal fit.", ALL_ESTIMANDS),
    spec!("terminal.estimator", Kind::Enum { values: &["ols"], aliases: &[] }, json!("ols"), Fixed, Always, None, true, true,
        "Terminal regression estimator. Only ordinary least squares on log concentration is implemented.", ALL_ESTIMANDS),
    spec!("terminal.compatibility", Kind::Enum { values: &["pknca", "sign-first"], aliases: &[] }, json!("pknca"), Fixed, Always, Some("--terminal-compatibility"), true, true,
        "Candidate ordering: `pknca` applies the adjusted-R^2 tolerance before the sign rule (PKNCA-compatible); `sign-first` filters non-positive slopes first.", ALL_ESTIMANDS),
    spec!("route.require_identifiable_systemic_volume", Kind::Bool, json!(true), Fixed, Always, Some("--route-require-identifiable-systemic-volume"), true, true,
        "Report Vss only when the systemic volume is identifiable for the route (otherwise status not_identifiable).", OBS),
    spec!("blq.analysis", Kind::Enum { values: &["conventional", "censored-lognormal"], aliases: &[] }, json!("conventional"), Fixed, Always, Some("--blq-policy"), false, true,
        "BLQ analysis family: `conventional` substitution/exclusion (observed-only estimand) or `censored-lognormal` terminal likelihood (a separately labelled model-assisted estimand).", ALL_ESTIMANDS),
    spec!("blq.predose", Kind::Enum { values: BLQ_RULES, aliases: BLQ_ALIASES }, json!("zero"), Fixed, Always, Some("--blq-predose"), true, true,
        "Conventional handling of BLQ samples at or before the dose time.", OBS),
    spec!("blq.postdose", Kind::Enum { values: BLQ_RULES, aliases: BLQ_ALIASES }, json!("exclude"), Fixed, Always, Some("--blq-postdose"), true, true,
        "Conventional handling of BLQ samples after the dose and before the last quantifiable sample.", OBS),
    spec!("blq.terminal", Kind::Enum { values: BLQ_RULES, aliases: BLQ_ALIASES }, json!("exclude"), Fixed, Always, Some("--blq-terminal"), true, true,
        "Conventional handling of BLQ samples after the last quantifiable sample.", OBS),
    spec!("missingness.policy", Kind::Enum { values: &["exclude-and-bridge", "exclude-no-bridge", "multiple-imputation"], aliases: MISSING_ALIASES }, json!("exclude-and-bridge"), Fixed, Always, Some("--missing-policy"), true, true,
        "Missing samples: exclude and integrate across the gap, exclude without bridging, or occasion-lognormal multiple imputation (a separately labelled estimand).", ALL_ESTIMANDS),
    spec!("censored.model", Kind::Enum { values: &["censored-lognormal"], aliases: &[] }, json!("censored-lognormal"), Fixed, Censored, None, true, true,
        "Censored terminal model. Only the left-censored lognormal (Tobit) terminal model is implemented.", MODEL),
    spec!("censored.include_observed_only", Kind::Bool, json!(true), Fixed, Censored, Some("--include-observed-only"), true, true,
        "Also report the observed-only comparator rows beside the model-assisted rows.", MODEL),
    spec!("censored.shortlist_size", Kind::UInt { min: 1 }, json!(4), Fixed, Censored, Some("--censored-shortlist-size"), true, true,
        "Number of OLS-prescreened terminal candidates refitted by censored likelihood.", MODEL),
    spec!("censored.tile_size", Kind::UInt { min: 1 }, json!(2), Fixed, Censored, Some("--censored-tile-size"), true, true,
        "Candidate tile size for the batched censored optimizer (execution only).", NONE),
    spec!("censored.min_observed", Kind::UInt { min: 3 }, json!(3), Fixed, Censored, Some("--censored-min-observed"), true, true,
        "Minimum quantified observations in a censored terminal candidate.", MODEL),
    spec!("censored.exclude_tmax", Kind::Bool, json!(false), FollowsTerminalExcludeTmax, Censored, None, true, true,
        "Exclude Tmax from censored terminal candidates. Defaults to terminal.exclude_tmax (TOML v1 default: true).", MODEL),
    spec!("censored.require_negative_ols_slope", Kind::Bool, json!(true), Fixed, Censored, None, true, true,
        "Require a negative OLS prescreen slope for censored terminal candidates.", MODEL),
    spec!("censored.criterion", Kind::Enum { values: &["bic", "aic", "aicc"], aliases: &[] }, json!("bic"), Fixed, Censored, Some("--censored-criterion"), true, true,
        "Information criterion used to select among censored terminal candidates.", MODEL),
    spec!("censored.max_iterations", Kind::UInt { min: 1 }, json!(100), Fixed, Censored, Some("--censored-max-iterations"), true, true,
        "Optimizer iteration limit for censored terminal fits.", MODEL),
    spec!("imputation.model", Kind::Enum { values: &["occasion-lognormal"], aliases: &[] }, json!("occasion-lognormal"), Fixed, Imputation, None, true, true,
        "Imputation model. Only the occasion-lognormal model (missing at random within nominal occasion, with MNAR shift sensitivity) is implemented.", MI),
    spec!("imputation.include_observed_only", Kind::Bool, json!(true), Fixed, Imputation, Some("--include-observed-only"), true, true,
        "Also report the observed-only comparator rows beside the multiple-imputation rows.", MI),
    spec!("imputation.impute_blq", Kind::Bool, json!(false), ImputeBlqFromBlqAnalysis, Imputation, None, true, true,
        "Also impute BLQ cells as left-censored values. Defaults to true when blq.analysis = censored-lognormal.", MI),
    spec!("imputation.replicates", Kind::UInt { min: 2 }, json!(50), Fixed, Imputation, Some("--imputation-replicates"), true, true,
        "Number of imputation replicates combined by Rubin's rules.", MI),
    spec!("imputation.seed", Kind::UInt { min: 0 }, json!(20_260_824u64), Fixed, Imputation, Some("--imputation-seed"), true, true,
        "Random seed for imputation draws (results are reproducible for a fixed seed).", MI),
    spec!("imputation.replicate_tile_size", Kind::UInt { min: 1 }, json!(8), Fixed, Imputation, Some("--imputation-tile-size"), true, true,
        "Replicates evaluated per batch tile (execution only).", NONE),
    spec!("imputation.sensitivity_shifts", Kind::FloatList, json!([0.0]), Fixed, Imputation, Some("--imputation-sensitivity-shifts"), true, true,
        "Log-scale MNAR delta shifts; each produces a sensitivity estimate. 0 is the MAR analysis.", MI),
    spec!("imputation.max_iterations", Kind::UInt { min: 1 }, json!(100), Fixed, Imputation, Some("--imputation-max-iterations"), true, true,
        "Optimizer iteration limit for the imputation model fit.", MI),
    spec!("memory.max_memory_mb", Kind::MemoryMb, json!(512.0), Fixed, Always, Some("--max-memory-mb"), true, true,
        "Working-memory target per chunk in MB (null = unlimited). Changes chunking and therefore the per-chunk input_hash, never values.", NONE),
    spec!("memory.chunk_size", Kind::OptUInt { min: 1 }, Value::Null, Fixed, Always, Some("--chunk-size"), true, true,
        "Explicit profiles-per-chunk override (execution only).", NONE),
];

/// Look up a registry entry.
pub fn spec(key: &str) -> Option<&'static SettingSpec> {
    REGISTRY.iter().find(|s| s.key == key)
}

/// Canonicalize and validate one value for `key`. Returns the canonical value or a
/// human-readable reason.
pub fn canonicalize(spec: &SettingSpec, value: &Value) -> Result<Value, String> {
    let finite = |v: &Value| v.as_f64().filter(|x| x.is_finite());
    match spec.kind {
        Kind::Enum { values, aliases } => {
            let s = value
                .as_str()
                .ok_or_else(|| format!("expected one of {}", values.join(", ")))?;
            let canonical = aliases
                .iter()
                .find(|(alias, _)| *alias == s)
                .map(|(_, c)| *c)
                .unwrap_or(s);
            if values.contains(&canonical) {
                Ok(Value::String(canonical.to_string()))
            } else {
                Err(format!("expected one of {}", values.join(", ")))
            }
        }
        Kind::Bool => value
            .as_bool()
            .map(Value::Bool)
            .ok_or_else(|| "expected true or false".into()),
        Kind::UInt { min } => match value.as_u64() {
            Some(n) if n >= min => Ok(json!(n)),
            _ => Err(format!("expected an integer >= {min}")),
        },
        Kind::OptUInt { min } => match value {
            Value::Null => Ok(Value::Null),
            v => match v.as_u64() {
                Some(n) if n >= min => Ok(json!(n)),
                _ => Err(format!("expected null or an integer >= {min}")),
            },
        },
        Kind::Float { min, max } => match finite(value) {
            Some(x) if x >= min && max.is_none_or(|m| x <= m) => Ok(json!(x)),
            _ => Err(range_text("a finite number", min, max)),
        },
        Kind::OptFloat { min, max } => match value {
            Value::Null => Ok(Value::Null),
            v => match finite(v) {
                Some(x) if x >= min && max.is_none_or(|m| x <= m) => Ok(json!(x)),
                _ => Err(range_text("null or a finite number", min, max)),
            },
        },
        Kind::FloatList => {
            let items = value
                .as_array()
                .ok_or_else(|| "expected a non-empty list of finite numbers".to_string())?;
            if items.is_empty() {
                return Err("expected a non-empty list of finite numbers".into());
            }
            items
                .iter()
                .map(|v| finite(v).map(|x| json!(x)))
                .collect::<Option<Vec<_>>>()
                .map(Value::Array)
                .ok_or_else(|| "expected a non-empty list of finite numbers".into())
        }
        Kind::MemoryMb => match value {
            Value::Null => Ok(Value::Null),
            v => match v.as_f64() {
                Some(x) if x > 0.0 && x.is_finite() => Ok(json!(x)),
                Some(_) => Ok(Value::Null),
                None => Err("expected a number of megabytes or null (unlimited)".into()),
            },
        },
    }
}

fn range_text(what: &str, min: f64, max: Option<f64>) -> String {
    match max {
        Some(m) => format!("expected {what} in [{min}, {m}]"),
        None => format!("expected {what} >= {min}"),
    }
}

/// Flatten a `{section: {field: value}}` JSON object into dotted keys. `null` leaves are
/// kept only for keys whose kind accepts `null`, because in a typed request an absent
/// optional field serializes to nothing (see [`AnalysisSettings`]).
pub fn flatten(object: &Value) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    if let Value::Object(sections) = object {
        for (section, fields) in sections {
            match fields {
                Value::Object(fields) => {
                    for (field, value) in fields {
                        out.insert(format!("{section}.{field}"), value.clone());
                    }
                }
                other => {
                    out.insert(section.clone(), other.clone());
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// Typed request schema (TOML schema_version = 2 and MCP requests).
// ---------------------------------------------------------------------------------------

macro_rules! token_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident => $token:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
        pub enum $name {
            $(#[serde(rename = $token)] $variant),+
        }
        impl $name {
            pub fn token(self) -> &'static str {
                match self { $(Self::$variant => $token),+ }
            }
        }
    };
}

token_enum!(
    /// Calculation engine.
    EngineName { Tensor => "tensor", Reference => "reference" }
);
token_enum!(
    /// Reference-engine terminal mode.
    ReferenceTerminal { Rolling => "rolling", Refit => "refit" }
);
token_enum!(
    /// Tensor exposure strategy.
    ExposureEngine { Fused => "fused", Apso => "apso", Blocked => "blocked" }
);
token_enum!(
    /// Tensor backend.
    Backend { NdarrayCpu => "ndarray-cpu" }
);
token_enum!(
    /// Floating-point precision.
    Precision { F64 => "f64" }
);
token_enum!(
    /// AUC/AUMC integration rule.
    IntegrationMethod { LinearUpLogDown => "linear-up-log-down", Linear => "linear", LogDown => "log-down" }
);
token_enum!(
    /// Linear-segment AUMC formula.
    AumcLinearRule { TrapezoidOnMoment => "trapezoid-on-moment", ExactPiecewiseLinear => "exact-piecewise-linear" }
);
token_enum!(
    /// IV-bolus leading-area handling.
    IvBolusC0 { BackExtrapolate => "back-extrapolate", None => "none" }
);
token_enum!(
    /// Terminal estimator.
    Estimator { Ols => "ols" }
);
token_enum!(
    /// Terminal candidate ordering.
    Compatibility { Pknca => "pknca", SignFirst => "sign-first" }
);
token_enum!(
    /// BLQ analysis family.
    BlqAnalysis { Conventional => "conventional", CensoredLognormal => "censored-lognormal" }
);
token_enum!(
    /// Conventional BLQ substitution rule.
    BlqRule { Exclude => "exclude", Zero => "zero", HalfLloq => "half-lloq", LloqOverSqrt2 => "lloq-over-sqrt2" }
);
token_enum!(
    /// Missing-sample policy.
    MissingnessPolicy { ExcludeAndBridge => "exclude-and-bridge", ExcludeNoBridge => "exclude-no-bridge", MultipleImputation => "multiple-imputation" }
);
token_enum!(
    /// Censored model.
    CensoredModel { CensoredLognormal => "censored-lognormal" }
);
token_enum!(
    /// Information criterion.
    Criterion { Bic => "bic", Aic => "aic", Aicc => "aicc" }
);
token_enum!(
    /// Imputation model.
    ImputationModel { OccasionLognormal => "occasion-lognormal" }
);

/// Engine settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<EngineName>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_terminal: Option<ReferenceTerminal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<ExposureEngine>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 1))]
    pub threads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<Backend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<Precision>,
}

/// Integration settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntegrationSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<IntegrationMethod>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aumc_linear_rule: Option<AumcLinearRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iv_bolus_c0: Option<IvBolusC0>,
}

/// Terminal-phase selection settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TerminalSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 2))]
    pub min_points: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub adjusted_r2_tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_tmax: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_positive_lambda: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_adjusted_r2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0))]
    pub min_half_life_span: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 100.0))]
    pub max_auc_extrapolated_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<Estimator>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility: Option<Compatibility>,
}

/// Route settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouteSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_identifiable_systemic_volume: Option<bool>,
}

/// BLQ settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlqSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<BlqAnalysis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predose: Option<BlqRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub postdose: Option<BlqRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal: Option<BlqRule>,
}

/// Missing-sample settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MissingnessSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<MissingnessPolicy>,
}

/// Censored-lognormal terminal settings (model-assisted estimand).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CensoredSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<CensoredModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_observed_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub shortlist_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub tile_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 3))]
    pub min_observed: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_tmax: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_negative_ols_slope: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<Criterion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub max_iterations: Option<u32>,
}

/// Multiple-imputation settings (multiple-imputation estimand).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImputationSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ImputationModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_observed_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impute_blq: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 2))]
    pub replicates: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub replicate_tile_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity_shifts: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub max_iterations: Option<u32>,
}

/// Memory/chunking settings (execution only; never change values).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemorySettings {
    /// Megabytes per chunk; 0 means unlimited.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub chunk_size: Option<u32>,
}

/// Analysis settings as accepted by TOML `schema_version = 2` and MCP requests. Every
/// field is optional; omitted fields take the canonical default (the same as the CLI).
/// Unknown fields are rejected.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integration: Option<IntegrationSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal: Option<TerminalSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<RouteSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blq: Option<BlqSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missingness: Option<MissingnessSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub censored: Option<CensoredSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imputation: Option<ImputationSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemorySettings>,
}

impl AnalysisSettings {
    /// The explicitly set keys, flattened to dotted form.
    pub fn to_flat(&self) -> BTreeMap<String, Value> {
        let mut flat = flatten(&serde_json::to_value(self).unwrap_or(Value::Null));
        // An explicit `max_memory_mb = 0` means unlimited.
        if let Some(v) = flat.get_mut("memory.max_memory_mb") {
            if v.as_f64().is_some_and(|x| x <= 0.0) {
                *v = Value::Null;
            }
        }
        flat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_keys_are_unique_and_defaults_canonical() {
        let mut keys = std::collections::HashSet::new();
        for s in REGISTRY {
            assert!(keys.insert(s.key), "duplicate key {}", s.key);
            let d = (s.default)();
            assert_eq!(
                canonicalize(s, &d).unwrap(),
                d,
                "default for {} not canonical",
                s.key
            );
        }
    }

    #[test]
    fn typed_schema_covers_every_v2_key_and_nothing_else() {
        // Fully populate the typed settings through JSON and compare key sets.
        let mut sections = serde_json::Map::new();
        for s in REGISTRY.iter().filter(|s| s.in_v2) {
            let (section, field) = s.key.split_once('.').unwrap();
            let mut value = (s.default)();
            if value.is_null() {
                value = match s.kind {
                    Kind::OptFloat { .. } => json!(0.5),
                    Kind::OptUInt { .. } | Kind::MemoryMb => json!(4),
                    _ => unreachable!(),
                };
            }
            sections
                .entry(section)
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .unwrap()
                .insert(field.to_string(), value);
        }
        let typed: AnalysisSettings = serde_json::from_value(Value::Object(sections)).unwrap();
        let flat = typed.to_flat();
        let v2: std::collections::BTreeSet<_> = REGISTRY
            .iter()
            .filter(|s| s.in_v2)
            .map(|s| s.key.to_string())
            .collect();
        let got: std::collections::BTreeSet<_> = flat.keys().cloned().collect();
        assert_eq!(v2, got);
    }

    #[test]
    fn aliases_canonicalize() {
        let s = spec("blq.postdose").unwrap();
        assert_eq!(
            canonicalize(s, &json!("lloq/2")).unwrap(),
            json!("half-lloq")
        );
        let m = spec("missingness.policy").unwrap();
        assert_eq!(
            canonicalize(m, &json!("bridge")).unwrap(),
            json!("exclude-and-bridge")
        );
        assert!(canonicalize(m, &json!("drop")).is_err());
    }

    #[test]
    fn memory_nonpositive_is_unlimited() {
        let s = spec("memory.max_memory_mb").unwrap();
        assert_eq!(canonicalize(s, &json!(0.0)).unwrap(), Value::Null);
        assert_eq!(canonicalize(s, &json!(-3)).unwrap(), Value::Null);
        assert_eq!(canonicalize(s, &json!(64)).unwrap(), json!(64.0));
    }
}
