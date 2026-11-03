//! The single settings resolver shared by `opnca calculate`, `opnca tensors` and the MCP
//! adapter.
//!
//! Sources are layered: canonical defaults, then a TOML config (v1 or v2), then explicit
//! CLI flags, then an MCP request. Each effective value records its origin. Explicit CLI
//! flags that disagree with the config are errors; settings that would have no effect
//! are errors (or, for TOML v1 only, notices, so that existing configs keep running).

use std::collections::BTreeMap;

use opnca_io::gather::{CensoredOutputPolicy, ImputationOutputPolicy};
use opnca_likelihood::{
    BoundedOptimizerConfig, CensoredTerminalConfig, LikelihoodCriterion, MultipleImputationConfig,
};
use opnca_policy::{
    AumcLinearRule, BlqPolicy, BlqSubstitution, CompatibilityMode, ExposureStrategy,
    IntegrationMethod, IntegrationPolicy, IvBolusC0Policy, MemoryPolicy, MissingnessPolicy,
    RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::ReferenceTerminalMode;
use opnca_types::MetricId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::error::{AppError, AppResult, ErrorCode, Notice, NoticeCode, Stage};
use crate::settings::{self, DefaultRule, Scope, SettingSpec, REGISTRY};

/// Where an effective setting value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// The canonical default (identical for the CLI, TOML v2 and MCP).
    Default,
    /// Derived from another setting (e.g. `censored.exclude_tmax` from
    /// `terminal.exclude_tmax`).
    Derived,
    /// A TOML `schema_version = 1` section default (legacy; may differ from `Default`).
    ConfigV1Default,
    /// Written in the TOML config.
    Config,
    /// An explicit command-line flag.
    Cli,
    /// An MCP (or other API) request field.
    Request,
}

/// Kind of a settings layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    ConfigV1,
    ConfigV2,
    Cli,
    Request,
}

/// One value in a layer.
#[derive(Debug, Clone)]
pub struct LayerEntry {
    pub value: Value,
    pub origin: Origin,
    /// The CLI flag that set it (for messages and grouping).
    pub flag: Option<String>,
}

/// A set of explicitly supplied settings from one source.
#[derive(Debug, Clone)]
pub struct Layer {
    pub kind: LayerKind,
    /// Human-readable source, e.g. the config path.
    pub source: String,
    pub entries: BTreeMap<String, LayerEntry>,
}

impl Layer {
    pub fn new(kind: LayerKind, source: impl Into<String>) -> Self {
        Self {
            kind,
            source: source.into(),
            entries: BTreeMap::new(),
        }
    }

    /// Set `key` with this layer's default origin.
    pub fn set(&mut self, key: &str, value: Value) -> &mut Self {
        let origin = match self.kind {
            LayerKind::ConfigV1 | LayerKind::ConfigV2 => Origin::Config,
            LayerKind::Cli => Origin::Cli,
            LayerKind::Request => Origin::Request,
        };
        self.entries.insert(
            key.to_string(),
            LayerEntry {
                value,
                origin,
                flag: None,
            },
        );
        self
    }

    /// Set `key` from a CLI flag.
    pub fn set_flag(&mut self, key: &str, value: Value, flag: &str) -> &mut Self {
        self.entries.insert(
            key.to_string(),
            LayerEntry {
                value,
                origin: Origin::Cli,
                flag: Some(flag.to_string()),
            },
        );
        self
    }

    /// Set `key` with an explicit origin (used for TOML v1 section defaults).
    pub fn set_with_origin(&mut self, key: &str, value: Value, origin: Origin) -> &mut Self {
        self.entries.insert(
            key.to_string(),
            LayerEntry {
                value,
                origin,
                flag: None,
            },
        );
        self
    }
}

/// Everything the resolver needs.
#[derive(Debug, Clone, Default)]
pub struct ResolveInput {
    /// Metric tokens, e.g. `["cmax", "auclast"]`.
    pub metrics: Vec<String>,
    pub config: Option<Layer>,
    pub cli: Option<Layer>,
    pub request: Option<Layer>,
}

/// One effective setting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedSetting {
    pub value: Value,
    pub origin: Origin,
    /// Whether the setting has any effect under the other settings.
    pub active: bool,
    /// The value as supplied, when canonicalisation changed it (e.g. an alias).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested: Option<Value>,
}

/// Schema tag of [`ResolvedPlan`].
pub const RESOLVED_PLAN_SCHEMA: &str = "opnca-resolved-plan/v1";

/// The complete effective calculation specification, with the origin of every value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedPlan {
    pub schema_version: String,
    /// Config schema used, if a TOML config was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_schema_version: Option<u32>,
    /// Canonical metric tokens in request order.
    pub metrics: Vec<String>,
    pub settings: BTreeMap<String, ResolvedSetting>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<Notice>,
}

/// Which engine executes, with its engine-specific option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineSpec {
    Tensor { exposure: ExposureStrategy },
    Reference { mode: ReferenceTerminalMode },
}

/// Typed policies built from a [`ResolvedPlan`].
#[derive(Debug, Clone)]
pub struct EffectiveAnalysis {
    pub metrics: Vec<MetricId>,
    pub engine: EngineSpec,
    pub integration: IntegrationPolicy,
    pub terminal: TerminalSelectionPolicy,
    pub route: RoutePolicy,
    pub blq: BlqPolicy,
    /// Missingness policy for the conventional (observed-only) computation.
    pub missingness: MissingnessPolicy,
    pub censored: Option<CensoredOutputPolicy>,
    pub imputation: Option<ImputationOutputPolicy>,
    pub memory: MemoryPolicy,
}

impl EffectiveAnalysis {
    /// The engine label written into result envelopes (unchanged from the CLI).
    pub fn engine_label(&self) -> String {
        match self.engine {
            EngineSpec::Reference {
                mode: ReferenceTerminalMode::RefitEachSuffix,
            } => "reference:refit".into(),
            EngineSpec::Reference {
                mode: ReferenceTerminalMode::RollingSufficientStatistics,
            } => "reference:rolling".into(),
            EngineSpec::Tensor { exposure } => {
                if self.imputation.is_some() {
                    "tensor+multiple-imputation".into()
                } else if self.censored.is_some() {
                    "tensor+censored-lognormal".into()
                } else {
                    match exposure {
                        ExposureStrategy::Apso => "tensor+exposure-apso".into(),
                        ExposureStrategy::Blocked => "tensor+exposure-blocked".into(),
                        ExposureStrategy::Fused => "tensor".into(),
                    }
                }
            }
        }
    }
}

/// Parse and check metric tokens with the existing CLI message.
pub fn parse_metrics(tokens: &[String]) -> AppResult<Vec<MetricId>> {
    tokens
        .iter()
        .map(|token| {
            opnca_io::metric_id::parse(token)
                .filter(|&m| opnca_io::metric_id::is_supported(m))
                .ok_or_else(|| {
                    AppError::new(
                        ErrorCode::UnsupportedCapability,
                        Stage::Settings,
                        format!(
                            "unrecognized or not-yet-computed metric {token:?} \
                             (not yet computed by either engine this phase, omit it from --metrics)"
                        ),
                    )
                    .field("metrics")
                    .hint("the capabilities tool (metrics) and `opnca calculate --help` list the executable metrics")
                })
        })
        .collect()
}

fn invalid(key: &str, reason: &str, source: &str) -> AppError {
    AppError::new(
        ErrorCode::InvalidSetting,
        Stage::Settings,
        format!("invalid value for {key} ({source}): {reason}"),
    )
    .field(key)
}

fn flag_or_key(entry: &LayerEntry, key: &str) -> String {
    entry.flag.clone().unwrap_or_else(|| key.to_string())
}

fn render(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "none".into(),
        other => other.to_string(),
    }
}

/// Canonicalize every value of a layer in place, recording requested originals.
fn canonical_layer(layer: &Layer) -> AppResult<BTreeMap<String, (LayerEntry, Option<Value>)>> {
    let mut out = BTreeMap::new();
    for (key, entry) in &layer.entries {
        let spec = settings::spec(key).ok_or_else(|| {
            AppError::new(
                ErrorCode::UnknownSetting,
                Stage::Settings,
                format!("unknown setting {key:?} in {}", layer.source),
            )
            .field(key)
        })?;
        let canonical = settings::canonicalize(spec, &entry.value)
            .map_err(|reason| invalid(key, &reason, &layer.source))?;
        let requested = (canonical != entry.value
            && !(entry.value.is_number()
                && canonical.is_number()
                && entry.value.as_f64() == canonical.as_f64()))
        .then(|| entry.value.clone());
        out.insert(
            key.clone(),
            (
                LayerEntry {
                    value: canonical,
                    origin: entry.origin,
                    flag: entry.flag.clone(),
                },
                requested,
            ),
        );
    }
    Ok(out)
}

fn is_active(spec: &SettingSpec, values: &BTreeMap<String, ResolvedSetting>) -> bool {
    let get = |k: &str| {
        values
            .get(k)
            .and_then(|s| s.value.as_str().map(str::to_string))
    };
    let mi = get("missingness.policy").as_deref() == Some("multiple-imputation");
    match spec.scope {
        Scope::Always => true,
        Scope::InertV1 => false,
        Scope::ReferenceEngine => get("engine.name").as_deref() == Some("reference"),
        Scope::Censored => get("blq.analysis").as_deref() == Some("censored-lognormal") && !mi,
        Scope::Imputation => mi,
    }
}

fn inert_reason(spec: &SettingSpec) -> &'static str {
    match spec.scope {
        Scope::ReferenceEngine => "it applies only with engine.name = reference (--engine reference)",
        Scope::Censored => "it applies only with blq.analysis = censored-lognormal (--blq-policy censored-lognormal) and without multiple imputation",
        Scope::Imputation => "it applies only with missingness.policy = multiple-imputation",
        Scope::InertV1 => "no engine reads it",
        Scope::Always => "",
    }
}

/// Resolve layered settings into a [`ResolvedPlan`]. Fails on unknown, invalid,
/// conflicting, inert (outside TOML v1) or non-executable settings.
pub fn resolve(input: &ResolveInput) -> AppResult<ResolvedPlan> {
    let canonical_metrics: Vec<String> = parse_metrics(&input.metrics)?
        .into_iter()
        .map(|m| opnca_io::metric_id::token(m).to_string())
        .collect();

    let mut notices = Vec::new();
    let config = input.config.as_ref().map(canonical_layer).transpose()?;
    let cli = input.cli.as_ref().map(canonical_layer).transpose()?;
    let request = input.request.as_ref().map(canonical_layer).transpose()?;
    let config_kind = input.config.as_ref().map(|l| l.kind);
    let config_source = input
        .config
        .as_ref()
        .map(|l| l.source.clone())
        .unwrap_or_default();

    // Layer-schema checks. (TOML v1 keys are checked against the raw file by the loader,
    // which also synthesizes v1's implicit `blq.analysis`.)
    if let (Some(LayerKind::ConfigV2), Some(entries)) = (config_kind, &config) {
        for key in entries.keys() {
            if !settings::spec(key).is_some_and(|s| s.in_v2) {
                return Err(AppError::new(
                    ErrorCode::UnknownSetting,
                    Stage::Settings,
                    format!("{key} is not part of config schema_version 2 ({config_source})"),
                )
                .field(key));
            }
        }
    }
    if let Some(entries) = &request {
        for key in entries.keys() {
            if !settings::spec(key).is_some_and(|s| s.in_v2) {
                return Err(AppError::new(
                    ErrorCode::UnknownSetting,
                    Stage::Settings,
                    format!("{key} is not an accepted request setting"),
                )
                .field(key));
            }
        }
    }

    // Explicit CLI flags against the config.
    if let (Some(cli_entries), Some(config_entries)) = (&cli, &config) {
        for (key, (cli_entry, _)) in cli_entries {
            if let Some((config_entry, _)) = config_entries.get(key) {
                let flag = flag_or_key(cli_entry, key);
                if cli_entry.value == config_entry.value {
                    notices.push(Notice {
                        code: NoticeCode::RedundantFlag,
                        key: Some(key.clone()),
                        message: format!(
                            "{flag} repeats {key} = {} from {config_source}",
                            render(&config_entry.value)
                        ),
                    });
                } else {
                    let what = if config_entry.origin == Origin::ConfigV1Default {
                        format!(
                            "{key} = {} (the schema_version = 1 default)",
                            render(&config_entry.value)
                        )
                    } else {
                        format!("{key} = {}", render(&config_entry.value))
                    };
                    return Err(AppError::new(
                        ErrorCode::ConfigConflict,
                        Stage::Settings,
                        format!(
                            "{flag} {} conflicts with {config_source}, which sets {what}; \
                             remove the flag or change the config",
                            render(&cli_entry.value)
                        ),
                    )
                    .field(key.clone())
                    .hint("a config file fixes every setting it contains; flags may only fill settings it leaves unset"));
                }
            }
        }
    }

    // Merge.
    let mut values: BTreeMap<String, ResolvedSetting> = BTreeMap::new();
    for layer in [&config, &cli, &request].into_iter().flatten() {
        for (key, (entry, requested)) in layer {
            values.insert(
                key.clone(),
                ResolvedSetting {
                    value: entry.value.clone(),
                    origin: entry.origin,
                    active: true,
                    requested: requested.clone(),
                },
            );
        }
    }
    // Fixed defaults first, derived defaults second (they read fixed/explicit values).
    for spec in REGISTRY
        .iter()
        .filter(|s| matches!(s.default_rule, DefaultRule::Fixed))
    {
        values
            .entry(spec.key.to_string())
            .or_insert(ResolvedSetting {
                value: (spec.default)(),
                origin: Origin::Default,
                active: true,
                requested: None,
            });
    }
    for spec in REGISTRY {
        if values.contains_key(spec.key) {
            continue;
        }
        let value = match spec.default_rule {
            DefaultRule::Fixed => unreachable!(),
            DefaultRule::FollowsTerminalExcludeTmax => {
                values["terminal.exclude_tmax"].value.clone()
            }
            DefaultRule::ImputeBlqFromBlqAnalysis => {
                json!(values["blq.analysis"].value == json!("censored-lognormal"))
            }
        };
        values.insert(
            spec.key.to_string(),
            ResolvedSetting {
                value,
                origin: Origin::Derived,
                active: true,
                requested: None,
            },
        );
    }

    // Activity and inert checks.
    let snapshot = values.clone();
    let mut inert_cli_flags: BTreeMap<String, Vec<(String, &'static str)>> = BTreeMap::new();
    let mut active_cli_flags = std::collections::BTreeSet::new();
    let mut v1_inert_sections = std::collections::BTreeSet::new();
    for spec in REGISTRY {
        let active = is_active(spec, &snapshot);
        let setting = values.get_mut(spec.key).expect("all keys filled");
        setting.active = active;
        if active {
            if let Some((entry, _)) = cli.as_ref().and_then(|c| c.get(spec.key)) {
                active_cli_flags.insert(flag_or_key(entry, spec.key));
            }
            continue;
        }
        if let Some((entry, _)) = request.as_ref().and_then(|r| r.get(spec.key)) {
            let _ = entry;
            return Err(AppError::new(
                ErrorCode::InertSetting,
                Stage::Settings,
                format!(
                    "{} has no effect: {}; remove it",
                    spec.key,
                    inert_reason(spec)
                ),
            )
            .field(spec.key));
        }
        if let Some((entry, _)) = cli.as_ref().and_then(|c| c.get(spec.key)) {
            inert_cli_flags
                .entry(flag_or_key(entry, spec.key))
                .or_default()
                .push((spec.key.to_string(), inert_reason(spec)));
        }
        if let (Some(kind), Some((entry, _))) =
            (config_kind, config.as_ref().and_then(|c| c.get(spec.key)))
        {
            if entry.origin != Origin::Config {
                continue;
            }
            match kind {
                LayerKind::ConfigV1 => {
                    let section = spec.key.split('.').next().unwrap_or(spec.key);
                    match spec.scope {
                        Scope::Censored | Scope::Imputation => {
                            if v1_inert_sections.insert(section.to_string()) {
                                notices.push(Notice {
                                    code: NoticeCode::InertSetting,
                                    key: Some(format!("[{section}]")),
                                    message: format!(
                                        "[{section}] in {config_source} has no effect: {}",
                                        inert_reason(spec)
                                    ),
                                });
                            }
                        }
                        _ => notices.push(Notice {
                            code: NoticeCode::InertSetting,
                            key: Some(spec.key.to_string()),
                            message: format!(
                                "{} in {config_source} has no effect: {}",
                                spec.key,
                                inert_reason(spec)
                            ),
                        }),
                    }
                }
                _ => {
                    return Err(AppError::new(
                        ErrorCode::InertSetting,
                        Stage::Settings,
                        format!(
                            "{} in {config_source} has no effect: {}; remove it",
                            spec.key,
                            inert_reason(spec)
                        ),
                    )
                    .field(spec.key))
                }
            }
        }
    }
    for (flag, keys) in inert_cli_flags {
        if active_cli_flags.contains(&flag) {
            continue; // e.g. --include-observed-only feeds an active group
        }
        let (key, reason) = &keys[0];
        return Err(AppError::new(
            ErrorCode::InertSetting,
            Stage::Settings,
            format!("{flag} has no effect: {reason}; remove it"),
        )
        .field(key.clone()));
    }

    // Executable-capability checks on engine resources.
    let threads = values["engine.threads"].value.as_u64().unwrap_or(1);
    if threads != 1 {
        return Err(AppError::new(
            ErrorCode::UnsupportedCapability,
            Stage::Capabilities,
            format!("engine.threads = {threads} is not executable: opnca runs one thread per calculation"),
        )
        .field("engine.threads"));
    }

    if config_kind == Some(LayerKind::ConfigV1) {
        notices.push(Notice {
            code: NoticeCode::ConfigV1Deprecated,
            key: None,
            message: format!(
                "{config_source} uses config schema_version = 1, which keeps its legacy defaults \
                 (terminal.adjusted_r2_tolerance = 0, terminal.require_positive_lambda = false, \
                 censored.exclude_tmax = true); schema_version = 2 uses the same defaults as the CLI"
            ),
        });
    }

    let plan = ResolvedPlan {
        schema_version: RESOLVED_PLAN_SCHEMA.into(),
        config_schema_version: config_kind.map(|k| if k == LayerKind::ConfigV1 { 1 } else { 2 }),
        metrics: canonical_metrics,
        settings: values,
        notices,
    };
    // Engine/mode combinations (existing CLI messages, unchanged).
    plan.effective()?;
    Ok(plan)
}

impl ResolvedPlan {
    fn str(&self, key: &str) -> &str {
        self.settings[key].value.as_str().unwrap_or_default()
    }
    fn bool(&self, key: &str) -> bool {
        self.settings[key].value.as_bool().unwrap_or_default()
    }
    fn uint(&self, key: &str) -> u64 {
        self.settings[key].value.as_u64().unwrap_or_default()
    }
    fn opt_f64(&self, key: &str) -> Option<f64> {
        self.settings[key].value.as_f64()
    }
    /// The setting value.
    pub fn value(&self, key: &str) -> Option<&Value> {
        self.settings.get(key).map(|s| &s.value)
    }

    /// SHA-256 over the canonical JSON of the metrics and every *active* effective value.
    /// Origins, notices and inactive values do not change the computation, so they are
    /// not hashed. Independent of the existing `plan_hash`/`input_hash` contracts.
    pub fn digest(&self) -> String {
        let active: BTreeMap<&String, &Value> = self
            .settings
            .iter()
            .filter(|(_, s)| s.active)
            .map(|(k, s)| (k, &s.value))
            .collect();
        let canonical = json!({
            "schema_version": self.schema_version,
            "metrics": self.metrics,
            "settings": active,
        });
        let mut h = Sha256::new();
        h.update(canonical.to_string().as_bytes());
        format!("{:x}", h.finalize())
    }

    /// Build the typed engine policies. Fails with the CLI's existing messages for
    /// engine/mode combinations that cannot execute.
    pub fn effective(&self) -> AppResult<EffectiveAnalysis> {
        let metrics = parse_metrics(&self.metrics)?;
        let blq_rule = |key: &str| match self.str(key) {
            "exclude" => BlqSubstitution::Exclude,
            "zero" => BlqSubstitution::Zero,
            "half-lloq" => BlqSubstitution::HalfLloq,
            _ => BlqSubstitution::LloqOverSqrt2,
        };
        let multiple_imputation = self.str("missingness.policy") == "multiple-imputation";
        let censored_requested = self.str("blq.analysis") == "censored-lognormal";

        let censored = (censored_requested && !multiple_imputation).then(|| {
            let defaults = CensoredTerminalConfig::default();
            CensoredOutputPolicy {
                config: CensoredTerminalConfig {
                    optimizer: BoundedOptimizerConfig {
                        max_iterations: self.uint("censored.max_iterations") as usize,
                        ..defaults.optimizer
                    },
                    shortlist_size: self.uint("censored.shortlist_size") as usize,
                    tile_size: self.uint("censored.tile_size") as usize,
                    min_observed: self.uint("censored.min_observed") as usize,
                    exclude_tmax: self.bool("censored.exclude_tmax"),
                    require_negative_ols_slope: self.bool("censored.require_negative_ols_slope"),
                    criterion: match self.str("censored.criterion") {
                        "aic" => LikelihoodCriterion::Aic,
                        "aicc" => LikelihoodCriterion::Aicc,
                        _ => LikelihoodCriterion::Bic,
                    },
                },
                include_observed_only: self.bool("censored.include_observed_only"),
            }
        });
        let imputation = multiple_imputation.then(|| {
            let defaults = MultipleImputationConfig::default();
            ImputationOutputPolicy {
                config: MultipleImputationConfig {
                    replicates: self.uint("imputation.replicates") as usize,
                    seed: self.uint("imputation.seed"),
                    replicate_tile_size: self.uint("imputation.replicate_tile_size") as usize,
                    sensitivity_shifts: self.settings["imputation.sensitivity_shifts"]
                        .value
                        .as_array()
                        .map(|a| a.iter().filter_map(Value::as_f64).collect())
                        .unwrap_or_default(),
                    optimizer: BoundedOptimizerConfig {
                        max_iterations: self.uint("imputation.max_iterations") as usize,
                        ..defaults.optimizer
                    },
                },
                include_observed_only: self.bool("imputation.include_observed_only"),
                impute_blq: self.bool("imputation.impute_blq"),
            }
        });

        let engine = match self.str("engine.name") {
            "reference" => EngineSpec::Reference {
                mode: match self.str("engine.reference_terminal") {
                    "refit" => ReferenceTerminalMode::RefitEachSuffix,
                    _ => ReferenceTerminalMode::RollingSufficientStatistics,
                },
            },
            _ => EngineSpec::Tensor {
                exposure: match self.str("engine.exposure") {
                    "apso" => ExposureStrategy::Apso,
                    "blocked" => ExposureStrategy::Blocked,
                    _ => ExposureStrategy::Fused,
                },
            },
        };

        if (censored.is_some() || imputation.is_some())
            && matches!(engine, EngineSpec::Reference { .. })
        {
            return Err(AppError::new(
                ErrorCode::UnsupportedCapability,
                Stage::Capabilities,
                "censored-lognormal and multiple-imputation analyses are tensor production modes; use --engine tensor (reference model fits remain validation controls)",
            )
            .field("engine.name"));
        }
        let exposure_token = self.str("engine.exposure");
        if exposure_token != "fused" {
            if matches!(engine, EngineSpec::Reference { .. }) {
                return Err(AppError::new(
                    ErrorCode::UnsupportedCapability,
                    Stage::Capabilities,
                    format!(
                        "--exposure-engine {exposure_token} only applies to --engine tensor (the reference engine has its own independent exposure implementation)"
                    ),
                )
                .field("engine.exposure"));
            }
            if censored.is_some() || imputation.is_some() {
                return Err(AppError::new(
                    ErrorCode::UnsupportedCapability,
                    Stage::Capabilities,
                    format!(
                        "--exposure-engine {exposure_token} is not yet wired into the censored-lognormal or multiple-imputation gather paths; use --exposure-engine fused (the default) with these modes"
                    ),
                )
                .field("engine.exposure"));
            }
        }

        let max_memory_bytes = self
            .opt_f64("memory.max_memory_mb")
            .map(|mb| (mb * 1024.0 * 1024.0) as usize);

        Ok(EffectiveAnalysis {
            metrics,
            engine,
            integration: IntegrationPolicy {
                method: match self.str("integration.method") {
                    "linear" => IntegrationMethod::Linear,
                    "log-down" => IntegrationMethod::LogDown,
                    _ => IntegrationMethod::LinearUpLogDown,
                },
                bridge_missing: self.bool("integration.bridge_missing"),
                actual_time_required: self.bool("integration.actual_time_required"),
                aumc_linear_rule: match self.str("integration.aumc_linear_rule") {
                    "exact-piecewise-linear" => AumcLinearRule::ExactPiecewiseLinear,
                    _ => AumcLinearRule::TrapezoidOnMoment,
                },
                iv_bolus_c0: match self.str("integration.iv_bolus_c0") {
                    "none" => IvBolusC0Policy::None,
                    _ => IvBolusC0Policy::BackExtrapolate,
                },
            },
            terminal: TerminalSelectionPolicy {
                min_points: self.uint("terminal.min_points") as usize,
                adjusted_r2_tolerance: self
                    .opt_f64("terminal.adjusted_r2_tolerance")
                    .unwrap_or(0.0),
                exclude_tmax: self.bool("terminal.exclude_tmax"),
                require_positive_lambda: self.bool("terminal.require_positive_lambda"),
                min_adjusted_r2: self.opt_f64("terminal.min_adjusted_r2"),
                min_half_life_span: self.opt_f64("terminal.min_half_life_span"),
                max_auc_extrapolated_pct: self.opt_f64("terminal.max_auc_extrapolated_pct"),
                estimator: TerminalEstimator::Ols,
                compatibility: match self.str("terminal.compatibility") {
                    "sign-first" => CompatibilityMode::SignFirst,
                    _ => CompatibilityMode::Pknca,
                },
            },
            route: RoutePolicy {
                require_identifiable_systemic_volume: self
                    .bool("route.require_identifiable_systemic_volume"),
            },
            blq: BlqPolicy {
                predose: blq_rule("blq.predose"),
                postdose: blq_rule("blq.postdose"),
                terminal: blq_rule("blq.terminal"),
            },
            missingness: match self.str("missingness.policy") {
                "exclude-no-bridge" => MissingnessPolicy::ExcludeNoBridge,
                // Multiple imputation keeps the bridged observed-only comparator.
                _ => MissingnessPolicy::ExcludeAndBridge,
            },
            censored,
            imputation,
            memory: MemoryPolicy {
                max_memory_bytes,
                profile_chunk_size: self.settings["memory.chunk_size"]
                    .value
                    .as_u64()
                    .map(|n| n as usize),
            },
        })
    }

    /// Notices rendered for a terminal, one line each (`note: …`).
    pub fn notice_lines(&self) -> Vec<String> {
        self.notices
            .iter()
            .map(|n| format!("note: {}", n.message))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics() -> Vec<String> {
        vec!["cmax".into(), "lambda_z".into()]
    }

    #[test]
    fn defaults_match_cli_defaults() {
        let plan = resolve(&ResolveInput {
            metrics: metrics(),
            ..Default::default()
        })
        .unwrap();
        let e = plan.effective().unwrap();
        assert_eq!(e.terminal.adjusted_r2_tolerance, 1e-4);
        assert!(e.terminal.require_positive_lambda);
        assert!(!e.terminal.exclude_tmax);
        assert_eq!(e.memory.max_memory_bytes, Some(512 * 1024 * 1024));
        assert!(e.censored.is_none() && e.imputation.is_none());
        assert_eq!(e.engine_label(), "tensor");
        assert!(plan
            .settings
            .values()
            .all(|s| matches!(s.origin, Origin::Default | Origin::Derived)));
    }

    #[test]
    fn request_inert_setting_is_rejected() {
        let mut req = Layer::new(LayerKind::Request, "request");
        req.set("censored.shortlist_size", json!(6));
        let err = resolve(&ResolveInput {
            metrics: metrics(),
            request: Some(req),
            ..Default::default()
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InertSetting);
    }

    #[test]
    fn cli_conflict_with_config_is_rejected_and_repeat_is_noted() {
        let mut cfg = Layer::new(LayerKind::ConfigV2, "a.toml");
        cfg.set("integration.method", json!("linear"));
        let mut cli = Layer::new(LayerKind::Cli, "command line");
        cli.set_flag("integration.method", json!("log-down"), "--integration");
        let err = resolve(&ResolveInput {
            metrics: metrics(),
            config: Some(cfg.clone()),
            cli: Some(cli),
            ..Default::default()
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::ConfigConflict);

        let mut cli = Layer::new(LayerKind::Cli, "command line");
        cli.set_flag("integration.method", json!("linear"), "--integration");
        let plan = resolve(&ResolveInput {
            metrics: metrics(),
            config: Some(cfg),
            cli: Some(cli),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(plan.notices[0].code, NoticeCode::RedundantFlag);
    }

    #[test]
    fn digest_ignores_origin_and_inactive_values() {
        let plain = resolve(&ResolveInput {
            metrics: metrics(),
            ..Default::default()
        })
        .unwrap();
        let mut req = Layer::new(LayerKind::Request, "request");
        req.set("integration.method", json!("linear-up-log-down"));
        let explicit = resolve(&ResolveInput {
            metrics: metrics(),
            request: Some(req),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(plain.digest(), explicit.digest());
        let mut req = Layer::new(LayerKind::Request, "request");
        req.set("integration.method", json!("linear"));
        let changed = resolve(&ResolveInput {
            metrics: metrics(),
            request: Some(req),
            ..Default::default()
        })
        .unwrap();
        assert_ne!(plain.digest(), changed.digest());
    }

    #[test]
    fn threads_other_than_one_are_not_executable() {
        let mut req = Layer::new(LayerKind::Request, "request");
        req.set("engine.threads", json!(4));
        let err = resolve(&ResolveInput {
            metrics: metrics(),
            request: Some(req),
            ..Default::default()
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::UnsupportedCapability);
    }

    #[test]
    fn censored_exclude_tmax_follows_terminal_by_default() {
        let mut req = Layer::new(LayerKind::Request, "request");
        req.set("blq.analysis", json!("censored-lognormal"));
        req.set("terminal.exclude_tmax", json!(true));
        let plan = resolve(&ResolveInput {
            metrics: metrics(),
            request: Some(req),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            plan.settings["censored.exclude_tmax"].origin,
            Origin::Derived
        );
        assert!(
            plan.effective()
                .unwrap()
                .censored
                .unwrap()
                .config
                .exclude_tmax
        );
    }
}
