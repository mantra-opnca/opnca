//! Argument definitions (spec §13.2-13.4). Flag names match the spec's own CLI
//! examples where the underlying policy is wired to an engine. Phase 7 adds
//! conventional deterministic BLQ and bridge/no-bridge controls. Phase 8 adds an
//! explicit censored-lognormal terminal mode. Phase 9 adds occasion-lognormal
//! multiple imputation with retained replicate and MNAR sensitivity axes.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Shown at the end of `opnca --help`.
const RESEARCH_USE_NOTICE: &str = "\
RESEARCH USE ONLY: opnca is a research tool. It has not been validated for clinical,
diagnostic, or regulatory use. Its internal validation covers a selection of synthetic
cases, so verifying that results are accurate and suitable for your application is your
responsibility. Provided \"as is\", without warranty (see the licence).";

#[derive(Parser)]
#[command(
    name = "opnca",
    version,
    about = "Tensor-native pharmacokinetic NCA (research use only)",
    after_help = RESEARCH_USE_NOTICE
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum Command {
    Calculate(CalculateArgs),
    /// Export the aligned analysis tensors (concentration, times, observation-state
    /// masks) as a NumPy `.npz` plus a JSON manifest, without calculating metrics
    Tensors(TensorsArgs),
    Validate(ValidateArgs),
    Benchmark(BenchmarkArgs),
    Explain(ExplainArgs),
    Bundle(BundleArgs),
    /// Clinical bioequivalence and comparative bioavailability decision analysis
    #[command(alias = "be", alias = "stats")]
    Bioequivalence(BioequivalenceArgs),
    /// Multi-tiered point, trajectory, metric, and crossover outlier screening
    Outliers(OutlierArgs),
    /// Bayesian cohort morphometry, Riemannian geodesic flows, and latent shape manifolds
    #[command(alias = "morph")]
    Morphometry(MorphometryArgs),
    /// Concentration-QTc (C-QT) modeling: Garnett white-paper LME, joint active/placebo
    /// model, rate-correction sensitivity, diagnostics, and assay sensitivity
    #[command(alias = "qtc")]
    Cqt(CqtArgs),
    /// Dose proportionality: Gough/Smith/Hummel power model, curvature/ANOVA, lack-of-fit
    #[command(alias = "dp")]
    DoseProportionality(DoseProportionalityArgs),
    /// Metabolite-to-parent exposure ratios (MPR), MIST disproportionate-metabolite
    /// screening, flip-flop kinetics, and linear/saturable unbound (fu) exposure
    #[command(alias = "metab")]
    Metabolite(MetaboliteArgs),
    /// Information-geometric Fisher Information Matrix (FIM) diagnostics, compositional
    /// structural base model identification, and cohort IIV screening
    #[command(alias = "compartmental", alias = "base-model", alias = "fim-analysis")]
    Fim(FimArgs),
    /// Proposes optimal sampling times from prior PK expectations (CL/V/ka scaled from
    /// preclinical/IVIVE), an explicit sample-count constraint, and exposure-metric weights
    #[command(alias = "design", alias = "optimal-sampling")]
    SamplingDesign(SamplingDesignArgs),
    /// Record a scientific review decision on an MCP/workspace plan (interactive
    /// terminal only), or show its signoff status
    Review(ReviewArgs),
    /// Maintain the curated evidence corpus: list, review claims, publish and verify bundles
    Evidence(EvidenceArgs),
    /// Verify an exported run bundle (digests, bindings and offline replay)
    Run(RunArgs),
    /// Serve the opnca Model Context Protocol server over stdio (feature `mcp`)
    #[cfg(feature = "mcp")]
    Mcp(opnca_mcp::ServerArgs),
    /// Execute one queued run (started by `opnca mcp`; not for direct use)
    #[cfg(feature = "mcp")]
    #[command(hide = true)]
    McpWorker(opnca_mcp::WorkerArgs),
}

#[derive(Args)]
pub struct ReviewArgs {
    #[command(subcommand)]
    pub action: ReviewAction,
}

#[derive(Subcommand)]
pub enum ReviewAction {
    /// Approve a plan (requires an interactive terminal and confirmation)
    Approve(ReviewDecisionArgs),
    /// Reject a plan (requires an interactive terminal and confirmation)
    Reject(ReviewDecisionArgs),
    /// Show a plan's review requests, decisions and signoff status
    Status(ReviewStatusArgs),
}

#[derive(Args)]
pub struct ReviewDecisionArgs {
    /// Workspace root used by the MCP server
    #[arg(long)]
    pub workspace: PathBuf,
    /// Plan handle (pl_...)
    #[arg(long)]
    pub plan: String,
    /// What was reviewed and why (required)
    #[arg(long)]
    pub note: String,
}

#[derive(Args)]
pub struct ReviewStatusArgs {
    #[arg(long)]
    pub workspace: PathBuf,
    #[arg(long)]
    pub plan: String,
}

#[derive(Args)]
pub struct EvidenceArgs {
    #[command(subcommand)]
    pub action: EvidenceAction,
}

#[derive(Subcommand)]
pub enum EvidenceAction {
    /// List claims with their review state
    List(EvidenceListArgs),
    /// Record a review decision on a claim (interactive terminal only)
    Review(EvidenceReviewArgs),
    /// Publish an immutable bundle manifest of the corpus
    Publish(EvidencePublishArgs),
    /// Verify the corpus against a published bundle (or print its current digest)
    Verify(EvidenceVerifyArgs),
}

#[derive(Args)]
pub struct EvidenceListArgs {
    /// Only claims in this review state
    #[arg(long)]
    pub state: Option<String>,
    /// Corpus directory (default: the source corpus of this build)
    #[arg(long)]
    pub corpus: Option<PathBuf>,
}

#[derive(Args)]
pub struct EvidenceReviewArgs {
    /// Claim id
    #[arg(long)]
    pub claim: String,
    /// Decision: reviewed, withdrawn or superseded
    #[arg(long, value_parser = ["reviewed", "withdrawn", "superseded"])]
    pub state: String,
    /// Reviewer name
    #[arg(long)]
    pub reviewer: String,
    /// Review note (what was checked)
    #[arg(long)]
    pub note: String,
    /// Review date (YYYY-MM-DD, default today)
    #[arg(long)]
    pub date: Option<String>,
    #[arg(long)]
    pub corpus: Option<PathBuf>,
}

#[derive(Args)]
pub struct EvidencePublishArgs {
    /// Bundle version (e.g. 2026.11.0)
    #[arg(long)]
    pub version: String,
    /// Publication date (YYYY-MM-DD, default today)
    #[arg(long)]
    pub date: Option<String>,
    #[arg(long)]
    pub corpus: Option<PathBuf>,
}

#[derive(Args)]
pub struct EvidenceVerifyArgs {
    /// Bundle version to verify against (default: print the current digest)
    #[arg(long)]
    pub version: Option<String>,
    #[arg(long)]
    pub corpus: Option<PathBuf>,
}

#[derive(Args)]
pub struct RunArgs {
    #[command(subcommand)]
    pub action: RunAction,
}

#[derive(Subcommand)]
pub enum RunAction {
    /// Verify a run bundle exported by `export_run`
    Verify(RunVerifyArgs),
}

#[derive(Args)]
pub struct RunVerifyArgs {
    /// Bundle directory
    pub bundle: PathBuf,
    /// Skip the offline replay (digest and binding checks only)
    #[arg(long)]
    pub no_replay: bool,
    /// Relative tolerance for replayed values
    #[arg(long, default_value_t = 1e-12)]
    pub tolerance: f64,
    /// Output format
    #[arg(long, default_value = "text", value_parser = ["text", "json"])]
    pub format: String,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum EngineChoice {
    Tensor,
    Reference,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum ReferenceTerminalChoice {
    Refit,
    Rolling,
}

/// Which computation strategy the tensor engine uses for exposure metrics
/// (Cmax/Tmax/Cmin/Tmin/AUC-last/AUMC-last). `apso` reduces each profile
/// through the Associative Pharmacokinetic Summary Operators algebra
/// (issue #12) instead of the default fused batch kernel; see
/// docs/guide/14_associative_operators.md for the measured comparison.
/// Only applies with `--engine tensor`, and is not yet wired into the
/// censored-lognormal or multiple-imputation gather paths.
#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum ExposureEngineChoice {
    Fused,
    Apso,
    /// The fused kernel on a blocked layout (eight profiles per block).
    Blocked,
}

/// Which analysis-tensor snapshot(s) `opnca tensors` exports.
#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum TensorStageChoice {
    /// As parsed and aligned, before BLQ/missingness policy.
    Input,
    /// The exact batch after deterministic BLQ/missingness policy, plus effective masks.
    Prepared,
    /// Both, as separate snapshots; the input state is never overwritten.
    Both,
}

#[derive(Parser)]
pub struct TensorsArgs {
    #[arg(long)]
    pub input: PathBuf,
    /// Output `.npz` path; the JSON manifest is written beside it as `<stem>.manifest.json`.
    #[arg(long, default_value = "analysis-tensors.npz")]
    pub output: PathBuf,
    #[arg(long, value_enum, default_value = "both")]
    pub stage: TensorStageChoice,
    /// Export only these fields (e.g. `concentration,usable`). Unselected tensors are
    /// never copied. Default: every field available at the chosen stage(s).
    #[arg(long, value_delimiter = ',')]
    pub fields: Option<Vec<String>>,
    /// Engine used to prepare the `prepared` stage. Both must give identical masks and values.
    #[arg(long, value_enum, default_value = "tensor")]
    pub engine: EngineChoice,
    /// TOML analysis config; only its `[blq]` and `[missingness]` sections are used.
    #[arg(long, conflicts_with_all = ["blq_predose", "blq_postdose", "blq_terminal", "missingness"])]
    pub config: Option<PathBuf>,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long)]
    pub nominal_time_col: Option<String>,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long)]
    pub lloq_col: Option<String>,
    #[arg(long)]
    pub blq_col: Option<String>,
    #[arg(long)]
    pub missing_col: Option<String>,
    #[arg(long)]
    pub excluded_col: Option<String>,
    /// Grouping column (repeatable): profile metadata such as cohort, arm or dose,
    /// recorded in the manifest beside the profile coordinate. Must be constant within
    /// each profile; never part of any tensor.
    #[arg(long = "group-col", value_name = "COLUMN")]
    pub group_cols: Vec<String>,
    #[command(flatten)]
    pub units: UnitOptions,
    #[arg(long, value_enum, default_value = "zero")]
    pub blq_predose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_postdose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_terminal: BlqChoice,
    #[arg(
        long = "missing-policy",
        visible_alias = "missingness",
        value_enum,
        default_value = "exclude-and-bridge"
    )]
    pub missingness: MissingnessChoice,
}

#[derive(Parser)]
pub struct CalculateArgs {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long)]
    pub nominal_time_col: Option<String>,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long)]
    pub lloq_col: Option<String>,
    #[arg(long)]
    pub blq_col: Option<String>,
    #[arg(long)]
    pub missing_col: Option<String>,
    #[arg(long)]
    pub excluded_col: Option<String>,
    /// Column holding the per-row dosing interval (tau); enables steady-state metrics.
    /// Each profile is taken to be one dosing interval, with time measured from its dose.
    #[arg(long, conflicts_with = "tau")]
    pub interval_col: Option<String>,
    /// Scalar dosing interval (tau) applied to every profile; enables steady-state metrics.
    #[arg(long)]
    pub tau: Option<f64>,
    /// Grouping column (repeatable, e.g. `--group-col COHORT --group-col ARM`): profile
    /// metadata carried into the results after `profile_id` and used by
    /// `--group-summary`. Each value must be constant within a profile; a blank or `NA`
    /// value is kept as its own (missing) group. Grouping never changes an estimate.
    #[arg(long = "group-col", value_name = "COLUMN")]
    pub group_cols: Vec<String>,
    #[command(flatten)]
    pub units: UnitOptions,

    #[arg(long, value_enum, default_value = "conventional")]
    pub blq_policy: BlqAnalysisChoice,

    #[arg(long, value_enum, default_value = "zero")]
    pub blq_predose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_postdose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_terminal: BlqChoice,
    #[arg(
        long = "missing-policy",
        visible_alias = "missingness",
        value_enum,
        default_value = "exclude-and-bridge"
    )]
    pub missingness: MissingnessChoice,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub include_observed_only: bool,
    #[arg(long, default_value_t = 4)]
    pub censored_shortlist_size: usize,
    #[arg(long, default_value_t = 2)]
    pub censored_tile_size: usize,
    #[arg(long, default_value_t = 3)]
    pub censored_min_observed: usize,
    #[arg(long, value_enum, default_value = "bic")]
    pub censored_criterion: LikelihoodCriterionChoice,
    #[arg(long, default_value_t = 100)]
    pub censored_max_iterations: usize,

    #[arg(long, default_value_t = 50)]
    pub imputation_replicates: usize,
    #[arg(long, default_value_t = 20_260_824)]
    pub imputation_seed: u64,
    #[arg(long, default_value_t = 8)]
    pub imputation_tile_size: usize,
    #[arg(long, value_delimiter = ',', default_value = "0")]
    pub imputation_sensitivity_shifts: Vec<f64>,
    #[arg(long, default_value_t = 100)]
    pub imputation_max_iterations: usize,

    #[arg(long, value_enum, default_value = "tensor")]
    pub engine: EngineChoice,
    #[arg(long, value_enum, default_value = "rolling")]
    pub reference_terminal: ReferenceTerminalChoice,
    #[arg(long, value_enum, default_value = "fused")]
    pub exposure_engine: ExposureEngineChoice,

    #[arg(long, value_enum, default_value = "linear-up-log-down")]
    pub integration: IntegrationChoice,
    /// Linear-segment AUMC formula: `trapezoid-on-moment` (trapezoid applied to the
    /// sampled t*C points, the Phoenix WinNonlin / PKNCA convention; default) or
    /// `exact-piecewise-linear` (exact integral of t*C(t) for linearly interpolated C).
    /// Log-integrated segments are unaffected.
    #[arg(long, value_enum, default_value = "trapezoid-on-moment")]
    pub aumc_linear_rule: AumcLinearRuleChoice,
    /// IV-bolus profiles whose first sample is after the dose time (no `t = 0` row):
    /// `back-extrapolate` (default) adds the dose-time-to-first-sample area from a
    /// log-linear `C0` back-extrapolated from the first two samples and flags the profile
    /// `c0_back_extrapolated`; `none` integrates from the first sample only and flags it
    /// `leading_area_missing`.
    #[arg(long, value_enum, default_value = "back-extrapolate")]
    pub iv_bolus_c0: IvBolusC0Choice,

    #[arg(long, value_delimiter = ',', required = true)]
    pub metrics: Vec<String>,

    #[arg(long, default_value_t = 3)]
    pub terminal_min_points: usize,
    #[arg(long, default_value_t = 1e-4)]
    pub terminal_adjusted_r2_tolerance: f64,
    #[arg(long, default_value_t = false)]
    pub terminal_exclude_tmax: bool,
    #[arg(long, default_value_t = true)]
    pub terminal_require_positive_lambda: bool,
    #[arg(long)]
    pub terminal_min_r2_adjusted: Option<f64>,
    #[arg(long)]
    pub terminal_min_half_life_span: Option<f64>,
    #[arg(long)]
    pub terminal_max_auc_extrapolated_pct: Option<f64>,
    #[arg(long, value_enum, default_value = "pknca")]
    pub terminal_compatibility: CompatibilityChoice,

    #[arg(long, default_value_t = true)]
    pub route_require_identifiable_systemic_volume: bool,

    /// Maximum working memory target in megabytes (default: 512; pass <= 0 or inf for unlimited).
    #[arg(long)]
    pub max_memory_mb: Option<f64>,
    /// Explicit profile chunk size override.
    #[arg(long)]
    pub chunk_size: Option<usize>,

    #[arg(long)]
    pub config: Option<PathBuf>,

    #[arg(long)]
    pub output: PathBuf,
    #[arg(long)]
    pub format: Option<String>,
    #[arg(long)]
    pub diagnostics: Option<PathBuf>,
    /// Write descriptive statistics of every metric by the full tuple of `--group-col`
    /// values (one overall group without them) to this `.csv` or `.json` file. Each
    /// estimand, imputation sensitivity variant and unit is summarised separately;
    /// only `ok` results contribute and every other status is counted.
    #[arg(long, value_name = "PATH")]
    pub group_summary: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum IntegrationChoice {
    Linear,
    LogDown,
    LinearUpLogDown,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum AumcLinearRuleChoice {
    TrapezoidOnMoment,
    ExactPiecewiseLinear,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum IvBolusC0Choice {
    BackExtrapolate,
    None,
}

impl IvBolusC0Choice {
    pub fn to_policy(self) -> opnca_policy::IvBolusC0Policy {
        match self {
            Self::BackExtrapolate => opnca_policy::IvBolusC0Policy::BackExtrapolate,
            Self::None => opnca_policy::IvBolusC0Policy::None,
        }
    }
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum CompatibilityChoice {
    Pknca,
    SignFirst,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum BlqChoice {
    Exclude,
    Zero,
    HalfLloq,
    LloqOverSqrt2,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum MissingnessChoice {
    ExcludeAndBridge,
    ExcludeNoBridge,
    MultipleImputation,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum BlqAnalysisChoice {
    Conventional,
    CensoredLognormal,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
#[value(rename_all = "kebab-case")]
pub enum LikelihoodCriterionChoice {
    Aic,
    Aicc,
    Bic,
}

#[derive(Parser)]
pub struct ValidateArgs {
    #[arg(long)]
    pub fixtures: Option<PathBuf>,
    #[arg(long)]
    pub report: Option<PathBuf>,
    /// Run Phase 8's deterministic assay-censoring simulation assessment.
    #[arg(long, default_value_t = false)]
    pub censoring_simulation: bool,
    #[arg(long, default_value_t = 256)]
    pub simulation_replicates: usize,
    #[arg(long, default_value_t = 20_260_824)]
    pub simulation_seed: u64,
    #[arg(long)]
    pub censoring_report: Option<PathBuf>,
    /// Run Phase 9's deterministic missing-data robustness assessment.
    #[arg(long, default_value_t = false)]
    pub imputation_simulation: bool,
    #[arg(long, default_value_t = 256)]
    pub imputation_simulation_profiles: usize,
    #[arg(long, default_value_t = 32)]
    pub imputation_simulation_replicates: usize,
    #[arg(long, default_value_t = 20_260_824)]
    pub imputation_simulation_seed: u64,
    #[arg(long)]
    pub imputation_report: Option<PathBuf>,
    /// Run issue #31's deterministic Cohort Morphometry MCMC calibration/coverage assessment.
    #[arg(long, default_value_t = false)]
    pub morphometry_simulation: bool,
    #[arg(long, default_value_t = 48)]
    pub morphometry_simulation_cohort_size: usize,
    #[arg(long, default_value_t = 500)]
    pub morphometry_simulation_draws: usize,
    #[arg(long, default_value_t = 20_260_828)]
    pub morphometry_simulation_seed: u64,
    #[arg(long)]
    pub morphometry_report: Option<PathBuf>,
    /// Run the deterministic sampling-design self-simulation NCA-recovery
    /// calibration study (optimized vs. naive evenly-spaced designs).
    #[arg(long, default_value_t = false)]
    pub sampling_design_simulation: bool,
    #[arg(long, default_value_t = 200)]
    pub sampling_design_simulation_replicates: usize,
    #[arg(long, value_delimiter = ',', default_value = "4,6,8")]
    pub sampling_design_simulation_n_samples: Vec<usize>,
    #[arg(long, default_value_t = 20_260_904)]
    pub sampling_design_simulation_seed: u64,
    #[arg(long)]
    pub sampling_design_report: Option<PathBuf>,
}

#[derive(Parser)]
pub struct BenchmarkArgs {
    #[arg(long, value_delimiter = ',', default_value = "tensor,reference")]
    pub engines: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "refit,rolling")]
    pub reference_terminal: Vec<String>,
    #[arg(long, default_value_t = 1)]
    pub threads: usize,
    #[arg(long, value_delimiter = ',', default_value = "32,128")]
    pub profiles: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "12,24")]
    pub samples: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "terminal")]
    pub suite: Vec<String>,
    #[arg(long)]
    pub report: Option<PathBuf>,
    #[arg(long, default_value_t = 10)]
    pub iterations: usize,
}

#[derive(Parser)]
pub struct ExplainArgs {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long)]
    pub profile: String,
    #[arg(long, default_value = "lambda_z")]
    pub metric: String,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "candidate-table,selection-rules,quality-flags"
    )]
    pub show: Vec<String>,
    /// Output format: `text` (default) or `json`.
    #[arg(long, default_value = "text", value_parser = ["text", "json"])]
    pub format: String,
    #[command(flatten)]
    pub units: UnitOptions,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long)]
    pub nominal_time_col: Option<String>,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long)]
    pub lloq_col: Option<String>,
    #[arg(long)]
    pub blq_col: Option<String>,
    #[arg(long)]
    pub missing_col: Option<String>,
    #[arg(long)]
    pub excluded_col: Option<String>,
    #[arg(long, value_enum, default_value = "zero")]
    pub blq_predose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_postdose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_terminal: BlqChoice,
    #[arg(
        long = "missing-policy",
        visible_alias = "missingness",
        value_enum,
        default_value = "exclude-and-bridge"
    )]
    pub missingness: MissingnessChoice,
    #[arg(long, value_enum, default_value = "linear-up-log-down")]
    pub integration: IntegrationChoice,
    #[arg(long, value_enum, default_value = "rolling")]
    pub reference_terminal: ReferenceTerminalChoice,
    #[arg(long, default_value_t = 3)]
    pub terminal_min_points: usize,
    #[arg(long, default_value_t = 1e-4)]
    pub terminal_adjusted_r2_tolerance: f64,
    #[arg(long, default_value_t = false)]
    pub terminal_exclude_tmax: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub terminal_require_positive_lambda: bool,
    #[arg(long)]
    pub terminal_min_r2_adjusted: Option<f64>,
    #[arg(long)]
    pub terminal_min_half_life_span: Option<f64>,
    #[arg(long)]
    pub terminal_max_auc_extrapolated_pct: Option<f64>,
    #[arg(long, value_enum, default_value = "pknca")]
    pub terminal_compatibility: CompatibilityChoice,
}

#[derive(Parser)]
pub struct BundleArgs {
    /// Path to write the generated reproducibility manifest (defaults to reproducibility/bundle_manifest.json).
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Verify all fixture checksums and plan hashes in the manifest against workspace files.
    #[arg(long, default_value_t = false)]
    pub verify: bool,
    /// Path to an existing manifest to verify (defaults to reproducibility/bundle_manifest.json).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum CrossoverDesignChoice {
    #[value(name = "two-by-two", alias = "2x2")]
    TwoByTwo,
    #[value(name = "replicated-two-by-four", alias = "2x4")]
    ReplicatedTwoByFour,
    #[value(name = "parallel")]
    Parallel,
    #[value(name = "williams-four-by-four", alias = "williams")]
    WilliamsFourByFour,
}

impl From<CrossoverDesignChoice> for opnca_types::CrossoverDesignType {
    fn from(c: CrossoverDesignChoice) -> Self {
        match c {
            CrossoverDesignChoice::TwoByTwo => opnca_types::CrossoverDesignType::TwoByTwo,
            CrossoverDesignChoice::ReplicatedTwoByFour => {
                opnca_types::CrossoverDesignType::ReplicatedTwoByFour
            }
            CrossoverDesignChoice::Parallel => opnca_types::CrossoverDesignType::Parallel,
            CrossoverDesignChoice::WilliamsFourByFour => {
                opnca_types::CrossoverDesignType::WilliamsFourByFour
            }
        }
    }
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum OutlierScaleChoice {
    Identity,
    Log,
}

impl From<OutlierScaleChoice> for opnca_types::OutlierScale {
    fn from(choice: OutlierScaleChoice) -> Self {
        match choice {
            OutlierScaleChoice::Identity => opnca_types::OutlierScale::Identity,
            OutlierScaleChoice::Log => opnca_types::OutlierScale::Log,
        }
    }
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum OutputFormatChoice {
    Table,
    Csv,
    Json,
}

// Plain comments on purpose: a doc comment on a flattened `Args` struct would replace the
// `about` text of every command that flattens it.
// Caller-declared unit labels for the direct CSV path (`calculate`, `tensors`, `explain`).
//
// The labels are display/provenance metadata only: opnca does not parse, convert or
// check them, never infers them from column names or values, and never rescales an input.
// Supply every value of a role in one consistent unit; clearance, volume and dose-normalised
// metrics are only dimensionally meaningful when the dose and concentration conventions are
// compatible. Units are input metadata, not a scientific setting: they change `input_hash`
// but never an estimate or `plan_hash`.
#[derive(Args, Debug, Clone)]
pub struct UnitOptions {
    /// Label for concentration values (free text, e.g. `ng/mL`, `µg/L`, `nmol/L`). Labels only;
    /// the values are not converted.
    #[arg(
        long = "concentration-unit",
        value_name = "LABEL",
        default_value = opnca_types::DEFAULT_CONCENTRATION_UNIT
    )]
    pub concentration_unit: String,
    /// Label for time values (free text, e.g. `h`, `min`, `day`). Labels only.
    #[arg(
        long = "time-unit",
        value_name = "LABEL",
        default_value = opnca_types::DEFAULT_TIME_UNIT
    )]
    pub time_unit: String,
    /// Label for dose values (free text, e.g. `mg`, `µg`, `mg/kg`). Labels only.
    #[arg(
        long = "dose-unit",
        value_name = "LABEL",
        default_value = opnca_types::DEFAULT_DOSE_UNIT
    )]
    pub dose_unit: String,
}

impl UnitOptions {
    /// Validate the three labels with the shared rule (`opnca_types::validate_unit_label`)
    /// and build the specification, naming the offending flag on failure.
    pub fn to_spec(&self) -> Result<opnca_types::UnitSpecification, String> {
        let check = |flag: &str, label: &str| {
            opnca_types::validate_unit_label(label).map_err(|reason| {
                format!(
                    "{flag}: the unit label {reason}. Unit labels are free text shown next to \
                     results (for example `ng/mL`, `µg/L`, `h`, `day`, `mg/kg`); they are not \
                     parsed or converted"
                )
            })
        };
        Ok(opnca_types::UnitSpecification {
            concentration: check("--concentration-unit", &self.concentration_unit)?,
            time: check("--time-unit", &self.time_unit)?,
            dose: check("--dose-unit", &self.dose_unit)?,
        })
    }
}

/// Exposure-calculation policy shared by the analyses that consume per-profile exposure
/// (`bioequivalence`, `outliers`): the integration rule plus conventional BLQ and
/// missingness handling, with the same defaults as `calculate`.
#[derive(Args, Debug, Clone)]
pub struct ExposureOptions {
    /// AUC integration rule: `linear`, `linear-up-log-down`, or the pure `log-down` rule (log
    /// on every positive, unequal segment, rising ones included), as in `calculate`.
    #[arg(long, value_enum, default_value = "linear-up-log-down")]
    pub integration: IntegrationChoice,
    /// IV-bolus profiles without a dose-time sample: `back-extrapolate` or `none`, as in
    /// `calculate`.
    #[arg(long, value_enum, default_value = "back-extrapolate")]
    pub iv_bolus_c0: IvBolusC0Choice,
    #[arg(long, value_enum, default_value = "zero")]
    pub blq_predose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_postdose: BlqChoice,
    #[arg(long, value_enum, default_value = "exclude")]
    pub blq_terminal: BlqChoice,
    #[arg(
        long = "missing-policy",
        visible_alias = "missingness",
        value_enum,
        default_value = "exclude-and-bridge"
    )]
    pub missingness: MissingnessChoice,
}

#[derive(Parser)]
pub struct BioequivalenceArgs {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long)]
    pub nominal_time_col: Option<String>,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long, default_value = "PERIOD")]
    pub period_col: String,
    #[arg(long, default_value = "TREATMENT")]
    pub treatment_col: String,
    #[arg(long)]
    pub sequence_col: Option<String>,
    #[arg(long)]
    pub subject_col: Option<String>,
    #[arg(long)]
    pub lloq_col: Option<String>,
    #[arg(long)]
    pub blq_col: Option<String>,
    #[arg(long)]
    pub missing_col: Option<String>,
    #[arg(long)]
    pub excluded_col: Option<String>,
    #[command(flatten)]
    pub exposure: ExposureOptions,

    #[arg(long, value_enum, default_value = "two-by-two")]
    pub design: CrossoverDesignChoice,
    /// YAML custom design description (see `opnca_io::design`). When given, overrides
    /// `--design` entirely and switches to the general fixed-effects crossover ANOVA
    /// engine, validating `--period-col`/`--treatment-col`/`--subject-col` rows against
    /// this file's declared sequences instead of auto-inferring them.
    #[arg(long)]
    pub design_file: Option<PathBuf>,
    /// Treatment code(s) to compare against the design file's reference treatment.
    /// Only valid with `--design-file`; defaults to every non-reference treatment
    /// declared in the file.
    #[arg(long, value_delimiter = ',')]
    pub test_treatment: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "auclast,cmax")]
    pub metrics: Vec<String>,
    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,
    #[arg(long, default_value_t = 0.80)]
    pub lower_limit: f64,
    #[arg(long, default_value_t = 1.25)]
    pub upper_limit: f64,
    /// Two-sided significance level for the conventional (rBA-style)
    /// difference-from-zero CI/p-value, independent of `--alpha`'s TOST role.
    #[arg(long, default_value_t = 0.05)]
    pub rba_alpha: f64,

    #[arg(long, default_value_t = false)]
    pub joint: bool,
    #[arg(long, default_value_t = false)]
    pub bootstrap: bool,
    #[arg(long, default_value_t = 1000)]
    pub bootstrap_replicates: usize,
    #[arg(long, default_value_t = 20_260_824)]
    pub bootstrap_seed: u64,
    #[arg(long, default_value_t = false)]
    pub sensitivity: bool,

    #[arg(long, value_enum, default_value = "tensor")]
    pub engine: EngineChoice,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Parser)]
pub struct OutlierArgs {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long)]
    pub nominal_time_col: Option<String>,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long)]
    pub lloq_col: Option<String>,
    #[arg(long)]
    pub blq_col: Option<String>,
    #[arg(long)]
    pub missing_col: Option<String>,
    #[arg(long)]
    pub excluded_col: Option<String>,
    /// Comparison-group column (repeatable, e.g. `--group-col DOSE`): fit the cohort-relative
    /// checks (point fences, trajectory shape, parameter fences, cohort bias) separately
    /// within each group, instead of across the whole file. Each value must be constant
    /// within a profile; a blank or `NA` value is kept as its own (missing) group. A group
    /// with fewer than 3 profiles is reported as not screened for trajectory shape (2 for
    /// cohort bias), never pooled into another group. Kinetic curvature and
    /// leave-one-timepoint-out sensitivity are within-profile and unaffected. Not supported
    /// together with `--period-col`/`--treatment-col` (crossover-delta screening).
    #[arg(long = "group-col", value_name = "COLUMN")]
    pub group_cols: Vec<String>,
    #[command(flatten)]
    pub exposure: ExposureOptions,

    /// Scale on which Tier 1/2/3 screening statistics are computed. Under `log`, a
    /// non-positive (true zero or BLQ) point is excluded from that run's fence-fitting
    /// rather than logged, and never flagged.
    #[arg(long, value_enum, default_value = "identity")]
    pub scale: OutlierScaleChoice,

    #[arg(long, default_value_t = 3.0)]
    pub zscore_threshold: f64,
    #[arg(long, default_value_t = 3.0)]
    pub mad_threshold: f64,
    #[arg(long, default_value_t = 1.5)]
    pub iqr_multiplier: f64,
    #[arg(long, default_value_t = 0.05)]
    pub dixon_alpha: f64,
    #[arg(long, default_value_t = 0.05)]
    pub grubbs_alpha: f64,
    #[arg(long, default_value_t = 50.0)]
    pub max_curvature: f64,

    #[arg(long, default_value_t = 0.90)]
    pub trajectory_quantile: f64,
    #[arg(long, value_delimiter = ',', default_value = "auclast,cmax")]
    pub metrics: Vec<String>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub loto_sensitivity: bool,
    /// Design-independent cohort geometric/arithmetic mean bias-sensitivity per metric
    /// (Tier 5) — how much each observation moves the reported cohort summary. Requires
    /// no crossover design, unlike `opnca bioequivalence --sensitivity`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub bias_sensitivity: bool,

    #[arg(long)]
    pub period_col: Option<String>,
    #[arg(long)]
    pub treatment_col: Option<String>,
    #[arg(long)]
    pub sequence_col: Option<String>,
    #[arg(long)]
    pub subject_col: Option<String>,
    #[arg(long, value_enum)]
    pub design: Option<CrossoverDesignChoice>,

    #[arg(long, value_enum, default_value = "tensor")]
    pub engine: EngineChoice,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Parser)]
pub struct MorphometryArgs {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long)]
    pub nominal_time_col: Option<String>,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long)]
    pub lloq_col: Option<String>,
    #[arg(long)]
    pub blq_col: Option<String>,
    #[arg(long)]
    pub missing_col: Option<String>,
    #[arg(long)]
    pub excluded_col: Option<String>,

    /// Base Riemannian curvature smoothness penalty lambda_0
    #[arg(long, default_value_t = 16.0)]
    pub base_smoothing_penalty: f64,

    /// Relaxation factor alpha_relax near cohort-supported features
    #[arg(long, default_value_t = 0.85)]
    pub cohort_feature_relaxation: f64,

    /// Spatial correlation length scale rho for Matérn-5/2 covariance
    #[arg(long, default_value_t = 0.20)]
    pub correlation_length_scale: f64,

    /// Prior variance scale for continuous geodesic smoothing
    #[arg(long, default_value_t = 0.10)]
    pub prior_smoothing_scale: f64,

    /// Step size scale for functional MCMC proposals
    #[arg(long, default_value_t = 0.12)]
    pub mcmc_step_size: f64,

    /// Number of MCMC posterior shape draws
    #[arg(long, default_value_t = 20)]
    pub mcmc_draws: usize,

    /// Expected analytical assay CV
    #[arg(long, default_value_t = 0.10)]
    pub assay_cv: f64,

    /// Outlier z-score threshold for isolated spike rejection
    #[arg(long, default_value_t = 3.5)]
    pub spike_z_threshold: f64,

    /// Cohort feature evidence threshold above which secondary features are confirmed
    #[arg(long, default_value_t = 0.20)]
    pub cohort_evidence_threshold: f64,

    /// Weight applied to one-sided Tobit barrier penalty for BLQ points
    #[arg(long, default_value_t = 1.0)]
    pub blq_penalty_weight: f64,

    /// Number of evaluation points per profile for dense continuous curves
    #[arg(long, default_value_t = 100)]
    pub dense_points: usize,

    /// Destination output directory
    #[arg(long)]
    pub output_dir: Option<PathBuf>,

    /// Destination single output file (optional)
    #[arg(long)]
    pub output: Option<PathBuf>,

    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum CqtModeChoice {
    /// Fit the base concentration-QTc model on pre-computed delta-QTc / delta-delta-QTc rows.
    Observations,
    /// Fit the joint pooled active+placebo model with an explicit treatment fixed effect.
    Joint,
    /// Rate-correction-method sensitivity from raw QT/RR observations plus baselines.
    RawQt,
    /// Positive-control (e.g. moxifloxacin) assay sensitivity screen.
    AssaySensitivity,
}

#[derive(Parser)]
pub struct CqtArgs {
    #[arg(long, value_enum, default_value = "observations")]
    pub mode: CqtModeChoice,

    /// Input CSV. Required for every mode: `observations` rows are
    /// (subject_id, concentration, delta_qtc[, time]); `joint` rows add
    /// treatment_active; `raw-qt` rows are (subject_id[, time], concentration,
    /// qt_ms, rr_ms); `assay-sensitivity` rows are (subject_id, time, delta_delta_qtc).
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "SUBJECT_ID")]
    pub id_col: String,
    #[arg(long, default_value = "CONCENTRATION")]
    pub concentration_col: String,
    #[arg(long, default_value = "DELTA_QTC")]
    pub delta_qtc_col: String,
    #[arg(long, default_value = "TREATMENT_ACTIVE")]
    pub treatment_active_col: String,
    #[arg(long, default_value = "TIME")]
    pub time_col: String,
    #[arg(long, default_value = "QT_MS")]
    pub qt_ms_col: String,
    #[arg(long, default_value = "RR_MS")]
    pub rr_ms_col: String,
    #[arg(long, default_value = "DELTA_DELTA_QTC")]
    pub delta_delta_qtc_col: String,

    /// Instead of `--input` carrying pre-computed delta_qtc, read active+placebo
    /// paired columns (active_delta_qtc_col/placebo_delta_qtc_col) and subtract them
    /// before fitting the `observations`-mode model. Ignored for other modes.
    #[arg(long, default_value_t = false)]
    pub from_placebo_pair: bool,
    #[arg(long, default_value = "ACTIVE_DELTA_QTC")]
    pub active_delta_qtc_col: String,
    #[arg(long, default_value = "PLACEBO_DELTA_QTC")]
    pub placebo_delta_qtc_col: String,

    /// Optional baseline QT/RR (or already rate-corrected QTc/RR) CSV: columns
    /// subject_id, baseline_qt_ms, baseline_rr_ms. Used by `observations`/`joint`
    /// modes' baseline-rate-correction-adequacy diagnostic, and required by `raw-qt`
    /// mode for per-subject rate correction.
    #[arg(long)]
    pub baseline_input: Option<PathBuf>,
    #[arg(long, default_value = "SUBJECT_ID")]
    pub baseline_id_col: String,
    #[arg(long, default_value = "BASELINE_QT_MS")]
    pub baseline_qt_ms_col: String,
    #[arg(long, default_value = "BASELINE_RR_MS")]
    pub baseline_rr_ms_col: String,

    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,
    #[arg(long, default_value_t = 10.0)]
    pub target_threshold_ms: f64,
    #[arg(long, default_value_t = false)]
    pub random_slope: bool,
    #[arg(long, default_value_t = false)]
    pub categorical_time: bool,
    #[arg(long, default_value_t = 0.5)]
    pub time_bin_tolerance_hours: f64,

    /// Therapeutic geometric-mean Cmax to evaluate the fitted model at (`observations`/`joint` modes).
    #[arg(long)]
    pub therapeutic_cmax: Option<f64>,
    #[arg(long)]
    pub supratherapeutic_cmax: Option<f64>,
    /// Evaluate placebo-corrected delta-delta-QTc(C) = slope * C instead of the plain fitted line.
    #[arg(long, default_value_t = false)]
    pub delta_delta_cmax: bool,
    #[arg(long, default_value_t = false)]
    pub include_intercept: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub diagnostics: bool,

    /// `raw-qt` mode: comma list of rate-correction methods to compare
    /// (fridericia,bazett,framingham,hodges).
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "fridericia,bazett,framingham,hodges"
    )]
    pub rate_correction_methods: Vec<String>,
    /// `raw-qt` mode: Cmax to evaluate ICH E14 at under each rate-correction method.
    #[arg(long)]
    pub cmax: Option<f64>,

    /// `assay-sensitivity` mode
    #[arg(long, default_value_t = 5.0)]
    pub assay_lower_bound_ms: f64,
    #[arg(long, default_value_t = 0.05)]
    pub assay_alpha: f64,

    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Parser)]
pub struct DoseProportionalityArgs {
    /// Input CSV: (subject_id, dose, metric_value) rows, one per subject x dose
    /// observation. `metric_value` is whatever exposure metric was chosen (Cmax,
    /// AUClast, AUCinf) -- the module itself is metric-agnostic.
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "SUBJECT_ID")]
    pub id_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "METRIC_VALUE")]
    pub metric_value_col: String,

    /// Strict (default Hummel dose-ratio-dependent) equivalence bounds.
    #[arg(long, default_value_t = 0.80)]
    pub lower_limit: f64,
    #[arg(long, default_value_t = 1.25)]
    pub upper_limit: f64,
    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,
    /// Liberal (Hummel et al. 2009 exploratory Phase 1) fixed acceptance bounds.
    #[arg(long, default_value_t = 0.5)]
    pub liberal_lower_limit: f64,
    #[arg(long, default_value_t = 2.0)]
    pub liberal_upper_limit: f64,

    /// Dose span the regulatory decision is evaluated over (defaults to observed min/max).
    #[arg(long)]
    pub min_dose: Option<f64>,
    #[arg(long)]
    pub max_dose: Option<f64>,
    /// Local-elasticity "is this segment proportional" tolerance (|beta_k - 1.0|).
    #[arg(long, default_value_t = 0.08)]
    pub curvature_tolerance: f64,
    /// Lack-of-fit F-test significance level (independent of `--alpha`'s TOST role).
    #[arg(long, default_value_t = 0.05)]
    pub lack_of_fit_alpha: f64,

    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Parser)]
pub struct SamplingDesignArgs {
    /// CSV of prior PK scenarios (columns: dose, clearance, volume, ka, bioavailability;
    /// blank/absent `ka` means IV bolus). Mutually exclusive with the single-scenario
    /// flags below -- give exactly one of the two.
    #[arg(long)]
    pub priors_csv: Option<PathBuf>,

    /// Single-scenario dose (mutually exclusive with --priors-csv).
    #[arg(long)]
    pub dose: Option<f64>,
    /// Single-scenario clearance (mutually exclusive with --priors-csv).
    #[arg(long)]
    pub clearance: Option<f64>,
    /// Single-scenario volume of distribution (mutually exclusive with --priors-csv).
    #[arg(long)]
    pub volume: Option<f64>,
    /// Single-scenario absorption rate constant; omit for IV bolus.
    #[arg(long)]
    pub ka: Option<f64>,
    /// Single-scenario bioavailability fraction.
    #[arg(long, default_value_t = 1.0)]
    pub bioavailability: f64,

    /// Number of sampling times to propose (an explicit constraint -- the returned
    /// design always has exactly this many points).
    #[arg(long)]
    pub n_samples: usize,
    #[arg(long, default_value_t = 0.0)]
    pub min_time: f64,
    #[arg(long, default_value_t = 24.0)]
    pub max_time: f64,
    #[arg(long, default_value_t = 0.25)]
    pub min_spacing: f64,

    /// Weight on AUC-estimation-accuracy in the composite objective.
    #[arg(long, default_value_t = 1.0)]
    pub weight_auc: f64,
    /// Weight on the Cmax/Tmax-capture proxy term; 0.0 (default) disables it.
    #[arg(long, default_value_t = 0.0)]
    pub weight_cmax: f64,
    /// Weight on the terminal-phase sample-spread proxy term; 0.0 (default) disables it.
    #[arg(long, default_value_t = 0.0)]
    pub weight_terminal: f64,

    #[arg(long, default_value_t = 100)]
    pub max_iterations: usize,
    #[arg(long, default_value_t = 0.05)]
    pub learning_rate: f64,

    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum MetaboliteModeChoice {
    /// Metabolite-to-parent MPR plus ICH M3(R2)/FDA-MIST disproportionate-metabolite screen.
    Ratio,
    /// Flip-flop / rate-limiting kinetics diagnosis from parent+metabolite lambda_z.
    Kinetics,
    /// Linear (constant fu) unbound exposure, with uncertainty when replicate precision is given.
    UnboundLinear,
    /// Saturable (Langmuir 1-site) time-resolved unbound exposure from a concentration-time profile.
    UnboundSaturable,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum AucBasisChoice {
    Last,
    Inf,
    SteadyStateTau,
}

#[derive(Parser)]
pub struct MetaboliteArgs {
    #[arg(long, value_enum, default_value = "ratio")]
    pub mode: MetaboliteModeChoice,

    /// Input CSV. `ratio` rows: (subject_id, parent_auc, metabolite_auc, parent_cmax,
    /// metabolite_cmax, parent_mw, metabolite_mw[, parent_dose]). `kinetics` rows:
    /// (subject_id, lambda_z_parent, lambda_z_metabolite). `unbound-linear` rows:
    /// (subject_id, total_auc, total_cmax, fu[, fu_cv_percent, fu_n_replicates,
    /// fu_method, dose, vss]). `unbound-saturable` rows: (subject_id, time,
    /// total_concentration), one profile per subject_id.
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "SUBJECT_ID")]
    pub id_col: String,

    // ratio mode columns
    #[arg(long, default_value = "PARENT_AUC")]
    pub parent_auc_col: String,
    #[arg(long, default_value = "METABOLITE_AUC")]
    pub metabolite_auc_col: String,
    #[arg(long, default_value = "PARENT_CMAX")]
    pub parent_cmax_col: String,
    #[arg(long, default_value = "METABOLITE_CMAX")]
    pub metabolite_cmax_col: String,
    #[arg(long, default_value = "PARENT_MW")]
    pub parent_mw_col: String,
    #[arg(long, default_value = "METABOLITE_MW")]
    pub metabolite_mw_col: String,
    #[arg(long, default_value = "PARENT_DOSE")]
    pub parent_dose_col: String,
    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub mist: bool,
    #[arg(long, default_value_t = opnca_ml::DEFAULT_MIST_THRESHOLD_FRACTION)]
    pub mist_threshold: f64,
    #[arg(long, value_enum, default_value = "steady-state-tau")]
    pub auc_basis: AucBasisChoice,
    /// Optional companion CSV for pointwise MPR sensitivity: columns time, parent_conc,
    /// metabolite_conc (one representative concentration-time profile).
    #[arg(long)]
    pub profile_input: Option<PathBuf>,

    // kinetics mode columns
    #[arg(long, default_value = "LAMBDA_Z_PARENT")]
    pub lambda_z_parent_col: String,
    #[arg(long, default_value = "LAMBDA_Z_METABOLITE")]
    pub lambda_z_metabolite_col: String,
    #[arg(long, default_value_t = 0.10)]
    pub flip_flop_rel_tol: f64,

    // unbound-linear mode columns
    #[arg(long, default_value = "TOTAL_AUC")]
    pub total_auc_col: String,
    #[arg(long, default_value = "TOTAL_CMAX")]
    pub total_cmax_col: String,
    #[arg(long, default_value = "FU")]
    pub fu_col: String,
    #[arg(long, default_value = "FU_CV_PERCENT")]
    pub fu_cv_percent_col: String,
    #[arg(long, default_value = "FU_N_REPLICATES")]
    pub fu_n_replicates_col: String,
    #[arg(long, default_value = "FU_METHOD")]
    pub fu_method_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "VSS")]
    pub vss_col: String,

    // unbound-saturable mode columns
    #[arg(long, default_value = "TIME")]
    pub time_col: String,
    #[arg(long, default_value = "TOTAL_CONCENTRATION")]
    pub total_concentration_col: String,
    #[arg(long)]
    pub kd: Option<f64>,
    #[arg(long)]
    pub bmax: Option<f64>,
    #[arg(long)]
    pub kd_cv_percent: Option<f64>,
    #[arg(long)]
    pub bmax_cv_percent: Option<f64>,

    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum FimModeChoice {
    /// Whole-cohort structural base model identification, candidate support, and IIV screening (default)
    Cohort,
    /// Detailed profile-level candidate ranking and FIM diagnostics for an individual subject
    Profile,
    /// Model-free NCA-anchored Riemannian natural gradient initial estimate generation
    #[value(alias = "ie")]
    InitialEstimates,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum FimErrorModelChoice {
    /// Lognormal error on positive observations with left-censoring for BLQ/zero observations (default)
    Lognormal,
    /// Additive normal error on concentration
    Additive,
    /// Proportional normal error on concentration
    Proportional,
    /// Combined additive and proportional normal error
    Combined,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum FimRouteChoice {
    /// Oral / extravascular administration (default)
    Oral,
    /// Intravenous bolus administration
    #[value(alias = "iv")]
    IvBolus,
    /// Intravenous infusion administration (requires --infusion-duration)
    Infusion,
}

#[derive(Parser)]
pub struct FimArgs {
    #[arg(long, value_enum, default_value = "cohort")]
    pub mode: FimModeChoice,

    /// Input concentration-time CSV
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, default_value = "USUBJID")]
    pub id_col: String,
    #[arg(long, default_value = "ACTUAL_TIME")]
    pub time_col: String,
    #[arg(long, default_value = "CONC")]
    pub conc_col: String,
    #[arg(long, default_value = "DOSE")]
    pub dose_col: String,
    #[arg(long, default_value = "ROUTE")]
    pub route_col: String,
    #[arg(long)]
    pub infusion_duration_col: Option<String>,
    #[arg(long)]
    pub lloq_col: Option<String>,

    /// Override or fallback administration route
    #[arg(long, value_enum)]
    pub route: Option<FimRouteChoice>,
    /// Fallback dose if missing from CSV
    #[arg(long)]
    pub dose: Option<f64>,
    /// Fixed infusion duration in hours (required for IV infusion)
    #[arg(long)]
    pub infusion_duration: Option<f64>,
    /// Fallback LLOQ for left-censored likelihood
    #[arg(long)]
    pub lloq: Option<f64>,

    /// Observation error model structure
    #[arg(long, value_enum, default_value = "lognormal")]
    pub error_model: FimErrorModelChoice,
    /// Log-scale residual standard deviation (for lognormal model, default: 0.10)
    #[arg(long, default_value_t = 0.10)]
    pub sigma: f64,
    /// Additive residual standard deviation (for additive/combined models)
    #[arg(long, default_value_t = 0.0)]
    pub sigma_add: f64,
    /// Proportional residual standard deviation (for proportional/combined models)
    #[arg(long, default_value_t = 0.0)]
    pub sigma_prop: f64,

    /// Target model structure specification or filter (e.g. "1-comp-oral", "2-comp-iv", "1-comp-lag", "savic")
    #[arg(long)]
    pub model: Option<String>,
    /// Maximum natural gradient optimization iterations per candidate
    #[arg(long, default_value_t = 25)]
    pub max_iterations: usize,
    /// Convergence tolerance for natural gradient flow
    #[arg(long, default_value_t = 1e-4)]
    pub tolerance: f64,
    /// Minimum cohort coverage fraction required for a model to be selected
    #[arg(long, default_value_t = 0.80)]
    pub min_coverage: f64,
    /// Delta-GIC margin for alternative model consideration
    #[arg(long, default_value_t = 2.0)]
    pub delta_gic: f64,

    /// Minimum subjects with successful fits required for IIV recommendation
    #[arg(long, default_value_t = 6)]
    pub iiv_min_subjects: usize,
    /// Cochran's Q test significance level for parameter heterogeneity
    #[arg(long, default_value_t = 0.05)]
    pub iiv_alpha: f64,
    /// Minimum I-squared inconsistency percentage for IIV recommendation
    #[arg(long, default_value_t = 25.0)]
    pub iiv_min_i_squared: f64,
    /// Minimum practical between-subject CV percentage for IIV recommendation
    #[arg(long, default_value_t = 10.0)]
    pub iiv_min_variability: f64,

    /// Profile ID to evaluate when running in profile or initial-estimates mode
    #[arg(long)]
    pub profile_id: Option<String>,
    /// Export copy-paste-ready NONMEM, Monolix, Pumas, and nlmixr2 initial estimate syntax blocks
    #[arg(long, default_value_t = false)]
    pub export_ie: bool,

    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "table")]
    pub format: OutputFormatChoice,
}
