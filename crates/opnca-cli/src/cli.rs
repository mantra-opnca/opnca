//! Argument definitions (spec §13.2-13.4). Flag names match the spec's own CLI
//! examples where the underlying policy is wired to an engine. Phase 7 adds
//! conventional deterministic BLQ and bridge/no-bridge controls. Phase 8 adds an
//! explicit censored-lognormal terminal mode. Phase 9 adds occasion-lognormal
//! multiple imputation with retained replicate and MNAR sensitivity axes.

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(name = "opnca", version, about = "Tensor-native pharmacokinetic NCA")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum Command {
    Calculate(CalculateArgs),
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
    #[arg(long, value_enum, default_value = "rolling")]
    pub reference_terminal: ReferenceTerminalChoice,
    #[arg(long, default_value_t = 3)]
    pub terminal_min_points: usize,
    #[arg(long, default_value_t = false)]
    pub terminal_exclude_tmax: bool,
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
pub enum OutputFormatChoice {
    Table,
    Csv,
    Json,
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
