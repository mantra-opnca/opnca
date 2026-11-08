//! The reproduction script (`analysis.R`).

use serde_json::Value;

use super::{r_bool, r_chr_vec, r_comment, r_int, r_num, r_str, ExpectedHashes};
use crate::dataset::{canonical, DatasetRecord, Prepared};
use crate::plan::{AnalysisKind, BeDesign, OutlierScaleChoice, PlanRecord};
use crate::resolve::{Origin, ResolvedPlan};

/// Typed access to resolved settings, with errors instead of panics.
struct Settings<'a>(&'a ResolvedPlan);

impl<'a> Settings<'a> {
    fn get(&self, key: &str) -> Result<&'a Value, String> {
        self.0
            .value(key)
            .ok_or_else(|| format!("the plan has no resolved value for {key}"))
    }
    fn str(&self, key: &str) -> Result<&'a str, String> {
        self.get(key)?
            .as_str()
            .ok_or_else(|| format!("{key} is not a string"))
    }
    fn bool(&self, key: &str) -> Result<bool, String> {
        self.get(key)?
            .as_bool()
            .ok_or_else(|| format!("{key} is not a boolean"))
    }
    fn uint(&self, key: &str) -> Result<u64, String> {
        self.get(key)?
            .as_u64()
            .ok_or_else(|| format!("{key} is not an unsigned integer"))
    }
    fn f64(&self, key: &str) -> Result<f64, String> {
        self.get(key)?
            .as_f64()
            .ok_or_else(|| format!("{key} is not a number"))
    }
    fn opt_f64(&self, key: &str) -> Result<Option<f64>, String> {
        match self.get(key)? {
            Value::Null => Ok(None),
            v => v
                .as_f64()
                .map(Some)
                .ok_or_else(|| format!("{key} is not a number or null")),
        }
    }
    fn opt_uint(&self, key: &str) -> Result<Option<u64>, String> {
        match self.get(key)? {
            Value::Null => Ok(None),
            v => v
                .as_u64()
                .map(Some)
                .ok_or_else(|| format!("{key} is not an integer or null")),
        }
    }
    fn f64_list(&self, key: &str) -> Result<Vec<f64>, String> {
        self.get(key)?
            .as_array()
            .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
            .ok_or_else(|| format!("{key} is not a list of numbers"))
    }
    /// `# key [origin]` annotation.
    fn note(&self, key: &str) -> String {
        let origin = self
            .0
            .settings
            .get(key)
            .map(|s| origin_token(s.origin, s.active))
            .unwrap_or("unknown");
        format!("# {key} [{origin}]")
    }
}

fn origin_token(origin: Origin, active: bool) -> &'static str {
    match (origin, active) {
        (_, false) => "inactive",
        (Origin::Default, _) => "default",
        (Origin::Derived, _) => "derived",
        (Origin::ConfigV1Default, _) => "config v1 default",
        (Origin::Config, _) => "config",
        (Origin::Cli, _) => "cli",
        (Origin::Request, _) => "request",
    }
}

/// One `name = value,  # note` argument line.
fn arg(name: &str, value: impl Into<String>, note: impl AsRef<str>) -> String {
    let value = value.into();
    let note = note.as_ref();
    if note.is_empty() {
        format!("  {name} = {value},")
    } else {
        format!("  {name} = {value},  {note}")
    }
}

/// `c(COHORT = "GROUP:COHORT", ...)`: the prepared files' grouping columns, labelled
/// with their source column names so R's output columns match the run's.
fn r_named_group_by(groups: &[String]) -> String {
    let items: Vec<String> = groups
        .iter()
        .map(|g| format!("{} = {}", r_str(g), r_str(&canonical::group_header(g))))
        .collect();
    format!("c({})", items.join(", "))
}

fn opt_num(x: Option<f64>) -> String {
    x.map(r_num).unwrap_or_else(|| "NULL".into())
}

fn has(prepared: &Prepared, col: &str) -> bool {
    match col {
        canonical::STUDY => prepared.mapping.study.is_some(),
        canonical::PERIOD => prepared.mapping.period.is_some(),
        canonical::ANALYTE => prepared.mapping.analyte.is_some(),
        canonical::OCCASION => prepared.mapping.occasion.is_some(),
        canonical::PROFILE_KEY
        | canonical::SUBJECT
        | canonical::ACTUAL_TIME
        | canonical::CONC
        | canonical::DOSE
        | canonical::ROUTE
        | canonical::BLQ
        | canonical::MISSING
        | canonical::EXCLUDED
        | canonical::SOURCE_ROW => true,
        c => prepared.present.iter().any(|p| p == c),
    }
}

/// Why the plan cannot be reproduced exactly by the R package, if it cannot.
fn check_reproducible(plan: &PlanRecord, prepared: &Prepared) -> Result<(), String> {
    if !plan.r.reproducible {
        return Err(plan
            .r
            .reason
            .clone()
            .unwrap_or_else(|| "the plan is marked not reproducible in R".into()));
    }
    crate::capabilities::r_reproducible(&plan.resolved)?;
    let s = Settings(&plan.resolved);
    // Settings the R package fixes rather than accepts as arguments.
    for (key, fixed) in [
        ("integration.bridge_missing", true),
        ("integration.actual_time_required", true),
    ] {
        if s.bool(key)? != fixed {
            return Err(format!(
                "the R package fixes {key} = {fixed}; this plan sets {}",
                !fixed
            ));
        }
    }
    for (key, only) in [
        ("engine.backend", "ndarray-cpu"),
        ("engine.precision", "f64"),
        ("terminal.estimator", "ols"),
        ("censored.model", "censored-lognormal"),
        ("imputation.model", "occasion-lognormal"),
    ] {
        if s.str(key)? != only {
            return Err(format!("the R package supports only {key} = {only}"));
        }
    }
    if s.uint("engine.threads")? != 1 {
        return Err("the R package runs one thread per calculation".into());
    }
    match plan.request.analysis {
        AnalysisKind::Calculate => {}
        AnalysisKind::Bioequivalence | AnalysisKind::Outliers => {
            let what = if plan.request.analysis == AnalysisKind::Bioequivalence {
                "opnca_bioequivalence()"
            } else {
                "screen_outliers()"
            };
            if has(prepared, canonical::INFUSION_DURATION) {
                return Err(format!(
                    "R's {what} takes no infusion_duration column, but this dataset has one"
                ));
            }
            if s.str("engine.exposure")? != "fused" {
                return Err(format!(
                    "R's {what} has no exposure_engine argument (it always uses the fused exposure path)"
                ));
            }
        }
    }
    if plan.request.analysis == AnalysisKind::Bioequivalence {
        if !has(prepared, canonical::PERIOD) || !has(prepared, canonical::TREATMENT) {
            return Err(
                "R's opnca_bioequivalence() needs PERIOD and TREATMENT columns in data.csv".into(),
            );
        }
        let be = plan.request.bioequivalence.clone().unwrap_or_default();
        if be.decision_sensitivity && be.design != BeDesign::TwoByTwo {
            return Err("decision sensitivity is computed for 2x2 designs only".into());
        }
    }
    if plan.request.analysis == AnalysisKind::Outliers {
        let o = plan.request.outliers.clone().unwrap_or_default();
        if o.crossover_design.is_some() {
            return Err(
                "R's screen_outliers() has no crossover-delta screen (outliers.crossover_design)"
                    .into(),
            );
        }
    }
    Ok(())
}

fn header(plan: &PlanRecord, dataset: &DatasetRecord, expected: Option<&ExpectedHashes>) -> String {
    let build = crate::build_info::current();
    let kind = match plan.request.analysis {
        AnalysisKind::Calculate => "calculate (opnca::opnca)",
        AnalysisKind::Bioequivalence => "bioequivalence (opnca::opnca_bioequivalence)",
        AnalysisKind::Outliers => "outlier screening (opnca::screen_outliers)",
    };
    let mut lines = vec![
        "analysis.R - reproduce an opnca run with the opnca R package".to_string(),
        String::new(),
        format!(
            "Generated by opnca {} (commit {}{}) from a fixed template filled with the",
            build.package_version,
            build.commit,
            if build.dirty { ", dirty tree" } else { "" }
        ),
        "frozen plan's resolved settings. It was generated deterministically; no language".into(),
        "model wrote or edited it.".into(),
        String::new(),
        format!("Plan:      {} (digest {})", plan.id, plan.digest),
        format!(
            "Settings:  resolved-settings digest {}",
            plan.resolved_digest
        ),
        format!("Analysis:  {kind}"),
        format!("Metrics:   {}", plan.resolved.metrics.join(", ")),
        format!("Dataset:   {} (digest {})", dataset.id, dataset.digest),
        format!(
            "Source:    {} (sha256 {})",
            dataset.source.file_name, dataset.source.sha256
        ),
        if plan.evidence_digest.is_empty() {
            "Evidence:  no evidence bundle".to_string()
        } else {
            format!("Evidence:  bundle digest {}", plan.evidence_digest)
        },
    ];
    if let Some(e) = expected {
        lines.push(format!("Expected plan_hash:  {}", e.plan_hash));
        if let Some(i) = &e.input_hash {
            lines.push(format!("Expected input_hash: {i} (first result row)"));
        }
    }
    lines.extend([
        String::new(),
        "Run it with the run's artifacts directory as the working directory:".into(),
        "  Rscript analysis.R".into(),
        "It reads data.csv (canonical units: concentration ng/mL, time h, dose mg) and".into(),
        "compares the R result with the run's own output, printing one PASS or FAIL line".into(),
        "per check; it exits with status 1 if any check fails.".into(),
        String::new(),
        "Every argument is written explicitly (no R default is relied on); the comment".into(),
        "after each names the plan setting it carries and that setting's origin.".into(),
    ]);
    r_comment(&lines.join("\n"))
}

const PRELUDE: &str = r##"if (!requireNamespace("opnca", quietly = TRUE)) {
  stop("the opnca R package is not installed; install opnca-r (https://github.com/mantra-opnca/opnca-r), version 0.2.4 or later", call. = FALSE)
}
if (utils::packageVersion("opnca") < "0.2.4") {
  stop("this script needs the opnca R package 0.2.4 or later (installed: ", format(utils::packageVersion("opnca")), ")", call. = FALSE)
}
if (!file.exists("data.csv")) {
  stop("data.csv not found: run this script with the run's artifacts directory as the working directory", call. = FALSE)
}

.checks_ok <- TRUE
.check <- function(label, pass, detail = "") {
  pass <- isTRUE(pass)
  cat(sprintf("  %-28s %s%s\n", label, if (pass) "PASS" else "FAIL", if (nzchar(detail)) paste0("  (", detail, ")") else ""))
  if (!pass) .checks_ok <<- FALSE
  invisible(pass)
}
.finish <- function(what) {
  if (.checks_ok) {
    cat("PASS: the opnca R package reproduced this run (", what, ").\n", sep = "")
  } else {
    cat("FAIL: the R result differs from the run; see the FAIL lines above.\n")
    if (!interactive()) quit(save = "no", status = 1)
    stop("reproduction check failed", call. = FALSE)
  }
}
.read_text_csv <- function(path) {
  utils::read.csv(path, colClasses = "character", na.strings = character(0),
                  check.names = FALSE, stringsAsFactors = FALSE, encoding = "UTF-8")
}
# Exact decimal parsing. R's own parser (as.numeric, read.csv) is not correctly
# rounded: on platforms without an extended long double (e.g. arm64) it returns a
# neighbouring double for many 15-17 significant-digit decimals, which changes
# input_hash although every value agrees to about 1e-16. jsonlite parses numbers with
# the C library's correctly rounded strtod(), as opnca's CSV reader (Rust) does.
.exact_parse <- requireNamespace("jsonlite", quietly = TRUE)
if (!.exact_parse) {
  cat("note: jsonlite is not installed; numbers are parsed with as.numeric(), which can differ\n",
      "      from opnca's parser in the last bit, so input_hash may differ although values agree.\n", sep = "")
}
.parse_number <- function(s) {
  s <- trimws(s)
  if (.exact_parse && length(s) > 0L) {
    ok <- grepl("^-?(0|[1-9][0-9]*)([.][0-9]+)?([eE][+-]?[0-9]+)?$", s)
    if (all(ok | !nzchar(s))) {
      json <- paste0("[", paste(ifelse(nzchar(s), s, "null"), collapse = ","), "]")
      return(as.numeric(jsonlite::parse_json(json, simplifyVector = TRUE)))
    }
  }
  suppressWarnings(as.numeric(s))
}
.rel_diff <- function(a, b) {
  a <- suppressWarnings(as.numeric(a))
  b <- suppressWarnings(as.numeric(b))
  d <- ifelse(is.na(a) & is.na(b), 0,
              ifelse(a == b, 0, abs(a - b) / pmax(abs(a), abs(b))))
  d[is.na(d)] <- Inf # one side missing, the other not
  d
}
"##;

fn data_block(prepared: &Prepared) -> String {
    let mut required: Vec<&str> = vec![canonical::PROFILE_KEY];
    for c in [
        canonical::STUDY,
        canonical::SUBJECT,
        canonical::PERIOD,
        canonical::ANALYTE,
        canonical::OCCASION,
    ] {
        if has(prepared, c) {
            required.push(c);
        }
    }
    required.extend([
        canonical::ACTUAL_TIME,
        canonical::CONC,
        canonical::DOSE,
        canonical::ROUTE,
    ]);
    let optional = [
        canonical::TREATMENT,
        canonical::SEQUENCE,
        canonical::NOMINAL_TIME,
        canonical::INFUSION_DURATION,
        canonical::LLOQ,
        canonical::INTERVAL,
    ];
    required.extend(optional.iter().filter(|c| has(prepared, c)));
    let group_headers = prepared.mapping.group_headers();
    required.extend(group_headers.iter().map(String::as_str));
    required.extend([canonical::BLQ, canonical::MISSING, canonical::EXCLUDED]);
    let mut numeric = vec![canonical::ACTUAL_TIME, canonical::CONC, canonical::DOSE];
    numeric.extend(
        [
            canonical::NOMINAL_TIME,
            canonical::INFUSION_DURATION,
            canonical::LLOQ,
            canonical::INTERVAL,
        ]
        .iter()
        .filter(|c| has(prepared, c)),
    );
    format!(
        r##"# data.csv is read as text and converted explicitly, column by column, exactly as
# opnca's CSV reader does: numbers correctly rounded (.parse_number), the state
# columns BLQ/MISSING/EXCLUDED from "true"/"false", and an empty concentration on a
# BLQ or missing row as 0.
data <- .read_text_csv("data.csv")
.absent <- setdiff({required}, names(data))
if (length(.absent) > 0L) {{
  stop("data.csv lacks column(s): ", paste(.absent, collapse = ", "), call. = FALSE)
}}
for (.col in {numeric}) data[[.col]] <- .parse_number(data[[.col]])
for (.col in c("BLQ", "MISSING", "EXCLUDED")) data[[.col]] <- data[[.col]] == "true"
data$CONC[is.na(data$CONC) & (data$BLQ | data$MISSING)] <- 0
"##,
        required = r_chr_vec(&required),
        numeric = r_chr_vec(&numeric),
    )
}

fn col_or_null(prepared: &Prepared, col: &str) -> String {
    if has(prepared, col) {
        r_str(col)
    } else {
        "NULL".into()
    }
}

fn calculate(
    plan: &PlanRecord,
    prepared: &Prepared,
    expected: Option<&ExpectedHashes>,
) -> Result<String, String> {
    let s = Settings(&plan.resolved);
    let mi = s.str("missingness.policy")? == "multiple-imputation";
    let censored = s.str("blq.analysis")? == "censored-lognormal";
    let include_observed_key = if mi {
        "imputation.include_observed_only"
    } else {
        "censored.include_observed_only"
    };
    let mut call = vec!["fit <- opnca::opnca(".to_string(), "  data,".to_string()];
    let c = |name: &str, col: &str| arg(name, col_or_null(prepared, col), "");
    call.push(arg(
        "id",
        r_str(canonical::PROFILE_KEY),
        "# composite profile key",
    ));
    let groups = &prepared.mapping.groups;
    if !groups.is_empty() {
        call.push(arg(
            "group_by",
            r_named_group_by(groups),
            "# declared grouping columns (profile metadata, labelled by source column)",
        ));
    }
    call.push(c("time", canonical::ACTUAL_TIME));
    call.push(c("nominal_time", canonical::NOMINAL_TIME));
    call.push(c("concentration", canonical::CONC));
    call.push(c("dose", canonical::DOSE));
    call.push(c("route", canonical::ROUTE));
    call.push(c("infusion_duration", canonical::INFUSION_DURATION));
    call.push(c("lloq", canonical::LLOQ));
    call.push(c("blq", canonical::BLQ));
    call.push(c("missing", canonical::MISSING));
    call.push(c("excluded", canonical::EXCLUDED));
    call.push(arg(
        "tau",
        col_or_null(prepared, canonical::INTERVAL),
        "# per-row dosing interval column (steady-state metrics)",
    ));
    for (name, key) in [
        ("blq_predose", "blq.predose"),
        ("blq_postdose", "blq.postdose"),
        ("blq_terminal", "blq.terminal"),
        ("missingness", "missingness.policy"),
    ] {
        call.push(arg(name, r_str(s.str(key)?), s.note(key)));
    }
    call.push("  model = opnca::blq_model(".into());
    call.push(arg(
        "  method",
        r_str(if censored {
            "censored_lognormal"
        } else {
            "conventional"
        }),
        format!(
            "{}{}",
            s.note("blq.analysis"),
            if censored && mi {
                "; not applied under multiple imputation (as in the run)"
            } else {
                ""
            }
        ),
    ));
    call.push(arg(
        "  include_observed_only",
        r_bool(s.bool(include_observed_key)?),
        format!(
            "{}{}",
            s.note(include_observed_key),
            if mi {
                "; R reads this for multiple imputation too"
            } else {
                ""
            }
        ),
    ));
    call.push(arg(
        "  shortlist_size",
        r_int(
            s.uint("censored.shortlist_size")?,
            "censored.shortlist_size",
        )?,
        s.note("censored.shortlist_size"),
    ));
    call.push(arg(
        "  tile_size",
        r_int(s.uint("censored.tile_size")?, "censored.tile_size")?,
        s.note("censored.tile_size"),
    ));
    call.push(arg(
        "  min_observed",
        r_int(s.uint("censored.min_observed")?, "censored.min_observed")?,
        s.note("censored.min_observed"),
    ));
    call.push(arg(
        "  criterion",
        r_str(s.str("censored.criterion")?),
        s.note("censored.criterion"),
    ));
    let last = format!(
        "    max_iterations = {}  {}",
        r_int(
            s.uint("censored.max_iterations")?,
            "censored.max_iterations"
        )?,
        s.note("censored.max_iterations")
    );
    call.push(last);
    call.push(format!(
        "    # censored.exclude_tmax = {} {}: R takes it from terminal_rules(exclude_tmax = ...)",
        s.bool("censored.exclude_tmax")?,
        s.note("censored.exclude_tmax")
            .trim_start_matches("# censored.exclude_tmax ")
    ));
    call.push(format!(
        "    # censored.require_negative_ols_slope = {} {}: fixed in R",
        s.bool("censored.require_negative_ols_slope")?,
        s.note("censored.require_negative_ols_slope")
            .trim_start_matches("# censored.require_negative_ols_slope ")
    ));
    call.push(format!(
        "    # censored.model = {} {}: the only censored model",
        s.str("censored.model")?,
        s.note("censored.model")
            .trim_start_matches("# censored.model ")
    ));
    call.push("  ),".into());
    call.push("  imputation = opnca::imputation_model(".into());
    call.push(arg(
        "  method",
        r_str(if mi { "occasion_lognormal" } else { "none" }),
        s.note("missingness.policy"),
    ));
    call.push(arg(
        "  include_observed_only",
        r_bool(s.bool("imputation.include_observed_only")?),
        s.note("imputation.include_observed_only"),
    ));
    call.push(arg(
        "  impute_blq",
        r_bool(s.bool("imputation.impute_blq")?),
        s.note("imputation.impute_blq"),
    ));
    call.push(arg(
        "  replicates",
        r_int(s.uint("imputation.replicates")?, "imputation.replicates")?,
        s.note("imputation.replicates"),
    ));
    call.push(arg(
        "  seed",
        // r_reproducible guarantees the seed is at most 2^53, so this integer-valued
        // double literal is exact.
        format!("{}", s.uint("imputation.seed")?),
        s.note("imputation.seed"),
    ));
    call.push(arg(
        "  tile_size",
        r_int(
            s.uint("imputation.replicate_tile_size")?,
            "imputation.replicate_tile_size",
        )?,
        s.note("imputation.replicate_tile_size"),
    ));
    let shifts = s.f64_list("imputation.sensitivity_shifts")?;
    call.push(arg(
        "  sensitivity_shifts",
        format!(
            "c({})",
            shifts
                .iter()
                .map(|x| r_num(*x))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        s.note("imputation.sensitivity_shifts"),
    ));
    call.push(format!(
        "    max_iterations = {}  {}",
        r_int(
            s.uint("imputation.max_iterations")?,
            "imputation.max_iterations"
        )?,
        s.note("imputation.max_iterations")
    ));
    call.push(format!(
        "    # imputation.model = {} {}: the only imputation model",
        s.str("imputation.model")?,
        s.note("imputation.model")
            .trim_start_matches("# imputation.model ")
    ));
    call.push("  ),".into());
    for (name, key) in [
        ("engine", "engine.name"),
        ("reference_terminal", "engine.reference_terminal"),
        ("exposure_engine", "engine.exposure"),
        ("integration", "integration.method"),
        ("aumc_linear_rule", "integration.aumc_linear_rule"),
        ("iv_bolus_c0", "integration.iv_bolus_c0"),
    ] {
        call.push(arg(name, r_str(s.str(key)?), s.note(key)));
    }
    call.push(arg(
        "metrics",
        r_chr_vec(&plan.resolved.metrics),
        "# plan metrics",
    ));
    call.push("  terminal = opnca::terminal_rules(".into());
    call.push(arg(
        "  min_points",
        r_int(s.uint("terminal.min_points")?, "terminal.min_points")?,
        s.note("terminal.min_points"),
    ));
    call.push(arg(
        "  adjusted_r2_tolerance",
        r_num(s.f64("terminal.adjusted_r2_tolerance")?),
        s.note("terminal.adjusted_r2_tolerance"),
    ));
    call.push(arg(
        "  exclude_tmax",
        r_bool(s.bool("terminal.exclude_tmax")?),
        s.note("terminal.exclude_tmax"),
    ));
    call.push(arg(
        "  require_positive_lambda",
        r_bool(s.bool("terminal.require_positive_lambda")?),
        s.note("terminal.require_positive_lambda"),
    ));
    for (name, key) in [
        ("min_adjusted_r2", "terminal.min_adjusted_r2"),
        ("min_half_life_span", "terminal.min_half_life_span"),
        (
            "max_auc_extrapolated_pct",
            "terminal.max_auc_extrapolated_pct",
        ),
    ] {
        call.push(arg(
            &format!("  {name}"),
            opt_num(s.opt_f64(key)?),
            s.note(key),
        ));
    }
    call.push(format!(
        "    compatibility = {}  {}",
        r_str(s.str("terminal.compatibility")?),
        s.note("terminal.compatibility")
    ));
    call.push("    # terminal.estimator = ols: the only estimator".into());
    call.push("  ),".into());
    call.push(arg(
        "route_require_identifiable_systemic_volume",
        r_bool(s.bool("route.require_identifiable_systemic_volume")?),
        s.note("route.require_identifiable_systemic_volume"),
    ));
    call.push(arg(
        "max_memory_mb",
        opt_num(s.opt_f64("memory.max_memory_mb")?),
        format!(
            "{} (NULL = unlimited; sets chunking and so the per-chunk input_hash)",
            s.note("memory.max_memory_mb")
        ),
    ));
    let chunk = match s.opt_uint("memory.chunk_size")? {
        None => "NULL".to_string(),
        Some(n) => r_int(n, "memory.chunk_size")?,
    };
    call.push(format!(
        "  chunk_size = {chunk}  {}",
        s.note("memory.chunk_size")
    ));
    call.push(")".into());
    call.push(
        "# engine.threads = 1, engine.backend = ndarray-cpu, engine.precision = f64: fixed in R"
            .into(),
    );

    let expected_plan = expected
        .map(|e| r_str(&e.plan_hash))
        .unwrap_or_else(|| "NA_character_".into());
    let expected_input = expected
        .and_then(|e| e.input_hash.as_deref())
        .map(r_str)
        .unwrap_or_else(|| "NA_character_".into());

    let group_check = if groups.is_empty() {
        String::new()
    } else {
        format!(
            r##"
# Grouping (issue #68): per-profile labels and the grouped summary.
for (.g in {cols}) {{
  .r <- ifelse(is.na(result[[.g]]), "", as.character(result[[.g]]))
  .check(paste("group", .g), nrow(result) == nrow(expected) && identical(.r, expected[[.g]]))
}}
groups <- as.data.frame(summary(fit))
.expected_groups <- .read_text_csv("group_summary.csv")
.check("group summary rows", nrow(groups) == nrow(.expected_groups),
       sprintf("R %d, run %d", nrow(groups), nrow(.expected_groups)))
if (nrow(groups) == nrow(.expected_groups)) {{
  .keys <- c({cols}, "metric", "estimand", "unit")
  .same_keys <- all(vapply(.keys, function(k) identical(ifelse(is.na(groups[[k]]), "", as.character(groups[[k]])), .expected_groups[[k]]), logical(1)))
  .counts <- c("n_profiles", "n_contributing", "n_not_identifiable", "n_insufficient_data", "n_failed", "n_flagged", "n_positive")
  .same_counts <- all(vapply(.counts, function(k) identical(as.character(groups[[k]]), .expected_groups[[k]]), logical(1)))
  .stat_rel <- unlist(lapply(c("mean", "sd", "cv_pct", "geomean", "geocv_pct", "median", "min", "max"),
                             function(k) .rel_diff(groups[[k]], .expected_groups[[k]])))
  .check("group summary", .same_keys && .same_counts && all(.stat_rel <= 1e-9),
         sprintf("max relative difference %.3g", if (length(.stat_rel)) max(.stat_rel) else 0))
}}
"##,
            cols = r_chr_vec(&groups.iter().map(String::as_str).collect::<Vec<_>>()),
        )
    };
    let version_check = if groups.is_empty() {
        String::new()
    } else {
        "if (!(\"group_by\" %in% names(formals(opnca::opnca)))) {\n  stop(\"this run declares grouping columns; it needs an opnca R package with opnca(group_by = ) (opnca-r#21)\", call. = FALSE)\n}\n".to_string()
    };
    let check = format!(
        r##"
# ---- Check against the run ---------------------------------------------------------
result <- as.data.frame(fit)
expected <- .read_text_csv("results.csv")
.expected_plan_hash <- {expected_plan}
.expected_input_hash <- {expected_input} # first result row
cat("opnca R reproduction check: plan {plan_id}, calculate\n")
.check("rows", nrow(result) == nrow(expected), sprintf("R %d, run %d", nrow(result), nrow(expected)))
if (nrow(result) == nrow(expected)) {{
  .check("profile/metric/estimand",
         identical(as.character(result$profile_id), expected$profile_id) &&
           identical(as.character(result$metric), expected$metric) &&
           identical(as.character(result$estimand), expected$estimand))
  .check("status", identical(as.character(result$status), expected$status))
  .flags <- ifelse(is.na(result$flags), "", as.character(result$flags))
  .check("flags", identical(.flags, expected$flags))
  .rel <- .rel_diff(result$value, expected$value)
  .check("values", all(.rel <= 1e-9),
         sprintf("max relative difference %.3g, tolerance 1e-9", if (length(.rel)) max(.rel) else 0))
}}
if (!("plan_hash" %in% names(result))) {{
  .check("plan_hash", FALSE,
         "the installed opnca R package does not report plan_hash; it needs opnca-r 0.2.4 at commit 83fc2f3 or later")
}} else {{
  if (is.na(.expected_plan_hash)) .expected_plan_hash <- expected$plan_hash[1]
  .check("plan_hash",
         nrow(result) > 0 && all(result$plan_hash == .expected_plan_hash) &&
           nrow(result) == nrow(expected) && all(expected$plan_hash == .expected_plan_hash),
         .expected_plan_hash)
  .first_input <- if (nrow(result) > 0) result$input_hash[1] else NA_character_
  .check("input_hash",
         (is.na(.expected_input_hash) || identical(.first_input, .expected_input_hash)) &&
           nrow(result) == nrow(expected) && all(result$input_hash == expected$input_hash),
         .first_input)
}}
{group_check}.finish("plan_hash, input_hash, values, status, estimand and flags{groups_done}")
"##,
        plan_id = plan.id,
        groups_done = if groups.is_empty() {
            ""
        } else {
            ", groups and the grouped summary"
        },
    );
    Ok(format!("{version_check}{}\n{check}", call.join("\n")))
}

fn bioequivalence(plan: &PlanRecord, prepared: &Prepared) -> Result<String, String> {
    let s = Settings(&plan.resolved);
    let be = plan.request.bioequivalence.clone().unwrap_or_default();
    let complete_blocks = matches!(be.design, BeDesign::TwoByTwo | BeDesign::Williams);
    let population = format!(
        r##"# Analysis population, exactly as the run: (1) drop profiles whose rows are all
# excluded; (2) for complete-block designs (2x2, williams) also drop every remaining
# row of a subject whose set of PERIOD values differs from the set of all PERIOD
# values in the file (be.json reports them as non_evaluable_subjects).
.all_excluded <- tapply(data$EXCLUDED, data$PROFILE_KEY, all)
.dropped_profiles <- names(.all_excluded)[.all_excluded]
.keep <- !(data$PROFILE_KEY %in% .dropped_profiles)
.complete_blocks <- {complete}
.non_evaluable <- character(0)
if (.complete_blocks) {{
  .set_key <- function(p) paste(sort(unique(p), method = "radix"), collapse = "\r")
  .all_periods <- .set_key(data$PERIOD)
  .subjects <- unique(data$SUBJECT)
  .per_subject <- tapply(data$PERIOD[.keep], data$SUBJECT[.keep], .set_key)
  .complete <- names(.per_subject)[.per_subject == .all_periods]
  .non_evaluable <- setdiff(.subjects, .complete)
  .keep <- .keep & !(data$SUBJECT %in% .non_evaluable)
}}
data <- data[.keep, , drop = FALSE]
cat(sprintf("analysis population: %d profile(s) dropped as fully excluded, %d non-evaluable subject(s)\n",
            length(.dropped_profiles), length(.non_evaluable)))
# Profile ids as opnca's crossover reader builds them: SUBJECT_P<period>.
data$BE_PROFILE_ID <- paste0(data$SUBJECT, "_P", as.integer(data$PERIOD))
"##,
        complete = r_bool(complete_blocks),
    );
    let mut call = vec![
        "be <- opnca::opnca_bioequivalence(".to_string(),
        "  data,".to_string(),
    ];
    call.push(arg("id", r_str("BE_PROFILE_ID"), ""));
    call.push(arg("time", r_str(canonical::ACTUAL_TIME), ""));
    call.push(arg("concentration", r_str(canonical::CONC), ""));
    call.push(arg("dose", r_str(canonical::DOSE), ""));
    call.push(arg("route", r_str(canonical::ROUTE), ""));
    call.push(arg("period", r_str(canonical::PERIOD), ""));
    call.push(arg("treatment", r_str(canonical::TREATMENT), ""));
    call.push(arg(
        "sequence",
        col_or_null(prepared, canonical::SEQUENCE),
        "",
    ));
    call.push(arg("subject", r_str(canonical::SUBJECT), ""));
    call.push(arg(
        "design",
        r_str(be.design.token()),
        "# bioequivalence.design",
    ));
    call.push(arg("design_file", "NULL", "# canonical designs only"));
    call.push(arg("test_treatments", "NULL", ""));
    call.push(arg(
        "metrics",
        r_chr_vec(&plan.resolved.metrics),
        "# plan metrics",
    ));
    call.push(arg("alpha", r_num(be.alpha), "# bioequivalence.alpha"));
    call.push(arg(
        "lower_limit",
        r_num(be.lower_limit),
        "# bioequivalence.lower_limit",
    ));
    call.push(arg(
        "upper_limit",
        r_num(be.upper_limit),
        "# bioequivalence.upper_limit",
    ));
    call.push(arg(
        "rba_alpha",
        r_num(be.rba_alpha),
        "# bioequivalence.rba_alpha",
    ));
    call.push(arg(
        "joint",
        "FALSE",
        "# not part of an MCP bioequivalence run",
    ));
    call.push(arg(
        "bootstrap",
        "FALSE",
        "# not part of an MCP bioequivalence run",
    ));
    call.push(arg(
        "bootstrap_replicates",
        "1000L",
        "# unused (bootstrap = FALSE)",
    ));
    call.push(arg(
        "bootstrap_seed",
        "20260824",
        "# unused (bootstrap = FALSE)",
    ));
    call.push(arg(
        "sensitivity",
        r_bool(be.decision_sensitivity),
        "# bioequivalence.decision_sensitivity",
    ));
    call.push(arg("lloq", col_or_null(prepared, canonical::LLOQ), ""));
    call.push(arg("blq", r_str(canonical::BLQ), ""));
    call.push(arg("missing", r_str(canonical::MISSING), ""));
    call.push(arg("excluded", r_str(canonical::EXCLUDED), ""));
    for (name, key) in [
        ("blq_predose", "blq.predose"),
        ("blq_postdose", "blq.postdose"),
        ("blq_terminal", "blq.terminal"),
        ("missingness", "missingness.policy"),
        ("integration", "integration.method"),
        ("iv_bolus_c0", "integration.iv_bolus_c0"),
    ] {
        call.push(arg(name, r_str(s.str(key)?), s.note(key)));
    }
    call.push(format!(
        "  engine = {}  {}",
        r_str(s.str("engine.name")?),
        s.note("engine.name")
    ));
    call.push(")".into());
    let check = format!(
        r##"
# ---- Check against the run (be_summary.csv) -----------------------------------------
result <- as.data.frame(be)
expected <- .read_text_csv("be_summary.csv")
cat("opnca R reproduction check: plan {plan_id}, bioequivalence\n")
.check("rows", nrow(result) == nrow(expected), sprintf("R %d, run %d", nrow(result), nrow(expected)))
if (nrow(result) == nrow(expected)) {{
  .check("metric/treatments",
         identical(as.character(result$metric), expected$metric) &&
           identical(as.character(result$reference_treatment), expected$reference_treatment) &&
           identical(as.character(result$test_treatment), expected$test_treatment))
  .columns <- c(gmr = "gmr", log_diff = "log_diff", se_log_diff = "se_log_diff",
                ci_lower = "ci_lower", ci_upper = "ci_upper", intra_subject_cv = "intra_subject_cv",
                total_error_variance = "error_variance", df = "df", p_value_tost = "p_value_tost",
                rba_ci_lower = "rba_ci_lower", rba_ci_upper = "rba_ci_upper",
                p_value_difference = "p_value_difference")
  .rel <- unlist(lapply(names(.columns), function(r) .rel_diff(result[[r]], expected[[.columns[[r]]]])))
  .check("estimates", all(.rel <= 1e-9),
         sprintf("max relative difference %.3g, tolerance 1e-9", if (length(.rel)) max(.rel) else 0))
  .check("conclusions",
         identical(tolower(as.character(result$is_be_regulatory)), tolower(expected$is_be_regulatory)) &&
           identical(tolower(as.character(result$is_significantly_different)),
                     tolower(expected$is_significantly_different)))
}}
.finish("summaries, estimates and conclusions")
"##,
        plan_id = plan.id,
    );
    Ok(format!("{population}\n{}\n{check}", call.join("\n")))
}

fn outliers(plan: &PlanRecord, prepared: &Prepared) -> Result<String, String> {
    let s = Settings(&plan.resolved);
    let o = plan.request.outliers.clone().unwrap_or_default();
    let group_by = o.group_by.as_ref().filter(|g| !g.is_empty());
    let mut call = Vec::new();
    if group_by.is_some() {
        call.push(
            "if (!(\"group_by\" %in% names(formals(opnca::screen_outliers)))) {\n  stop(\"this run compares within groups (outliers.group_by); it needs an opnca R package with screen_outliers(group_by = ) (opnca-r#55)\", call. = FALSE)\n}"
                .to_string(),
        );
        call.push(
            "# Grouped: trajectory screening is attempted in every stratum; a stratum under 3 profiles\n# is reported as not screened (the run does the same), not pooled."
                .to_string(),
        );
        call.push(".run_trajectory <- TRUE".to_string());
    } else {
        call.push(
            "# Trajectory screening needs at least 3 profiles; the run skips it otherwise."
                .to_string(),
        );
        call.push(".run_trajectory <- length(unique(data$PROFILE_KEY)) >= 3L".to_string());
    }
    call.push("screen <- opnca::screen_outliers(".to_string());
    call.push("  data,".to_string());
    call.push(arg("id", r_str(canonical::PROFILE_KEY), ""));
    call.push(arg("time", r_str(canonical::ACTUAL_TIME), ""));
    call.push(arg("concentration", r_str(canonical::CONC), ""));
    call.push(arg("dose", r_str(canonical::DOSE), ""));
    call.push(arg("route", r_str(canonical::ROUTE), ""));
    call.push(arg("lloq_col", col_or_null(prepared, canonical::LLOQ), ""));
    call.push(arg("blq_col", r_str(canonical::BLQ), ""));
    call.push(arg("missing_col", r_str(canonical::MISSING), ""));
    call.push(arg("excluded_col", r_str(canonical::EXCLUDED), ""));
    if let Some(cols) = group_by {
        call.push(arg(
            "group_by",
            r_named_group_by(cols),
            "# outliers.group_by (compare within groups; labelled by source column)",
        ));
    }
    for (name, key) in [
        ("integration", "integration.method"),
        ("iv_bolus_c0", "integration.iv_bolus_c0"),
        ("blq_predose", "blq.predose"),
        ("blq_postdose", "blq.postdose"),
        ("blq_terminal", "blq.terminal"),
        ("missingness", "missingness.policy"),
    ] {
        call.push(arg(name, r_str(s.str(key)?), s.note(key)));
    }
    call.push(arg(
        "scale",
        r_str(match o.scale {
            OutlierScaleChoice::Identity => "identity",
            OutlierScaleChoice::Log => "log",
        }),
        "# outliers.scale",
    ));
    call.push("  rules = opnca::point_outlier_rules(".into());
    call.push(arg(
        "  zscore",
        r_num(o.zscore_threshold),
        "# outliers.zscore_threshold",
    ));
    call.push(arg(
        "  mad",
        r_num(o.mad_threshold),
        "# outliers.mad_threshold",
    ));
    call.push(arg(
        "  iqr",
        r_num(o.iqr_multiplier),
        "# outliers.iqr_multiplier",
    ));
    call.push(arg(
        "  dixon_alpha",
        r_num(o.dixon_alpha),
        "# outliers.dixon_alpha",
    ));
    call.push(arg(
        "  grubbs_alpha",
        r_num(o.grubbs_alpha),
        "# outliers.grubbs_alpha",
    ));
    call.push(format!(
        "    max_curvature = {}  # outliers.max_curvature",
        r_num(o.max_curvature)
    ));
    call.push("  ),".into());
    call.push(arg(
        "trajectory_quantile",
        r_num(o.trajectory_quantile),
        "# outliers.trajectory_quantile",
    ));
    call.push(arg(
        "metrics",
        r_chr_vec(&plan.resolved.metrics),
        "# plan metrics",
    ));
    call.push(arg("run_observation", "TRUE", ""));
    call.push(arg("run_trajectory", ".run_trajectory", ""));
    call.push(arg("run_metric", "TRUE", ""));
    call.push(arg(
        "loto_sensitivity",
        r_bool(o.loto_sensitivity),
        "# outliers.loto_sensitivity",
    ));
    call.push(arg(
        "bias_sensitivity",
        r_bool(o.bias_sensitivity),
        "# outliers.bias_sensitivity",
    ));
    call.push(format!(
        "  engine = {}  {}",
        r_str(s.str("engine.name")?),
        s.note("engine.name")
    ));
    call.push(")".into());
    let check = format!(
        r##"
# ---- Check against the run (outliers.json; needs jsonlite) --------------------------
if (!requireNamespace("jsonlite", quietly = TRUE)) {{
  stop("the comparison with outliers.json needs the jsonlite package", call. = FALSE)
}}
run <- jsonlite::fromJSON("outliers.json", simplifyVector = FALSE)
cat("opnca R reproduction check: plan {plan_id}, outlier screening\n")
.key <- function(pid, time, rule) paste(pid, sprintf("%.17g", as.numeric(time)), rule, sep = "\r")
.obs_r <- screen$observation_outliers
.obs_e <- run$observation$triggers
.keys_r <- if (nrow(.obs_r) > 0) sort(.key(.obs_r$profile_id, .obs_r$actual_time, .obs_r$rule)) else character(0)
.keys_e <- sort(vapply(.obs_e, function(t) .key(t$profile_id, t$actual_time, t$rule), character(1)))
.check("tier 1 observation flags", identical(.keys_r, .keys_e), sprintf("R %d, run %d", length(.keys_r), length(.keys_e)))
if (identical(.keys_r, .keys_e) && length(.keys_r) > 0) {{
  .stat_r <- .obs_r$test_statistic[order(.key(.obs_r$profile_id, .obs_r$actual_time, .obs_r$rule))]
  .stat_e <- vapply(.obs_e, function(t) as.numeric(t$test_statistic), numeric(1))[
    order(vapply(.obs_e, function(t) .key(t$profile_id, t$actual_time, t$rule), character(1)))]
  .rel <- .rel_diff(.stat_r, .stat_e)
  .check("tier 1 test statistics", all(.rel <= 1e-9), sprintf("max relative difference %.3g", max(.rel)))
}}
if (.run_trajectory) {{
  .traj_r <- sort(as.character(screen$trajectory_outliers$profile_id[screen$trajectory_outliers$flagged_trajectory]))
  .traj_e <- sort(unlist(run$trajectory$flagged_profiles))
  if (is.null(.traj_e)) .traj_e <- character(0)
  .check("tier 2 trajectory flags", identical(.traj_r, .traj_e), sprintf("R %d, run %d", length(.traj_r), length(.traj_e)))
}}
.met_key <- function(metric, pid, rule) paste(metric, pid, rule, sep = "\r")
.met_r <- screen$metric_outliers
.mk_r <- if (nrow(.met_r) > 0) sort(.met_key(.met_r$metric, .met_r$profile_id, .met_r$rule)) else character(0)
.mk_e <- sort(unlist(lapply(run$metric, function(m)
  vapply(m$triggers, function(t) .met_key(m$metric, t$profile_id, t$rule), character(1)))))
if (is.null(.mk_e)) .mk_e <- character(0)
.check("tier 3 metric flags", identical(.mk_r, .mk_e), sprintf("R %d, run %d", length(.mk_r), length(.mk_e)))
{strata_check}.finish("tier 1-3 flags and tier 1 statistics{strata_done}")
"##,
        plan_id = plan.id,
        strata_check = if group_by.is_some() {
            r##"# Comparison strata (issue #72): the same groups, with the same profile counts.
.strata_r <- screen$strata
.strata_e <- run$comparison_strata
.lab_r <- if (is.null(.strata_r)) character(0) else as.character(.strata_r$stratum)
.lab_e <- vapply(.strata_e, function(s) s$label, character(1))
.check("comparison strata", identical(sort(.lab_r), sort(.lab_e)), sprintf("R %d, run %d", length(.lab_r), length(.lab_e)))
if (identical(sort(.lab_r), sort(.lab_e))) {
  .n_r <- setNames(as.integer(.strata_r$n_profiles), .lab_r)[sort(.lab_e)]
  .n_e <- setNames(vapply(.strata_e, function(s) as.integer(s$n_profiles), integer(1)), .lab_e)[sort(.lab_e)]
  .check("comparison stratum sizes", identical(.n_r, .n_e))
}
"##
        } else {
            ""
        },
        strata_done = if group_by.is_some() {
            ", comparison strata"
        } else {
            ""
        },
    );
    Ok(format!("{}\n{check}", call.join("\n")))
}

/// A self-contained R script that reproduces a run of `plan` on `dataset` with the
/// opnca R package and checks the result against the run's artifacts. `expected`
/// carries the run's `plan_hash` / `input_hash` (calculate runs).
///
/// Returns `Err(reason)` when the plan cannot be reproduced exactly in R.
pub fn script(
    plan: &PlanRecord,
    dataset: &DatasetRecord,
    expected: Option<&ExpectedHashes>,
) -> Result<String, String> {
    let prepared = dataset.prepared.as_ref().ok_or_else(|| {
        format!(
            "{} is a raw dataset; runs use prepared datasets",
            dataset.id
        )
    })?;
    if dataset.digest != plan.dataset_digest {
        return Err("the dataset does not match the plan's dataset digest".into());
    }
    check_reproducible(plan, prepared)?;
    let body = match plan.request.analysis {
        AnalysisKind::Calculate => calculate(plan, prepared, expected)?,
        AnalysisKind::Bioequivalence => bioequivalence(plan, prepared)?,
        AnalysisKind::Outliers => outliers(plan, prepared)?,
    };
    Ok(format!(
        "{}\n\n{PRELUDE}\n{}\n{body}",
        header(plan, dataset, expected),
        data_block(prepared)
    ))
}
