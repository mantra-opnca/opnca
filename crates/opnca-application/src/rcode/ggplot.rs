//! ggplot2 plotting recipes over run artifacts.
//!
//! Each recipe is a fixed template. The generated code uses ggplot2 and base R only
//! (plus jsonlite where a JSON artifact is read), reads the run's artifacts by file name
//! from the working directory, ends with an explicit `print(p)` and a `ggsave()` line
//! (commented unless [`RecipeOptions::save_as`] is given), and states in its header
//! what the plot shows and what it does not prove.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{r_bool, r_comment, r_num, r_str};
use crate::plan::{AnalysisKind, PlanRecord};

/// A plotting recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Recipe {
    /// Concentration against actual time per profile (linear or log axis), with BLQ,
    /// missing and excluded samples marked by shape. Any run (`data.csv`).
    ConcTime,
    /// Observations, the selected terminal suffix and the fitted terminal line from
    /// `terminal.csv` (log axis). Calculate runs.
    TerminalFit,
    /// All profiles on one panel, optionally coloured by an identity column. Any run.
    Spaghetti,
    /// Box and jittered points of one metric, one facet per estimand (calculate,
    /// `results.csv`) or per-treatment exposures (bioequivalence, `exposures.csv`).
    MetricDistribution,
    /// GMR with its confidence interval against the plan's limits. Bioequivalence runs.
    BeForest,
    /// Concentration-time with tier-1 flagged samples marked. Outlier-screening runs.
    OutlierFlags,
    /// Paired primary-versus-branch values from a scenario comparison
    /// (`comparison.csv`), status flips marked. Calculate comparisons.
    ScenarioDeltas,
}

impl Recipe {
    pub const ALL: [Recipe; 7] = [
        Recipe::ConcTime,
        Recipe::TerminalFit,
        Recipe::Spaghetti,
        Recipe::MetricDistribution,
        Recipe::BeForest,
        Recipe::OutlierFlags,
        Recipe::ScenarioDeltas,
    ];

    pub fn token(self) -> &'static str {
        match self {
            Recipe::ConcTime => "conc_time",
            Recipe::TerminalFit => "terminal_fit",
            Recipe::Spaghetti => "spaghetti",
            Recipe::MetricDistribution => "metric_distribution",
            Recipe::BeForest => "be_forest",
            Recipe::OutlierFlags => "outlier_flags",
            Recipe::ScenarioDeltas => "scenario_deltas",
        }
    }

    /// Why the recipe does not apply to an analysis kind, if it does not.
    pub fn refusal(self, kind: AnalysisKind) -> Option<&'static str> {
        use AnalysisKind::*;
        match (self, kind) {
            (Recipe::ConcTime | Recipe::Spaghetti, _) => None,
            (Recipe::TerminalFit, Calculate) => None,
            (Recipe::TerminalFit, _) => Some("terminal_fit needs observations.csv and terminal.csv, which only calculate runs write"),
            (Recipe::MetricDistribution, Calculate | Bioequivalence) => None,
            (Recipe::MetricDistribution, Outliers) => Some("metric_distribution needs per-profile metrics (results.csv from a calculate run or exposures.csv from a bioequivalence run); outlier runs write only flags"),
            (Recipe::BeForest, Bioequivalence) => None,
            (Recipe::BeForest, _) => Some("be_forest needs be_summary.csv, which only bioequivalence runs write"),
            (Recipe::OutlierFlags, Outliers) => None,
            (Recipe::OutlierFlags, _) => Some("outlier_flags needs outliers.json, which only outlier-screening runs write"),
            (Recipe::ScenarioDeltas, Calculate) => None,
            (Recipe::ScenarioDeltas, _) => Some("scenario_deltas needs paired metric rows in comparison.csv, which compare_scenarios writes for calculate runs only"),
        }
    }
}

/// Options of a recipe. Options that a recipe does not use are rejected, not ignored.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecipeOptions {
    /// Log10 concentration axis (conc_time, spaghetti, outlier_flags; terminal_fit is
    /// always on a log axis).
    #[serde(default)]
    pub log_scale: bool,
    /// Metric token (metric_distribution: defaults to the plan's first metric;
    /// scenario_deltas: defaults to every metric). Must be one of the plan's metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    /// Column of data.csv to colour profiles by (spaghetti): TREATMENT, PERIOD,
    /// SEQUENCE, STUDY, ANALYTE, OCCASION or ROUTE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_by: Option<String>,
    /// Maximum number of profile panels (conc_time, terminal_fit, outlier_flags);
    /// default 24, at most 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 100))]
    pub max_profiles: Option<u32>,
    /// File name for an active `ggsave()` at the end (`.png`, `.pdf` or `.jpeg`, no
    /// directories). Without it the `ggsave()` line is left commented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_as: Option<String>,
}

/// Generated plotting code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecipeCode {
    pub recipe: Recipe,
    /// R code (ggplot2, base R and, for JSON inputs, jsonlite).
    pub code: String,
    /// Artifact file names the code reads from the working directory.
    pub inputs: Vec<String>,
    /// What the plot displays.
    pub shows: String,
    /// What the plot does not show or prove.
    pub does_not_show: String,
}

const COLOR_COLUMNS: &[&str] = &[
    "TREATMENT",
    "PERIOD",
    "SEQUENCE",
    "STUDY",
    "ANALYTE",
    "OCCASION",
    "ROUTE",
];

/// Exposure metrics drawn on a log axis by metric_distribution.
const LOG_METRICS: &[&str] = &[
    "cmax",
    "cmin",
    "clast",
    "c0",
    "auclast",
    "aucpartial",
    "auctau",
    "aumclast",
    "aucinf_obs",
    "aucinf_pred",
    "aumcinf_obs",
    "aumcinf_pred",
    "cavgss",
    "cmax_dn",
    "auclast_dn",
];

fn valid_file_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    !name.is_empty()
        && name.len() <= 100
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && [".png", ".pdf", ".jpeg", ".jpg"]
            .iter()
            .any(|e| lower.ends_with(e))
}

fn check_options(recipe: Recipe, plan: &PlanRecord, o: &RecipeOptions) -> Result<(), String> {
    let r = recipe.token();
    if o.log_scale
        && !matches!(
            recipe,
            Recipe::ConcTime | Recipe::Spaghetti | Recipe::OutlierFlags
        )
    {
        return Err(format!(
            "log_scale applies to conc_time, spaghetti and outlier_flags, not {r}{}",
            if recipe == Recipe::TerminalFit {
                " (terminal_fit is always on a log axis)"
            } else if recipe == Recipe::MetricDistribution {
                " (exposure metrics are drawn on a log axis automatically)"
            } else {
                ""
            }
        ));
    }
    if let Some(m) = &o.metric {
        if !matches!(recipe, Recipe::MetricDistribution | Recipe::ScenarioDeltas) {
            return Err(format!(
                "metric applies to metric_distribution and scenario_deltas, not {r}"
            ));
        }
        if !plan.resolved.metrics.iter().any(|x| x == m) {
            return Err(format!(
                "metric {m:?} is not one of the plan's metrics ({})",
                plan.resolved.metrics.join(", ")
            ));
        }
    }
    if let Some(c) = &o.color_by {
        if recipe != Recipe::Spaghetti {
            return Err(format!("color_by applies to spaghetti only, not {r}"));
        }
        if !COLOR_COLUMNS.contains(&c.as_str()) && !plan.group_columns.iter().any(|g| g == c) {
            let mut allowed: Vec<&str> = COLOR_COLUMNS.to_vec();
            allowed.extend(plan.group_columns.iter().map(String::as_str));
            return Err(format!(
                "color_by must be one of {} (a column of data.csv or a declared grouping column)",
                allowed.join(", ")
            ));
        }
    }
    if let Some(n) = o.max_profiles {
        if !matches!(
            recipe,
            Recipe::ConcTime | Recipe::TerminalFit | Recipe::OutlierFlags
        ) {
            return Err(format!(
                "max_profiles applies to conc_time, terminal_fit and outlier_flags, not {r}"
            ));
        }
        if !(1..=100).contains(&n) {
            return Err("max_profiles must be between 1 and 100".into());
        }
    }
    if let Some(f) = &o.save_as {
        if !valid_file_name(f) {
            return Err("save_as must be a plain file name (letters, digits, '_', '-', '.') ending in .png, .pdf, .jpeg or .jpg".into());
        }
    }
    Ok(())
}

const COMMON: &str = r##"library(ggplot2)
.palette <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
.theme <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#e1e0d9", linewidth = 0.3),
        strip.text = element_text(face = "bold", hjust = 0),
        legend.position = "bottom",
        plot.caption = element_text(colour = "#52514e", hjust = 0))
.read_text_csv <- function(path) {
  if (!file.exists(path)) {
    stop(path, " not found: run this code with the run's artifacts directory as the working directory", call. = FALSE)
  }
  utils::read.csv(path, colClasses = "character", na.strings = character(0),
                  check.names = FALSE, stringsAsFactors = FALSE, encoding = "UTF-8")
}
.num <- function(x) suppressWarnings(as.numeric(x))
.wrap <- function(x, width = 110) paste(strwrap(x, width), collapse = "\n")
"##;

fn header(recipe: Recipe, plan: &PlanRecord, inputs: &[&str], shows: &str, not: &str) -> String {
    let build = crate::build_info::current();
    r_comment(&format!(
        "opnca ggplot2 recipe: {} (plan {}, {:?} analysis)\n\
         Generated by opnca {} (commit {}) from a fixed template; it was not written by a\n\
         language model. Run it with the run's artifacts directory as the working directory.\n\
         Inputs: {}\n\
         Shows: {shows}\n\
         Does not show or prove: {not}",
        recipe.token(),
        plan.id,
        plan.request.analysis,
        build.package_version,
        build.commit,
        inputs.join(", ")
    ))
}

fn footer(recipe: Recipe, o: &RecipeOptions) -> String {
    match &o.save_as {
        Some(f) => format!(
            "print(p)\nggsave({}, p, width = 8, height = 6, dpi = 150)\n",
            r_str(f)
        ),
        None => format!(
            "print(p)\n# ggsave(\"{}.png\", p, width = 8, height = 6, dpi = 150)\n",
            recipe.token()
        ),
    }
}

/// R code fragment computing `d$STATE` and `d$Y` from data.csv (shared by conc_time
/// and outlier_flags).
const STATES: &str = r##"d <- .read_text_csv("data.csv")
d$ACTUAL_TIME <- .num(d$ACTUAL_TIME)
d$CONC <- .num(d$CONC)
.lloq <- if ("LLOQ" %in% names(d)) .num(d$LLOQ) else rep(NA_real_, nrow(d))
d$STATE <- ifelse(d$EXCLUDED == "true", "excluded",
           ifelse(d$MISSING == "true", "missing",
           ifelse(d$BLQ == "true", "BLQ", "observed")))
d$STATE <- factor(d$STATE, levels = c("observed", "BLQ", "missing", "excluded"))
# BLQ samples are drawn at the LLOQ when it is known (otherwise at the reported value);
# samples without a drawable concentration are counted in the caption.
d$Y <- ifelse(d$STATE == "BLQ" & !is.na(.lloq), .lloq, d$CONC)
.all_profiles <- unique(d$PROFILE_KEY)
"##;

fn conc_time(plan: &PlanRecord, o: &RecipeOptions) -> (String, Vec<&'static str>, String, String) {
    let n = o.max_profiles.unwrap_or(24);
    let shows = format!(
        "Concentration (ng/mL) against actual time since dose (h), one panel per profile (the first {n} profiles in data.csv order), on a {} axis. Observed samples are joined by a grey line; BLQ samples (drawn at the LLOQ when it is known), missing and excluded samples are marked by shape and colour.",
        if o.log_scale { "log10 concentration" } else { "linear" }
    );
    let not = "It does not show the BLQ substitution, missing-sample bridging or integration rule the analysis used, nominal times, or any fitted model; the line between samples is not the AUC integration path. Samples without a concentration (or non-positive on a log axis) are not drawn. An unusual-looking point is not evidence of a data error.".to_string();
    let code = format!(
        r##"{STATES}.log <- {log}
.not_drawn <- sum(is.na(d$Y) | (.log & !is.na(d$Y) & d$Y <= 0))
d <- d[!is.na(d$Y) & (!.log | d$Y > 0), , drop = FALSE]
.shown <- utils::head(.all_profiles, {n}L)
d <- d[d$PROFILE_KEY %in% .shown, , drop = FALSE]
d$PROFILE_KEY <- factor(d$PROFILE_KEY, levels = .shown)
.line <- d[d$STATE == "observed", , drop = FALSE]
.line <- .line[order(.line$PROFILE_KEY, .line$ACTUAL_TIME), , drop = FALSE]
p <- ggplot(d, aes(x = ACTUAL_TIME, y = Y)) +
  geom_line(data = .line, aes(group = PROFILE_KEY), colour = "#898781", linewidth = 0.5) +
  geom_point(aes(shape = STATE, colour = STATE), size = 2.2, stroke = 0.9) +
  scale_shape_manual(values = c(observed = 16, BLQ = 6, missing = 4, excluded = 1), name = "Sample") +
  scale_colour_manual(values = c(observed = .palette[1], BLQ = .palette[2], missing = .palette[3], excluded = .palette[4]), name = "Sample") +
  facet_wrap(~PROFILE_KEY, scales = "free_y") +
  labs(x = "Actual time since dose (h)", y = "Concentration (ng/mL)",
       title = "Concentration-time profiles",
       caption = .wrap(sprintf("Plan {plan}. %d of %d profile(s) shown; %d sample(s) not drawn (no concentration%s).",
                         length(.shown), length(.all_profiles), .not_drawn, if (.log) " or not positive" else ""))) +
  .theme
if (.log) p <- p + scale_y_log10()
"##,
        log = r_bool(o.log_scale),
        plan = plan.id,
    );
    (code, vec!["data.csv"], shows, not)
}

fn terminal_fit(
    plan: &PlanRecord,
    o: &RecipeOptions,
) -> (String, Vec<&'static str>, String, String) {
    let n = o.max_profiles.unwrap_or(24);
    let shows = format!(
        "For each profile (the first {n}): the concentrations the analysis used (CONC_PREPARED from observations.csv) on a log10 axis, the selected terminal suffix highlighted, and the fitted terminal line exp(INTERCEPT - LAMBDA_Z * (t - ANCHOR_TIME)) drawn over the selected suffix from the values the run's engine exported in terminal.csv (nothing is refitted). Panel titles give lambda_z, half-life and adjusted R^2."
    );
    let not = "A line that looks good does not validate the terminal phase: it shows only the suffix the plan's selection rule chose, not the rejected candidates or whether the phase is truly log-linear. It does not show uncertainty, and it does not show model-assisted (censored-likelihood or multiple-imputation) terminal estimates, which are separate estimands in results.csv.".to_string();
    let code = format!(
        r##"obs <- .read_text_csv("observations.csv")
term <- .read_text_csv("terminal.csv")
obs$ACTUAL_TIME <- .num(obs$ACTUAL_TIME)
obs$CONC_PREPARED <- .num(obs$CONC_PREPARED)
obs$IN_TERMINAL <- obs$IN_TERMINAL == "true"
for (.c in c("START_TIME", "LAMBDA_Z", "INTERCEPT", "ANCHOR_TIME", "ADJ_R2", "HALF_LIFE", "TLAST")) {{
  term[[.c]] <- .num(term[[.c]])
}}
.all_profiles <- unique(obs$PROFILE_KEY)
.shown <- utils::head(.all_profiles, {n}L)
.fits <- term[term$SELECTED == "true" & is.finite(term$LAMBDA_Z) & is.finite(term$INTERCEPT) &
                is.finite(term$ANCHOR_TIME) & term$PROFILE_KEY %in% .shown, , drop = FALSE]
# The fitted line spans the selected suffix: its first and last points.
.in_term <- obs[obs$IN_TERMINAL, , drop = FALSE]
.end <- tapply(.in_term$ACTUAL_TIME, .in_term$PROFILE_KEY, max)
.fits$END_TIME <- ifelse(is.na(.end[.fits$PROFILE_KEY]), .fits$TLAST, .end[.fits$PROFILE_KEY])
.k <- 50L
line <- .fits[rep(seq_len(nrow(.fits)), each = .k), c("PROFILE_KEY", "INTERCEPT", "LAMBDA_Z", "ANCHOR_TIME", "START_TIME", "END_TIME"), drop = FALSE]
.u <- rep(seq(0, 1, length.out = .k), times = nrow(.fits))
line$ACTUAL_TIME <- line$START_TIME + .u * (line$END_TIME - line$START_TIME)
line$FITTED <- exp(line$INTERCEPT - line$LAMBDA_Z * (line$ACTUAL_TIME - line$ANCHOR_TIME))
pts <- obs[obs$PROFILE_KEY %in% .shown & is.finite(obs$CONC_PREPARED) & obs$CONC_PREPARED > 0, , drop = FALSE]
pts$POINT <- factor(ifelse(pts$IN_TERMINAL, "selected terminal suffix", "other used sample"),
                    levels = c("selected terminal suffix", "other used sample"))
.label <- setNames(rep("no terminal fit selected", length(.shown)), .shown)
.label[.fits$PROFILE_KEY] <- sprintf("lambda_z %.4g 1/h, t1/2 %.3g h\nadj. R2 %.4f",
                                     .fits$LAMBDA_Z, .fits$HALF_LIFE, .fits$ADJ_R2)
.facet <- function(k) factor(paste0(k, "\n", .label[k]), levels = paste0(.shown, "\n", .label[.shown]))
pts$FACET <- .facet(pts$PROFILE_KEY)
line$FACET <- .facet(line$PROFILE_KEY)
p <- ggplot(pts, aes(x = ACTUAL_TIME, y = CONC_PREPARED)) +
  geom_line(data = line, aes(y = FITTED, group = FACET), colour = .palette[2], linewidth = 0.8) +
  geom_point(aes(shape = POINT, colour = POINT), size = 2.2) +
  scale_shape_manual(values = c("selected terminal suffix" = 16, "other used sample" = 1), name = NULL) +
  scale_colour_manual(values = c("selected terminal suffix" = .palette[1], "other used sample" = "#898781"), name = NULL) +
  scale_y_log10() +
  facet_wrap(~FACET, scales = "free") +
  labs(x = "Actual time since dose (h)", y = "Concentration used (ng/mL, log scale)",
       title = "Selected terminal phase and fitted line",
       caption = .wrap(sprintf("Plan {plan}. %d of %d profile(s) shown; %d with a selected terminal fit. Line: exp(INTERCEPT - LAMBDA_Z * (t - ANCHOR_TIME)) from terminal.csv.",
                         length(.shown), length(.all_profiles), nrow(.fits)))) +
  .theme
"##,
        plan = plan.id,
    );
    (code, vec!["observations.csv", "terminal.csv"], shows, not)
}

fn spaghetti(plan: &PlanRecord, o: &RecipeOptions) -> (String, Vec<&'static str>, String, String) {
    let group = o.color_by.clone();
    let shows =
        format!(
        "All profiles' observed concentrations on one panel, one line per profile, on a {} axis{}.",
        if o.log_scale { "log10 concentration" } else { "linear" },
        group
            .as_deref()
            .map(|g| format!(", coloured by {g} (up to 8 groups)"))
            .unwrap_or_default()
    );
    let not = "Only samples with state observed are drawn: BLQ, missing and excluded samples are omitted. It shows no statistical difference between groups, no pairing of a subject's profiles across periods, and overlapping lines can hide individual profiles.".to_string();
    let colour = match &group {
        Some(g) => format!(
            r##".group <- {g}
.column <- {column}
if (!(.column %in% names(d))) {{
  stop("data.csv has no ", .column, " column (it was not mapped for this dataset)", call. = FALSE)
}}
d$GROUP <- ifelse(is.na(d[[.column]]) | d[[.column]] == "", "(missing)", as.character(d[[.column]]))
.levels <- sort(unique(d$GROUP), method = "radix")
if (length(.levels) > 8L) {{
  .note <- sprintf(" More than 8 %s groups (%d): not coloured.", .group, length(.levels))
  d$GROUP <- "all profiles"
  .levels <- "all profiles"
}} else {{
  .note <- ""
}}
d$GROUP <- factor(d$GROUP, levels = .levels)
p <- ggplot(d, aes(x = ACTUAL_TIME, y = CONC, group = PROFILE_KEY, colour = GROUP)) +
  scale_colour_manual(values = setNames(.palette[seq_along(.levels)], .levels), name = .group)
"##,
            g = r_str(g),
            column = r_str(&if plan.group_columns.iter().any(|x| x == g) {
                crate::dataset::canonical::group_header(g)
            } else {
                g.clone()
            }),
        ),
        None => r##".note <- ""
p <- ggplot(d, aes(x = ACTUAL_TIME, y = CONC, group = PROFILE_KEY, colour = "profile")) +
  scale_colour_manual(values = c(profile = .palette[1]), guide = "none")
"##
        .to_string(),
    };
    let code = format!(
        r##"d <- .read_text_csv("data.csv")
d$ACTUAL_TIME <- .num(d$ACTUAL_TIME)
d$CONC <- .num(d$CONC)
.log <- {log}
.n_profiles <- length(unique(d$PROFILE_KEY))
d <- d[d$BLQ != "true" & d$MISSING != "true" & d$EXCLUDED != "true" & is.finite(d$CONC) &
         (!.log | d$CONC > 0), , drop = FALSE]
d <- d[order(d$PROFILE_KEY, d$ACTUAL_TIME), , drop = FALSE]
{colour}p <- p +
  geom_line(alpha = 0.6, linewidth = 0.5) +
  geom_point(size = 0.9, alpha = 0.6) +
  labs(x = "Actual time since dose (h)", y = "Concentration (ng/mL)",
       title = "All concentration-time profiles",
       caption = .wrap(sprintf("Plan {plan}. %d profile(s); observed samples only.%s", .n_profiles, .note))) +
  .theme
if (.log) p <- p + scale_y_log10()
"##,
        log = r_bool(o.log_scale),
        plan = plan.id,
    );
    (code, vec!["data.csv"], shows, not)
}

fn metric_distribution(
    plan: &PlanRecord,
    o: &RecipeOptions,
) -> (String, Vec<&'static str>, String, String) {
    let metric = o
        .metric
        .clone()
        .unwrap_or_else(|| plan.resolved.metrics.first().cloned().unwrap_or_default());
    let log = LOG_METRICS.contains(&metric.as_str());
    let axis = if log { "log10" } else { "linear" };
    if plan.request.analysis == AnalysisKind::Bioequivalence {
        let shows = format!(
            "Per-profile {metric} used by the bioequivalence model (exposures.csv), one box with jittered points per treatment, a subject's profiles joined by thin lines, on a {axis} axis."
        );
        let not = "It is descriptive: it does not show the GMR, its confidence interval or the bioequivalence conclusion (see be_forest), period or sequence effects, or profiles outside the analysis population.".to_string();
        let code = format!(
            r##"e <- .read_text_csv("exposures.csv")
e <- e[e$METRIC == {m}, , drop = FALSE]
e$VALUE <- .num(e$VALUE)
.total <- nrow(e)
.log <- {log}
e <- e[is.finite(e$VALUE) & (!.log | e$VALUE > 0), , drop = FALSE]
p <- ggplot(e, aes(x = TREATMENT, y = VALUE)) +
  geom_line(aes(group = SUBJECT_INDEX), colour = "#c3c2b7", linewidth = 0.3) +
  geom_boxplot(outlier.shape = NA, width = 0.45, colour = "#52514e", fill = NA) +
  geom_point(aes(colour = TREATMENT), size = 1.8, alpha = 0.8) +
  scale_colour_manual(values = setNames(.palette[seq_along(unique(e$TREATMENT))], sort(unique(e$TREATMENT), method = "radix")), guide = "none") +
  labs(x = "Treatment", y = {ylab},
       title = sprintf("%s by treatment", {m}),
       caption = .wrap(sprintf("Plan {plan}. %d of %d profile value(s) drawn (missing{pos} values omitted).", nrow(e), .total))) +
  .theme
if (.log) p <- p + scale_y_log10()
"##,
            m = r_str(&metric),
            log = r_bool(log),
            ylab = r_str(&format!("{metric} (exposures.csv)")),
            plan = plan.id,
            pos = if log { " or non-positive" } else { "" },
        );
        return (code, vec!["exposures.csv"], shows, not);
    }
    let shows = format!(
        "Per-profile values of {metric} with status ok from results.csv: a box with jittered points, one panel per estimand (and per sensitivity shift for multiple imputation), on a {axis} axis."
    );
    let not = "Estimands are never pooled: observed-only, model-assisted and multiple-imputation values are different estimands and appear in separate panels. Rows whose status is not ok are omitted (counted in the caption). It does not show the uncertainty of individual estimates, and the box is a description, not a test.".to_string();
    let code = format!(
        r##"r <- .read_text_csv("results.csv")
r <- r[r$metric == {m}, , drop = FALSE]
.total <- nrow(r)
r$value <- .num(r$value)
.log <- {log}
r <- r[r$status == "ok" & is.finite(r$value) & (!.log | r$value > 0), , drop = FALSE]
.shift <- if ("sensitivity_shift_log" %in% names(r)) r$sensitivity_shift_log else rep("", nrow(r))
r$FACET <- ifelse(nzchar(.shift), paste0(r$estimand, " (log shift ", .shift, ")"), r$estimand)
.unit <- if (nrow(r) > 0) r$unit[1] else ""
p <- ggplot(r, aes(x = FACET, y = value)) +
  geom_boxplot(outlier.shape = NA, width = 0.45, colour = "#52514e") +
  geom_point(position = position_jitter(width = 0.08, height = 0, seed = 1), size = 1.8, alpha = 0.8, colour = .palette[1]) +
  facet_wrap(~FACET, scales = "free_x") +
  labs(x = NULL, y = sprintf("%s (%s)", {m}, .unit),
       title = sprintf("Distribution of %s by estimand", {m}),
       caption = .wrap(sprintf("Plan {plan}. %d of %d row(s) drawn (status ok{pos}).", nrow(r), .total))) +
  .theme +
  theme(axis.text.x = element_blank())
if (.log) p <- p + scale_y_log10()
"##,
        m = r_str(&metric),
        log = r_bool(log),
        plan = plan.id,
        pos = if log { ", positive" } else { "" },
    );
    (code, vec!["results.csv"], shows, not)
}

fn be_forest(plan: &PlanRecord) -> (String, Vec<&'static str>, String, String) {
    let be = plan.request.bioequivalence.clone().unwrap_or_default();
    let level = ((1.0 - 2.0 * be.alpha) * 100.0 * 1e9).round() / 1e9;
    let shows = format!(
        "The geometric mean ratio (test/reference) and its {level}% confidence interval for each metric and test treatment from be_summary.csv, against the plan's limits {} and {} (dashed) and 1 (grey), on a log axis.",
        be.lower_limit, be.upper_limit
    );
    let not = "It does not by itself establish bioequivalence: it does not show the analysis population (fully excluded profiles and non-evaluable subjects, see be.json), model assumptions, reference-scaled or other regional criteria, or power.".to_string();
    let code = format!(
        r##"s <- .read_text_csv("be_summary.csv")
for (.c in c("gmr", "ci_lower", "ci_upper")) s[[.c]] <- .num(s[[.c]])
.lower <- {lo}
.upper <- {up}
s$LABEL <- sprintf("%s: %s vs %s", s$metric, s$test_treatment, s$reference_treatment)
s$LABEL <- factor(s$LABEL, levels = rev(unique(s$LABEL)))
s$WITHIN <- ifelse(s$ci_lower >= .lower & s$ci_upper <= .upper, "CI within limits", "CI not within limits")
s$TEXT <- sprintf("%.4f (%.4f, %.4f)", s$gmr, s$ci_lower, s$ci_upper)
p <- ggplot(s, aes(y = LABEL)) +
  geom_vline(xintercept = 1, colour = "#c3c2b7") +
  geom_vline(xintercept = c(.lower, .upper), linetype = "dashed", colour = "#52514e") +
  geom_errorbar(aes(xmin = ci_lower, xmax = ci_upper), width = 0.15, orientation = "y", colour = .palette[1]) +
  geom_point(aes(x = gmr, shape = WITHIN), size = 3, colour = .palette[1]) +
  geom_text(aes(x = gmr, label = TEXT), vjust = -1.2, size = 3, colour = "#0b0b0b") +
  scale_shape_manual(values = c("CI within limits" = 16, "CI not within limits" = 1), name = NULL) +
  scale_x_log10(breaks = sort(unique(c(.lower, 1, .upper, pretty(range(c(s$ci_lower, s$ci_upper, .lower, .upper), na.rm = TRUE)))))) +
  labs(x = "Geometric mean ratio, test/reference (log scale)", y = NULL,
       title = "Average bioequivalence: GMR with {level}% confidence interval",
       caption = .wrap(sprintf("Plan {plan}. Design {design}. Dashed lines: limits %s and %s.", format(.lower), format(.upper)))) +
  .theme
"##,
        lo = r_num(be.lower_limit),
        up = r_num(be.upper_limit),
        plan = plan.id,
        design = be.design.token(),
    );
    (code, vec!["be_summary.csv"], shows, not)
}

fn outlier_flags(
    plan: &PlanRecord,
    o: &RecipeOptions,
) -> (String, Vec<&'static str>, String, String) {
    let n = o.max_profiles.unwrap_or(24);
    let crossover = plan
        .request
        .outliers
        .as_ref()
        .and_then(|x| x.crossover_design)
        .is_some();
    let shows = format!(
        "Concentration against actual time per profile ({} axis; profiles with tier-1 flags first, at most {n}), observed samples joined by a line, with every tier-1 (observation-level) flagged sample ringed and the triggering rules listed in the caption.",
        if o.log_scale { "log10" } else { "linear" }
    );
    let not = "A flagged point is not evidence of a data error and does not justify excluding it: flags are statistical diagnostics from many tests with no multiplicity adjustment, so some are expected by chance. Tier-2 (trajectory) and tier-3 (metric) flags and the sensitivity analyses in outliers.json are not drawn.".to_string();
    let key = if crossover {
        "# The run screened crossover profiles, whose ids are SUBJECT_P<period>.\nd$FLAG_KEY <- paste0(d$SUBJECT, \"_P\", as.integer(d$PERIOD))\n"
    } else {
        "d$FLAG_KEY <- d$PROFILE_KEY\n"
    };
    let code = format!(
        r##"if (!requireNamespace("jsonlite", quietly = TRUE)) stop("this recipe reads outliers.json with the jsonlite package", call. = FALSE)
{STATES}{key}run <- jsonlite::fromJSON("outliers.json", simplifyVector = FALSE)
.tr <- run$observation$triggers
flags <- data.frame(
  FLAG_KEY = vapply(.tr, function(t) as.character(t$profile_id), character(1)),
  ACTUAL_TIME = vapply(.tr, function(t) as.numeric(t$actual_time), numeric(1)),
  RULE = vapply(.tr, function(t) as.character(t$rule), character(1)),
  stringsAsFactors = FALSE
)
.log <- {log}
.flag_profiles <- unique(d$PROFILE_KEY[d$FLAG_KEY %in% flags$FLAG_KEY])
.shown <- utils::head(c(.flag_profiles, setdiff(.all_profiles, .flag_profiles)), {n}L)
d <- d[d$PROFILE_KEY %in% .shown & !is.na(d$Y) & (!.log | d$Y > 0), , drop = FALSE]
d$PROFILE_KEY <- factor(d$PROFILE_KEY, levels = .shown)
.cell <- function(k, t) paste(k, sprintf("%.17g", t), sep = "\r")
d$FLAGGED <- .cell(d$FLAG_KEY, d$ACTUAL_TIME) %in% .cell(flags$FLAG_KEY, flags$ACTUAL_TIME)
.line <- d[d$STATE == "observed", , drop = FALSE]
.line <- .line[order(.line$PROFILE_KEY, .line$ACTUAL_TIME), , drop = FALSE]
.rules <- if (nrow(flags)) paste(sort(unique(flags$RULE), method = "radix"), collapse = ", ") else "none"
p <- ggplot(d, aes(x = ACTUAL_TIME, y = Y)) +
  geom_line(data = .line, aes(group = PROFILE_KEY), colour = "#898781", linewidth = 0.5) +
  geom_point(aes(shape = STATE), colour = .palette[1], size = 1.8) +
  geom_point(data = d[d$FLAGGED, , drop = FALSE], aes(colour = "tier-1 flag"), shape = 21,
             fill = NA, size = 4.2, stroke = 1.1) +
  scale_shape_manual(values = c(observed = 16, BLQ = 6, missing = 4, excluded = 1), name = "Sample") +
  scale_colour_manual(values = c("tier-1 flag" = .palette[2]), name = NULL) +
  facet_wrap(~PROFILE_KEY, scales = "free_y") +
  labs(x = "Actual time since dose (h)", y = "Concentration (ng/mL)",
       title = "Observation-level (tier 1) outlier flags",
       caption = .wrap(sprintf("Plan {plan}. %d tier-1 flag(s) on %d sample(s); rules: %s. %d of %d profile(s) shown.\nFlags are diagnostics, not data errors; no multiplicity adjustment.",
                         nrow(flags), length(unique(.cell(flags$FLAG_KEY, flags$ACTUAL_TIME))), .rules,
                         length(.shown), length(.all_profiles)))) +
  .theme
if (.log) p <- p + scale_y_log10()
"##,
        log = r_bool(o.log_scale),
        plan = plan.id,
    );
    (code, vec!["data.csv", "outliers.json"], shows, not)
}

fn scenario_deltas(
    plan: &PlanRecord,
    o: &RecipeOptions,
) -> (String, Vec<&'static str>, String, String) {
    let filter = match &o.metric {
        Some(m) => format!("cmp <- cmp[cmp$METRIC == {}, , drop = FALSE]\n", r_str(m)),
        None => String::new(),
    };
    let shows = format!(
        "For each profile, the branch value against the primary value of {} (comparison.csv from compare_scenarios), one panel per metric and estimand, with the line of identity; rows whose status differs between primary and branch (status flips) are marked.",
        o.metric.as_deref().unwrap_or("every metric")
    );
    let not = "It does not show why a value changed or whether a change matters; a sensitivity branch is a different analysis, not a correction of the primary. Pairs with a value missing on either side cannot be drawn and are counted in the caption.".to_string();
    let code = format!(
        r##"cmp <- .read_text_csv("comparison.csv")
{filter}cmp$PRIMARY_VALUE <- .num(cmp$PRIMARY_VALUE)
cmp$BRANCH_VALUE <- .num(cmp$BRANCH_VALUE)
cmp$PAIR <- factor(ifelse(cmp$STATUS_FLIP == "true", "status flip", "same status"),
                   levels = c("same status", "status flip"))
cmp$FACET <- paste(cmp$METRIC, cmp$ESTIMAND, sep = " | ")
.drawn <- is.finite(cmp$PRIMARY_VALUE) & is.finite(cmp$BRANCH_VALUE)
.flips <- sum(cmp$STATUS_FLIP == "true")
.flips_undrawn <- sum(cmp$STATUS_FLIP == "true" & !.drawn)
d <- cmp[.drawn, , drop = FALSE]
p <- ggplot(d, aes(x = PRIMARY_VALUE, y = BRANCH_VALUE)) +
  geom_abline(slope = 1, intercept = 0, colour = "#c3c2b7") +
  geom_point(aes(shape = PAIR, colour = PAIR), size = 2.2) +
  scale_shape_manual(values = c("same status" = 16, "status flip" = 17), name = NULL) +
  scale_colour_manual(values = c("same status" = .palette[1], "status flip" = .palette[2]), name = NULL) +
  facet_wrap(~FACET, scales = "free") +
  labs(x = "Primary value", y = "Branch value",
       title = "Sensitivity branch against primary, per profile",
       caption = .wrap(sprintf("Plan {plan}. %d pair(s) drawn of %d; %d status flip(s), %d of them without both values (not drawn).",
                         nrow(d), nrow(cmp), .flips, .flips_undrawn))) +
  .theme
"##,
        plan = plan.id,
    );
    (code, vec!["comparison.csv"], shows, not)
}

/// ggplot2 code for `recipe` over a run of `plan`. Refuses recipes that do not apply to
/// the plan's analysis kind, and options the recipe does not use.
pub fn ggplot(
    recipe: Recipe,
    plan: &PlanRecord,
    options: &RecipeOptions,
) -> Result<RecipeCode, String> {
    if let Some(reason) = recipe.refusal(plan.request.analysis) {
        return Err(reason.into());
    }
    check_options(recipe, plan, options)?;
    let (body, inputs, shows, not) = match recipe {
        Recipe::ConcTime => conc_time(plan, options),
        Recipe::TerminalFit => terminal_fit(plan, options),
        Recipe::Spaghetti => spaghetti(plan, options),
        Recipe::MetricDistribution => metric_distribution(plan, options),
        Recipe::BeForest => be_forest(plan),
        Recipe::OutlierFlags => outlier_flags(plan, options),
        Recipe::ScenarioDeltas => scenario_deltas(plan, options),
    };
    let code = format!(
        "{}\n\n{COMMON}\n{body}\n{}",
        header(recipe, plan, &inputs, &shows, &not),
        footer(recipe, options)
    );
    Ok(RecipeCode {
        recipe,
        code,
        inputs: inputs.into_iter().map(str::to_string).collect(),
        shows,
        does_not_show: not,
    })
}
