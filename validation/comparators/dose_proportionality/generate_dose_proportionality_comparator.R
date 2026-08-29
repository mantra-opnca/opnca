#!/usr/bin/env Rscript

# Independent implementation-equivalence comparator for opnca-ml's dose_proportionality
# module: fixed, literal (non-random) inputs, fit independently in R (base `lm()` for
# the OLS scenario, `sandwich::vcovCL(type="CR0")` for the cluster-robust SE scenario),
# and written to a JSON fixture that
# crates/opnca-ml/tests/dose_proportionality_comparator_equivalence.rs checks opnca's
# own `fit_power_model` output against. This is a code-equivalence check, distinct from
# the self-simulation calibration study in validation/ml/dose_proportionality/.
suppressPackageStartupMessages(library(sandwich))
suppressPackageStartupMessages(library(jsonlite))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/comparators/dose_proportionality/dose_proportionality_comparator.json"
}

## ---- Scenario A: parallel-group design, one observation per subject (plain OLS) ----
parallel_dose <- rep(c(10.0, 25.0, 50.0, 100.0), each = 6)
parallel_metric <- c(
  69.2315, 63.2728, 67.8606, 64.551, 66.5169, 63.9087,
  165.3281, 151.0985, 162.0544, 154.1509, 158.8455, 152.6171,
  319.3929, 291.9031, 313.0684, 297.7999, 306.8693, 294.8368,
  617.0263, 563.9196, 604.8084, 575.3115, 592.8324, 569.5871
)
parallel_subject <- seq_along(parallel_dose)

fit_parallel <- lm(log(parallel_metric) ~ log(parallel_dose))
beta_parallel <- unname(coef(fit_parallel)["log(parallel_dose)"])
alpha_parallel <- unname(coef(fit_parallel)["(Intercept)"])
se_parallel <- unname(sqrt(vcov(fit_parallel)["log(parallel_dose)", "log(parallel_dose)"]))
df_parallel <- fit_parallel$df.residual

## ---- Scenario B: repeated-subject design, every subject dosed at every level ----
## (cluster-robust SE via sandwich::vcovCL, type="CR0" -- uncorrected, matching
## opnca's fit_power_model exactly: crates/opnca-ml/src/dose_proportionality/
## power_model.rs's cluster-robust branch applies no small-sample multiplier.)
repeated_subject <- rep(1:6, each = 4)
repeated_dose <- rep(c(10.0, 25.0, 50.0, 100.0), times = 6)
repeated_metric <- c(
  71.3399, 165.3281, 327.4783, 610.8868,
  60.7919, 152.6171, 286.123, 566.7463,
  69.2315, 160.4419, 322.6028, 604.8084,
  63.2728, 154.9236, 290.4472, 581.0935,
  68.2008, 158.8455, 313.0684, 589.8756,
  63.2728, 155.7001, 296.3146, 578.1953
)

fit_repeated <- lm(log(repeated_metric) ~ log(repeated_dose))
beta_repeated <- unname(coef(fit_repeated)["log(repeated_dose)"])
alpha_repeated <- unname(coef(fit_repeated)["(Intercept)"])
df_repeated <- fit_repeated$df.residual
## Naive (non-cluster-robust, homoskedastic OLS) SE of beta -- opnca's own
## fit_power_model floors its cluster-robust SE at this value
## (`cluster_var.max(naive_var).sqrt()`), so it must be computed here too: on this
## particular fixed dataset the naive SE turns out LARGER than the cluster-robust
## sandwich SE (a real, expected property of balanced repeated-measures designs --
## a per-subject effect that is roughly constant across a subject's own dose levels
## is nearly orthogonal to the slope score, so clustering can legitimately shrink,
## not inflate, the slope's SE relative to naive OLS), so the floor is what actually
## determines opnca's reported se_beta here, not the raw sandwich value alone.
se_repeated_naive <- unname(summary(fit_repeated)$coefficients["log(repeated_dose)", "Std. Error"])

## type="HC0", cadjust=FALSE is sandwich's documented uncorrected-cluster-sandwich
## combination (see ?vcovCL: `all.equal(sandwich(m), vcovCL(m, type="HC0", cadjust=FALSE))`),
## matching opnca's uncorrected meat/bread formula with no small-sample multiplier.
vcov_cr0 <- vcovCL(fit_repeated, cluster = repeated_subject, type = "HC0", cadjust = FALSE)
se_repeated_sandwich <- unname(sqrt(vcov_cr0["log(repeated_dose)", "log(repeated_dose)"]))

fixture <- list(
  schema_version = 1,
  description = paste(
    "R lm()/sandwich::vcovCL comparator for opnca-ml::dose_proportionality::",
    "fit_power_model: a fixed parallel-group dataset (plain OLS scenario) and a",
    "fixed repeated-subject dataset (cluster-robust CR0 sandwich SE scenario,",
    "same uncorrected Liang-Zeger formula opnca implements)."
  ),
  comparator = list(
    package = "lm (base R) + sandwich",
    version = as.character(packageVersion("sandwich")),
    generated_by = "generate_dose_proportionality_comparator.R",
    role = "scientific correctness comparator, never a speed baseline"
  ),
  parallel = list(
    subject_id = parallel_subject,
    dose = parallel_dose,
    metric_value = parallel_metric,
    expected = list(
      alpha_intercept = alpha_parallel,
      beta_slope = beta_parallel,
      se_beta = se_parallel,
      residual_df = df_parallel
    )
  ),
  repeated_subject = list(
    subject_id = repeated_subject,
    dose = repeated_dose,
    metric_value = repeated_metric,
    expected = list(
      alpha_intercept = alpha_repeated,
      beta_slope = beta_repeated,
      se_beta_cr0_sandwich = se_repeated_sandwich,
      se_beta_naive_ols = se_repeated_naive,
      se_beta_floored = max(se_repeated_sandwich, se_repeated_naive),
      residual_df = df_repeated
    )
  )
)

jsonlite::write_json(
  fixture,
  output,
  pretty = TRUE,
  auto_unbox = TRUE,
  digits = 16,
  null = "null"
)
cat("wrote", output, "\n")
cat("parallel: alpha=", alpha_parallel, " beta=", beta_parallel, " se=", se_parallel, "\n")
cat("repeated: alpha=", alpha_repeated, " beta=", beta_repeated, " se(CR0 sandwich)=", se_repeated_sandwich, " se(naive)=", se_repeated_naive, "\n")
