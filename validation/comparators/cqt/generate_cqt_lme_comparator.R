#!/usr/bin/env Rscript

# Independently fit a fixed, literal concentration-QTc dataset with R's `nlme`
# (random-intercept and random-intercept-and-slope models) and base `lm()`, for
# comparison against opnca's own `fit_cqt_model`/`fit_cqt_random_slope`. Unlike the
# calibration simulations elsewhere in this repo, this script uses no RNG at all:
# every input value below is a literal, deterministically-computed number, so the
# fixture is reproducible without pinning a seed.
suppressPackageStartupMessages(library(nlme))
suppressPackageStartupMessages(library(jsonlite))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/comparators/cqt/cqt_lme_comparator.json"
}

true_beta0 <- 1.0
true_beta1 <- 0.05
concentrations <- c(0, 20, 60, 120)
n_subjects <- 10

subject_intercept_offset <- c(-0.8, 0.5, 1.2, -0.3, 0.9, -1.5, 0.2, 1.8, -0.6, 0.4)
subject_slope_offset <- c(-0.010, 0.008, 0.015, -0.005, 0.020, -0.018, 0.003, 0.012, -0.008, 0.006)
residual_pattern <- c(0.30, -0.20, 0.15, -0.10)

subject_id <- integer(0)
concentration <- numeric(0)
delta_qtc <- numeric(0)
for (s in seq_len(n_subjects)) {
  for (j in seq_along(concentrations)) {
    c_val <- concentrations[j]
    resid <- residual_pattern[j] * (1 + 0.1 * (s %% 3))
    y <- (true_beta0 + subject_intercept_offset[s]) +
      (true_beta1 + subject_slope_offset[s]) * c_val + resid
    subject_id <- c(subject_id, s)
    concentration <- c(concentration, c_val)
    delta_qtc <- c(delta_qtc, y)
  }
}

input <- data.frame(subject_id = subject_id, concentration = concentration, delta_qtc = delta_qtc)
input$subject_id_f <- factor(input$subject_id)

fit_random_intercept <- lme(
  delta_qtc ~ concentration,
  random = ~1 | subject_id_f,
  data = input,
  method = "REML"
)
fi <- summary(fit_random_intercept)

fit_random_slope <- lme(
  delta_qtc ~ concentration,
  random = ~concentration | subject_id_f,
  data = input,
  method = "REML",
  control = lmeControl(msMaxIter = 500, niterEM = 200, opt = "optim")
)
fs <- summary(fit_random_slope)
rs_var_corr <- VarCorr(fit_random_slope)

fit_ols <- lm(delta_qtc ~ concentration, data = input)
fo <- summary(fit_ols)

fixture <- list(
  schema_version = 1,
  description = paste(
    "nlme comparator: literal (non-random) 10-subject/4-concentration",
    "concentration-QTc dataset, fit via REML random-intercept and",
    "random-intercept-and-slope LME plus plain OLS."
  ),
  comparator = list(
    package = "nlme",
    version = as.character(packageVersion("nlme")),
    generated_by = "generate_cqt_lme_comparator.R",
    role = "scientific correctness comparator, never a speed baseline"
  ),
  true_parameters = list(
    beta0 = true_beta0,
    beta1 = true_beta1
  ),
  observations = mapply(
    function(sid, conc, y) list(subject_id = sid, concentration = conc, delta_qtc = y),
    subject_id, concentration, delta_qtc,
    SIMPLIFY = FALSE
  ),
  random_intercept_fit = list(
    method = "REML",
    intercept = unname(fixef(fit_random_intercept)["(Intercept)"]),
    slope = unname(fixef(fit_random_intercept)["concentration"]),
    se_intercept = unname(fi$tTable["(Intercept)", "Std.Error"]),
    se_slope = unname(fi$tTable["concentration", "Std.Error"]),
    sigma_between = as.numeric(VarCorr(fit_random_intercept)["(Intercept)", "StdDev"]),
    sigma_residual = fi$sigma,
    residual_df = fi$tTable["concentration", "DF"]
  ),
  random_slope_fit = list(
    method = "REML",
    intercept = unname(fixef(fit_random_slope)["(Intercept)"]),
    slope = unname(fixef(fit_random_slope)["concentration"]),
    se_intercept = unname(fs$tTable["(Intercept)", "Std.Error"]),
    se_slope = unname(fs$tTable["concentration", "Std.Error"]),
    sigma_between_intercept = as.numeric(rs_var_corr["(Intercept)", "StdDev"]),
    sigma_between_slope = as.numeric(rs_var_corr["concentration", "StdDev"]),
    random_effect_correlation = as.numeric(rs_var_corr["concentration", "Corr"]),
    sigma_residual = fs$sigma,
    residual_df = fs$tTable["concentration", "DF"]
  ),
  ols_fit = list(
    intercept = unname(coef(fit_ols)["(Intercept)"]),
    slope = unname(coef(fit_ols)["concentration"]),
    se_intercept = unname(fo$coefficients["(Intercept)", "Std. Error"]),
    se_slope = unname(fo$coefficients["concentration", "Std. Error"]),
    residual_df = fo$df[2]
  )
)

write_json(fixture, output, pretty = TRUE, auto_unbox = TRUE, digits = 16, null = "null")
