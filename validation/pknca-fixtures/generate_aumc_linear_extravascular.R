#!/usr/bin/env Rscript

# Independently generate the AUMC / MRT comparator fixture under strictly linear
# integration. PKNCA is used only at generation time; its AGPL-3 source is not
# redistributed. Generated against the PKNCA GitHub dev build pinned by commit
# e11248199f52b52c2977ed873b95a12266176233 (version 0.12.1.9000); CRAN 0.12.1 uses
# the identical `aumcintegrate_linear`/`aumcintegrate_log` formulas, so either build
# reproduces these values.
#
# Why this fixture exists: PKNCA (and Phoenix WinNonlin) form the linear-segment
# AUMC contribution as the trapezoid applied to the sampled (t, t*C) points,
#   dt * (t1*C1 + t2*C2) / 2,
# whereas the exact integral of t*C(t) for a linearly interpolated C is
#   dt/6 * ((2 t1 + t2) C1 + (t1 + 2 t2) C2).
# The two differ by dt^2 (C2 - C1) / 6 per segment. opnca's default
# `aumc_linear_rule = trapezoid-on-moment` reproduces the comparator convention;
# the opt-in `exact-piecewise-linear` rule is expected to FAIL this fixture on
# every AUMC-derived value (see README.md).
suppressPackageStartupMessages(library(PKNCA))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/pknca-fixtures/aumc_linear_extravascular.json"
}

# Rise-then-decline extravascular profile. The absorption phase is hand-set (so its
# rising segments are genuinely non-constant and the two linear AUMC rules disagree);
# the terminal phase from 6 h onward is an exact monoexponential (lambda_z = 0.18/h),
# so both engines' PKNCA-style best-adjusted-R2 terminal selection unambiguously
# picks the same 5-point suffix and the comparison isolates the AUMC formula, not
# a selection-heuristic difference.
lambda_z <- 0.18
times <- c(0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24)
conc <- c(0, 3.2, 6.1, 9.4, 9.9, 9.1, rep(NA_real_, 5))
tail_idx <- which(times >= 6)
conc[tail_idx] <- 8.0 * exp(-lambda_z * (times[tail_idx] - 6))
conc <- round(conc, 10)

input <- data.frame(subject = "S1", time = times, conc = conc)
dose_input <- data.frame(subject = "S1", time = 0, dose = 100)

old_options <- PKNCA.options(auc.method = "linear")
on.exit(PKNCA.options(old_options), add = TRUE)

concentration <- PKNCAconc(input, conc ~ time | subject)
dosing <- PKNCAdose(dose_input, dose ~ time | subject, route = "extravascular")
intervals <- data.frame(
  start = 0,
  end = Inf,
  auclast = TRUE,
  aumclast = TRUE,
  aucinf.obs = TRUE,
  aumcinf.obs = TRUE,
  aumcinf.pred = TRUE,
  lambda.z = TRUE,
  half.life = TRUE,
  mrt.obs = TRUE
)
result <- as.data.frame(pk.nca(PKNCAdata(concentration, dosing, intervals = intervals))$result)
values <- setNames(result$PPORRES, result$PPTESTCD)

fixture <- list(
  schema_version = 1,
  description = paste(
    "PKNCA comparator for AUMC / MRT under strictly linear integration:",
    "PKNCA forms linear-segment AUMC as the trapezoid on the sampled (t, t*C) points,",
    "which opnca's default aumc_linear_rule = trapezoid-on-moment reproduces;",
    "the opt-in exact-piecewise-linear rule is expected to fail this fixture."
  ),
  comparator = list(
    package = "PKNCA",
    version = as.character(packageVersion("PKNCA")),
    commit = "e11248199f52b52c2977ed873b95a12266176233",
    generated_by = "generate_aumc_linear_extravascular.R",
    role = "scientific correctness comparator, never a speed baseline"
  ),
  integration = list(
    method = "linear",
    bridge_missing = TRUE,
    actual_time_required = TRUE,
    aumc_linear_rule = "trapezoid-on-moment"
  ),
  terminal = list(
    min_points = 3,
    adjusted_r2_tolerance = 0.0001,
    exclude_tmax = TRUE,
    require_positive_lambda = TRUE,
    min_adjusted_r2 = NULL,
    min_half_life_span = NULL,
    max_auc_extrapolated_pct = NULL,
    estimator = "ols",
    compatibility = "pknca"
  ),
  route = list(require_identifiable_systemic_volume = TRUE),
  # Stated before the numbers were inspected: lambda_z is a regression fit rather
  # than pure segment arithmetic, so 1e-8 relative-or-absolute rather than the
  # 1e-10 the pure-arithmetic BLQ/missing fixture uses.
  tolerance = 1e-8,
  profiles = list(list(
    id = "S1",
    dose = 100,
    route = "extravascular",
    times = times,
    concentrations = conc,
    expected = list(
      auclast = unname(values[["auclast"]]),
      aumclast = unname(values[["aumclast"]]),
      aucinf_obs = unname(values[["aucinf.obs"]]),
      aumcinf_obs = unname(values[["aumcinf.obs"]]),
      aumcinf_pred = unname(values[["aumcinf.pred"]]),
      lambda_z = unname(values[["lambda.z"]]),
      half_life = unname(values[["half.life"]]),
      mrt_inf = unname(values[["mrt.obs"]])
    )
  ))
)

jsonlite::write_json(
  fixture,
  output,
  pretty = TRUE,
  auto_unbox = TRUE,
  digits = 16,
  null = "null"
)
