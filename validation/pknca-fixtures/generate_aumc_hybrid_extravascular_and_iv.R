#!/usr/bin/env Rscript

# Independently generate the AUMC / MRT / Vss comparator fixture under the production
# default linear-up/log-down integration. PKNCA is used only at generation time; its
# AGPL-3 source is not redistributed. Generated against the PKNCA GitHub dev build
# pinned by commit e11248199f52b52c2977ed873b95a12266176233 (version 0.12.1.9000);
# CRAN 0.12.1 uses the identical integration formulas.
#
# Two profiles:
# - S1, extravascular, rise-then-decline: the absorption-phase segments are rising, so
#   they take the *linear* rule even under lin-up/log-down — this is where opnca's
#   default `aumc_linear_rule = trapezoid-on-moment` matters on real-shaped data.
#   The declining tail is an exact monoexponential so terminal selection is
#   unambiguous.
# - S2, IV bolus, pure monoexponential from a sampled t = 0 value: every segment is
#   log-down, so it exercises PKNCA's `aumcintegrate_log` (which opnca's
#   `t1*E_log + dt^2*C1*phi2` matches algebraically) plus the `aumcintegrate_inf`
#   tail, and pins cl / vz / vss / mrt against PKNCA for the first time.
suppressPackageStartupMessages(library(PKNCA))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/pknca-fixtures/aumc_hybrid_extravascular_and_iv.json"
}

lambda_z_ev <- 0.18
times_ev <- c(0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24)
conc_ev <- c(0, 3.2, 6.1, 9.4, 9.9, 9.1, rep(NA_real_, 5))
tail_idx <- which(times_ev >= 6)
conc_ev[tail_idx] <- 8.0 * exp(-lambda_z_ev * (times_ev[tail_idx] - 6))
conc_ev <- round(conc_ev, 10)

lambda_z_iv <- 0.2
times_iv <- c(0, 0.25, 0.5, 1, 2, 4, 8, 12, 24)
conc_iv <- round(20 * exp(-lambda_z_iv * times_iv), 10)

input <- rbind(
  data.frame(subject = "S1", time = times_ev, conc = conc_ev),
  data.frame(subject = "S2", time = times_iv, conc = conc_iv)
)
dose_input <- data.frame(
  subject = c("S1", "S2"),
  time = 0,
  dose = c(100, 50),
  route = c("extravascular", "intravascular")
)

old_options <- PKNCA.options(auc.method = "lin up/log down")
on.exit(PKNCA.options(old_options), add = TRUE)

concentration <- PKNCAconc(input, conc ~ time | subject)
dosing <- PKNCAdose(dose_input, dose ~ time | subject, route = "route")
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
  mrt.obs = TRUE,
  cl.obs = TRUE,
  vz.obs = TRUE,
  vss.obs = TRUE
)
result <- as.data.frame(pk.nca(PKNCAdata(concentration, dosing, intervals = intervals))$result)
pick <- function(subject, test) {
  v <- result$PPORRES[result$subject == subject & result$PPTESTCD == test]
  stopifnot(length(v) == 1)
  unname(v)
}

profile <- function(id, dose, route, times, conc, extra = list()) {
  expected <- list(
    auclast = pick(id, "auclast"),
    aumclast = pick(id, "aumclast"),
    aucinf_obs = pick(id, "aucinf.obs"),
    aumcinf_obs = pick(id, "aumcinf.obs"),
    aumcinf_pred = pick(id, "aumcinf.pred"),
    lambda_z = pick(id, "lambda.z"),
    half_life = pick(id, "half.life"),
    mrt_inf = pick(id, "mrt.obs")
  )
  list(
    id = id, dose = dose, route = route, times = times, concentrations = conc,
    expected = c(expected, extra)
  )
}

fixture <- list(
  schema_version = 1,
  description = paste(
    "PKNCA comparator for AUMC / MRT / Vss under linear-up/log-down integration:",
    "rising extravascular absorption segments take PKNCA's trapezoid-on-(t, t*C)",
    "linear AUMC rule (opnca default); declining and IV-bolus segments take the",
    "exact log-linear moment both tools share; cl / vz / vss pinned on the IV profile."
  ),
  comparator = list(
    package = "PKNCA",
    version = as.character(packageVersion("PKNCA")),
    commit = "e11248199f52b52c2977ed873b95a12266176233",
    generated_by = "generate_aumc_hybrid_extravascular_and_iv.R",
    role = "scientific correctness comparator, never a speed baseline"
  ),
  integration = list(
    method = "linear-up-log-down",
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
  # Stated before the numbers were inspected (see generate_aumc_linear_extravascular.R).
  tolerance = 1e-8,
  profiles = list(
    profile("S1", 100, "extravascular", times_ev, conc_ev),
    profile(
      "S2", 50, "iv-bolus", times_iv, conc_iv,
      extra = list(
        cl = pick("S2", "cl.obs"),
        vz = pick("S2", "vz.obs"),
        vss = pick("S2", "vss.obs")
      )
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
