#!/usr/bin/env Rscript

# Independently generate the PKNCA Tobit-regression censored-terminal comparator
# fixture. PKNCA is used only at generation time; its AGPL-3 source is not
# redistributed.
#
# This uses PKNCA's Tobit half-life feature (`hl_method = "tobit"`), which is NOT
# yet in a released PKNCA version as of this writing -- it lives only on the
# `humanpred/pknca` GitHub `main` branch (dev version `0.12.1.9000`). Install the
# exact pinned commit this fixture was generated against before regenerating:
#
#   Rscript -e 'remotes::install_github("humanpred/pknca", ref="e11248199f52b52c2977ed873b95a12266176233")'
#
# Do not install from a floating `ref="main"` -- the feature is pre-release and its
# exact numerics could change before it reaches a tagged CRAN version.
suppressPackageStartupMessages(library(PKNCA))
suppressPackageStartupMessages(library(jsonlite))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/pknca-fixtures/censored_terminal/tobit_censored_terminal.json"
}

pknca_ns <- getNamespace("PKNCA")
if (!exists("fit_half_life_tobit", envir = pknca_ns)) {
  stop(
    "This PKNCA install does not have the Tobit half-life feature. Install the ",
    "pinned dev-branch commit named at the top of this script before regenerating."
  )
}
fit_half_life_tobit <- get("fit_half_life_tobit", envir = pknca_ns)

# One literal terminal-phase window: 4 quantifiable points with a clean
# monoexponential-ish decline, followed by 2 genuinely BLQ points -- hand-picked
# (not simulated) so this script needs no seed and is exactly reproducible. The
# window is passed to opnca's fit_local_censored on the identical manually-selected
# points (crates/opnca-likelihood/tests/pknca_tobit_equivalence.rs), so both engines
# fit the exact same censored log-linear model to the exact same data -- isolating
# "does the optimizer converge to the same MLE" from any difference in automatic
# terminal-window selection heuristics between the two engines.
time <- c(4, 6, 8, 10, 12, 14)
conc <- c(8.0, 4.8, 2.9, 1.75, 0.4, 0.15)
lloq <- 0.5
tlast <- 10 # last quantifiable (non-BLQ) time

mask_blq <- conc < lloq
log_conc <- ifelse(mask_blq, NA_real_, log(conc))
fit_data <- data.frame(
  time = time,
  log_conc = log_conc,
  mask_blq = mask_blq,
  log_lloq = log(lloq)
)

fit <- fit_half_life_tobit(data = fit_data, tlast = tlast)
if (!is.finite(fit$lambda.z)) {
  stop("Tobit half-life fit did not converge on the fixture data -- pick different points.")
}
log_c0 <- log(fit$clast.pred) + fit$lambda.z * tlast

# Cross-check with the full public pk.calc.half.life() entry point in manual-point
# mode, to confirm the internal call above matches the real user-facing API.
public_fit <- pk.calc.half.life(
  conc = conc, time = time, tmax = 1, tlast = tlast,
  hl_method = "tobit", lloq = lloq, manually.selected.points = TRUE
)
stopifnot(isTRUE(all.equal(fit$lambda.z, public_fit$lambda.z, tolerance = 1e-10)))

fixture <- list(
  schema_version = 1,
  description = paste(
    "PKNCA (dev, 0.12.1.9000) Tobit censored-terminal half-life comparator:",
    "one profile, 4 quantifiable points + 2 genuine BLQ points, manually",
    "selected (no automatic window search on either side), for direct",
    "comparison against opnca's fit_local_censored on the identical points",
    "(crates/opnca-likelihood/tests/pknca_tobit_equivalence.rs)."
  ),
  comparator = list(
    package = "PKNCA",
    version = as.character(packageVersion("PKNCA")),
    commit = "e11248199f52b52c2977ed873b95a12266176233",
    generated_by = "generate_tobit_censored_terminal.R",
    role = "scientific correctness comparator, never a speed baseline",
    note = paste(
      "Tobit half-life (hl_method='tobit') is pre-release, dev-branch-only in",
      "PKNCA as of generation time -- not yet in a tagged CRAN release."
    )
  ),
  model = list(
    form = "log(C) = intercept - lambda_z * time, raw actual time (no centering)",
    censoring = "left-censored normal likelihood below log(lloq) for BLQ cells",
    equivalent_to = "Beal's M3 method"
  ),
  tolerance_note = paste(
    "opnca fits the same censored log-linear model via a different optimizer",
    "(projected batched BFGS vs. PKNCA's stats::optim BFGS with a different",
    "parameterization/init) -- close but not bit-identical agreement is expected."
  ),
  profile = list(
    id = "S1",
    times = time,
    concentrations = conc,
    blq = mask_blq,
    lloq = rep(lloq, length(time)),
    tlast = tlast,
    expected = list(
      intercept = unname(log_c0),
      lambda_z = unname(fit$lambda.z),
      slope = unname(-fit$lambda.z),
      sigma = unname(fit$tobit_residual),
      half_life = unname(fit$half.life),
      clast_pred = unname(fit$clast.pred)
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
