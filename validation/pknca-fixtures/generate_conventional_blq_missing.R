#!/usr/bin/env Rscript

# Independently generate the matched conventional-policy comparator fixture.
# PKNCA is used only at generation time; its AGPL-3 source is not redistributed.
suppressPackageStartupMessages(library(PKNCA))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/pknca-fixtures/conventional_blq_missing.json"
}

input <- data.frame(
  subject = "S1",
  time = c(0, 1, 2, 4, 6),
  conc = c(0, 10, NA, 5, 0)
)

old_options <- PKNCA.options(
  conc.blq = list(first = "keep", middle = "drop", last = "drop"),
  auc.method = "lin up/log down"
)
on.exit(PKNCA.options(old_options), add = TRUE)

concentration <- PKNCAconc(input, conc ~ time | subject)
intervals <- data.frame(
  start = 0,
  end = Inf,
  auclast = TRUE,
  cmax = TRUE,
  tmax = TRUE,
  tlast = TRUE,
  clast.obs = TRUE
)
result <- as.data.frame(pk.nca(PKNCAdata(concentration, intervals = intervals))$result)
values <- setNames(result$PPORRES, result$PPTESTCD)

fixture <- list(
  schema_version = 1,
  description = paste(
    "PKNCA 0.12.1 comparator: predose BLQ zero, terminal BLQ excluded,",
    "one internal missing sample bridged, linear-up/log-down AUC."
  ),
  comparator = list(
    package = "PKNCA",
    version = as.character(packageVersion("PKNCA")),
    generated_by = "generate_conventional_blq_missing.R",
    role = "scientific correctness comparator, never a speed baseline"
  ),
  integration = list(
    method = "linear-up-log-down",
    bridge_missing = TRUE,
    actual_time_required = TRUE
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
  blq = list(predose = "zero", postdose = "exclude", terminal = "exclude"),
  missingness = list(policy = "exclude-and-bridge"),
  tolerance = 1e-10,
  profiles = list(list(
    id = "S1",
    dose = 100,
    route = "extravascular",
    times = input$time,
    concentrations = c(0, 10, 0, 5, 0),
    blq = c(TRUE, FALSE, FALSE, FALSE, TRUE),
    missing = c(FALSE, FALSE, TRUE, FALSE, FALSE),
    excluded = rep(FALSE, 5),
    lloq = c(1, 1, 1, 1, 1),
    expected = list(
      auclast = unname(values[["auclast"]]),
      cmax = unname(values[["cmax"]]),
      tmax = unname(values[["tmax"]]),
      clast = unname(values[["clast.obs"]]),
      tlast = unname(values[["tlast"]])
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
