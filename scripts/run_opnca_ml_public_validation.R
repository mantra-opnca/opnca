args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || length(args) > 2L) {
  stop(
    "usage: Rscript scripts/run_opnca_ml_public_validation.R ",
    "DATASET_DIRECTORY [OPNCA_BINARY]"
  )
}
if (!requireNamespace("jsonlite", quietly = TRUE) ||
    !requireNamespace("digest", quietly = TRUE)) {
  stop("jsonlite and digest are required")
}

dataset_root <- normalizePath(args[[1L]], mustWork = TRUE)
opnca_binary <- if (length(args) == 2L) args[[2L]] else "target/debug/opnca"
if (!file.exists(opnca_binary)) {
  stop("opnca binary not found at ", opnca_binary, "; run cargo build -p opnca-cli")
}
opnca_binary <- normalizePath(opnca_binary, mustWork = TRUE)

datasets <- c("warfarin", "mavoglurant", "cefamandole", "indometh")
metrics <- c(
  "cmax", "tmax", "clast", "tlast", "auclast", "aumclast", "lambda_z",
  "half_life", "aucinf_obs"
)

sha256_file <- function(path) {
  unname(digest::digest(file = path, algo = "sha256", serialize = FALSE))
}

run_engine <- function(dataset, engine, output) {
  input <- file.path(dataset_root, dataset, "opnca_input.csv")
  command_args <- c(
    "calculate",
    "--input", input,
    "--engine", engine,
    "--metrics", paste(metrics, collapse = ","),
    "--output", output,
    "--format", "csv"
  )
  status <- system2(opnca_binary, command_args)
  if (status != 0L) {
    stop("opnca ", engine, " run failed for ", dataset, " with status ", status)
  }
}

summaries <- lapply(datasets, function(dataset) {
  tensor_path <- file.path(dataset_root, dataset, "nca_results.csv")
  reference_path <- file.path(dataset_root, dataset, "reference_nca_results.csv")
  run_engine(dataset, "tensor", tensor_path)
  run_engine(dataset, "reference", reference_path)

  tensor <- read.csv(tensor_path, stringsAsFactors = FALSE, na.strings = c("", "NA"))
  reference <- read.csv(reference_path, stringsAsFactors = FALSE, na.strings = c("", "NA"))
  key <- c("profile_id", "metric", "estimand")
  comparison <- merge(
    tensor[, c(key, "value", "status")],
    reference[, c(key, "value", "status")],
    by = key,
    suffixes = c("_tensor", "_reference"),
    all = TRUE
  )
  finite_pair <- is.finite(comparison$value_tensor) & is.finite(comparison$value_reference)
  absolute_difference <- rep(NA_real_, nrow(comparison))
  relative_difference <- rep(NA_real_, nrow(comparison))
  absolute_difference[finite_pair] <- abs(
    comparison$value_tensor[finite_pair] - comparison$value_reference[finite_pair]
  )
  denominator <- pmax(
    abs(comparison$value_tensor[finite_pair]),
    abs(comparison$value_reference[finite_pair]),
    1
  )
  relative_difference[finite_pair] <- absolute_difference[finite_pair] / denominator
  both_missing <- is.na(comparison$value_tensor) & is.na(comparison$value_reference)
  value_agrees <- both_missing |
    (finite_pair & (absolute_difference <= 1e-10 | relative_difference <= 1e-10))
  status_agrees <- comparison$status_tensor == comparison$status_reference

  list(
    dataset = dataset,
    profiles = length(unique(tensor$profile_id)),
    requested_metrics = length(metrics),
    tensor_result_rows = nrow(tensor),
    reference_result_rows = nrow(reference),
    tensor_status_counts = as.list(table(tensor$status, useNA = "ifany")),
    reference_status_counts = as.list(table(reference$status, useNA = "ifany")),
    compared_rows = nrow(comparison),
    status_mismatches = sum(!status_agrees | is.na(status_agrees)),
    value_mismatches_at_1e_10 = sum(!value_agrees | is.na(value_agrees)),
    max_absolute_difference = if (any(finite_pair)) {
      max(absolute_difference, na.rm = TRUE)
    } else {
      NA_real_
    },
    max_relative_difference = if (any(finite_pair)) {
      max(relative_difference, na.rm = TRUE)
    } else {
      NA_real_
    },
    tensor_results_sha256 = sha256_file(tensor_path),
    reference_results_sha256 = sha256_file(reference_path)
  )
})

summary <- list(
  schema_version = "opnca-ml-public-validation/v1",
  generated_at_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
  command = "opnca calculate",
  integration = "linear-up-log-down",
  metrics = metrics,
  comparison_tolerance = list(absolute = 1e-10, relative = 1e-10),
  scope = paste(
    "Observed-only, dose-independent NCA ingestion and tensor/reference agreement;",
    "not an ML model-performance assessment"
  ),
  datasets = summaries,
  all_runs_passed = all(vapply(summaries, function(result) {
    result$status_mismatches == 0L && result$value_mismatches_at_1e_10 == 0L
  }, logical(1L)))
)

jsonlite::write_json(
  summary,
  file.path(dataset_root, "validation_summary.json"),
  pretty = TRUE,
  auto_unbox = TRUE,
  digits = NA,
  na = "null"
)
cat("wrote", file.path(dataset_root, "validation_summary.json"), "\n")
