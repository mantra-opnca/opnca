args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop(
    "usage: Rscript scripts/extract_opnca_ml_public_datasets.R OUTPUT_DIRECTORY"
  )
}

required_namespaces <- c("jsonlite", "digest")
required_data_packages <- c("npde", "nlmixr2data", "nlme")
missing_packages <- c(
  required_namespaces[
    !vapply(required_namespaces, requireNamespace, logical(1L), quietly = TRUE)
  ],
  required_data_packages[
    !vapply(required_data_packages, function(package) {
      nzchar(find.package(package, quiet = TRUE))
    }, logical(1L))
  ]
)
if (length(missing_packages) > 0L) {
  stop(
    "missing required R packages: ",
    paste(missing_packages, collapse = ", "),
    ". Install them before extracting the public validation data."
  )
}

output_root <- normalizePath(args[[1L]], mustWork = FALSE)
dir.create(output_root, recursive = TRUE, showWarnings = FALSE)

write_dataset_csv <- function(data, dataset, filename) {
  directory <- file.path(output_root, dataset)
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  path <- file.path(directory, filename)
  write.csv(data, path, row.names = FALSE, na = "", quote = TRUE)
  path
}

sha256_file <- function(path) {
  unname(digest::digest(file = path, algo = "sha256", serialize = FALSE))
}

package_metadata <- function(package) {
  description <- utils::packageDescription(package)
  list(
    package = package,
    version = unname(description$Version),
    license = unname(description$License)
  )
}

profile_counts <- function(ids) {
  counts <- unname(table(ids))
  list(min = min(counts), median = unname(stats::median(counts)), max = max(counts))
}

data("warfarin", package = "npde", envir = environment())
warfarin_source <- as.data.frame(warfarin)
stopifnot(
  identical(names(warfarin_source), c("id", "time", "amt", "dv", "dvid", "wt", "sex", "age")),
  length(unique(warfarin_source$id)) == 32L,
  max(warfarin_source$time) == 120,
  all(warfarin_source$dvid == 1),
  all(vapply(split(warfarin_source$amt, warfarin_source$id), function(value) {
    length(unique(value)) == 1L
  }, logical(1L))),
  all(vapply(split(warfarin_source$wt, warfarin_source$id), function(value) {
    length(unique(value)) == 1L
  }, logical(1L)))
)
warfarin_profile <- paste0("warfarin-", warfarin_source$id)
warfarin_input <- data.frame(
  USUBJID = warfarin_profile,
  ACTUAL_TIME = warfarin_source$time,
  CONC = warfarin_source$dv,
  DOSE = warfarin_source$amt,
  ROUTE = "extravascular",
  SOURCE_SUBJECT = warfarin_source$id,
  OCCASION = 1L,
  AGE_YEARS = warfarin_source$age,
  SEX_CODE = warfarin_source$sex,
  SEX_LABEL = ifelse(warfarin_source$sex == 0, "female", "male"),
  WEIGHT_KG = warfarin_source$wt,
  DOSE_KNOWN = TRUE,
  ROUTE_BASIS = "npde documentation: single oral dose",
  FORMULATION = "warfarin sodium; dosage form not encoded",
  FOOD_CONDITION = "not encoded",
  stringsAsFactors = FALSE
)
warfarin_source_path <- write_dataset_csv(warfarin_source, "warfarin", "source.csv")
warfarin_input_path <- write_dataset_csv(warfarin_input, "warfarin", "opnca_input.csv")

data("mavoglurant", package = "nlmixr2data", envir = environment())
mavoglurant_source <- as.data.frame(mavoglurant)
expected_mavoglurant_columns <- c(
  "ID", "CMT", "EVID", "MDV", "DV", "AMT", "TIME", "DOSE", "OCC", "RATE",
  "AGE", "SEX", "WT", "HT"
)
stopifnot(
  identical(names(mavoglurant_source), expected_mavoglurant_columns),
  nrow(mavoglurant_source) == 2678L
)
mavoglurant_doses <- mavoglurant_source[mavoglurant_source$EVID == 1, ]
mavoglurant_observations <- mavoglurant_source[
  mavoglurant_source$EVID == 0 & mavoglurant_source$MDV == 0,
]
mavoglurant_dose_key <- paste(mavoglurant_doses$ID, mavoglurant_doses$OCC, sep = "-")
mavoglurant_observation_key <- paste(
  mavoglurant_observations$ID,
  mavoglurant_observations$OCC,
  sep = "-"
)
stopifnot(
  !anyDuplicated(mavoglurant_dose_key),
  setequal(unique(mavoglurant_observation_key), mavoglurant_dose_key),
  all(mavoglurant_doses$AMT > 0),
  all(mavoglurant_doses$RATE > 0),
  all(mavoglurant_doses$AMT == mavoglurant_doses$DOSE)
)
mavoglurant_dose_index <- match(mavoglurant_observation_key, mavoglurant_dose_key)
mavoglurant_joined_dose <- mavoglurant_doses[mavoglurant_dose_index, ]
mavoglurant_input <- data.frame(
  USUBJID = paste0("mavoglurant-", mavoglurant_observation_key),
  ACTUAL_TIME = mavoglurant_observations$TIME,
  CONC = mavoglurant_observations$DV,
  DOSE = mavoglurant_joined_dose$AMT,
  ROUTE = "intravenous_infusion",
  SOURCE_SUBJECT = mavoglurant_observations$ID,
  OCCASION = mavoglurant_observations$OCC,
  AGE_YEARS = mavoglurant_observations$AGE,
  SEX_CODE = mavoglurant_observations$SEX,
  WEIGHT_KG = mavoglurant_observations$WT,
  HEIGHT_M = mavoglurant_observations$HT,
  INFUSION_RATE_MG_PER_H = mavoglurant_joined_dose$RATE,
  INFUSION_DURATION_H = mavoglurant_joined_dose$AMT / mavoglurant_joined_dose$RATE,
  DOSE_KNOWN = TRUE,
  ROUTE_BASIS = paste(
    "positive RATE on every dose row; nlmixr2 PBPK vignette doses Venous_Blood"
  ),
  FORMULATION = paste(
    "IV formulation not encoded; treated as constant within this IV dataset"
  ),
  FOOD_CONDITION = "not applicable to IV infusion",
  stringsAsFactors = FALSE
)
mavoglurant_source_path <- write_dataset_csv(
  mavoglurant_source,
  "mavoglurant",
  "source_events.csv"
)
mavoglurant_input_path <- write_dataset_csv(
  mavoglurant_input,
  "mavoglurant",
  "opnca_input.csv"
)

data("Cefamandole", package = "nlme", envir = environment())
cefamandole_source <- as.data.frame(Cefamandole)
stopifnot(
  nrow(cefamandole_source) == 84L,
  length(unique(cefamandole_source$Subject)) == 6L,
  all(table(cefamandole_source$Subject) == 14L)
)
cefamandole_input <- data.frame(
  USUBJID = paste0("cefamandole-", cefamandole_source$Subject),
  ACTUAL_TIME = cefamandole_source$Time / 60,
  CONC = cefamandole_source$conc,
  DOSE = 15,
  ROUTE = "intravenous_bolus",
  SOURCE_SUBJECT = as.character(cefamandole_source$Subject),
  OCCASION = 1L,
  SOURCE_TIME_MIN = cefamandole_source$Time,
  DOSE_KNOWN = TRUE,
  ROUTE_BASIS = "nlme documentation: intravenous dose",
  FORMULATION = "not encoded",
  FOOD_CONDITION = "not applicable to documented IV administration",
  stringsAsFactors = FALSE
)
cefamandole_source_path <- write_dataset_csv(
  cefamandole_source,
  "cefamandole",
  "source.csv"
)
cefamandole_input_path <- write_dataset_csv(
  cefamandole_input,
  "cefamandole",
  "opnca_input.csv"
)

data("Indometh", package = "datasets", envir = environment())
indometh_source <- as.data.frame(Indometh)
stopifnot(
  nrow(indometh_source) == 66L,
  length(unique(indometh_source$Subject)) == 6L,
  all(table(indometh_source$Subject) == 11L)
)
indometh_input <- data.frame(
  USUBJID = paste0("indometh-", indometh_source$Subject),
  ACTUAL_TIME = indometh_source$time,
  CONC = indometh_source$conc,
  # The opnca CSV boundary requires a numeric dose even for dose-independent metrics.
  # Zero is an explicit unknown-dose sentinel and must not be used for CL/Vz metrics.
  DOSE = 0,
  ROUTE = "intravenous_bolus",
  SOURCE_SUBJECT = as.character(indometh_source$Subject),
  OCCASION = 1L,
  DOSE_KNOWN = FALSE,
  ROUTE_BASIS = "datasets documentation: intravenous injection",
  FORMULATION = "not encoded",
  FOOD_CONDITION = "not applicable to documented IV administration",
  stringsAsFactors = FALSE
)
indometh_source_path <- write_dataset_csv(indometh_source, "indometh", "source.csv")
indometh_input_path <- write_dataset_csv(indometh_input, "indometh", "opnca_input.csv")

manifest <- list(
  schema_version = "opnca-ml-public-datasets/v1",
  generated_at_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
  generator = "scripts/extract_opnca_ml_public_datasets.R",
  nca_csv_unit_note = paste(
    "opnca's generic CSV boundary currently assigns default metadata units rather than",
    "reading source units; nca_results.csv values are on the source numeric scales, but",
    "its unit column is not source-aware"
  ),
  datasets = list(
    list(
      id = "npde::warfarin",
      package = package_metadata("npde"),
      design = "single oral warfarin sodium dose, documented as 1.5 mg/kg",
      source_rows = nrow(warfarin_source),
      documented_rows = 251L,
      subjects = length(unique(warfarin_source$id)),
      profiles = length(unique(warfarin_profile)),
      observations_per_profile = profile_counts(warfarin_profile),
      time_range_h = range(warfarin_source$time),
      concentration_unit = "mg/L",
      dose_unit = "mg",
      source_sha256 = sha256_file(warfarin_source_path),
      opnca_input_sha256 = sha256_file(warfarin_input_path),
      observed_nca_runnable = TRUE,
      opnca_ml_ready = TRUE,
      qualifications = c(
        "sampling is unequal across subjects and extends to 120 h",
        "weight, age, and binary sex code are retained",
        "npde 3.5 contains 247 rows although its help page documents 251",
        "the package removed the time-zero dose-event rows and repeats dose amount on observations"
      )
    ),
    list(
      id = "nlmixr2data::mavoglurant",
      package = package_metadata("nlmixr2data"),
      design = paste(
        "single IV-infusion occasions from the 120-subject IV disposition study,",
        "including crossover occasions"
      ),
      source_rows = nrow(mavoglurant_source),
      subjects = length(unique(mavoglurant_source$ID)),
      profiles = length(unique(mavoglurant_observation_key)),
      dose_records = nrow(mavoglurant_doses),
      concentration_records = nrow(mavoglurant_observations),
      observations_per_profile = profile_counts(mavoglurant_observation_key),
      time_range_h = range(mavoglurant_observations$TIME),
      concentration_unit = "ng/mL (documented by the nlmixr2 PBPK vignette)",
      dose_unit = "mg",
      source_sha256 = sha256_file(mavoglurant_source_path),
      opnca_input_sha256 = sha256_file(mavoglurant_input_path),
      observed_nca_runnable = TRUE,
      opnca_ml_ready = FALSE,
      qualifications = c(
        "ID and OCC are combined into 198 distinct profiles before analysis",
        "each profile has exactly one matched dose row and all dose rows have positive RATE",
        "route is supported by positive infusion rates and the public nlmixr2 PBPK vignette's Venous_Blood dose compartment",
        "the public vignette labels observed concentrations as ng/mL",
        "the object is the 120-subject IV disposition dataset, not the separate pooled oral IR/MR food-effect data",
        "food condition is not applicable to IV dosing; IV formulation is not encoded and is treated as constant for this validation",
        "the extensive PBPK physiology is supplied by weight-derived equations and fixed model assumptions rather than additional per-record formulation fields",
        "opnca's CSV boundary does not yet carry infusion duration into BatchMetadata"
      ),
      blockers = paste(
        "exact infusion-duration metadata is retained in CSV but not consumed by the",
        "current loader"
      )
    ),
    list(
      id = "nlme::Cefamandole",
      package = package_metadata("nlme"),
      design = "single IV dose, 15 mg/kg",
      source_rows = nrow(cefamandole_source),
      subjects = length(unique(cefamandole_source$Subject)),
      profiles = length(unique(cefamandole_source$Subject)),
      observations_per_profile = profile_counts(cefamandole_source$Subject),
      source_time_range_min = range(cefamandole_source$Time),
      normalized_time_range_h = range(cefamandole_input$ACTUAL_TIME),
      concentration_unit = "mcg/mL (numerically equal to mg/L)",
      dose_unit = "mg/kg",
      source_sha256 = sha256_file(cefamandole_source_path),
      opnca_input_sha256 = sha256_file(cefamandole_input_path),
      observed_nca_runnable = TRUE,
      opnca_ml_ready = FALSE,
      qualifications = c(
        "rich 14-sample IV profiles but only six subjects",
        "source times are converted from minutes to hours",
        "body weights are not present, so dose remains normalized as 15 mg/kg"
      ),
      blockers = paste(
        "opnca-ml's current dose conditioning expects a total amount; subject weights",
        "are unavailable for converting 15 mg/kg to mg"
      )
    ),
    list(
      id = "datasets::Indometh",
      package = package_metadata("datasets"),
      design = "single IV injection; dose amount absent",
      source_rows = nrow(indometh_source),
      subjects = length(unique(indometh_source$Subject)),
      profiles = length(unique(indometh_source$Subject)),
      observations_per_profile = profile_counts(indometh_source$Subject),
      time_range_h = range(indometh_source$time),
      concentration_unit = "mcg/mL (numerically equal to mg/L)",
      dose_unit = "unknown",
      source_sha256 = sha256_file(indometh_source_path),
      opnca_input_sha256 = sha256_file(indometh_input_path),
      observed_nca_runnable = TRUE,
      opnca_ml_ready = FALSE,
      qualifications = c(
        "dose-independent exposure and terminal metrics are runnable",
        "DOSE=0 is an explicit loader sentinel and must not be used for dose-normalized, CL, or V metrics",
        "the R object and its current documentation do not provide dose metadata"
      ),
      blockers = "opnca-ml reconstruction requires a scientifically supported dose history"
    )
  )
)

jsonlite::write_json(
  manifest,
  file.path(output_root, "manifest.json"),
  pretty = TRUE,
  auto_unbox = TRUE,
  digits = NA
)

cat("wrote four public validation datasets to", output_root, "\n")
