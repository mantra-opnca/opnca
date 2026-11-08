---
layout: default
title: "9. R Package Guide"
description: "R bindings for opnca, data.frame workflows, and side-by-side PKNCA parity checks."
parent: "User Guide"
nav_order: 9
---

> Research use only. opnca is a research tool. It has not been validated for clinical, diagnostic, or regulatory use; verifying that its results are accurate and suitable for your application is your responsibility. See [Intended use]({{ '/' | relative_url }}#intended-use).

## Overview

The `opnca` R package provides bindings to the Rust tensor engine, so that whole-batch NCA can be run within R workflows (e.g. `tidyverse`, `data.table`). Data frames are converted to numeric arrays and masks at the boundary, and no claim is made about the copy cost of that conversion.

---

## Installation

From the root of the repository:

```R
# Install source package:
install.packages("bindings/r", repos = NULL, type = "source")
library(opnca)
```

---

## Basic Usage

### 1. Simple NCA Calculation

```R
library(opnca)

# Standard pharmacokinetic data frame:
data <- data.frame(
  USUBJID = c(1, 1, 1, 1, 1, 2, 2, 2, 2, 2),
  ACTUAL_TIME = c(0, 1, 2, 4, 8, 0, 1, 2, 4, 8),
  CONC = c(0, 12.4, 9.8, 4.2, 1.1, 0, 15.1, 11.2, 5.0, 1.3),
  DOSE = c(100, 100, 100, 100, 100, 100, 100, 100, 100, 100),
  ROUTE = rep("extravascular", 10)
)

# Run whole-batch calculation (single Rust FFI call):
fit <- opnca(
  data,
  id = "USUBJID",
  time = "ACTUAL_TIME",
  concentration = "CONC",
  dose = "DOSE",
  route = "ROUTE",
  metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life", "cl_f"),
  integration = "linear-up-log-down",
  # Linear-segment AUMC formula. "trapezoid-on-moment" (default) applies the
  # trapezoid to the sampled t*C points, matching Phoenix WinNonlin and PKNCA;
  # "exact-piecewise-linear" uses the exact integral of t*C(t) for linearly
  # interpolated C. Only matters for aumclast / aumcinf / mrt_inf / vss.
  aumc_linear_rule = "trapezoid-on-moment",
  # IV-bolus profiles with no sample at the dose time: "back-extrapolate" (default)
  # adds the dose-time-to-first-sample area from a log-linear C0 and flags
  # c0_back_extrapolated; "none" omits it, flags leading_area_missing and warns.
  iv_bolus_c0 = "back-extrapolate"
)

# Convert to tidy long-format data.frame:
df_results <- as.data.frame(fit)
print(df_results)
```

---

## Processing Large Simulation Panels, Composite Identity and Grouping

In clinical trial simulations (or population PK simulations), thousands of concentration-time profiles are generated across trial arms, simulation replicates and demographic subgroups. `opnca` evaluates the entire batch of profiles as whole-batch operators in a single call, so the R code does not loop over profiles.

Two arguments describe such a panel without any manual key construction or joins. `id` accepts several identity columns, and the profile key is then built from them exactly as the MCP server builds `PROFILE_KEY` (the values joined with `|`, with `|` and `\\` escaped); the identity columns are returned beside `profile_id`. `group_by` selects any number of grouping columns, such as arm or dose, which are profile metadata rather than part of the key. Each grouping value must be constant within a profile, and a missing value (`NA` or blank) is kept as its own group with a message. Grouping never changes an estimate or a provenance hash.

```R
library(opnca)

sim_data <- data.frame(
  SIM_ID = rep(c(1, 2), each = 10),
  USUBJID = rep(c("S1", "S2", "S1", "S2"), each = 5),
  ARM = rep(c("Active", "Active", "Placebo", "Placebo"), each = 5),
  DOSE = rep(c(100, 100, 0, 0), each = 5),
  ROUTE = "extravascular",
  ACTUAL_TIME = rep(c(0, 1, 2, 4, 8), 4),
  CONC = c(
    0, 12.4, 9.8, 4.2, 1.1,
    0, 15.1, 11.2, 5.0, 1.3,
    0, 11.8, 9.1, 4.0, 1.0,
    0, 14.2, 10.7, 4.8, 1.2
  )
)

fit <- opnca(
  sim_data,
  id = c("SIM_ID", "USUBJID"),
  group_by = c("ARM", "DOSE"),
  metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life")
)

# Per-profile results: profile_id, SIM_ID, USUBJID, ARM, DOSE, metric, estimand, value, ...
head(as.data.frame(fit))

# Descriptive statistics by the full ARM x DOSE tuple, per metric and estimand:
summary(fit)

# Or by any subset of the selected columns:
summary(fit, by = "ARM")
```

`summary()` returns one row per group, metric, estimand, imputation sensitivity variant and unit, with `n_profiles`, `n_contributing` (status `ok` with a finite value, the only results in the statistics), the counts of every other status, and the mean, SD, CV%, geometric mean and CV% (strictly positive values only, counted in `n_positive`), median, minimum and maximum. Observed-only, model-assisted and multiple-imputation estimates are therefore never pooled. The statistics come from the same Rust implementation as `opnca calculate --group-summary` and the MCP server's grouped summaries.

### Other Metadata
Covariates that are not used for grouping (for example `AGE`, `WEIGHT` or a true simulation parameter such as `CL_TRUE`) are not passed to the engine, since only numeric and boolean mask tensors cross the FFI boundary. They can be joined to the results on `profile_id` with a standard tabular join when a wide table is needed.

---

## Configuring Scientific Policies

`opnca` provides helper constructors matching the CLI argument vocabulary:

### Terminal Slope Selection Policy
```R
rules <- opnca::terminal_rules(
  min_points = 3L,
  adjusted_r2_tolerance = 1e-4,
  exclude_tmax = TRUE,
  min_adjusted_r2 = 0.85,
  compatibility = "pknca"
)

fit <- opnca::opnca(
  data,
  metrics = c("lambda_z", "half_life", "aucinf_obs"),
  terminal = rules
)
```

### BLQ and Missing Data Policies
```R
# Model-assisted censored-lognormal terminal phase:
fit_blq <- opnca::opnca(
  data,
  lloq = "LLOQ",
  blq = "BLQ",
  model = blq_model("censored_lognormal", criterion = "bic")
)

# Occasion-lognormal multiple imputation:
fit_imp <- opnca::opnca(
  data,
  nominal_time = "NOMINAL_TIME",
  missingness = "multiple-imputation",
  imputation = imputation_model(
    "occasion_lognormal",
    replicates = 50L,
    sensitivity_shifts = c(-0.5, 0, 0.5)
  )
)
```

---

## Side-by-Side Equivalence with PKNCA

To verify scientific correctness against PKNCA on a common dataset:

```R
library(opnca)
library(PKNCA)
library(dplyr)

# 1. Run with PKNCA
conc_obj <- PKNCAconc(data, CONC ~ ACTUAL_TIME | USUBJID)
dose_obj <- PKNCAdose(distinct(data, USUBJID, DOSE, ROUTE), DOSE ~ 0 | USUBJID)
data_obj <- PKNCAdata(conc_obj, dose_obj)
pknca_res <- pk.nca(data_obj)
pknca_summary <- as.data.frame(pknca_res)

# 2. Run with opnca
fit <- opnca::opnca(
  data,
  metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"),
  terminal = opnca::terminal_rules(compatibility = "pknca")
)
opnca_res <- as.data.frame(fit)

# 3. Compare Cmax and AUClast:
comparison <- inner_join(
  opnca_res %>% filter(metric == "cmax") %>% select(USUBJID = profile_id, opnca_cmax = value),
  pknca_summary %>% filter(PPTESTCD == "cmax") %>% select(USUBJID = USUBJID, pknca_cmax = PPORRES),
  by = "USUBJID"
)

print(comparison)
# Compare the selected metrics under the same policies and units.
```

---

## Clinical Bioequivalence Analysis (`opnca_bioequivalence`)

Evaluate clinical bioequivalence directly in R across $2\times 2$, $2\times 4$ replicate, parallel, or Williams study designs without external mixed-effects packages:

```R
library(opnca)

study_data <- read.csv("crossover_study.csv")

# Run 2x2 Crossover Bioequivalence with Joint TOST and Wild Bootstrap:
be_fit <- opnca_bioequivalence(
  data = study_data,
  id = "USUBJID",
  period = "PERIOD",
  treatment = "TREATMENT",
  sequence = "SEQUENCE",
  design = "2x2",
  metrics = c("auclast", "cmax"),
  joint = TRUE,
  bootstrap = TRUE,
  bootstrap_replicates = 2000L,
  sensitivity = TRUE,
  engine = "tensor"
)

# Formatted clinical report:
print(be_fit)

# Extract standard summary data frame:
df_summary <- as.data.frame(be_fit)

# Inspect joint bivariate Hotelling outcome:
print(be_fit$joint)

# Inspect top influential leverage observations:
head(be_fit$sensitivity)
```

---

## Multi-Tiered Outlier Screening (`screen_outliers`)

Screen pharmacokinetic observations, trajectory covariance, scalar metric distributions,
Leave-One-Timepoint-Out (LOTO) leverage, and design-independent cohort bias sensitivity
(see [Chapter 11]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }})
for the full statistical detail on every tier, `scale`'s BLQ/zero handling, and Tier 5):

```R
library(opnca)

# Configure statistical rule thresholds:
rules <- point_outlier_rules(
  zscore = 3.0,
  mad = 3.0,
  iqr = 1.5,
  dixon_alpha = 0.05,
  grubbs_alpha = 0.05,
  max_curvature = 50.0
)

# Run screening on the log scale, with BLQ points excluded from fence-fitting, plus
# design-independent cohort bias sensitivity (no crossover design required):
outlier_fit <- screen_outliers(
  data = study_data,
  blq_col = "BLQ",
  scale = "log",
  rules = rules,
  trajectory_quantile = 0.90,
  metrics = c("auclast", "cmax", "tmax"),
  loto_sensitivity = TRUE,
  bias_sensitivity = TRUE,
  engine = "tensor"
)

# Summary of flagged items:
print(outlier_fit)

# Extract specific tiers:
obs_triggers <- outlier_fit$observation_outliers
traj_outliers <- outlier_fit$trajectory_outliers
metric_outliers <- outlier_fit$metric_outliers
loto_leverage <- outlier_fit$sensitivity_leverage
cohort_bias <- outlier_fit$bias_sensitivity
```

By default every cohort comparison pools all profiles. In an ascending-dose study, pass
`group_by` to fit the cohort-relative checks (point fences, trajectory shape, parameter
fences, cohort bias) within each group instead; `group_by = NULL` is the pooled default
and leaves the result unchanged:

```R
outlier_fit <- screen_outliers(study_data, scale = "log", group_by = "DOSE")
outlier_fit$strata               # each comparison group and its profile count
outlier_fit$strata_status        # per tier, metric and group: fitted or not, with its cutoff or mean
outlier_fit$trajectory_outliers  # stratum, stratum_n_profiles and stratum_status columns
```

A group with fewer than 3 profiles is reported as not screened for trajectory shape (2 for
cohort bias) and is never pooled into another group. Kinetic curvature is a within-profile
check with a raw-scale threshold, so `group_by` does not change it; leave-one-timepoint-out
sensitivity is also unchanged. See [Chapter 11, Comparing within
groups]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }}#comparing-within-groups).

---

## 7. Cohort Morphometry & Geodesic Manifold Reconstruction (`opnca_morphometry`)

Fit a cohort-conditioned Riemannian exposure manifold, perform functional MCMC shape sampling, and evaluate dense continuous trajectories:

```r
library(opnca)
library(ggplot2)

morph_fit <- opnca_morphometry(
  theoph_data,
  base_smoothing_penalty = 12.0,
  correlation_length_scale = 0.20,
  prior_smoothing_scale = 0.10,
  mcmc_draws = 20L,
  dense_points = 100L
)

# Access tidy outputs:
exposures <- morph_fit$exposures
curves <- morph_fit$curves
attributions <- morph_fit$attributions

# Plot continuous trajectories with 95% credible ribbons:
ggplot(curves, aes(x = actual_time)) +
  geom_ribbon(
    aes(ymin = reconstructed_interval_lower, ymax = reconstructed_interval_upper),
    fill = "#B2182B", alpha = 0.20
  ) +
  geom_line(aes(y = reconstructed_mean), colour = "#B2182B", linewidth = 0.85) +
  geom_point(
    data = subset(curves, !is.na(observed_concentration)),
    aes(y = observed_concentration), colour = "#2166AC", size = 1.8
  ) +
  facet_wrap(~subject, scales = "free_y") +
  theme_bw()
```

---

## 8. Regulatory Research Modules: C-QT, Dose Proportionality, Metabolite/Unbound

`opnca_cqt()`, `opnca_dose_proportionality()`, and `opnca_metabolite()` expose three
`opnca-ml` research modules. These are statistical estimators over already-computed
exposure metrics (or raw QT/RR/concentration observations) and do not use the
`BatchInput`/tensor pipeline, although each makes one batch-level Rust FFI call per invocation, as every other function in this package does. See
[Chapter 15]({{ '/guide/15_regulatory_research_modules.html' | relative_url }}) for
the full walkthrough (including the CLI equivalents) and the validation summary.

```r
library(opnca)

# Concentration-QTc: Garnett white-paper linear mixed-effects model.
cqt_fit <- opnca_cqt(
  cqt_data,
  concentration = "CONCENTRATION", delta_qtc = "DELTA_QTC", time = "TIME",
  therapeutic_cmax = 100, supratherapeutic_cmax = 150
)
print(cqt_fit)
cqt_fit$slope; cqt_fit$therapeutic_ich_e14_negative
cqt_fit$fixed_effects  # data frame, full design (incl. treatment_active for mode = "joint")

# Dose proportionality: Gough/Smith/Hummel power model, strict + liberal decisions.
dp_fit <- opnca_dose_proportionality(dose_data, dose = "DOSE", metric_value = "METRIC_VALUE")
print(dp_fit)
dp_fit$beta_slope; dp_fit$strict_is_dose_proportional; dp_fit$liberal_is_dose_proportional
dp_fit$cohorts             # per-dose-tier data frame
dp_fit$elasticity_segments # local elasticity per adjacent dose pair

# Metabolite-to-parent ratio (MPR) + ICH M3(R2)/FDA-MIST screening:
mpr_fit <- opnca_metabolite(
  metabolite_data, mode = "ratio",
  parent_auc = "PARENT_AUC", metabolite_auc = "METABOLITE_AUC",
  parent_cmax = "PARENT_CMAX", metabolite_cmax = "METABOLITE_CMAX",
  parent_mw = "PARENT_MW", metabolite_mw = "METABOLITE_MW", parent_dose = "PARENT_DOSE"
)
mpr_fit$geometric_mean_mpr_auc; mpr_fit$apparent_formation_clearance
mpr_fit$cohort_mist_is_disproportionate
as.data.frame(mpr_fit)  # per-subject MIST screen

# Flip-flop / rate-limiting kinetics from parent + metabolite terminal rate constants:
kin_fit <- opnca_metabolite(
  kinetics_data, mode = "kinetics",
  lambda_z_parent = "LAMBDA_Z_PARENT", lambda_z_metabolite = "LAMBDA_Z_METABOLITE"
)
as.data.frame(kin_fit)  # per-subject classification: EliminationRateLimited / FormationRateLimited

# Unbound (fu) exposure -- linear (constant fu) with measurement-uncertainty propagation:
ub_fit <- opnca_metabolite(
  unbound_data, mode = "unbound_linear",
  total_auc = "TOTAL_AUC", total_cmax = "TOTAL_CMAX", fu = "FU",
  fu_cv_percent = "FU_CV_PERCENT", fu_n_replicates = "FU_N_REPLICATES"
)

# ...or saturable (Langmuir 1-site) time-resolved unbound exposure:
sat_fit <- opnca_metabolite(
  profile_data, mode = "unbound_saturable",
  time = "TIME", total_concentration = "TOTAL_CONCENTRATION",
  kd = 5, bmax = 50, kd_cv_percent = 10, bmax_cv_percent = 10
)
sat_fit$saturation_bias_pct  # % exposure a constant-fu approximation would have missed
```

`opnca cqt --mode raw-qt` (rate-correction-method sensitivity) and
`--mode assay-sensitivity` (positive-control assay sensitivity) are available only in the CLI; `opnca_cqt()` does not expose them.

---

## 9. FIM Compartmental Base Model Identification & IIV Screening (`opnca_fim`)

`opnca_fim()` performs automated information-geometric base model identification, FIM diagnostics,
and Cochran's $Q$ / $I^2$ Inter-Individual Variability (IIV) screening, with export
to NONMEM, Monolix, Pumas, and nlmixr2. See
[Chapter 16]({{ '/guide/16_fim_compartmental_analysis.html' | relative_url }}) for
the full mathematical formulation.

```r
library(opnca)

# Run whole-cohort structural synthesis and IIV screening:
fim_fit <- opnca_fim(
  cohort_data,
  id = "USUBJID",
  time = "ACTUAL_TIME",
  concentration = "CONC",
  dose = "DOSE",
  route = "ROUTE",
  mode = "cohort",
  export_ie = TRUE
)

# Print candidate rankings, population parameters, and syntax blocks:
print(fim_fit)

# Inspect population parameters and Cochran Q / I^2 heterogeneity tests:
fim_fit$cohort_parameters
#   parameter typical_value ci_lower ci_upper  bsv_pct cochran_q i_squared_pct iiv_recommended
# 1      CL_F        0.1455   0.1245   0.1701 19.21947    104.48      95.21440            TRUE
# 2      V1_F        0.9107   0.7584   1.0935 22.21877     55.04      90.91587            TRUE
# 3        KA        1.7998   1.2738   2.5430 40.32491     37.21      86.56337            TRUE

# Access ready-to-run nlmixr2 initial estimate block:
cat(fim_fit$initial_estimates$nlmixr2)

# Access NONMEM $THETA block:
cat(fim_fit$initial_estimates$nonmem)

# Run profile candidate ranking for a single subject:
prof_fit <- opnca_fim(theoph_data, mode = "profile")
prof_fit$recommended_structure
prof_fit$parameter_estimates
```

## 10. Optimal Sampling Design (`opnca_sampling_design`)

Proposes optimal sampling times from one or more prior PK parameter scenarios (e.g.
CL/V/ka estimates scaled from preclinical or IVIVE data), an explicit sample-count
constraint, and exposure-metric weights. See
[Chapter 17]({{ '/guide/17_optimal_sampling_design.html' | relative_url }}) for the
full objective, the multi-scenario-robustness semantics, and its comparison to
established optimal-design literature (D'Argenio & Katz 1983; Hughes et al. 2019;
PFIM/PopED).

```r
library(opnca)

priors <- data.frame(
  dose = c(100, 100, 100),
  clearance = c(4.5, 5.5, 5.0),
  volume = c(22, 24, 20),
  ka = c(1.0, 1.4, 0.8),        # NA for a row means IV bolus
  bioavailability = c(1.0, 1.0, 1.0)
)

res <- opnca_sampling_design(
  priors,
  n_samples = 8,
  min_time = 0, max_time = 24,
  weight_auc = 1.0, weight_cmax = 1.0, weight_terminal = 0.5
)
print(res)

# Proposed sample times:
res$optimal_times

# Per-scenario diagnostics (true vs. achieved AUC, true Tmax/Cmax vs. the achieved
# Cmax-proximity proxy, achieved terminal-phase sample spread):
res$diagnostics
```

`opnca_sampling_design()` calls the same `propose_sampling_design` Rust entry point
as the CLI's `opnca sampling-design`, so R and CLI output are expected to agree on the
same input. Multiple prior scenarios are optimized jointly, and the returned design
minimizes the mean composite loss across all supplied scenarios.


## Using the R package with the MCP server

The [MCP server]({{ '/guide/19_mcp_server.html' | relative_url }}) generates R scripts
that reproduce a run with this package (every setting of the frozen plan written out, and
a check that `plan_hash`, `input_hash` and the values match the run), and ggplot2 recipes
over a run's artifacts. Ask an MCP client for `r_code` on a completed run.
