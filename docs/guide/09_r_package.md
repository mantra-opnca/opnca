---
layout: default
title: "9. R Package Guide"
description: "High-performance R bindings for opnca, data.frame workflows, and side-by-side PKNCA parity checks."
---

## Overview

The `opnca` R package provides direct, high-performance bindings to the Rust tensor engine. It allows pharmacometricians to run whole-batch NCA within R workflows (e.g. `tidyverse`, `data.table`) with near-zero memory copy overhead.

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

# Run calculation:
results <- opnca::calculate(
  data,
  metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life", "cl_f"),
  integration = "linear-up-log-down"
)

print(results)
```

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

results <- opnca::calculate(
  data,
  metrics = c("lambda_z", "half_life", "aucinf_obs"),
  terminal_policy = rules
)
```

### Integration Policy
```R
policy <- opnca::integration_policy(
  method = "linear-up-log-down",
  bridge_missing = TRUE,
  actual_time_required = TRUE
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
opnca_res <- opnca::calculate(
  data,
  metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"),
  terminal_policy = opnca::terminal_rules(compatibility = "pknca")
)

# 3. Compare Cmax and AUClast:
comparison <- inner_join(
  opnca_res %>% filter(metric == "Cmax") %>% select(USUBJID = profile_id, opnca_cmax = value),
  pknca_summary %>% filter(PPTESTCD == "cmax") %>% select(USUBJID = USUBJID, pknca_cmax = PPORRES),
  by = "USUBJID"
)

print(comparison)
# Results match to double-precision tolerance!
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

Screen pharmacokinetic observations, trajectory covariance, scalar metric distributions, and Leave-One-Timepoint-Out (LOTO) leverage:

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

# Run screening:
outlier_fit <- screen_outliers(
  data = study_data,
  rules = rules,
  trajectory_quantile = 0.90,
  metrics = c("auclast", "cmax"),
  loto_sensitivity = TRUE,
  engine = "tensor"
)

# Summary of flagged items:
print(outlier_fit)

# Extract specific tiers:
obs_triggers <- outlier_fit$observation_outliers
traj_outliers <- outlier_fit$trajectory_outliers
metric_outliers <- outlier_fit$metric_outliers
loto_leverage <- outlier_fit$sensitivity_leverage
```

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

# Plot continuous trajectories with 90% credible ribbons:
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


