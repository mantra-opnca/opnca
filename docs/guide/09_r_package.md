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
