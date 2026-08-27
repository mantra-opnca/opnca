---
layout: default
title: "8. CLI Reference & Recipes"
description: "Comprehensive command-line interface documentation for calculate, explain, validate, benchmark, and bundle."
---

## Command Overview

The `opnca` CLI provides five core subcommands:

```
opnca <COMMAND> [OPTIONS]

Commands:
  calculate   Compute whole-batch NCA metrics from tabular data
  explain     Inspect candidate frontiers and rule rejection reasons for a profile
  validate    Execute differential testing against analytical and reference engines
  benchmark   Run multi-condition performance and scaling benchmarks
  bundle      Generate complete self-contained reproducibility bundles
```

---

## 1. `opnca calculate`

Computes requested noncompartmental metrics over an input dataset.

### Syntax
```bash
opnca calculate --input <FILE> --metrics <LIST> --output <FILE> [OPTIONS]
```

### Core Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `--input <PATH>` | *Required* | Path to input CSV or TSV file. |
| `--output <PATH>` | *Required* | Path to write output results. |
| `--format <FORMAT>` | `csv` | Output file format: `csv`, `tsv`, `json`. |
| `--metrics <METRICS>` | *Required* | Comma-separated metric list (e.g. `cmax,tmax,auclast,lambda_z,cl_f`). |
| `--engine <ENGINE>` | `tensor` | Execution engine: `tensor` (production) or `reference` (scalar loop). |
| `--integration <METHOD>`| `linear-up-log-down` | Exposure method: `linear`, `linear-up-log-down`, `log-down`. |
| `--config <PATH>` | `None` | Optional path to a TOML configuration file. |
| `--diagnostics <PATH>` | `None` | Optional path to write detailed JSON diagnostics. |

### Column Mapping Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--id-col <NAME>` | `USUBJID` | Subject/profile ID column name. |
| `--time-col <NAME>` | `ACTUAL_TIME` | Actual elapsed time column name. |
| `--nominal-time-col <NAME>` | `None` | Nominal sampling time column name. |
| `--conc-col <NAME>` | `CONC` | Concentration column name. |
| `--dose-col <NAME>` | `DOSE` | Dose column name. |
| `--route-col <NAME>` | `ROUTE` | Administration route column name. |
| `--lloq-col <NAME>` | `None` | Lower Limit of Quantification column name. |
| `--blq-col <NAME>` | `None` | BLQ indicator column name. |
| `--missing-col <NAME>` | `None` | Missing sample indicator column name. |
| `--excluded-col <NAME>` | `None` | Excluded sample indicator column name. |

### Terminal Slope Selection Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--terminal-min-points <N>` | `3` | Minimum points required for a valid terminal phase. |
| `--terminal-adjusted-r2-tolerance <TOL>` | `1e-4` | Tolerance band below best adjusted $R^2$. |
| `--terminal-exclude-tmax` | `false` | Exclude $C_{\max}/T_{\max}$ points from terminal eligibility. |
| `--terminal-min-r2-adjusted <VAL>` | `None` | Minimum required adjusted $R^2$ threshold. |
| `--terminal-min-half-life-span <VAL>` | `None` | Minimum span in half-lives ($t_{\text{span}} / t_{1/2}$). |
| `--terminal-max-auc-extrapolated-pct <VAL>`| `None`| Maximum allowed percent extrapolated AUC. |
| `--terminal-compatibility <MODE>` | `pknca` | Rule compatibility: `pknca` or `sign-first`. |

---

## 2. `opnca explain`

Audits the complete terminal candidate frontier and filter rejections for a specific profile.

```bash
opnca explain \
  --input clinical_data.csv \
  --profile SUBJ-042 \
  --metric lambda_z \
  --show candidate-table,selection-rules,quality-flags
```

---

## 3. `opnca validate`

Executes internal differential verification and layer checks:

```bash
# Run all internal analytical fixtures and reference engine comparisons:
opnca validate

# Validate against external PKNCA comparison fixtures:
opnca validate --fixtures validation/pknca-fixtures
```

---

## 4. `opnca benchmark`

Runs the Criterion benchmark matrix comparing tensor vs reference execution across profile and time dimensions:

```bash
opnca benchmark --quick
```

---

## 5. `opnca bundle`

Generates an end-to-end reproducibility artifact bundle containing inputs, serialized execution plan, environment metadata, and SHA-256 hashes:

```bash
opnca bundle \
  --input data.csv \
  --metrics cmax,auclast,lambda_z \
  --output reproducibility/bundle_manifest.json
```

---

## TOML Configuration File Example (`plan.toml`)

Instead of passing dozens of CLI flags, you can define a declarative TOML configuration:

```toml
metrics = [
  "Cmax", "Tmax", "AucLast", "LambdaZ", "HalfLife", 
  "AucInfObs", "ClOverF", "VzOverF"
]

[integration]
method = "LinearUpLogDown"
bridge_missing = true
actual_time_required = true

[terminal]
min_points = 3
adjusted_r2_tolerance = 0.0001
exclude_tmax = true
require_positive_lambda = true
min_adjusted_r2 = 0.85
compatibility = "Pknca"

[blq]
predose = "Zero"
postdose = "Exclude"
terminal = "Exclude"

[missingness]
policy = "ExcludeAndBridge"

[route]
require_identifiable_systemic_volume = true

[numerical]
time_origin_centering = true
deterministic_reduction = true
```

Run with:
```bash
opnca calculate --input data.csv --config plan.toml --output results.csv
```
