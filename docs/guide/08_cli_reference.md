---
layout: default
title: "8. CLI Reference & Recipes"
description: "Comprehensive command-line interface documentation for calculate, explain, validate, benchmark, and bundle."
---

## Command Overview

The `opnca` CLI provides seven subcommands:

```
opnca <COMMAND> [OPTIONS]

Commands:
  calculate       Compute whole-batch NCA metrics from tabular data
  bioequivalence  Clinical bioequivalence and comparative bioavailability decision analysis
  outliers        Multi-tiered point, trajectory, metric, and crossover outlier screening
  explain         Inspect candidate frontiers and rule rejection reasons for a profile
  validate        Execute differential testing against analytical and reference engines
  benchmark       Run multi-condition performance and scaling benchmarks
  bundle          Generate complete self-contained reproducibility bundles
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

## 6. `opnca bioequivalence`

Performs tensor-native clinical bioequivalence and comparative bioavailability decision analysis across crossover or parallel study designs without requiring external LME modeling packages.

### Syntax
```bash
opnca bioequivalence --input <FILE> [OPTIONS]
```

### Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `--input <PATH>` | *Required* | Path to crossover or parallel study dataset CSV/TSV. |
| `--design <DESIGN>` | `two-by-two` | Study design: `two-by-two`, `replicated-two-by-four`, `parallel`, `williams-four-by-four`. |
| `--metrics <METRICS>` | `auclast,cmax` | Comma-separated exposure metrics to evaluate. |
| `--period-col <COL>` | `PERIOD` | Period column name. |
| `--treatment-col <COL>`| `TREATMENT` | Treatment arm column name (e.g. `R`, `T`). |
| `--sequence-col <COL>` | *Inferred* | Optional sequence column (e.g. `RT`, `TR`). Inferred from period treatments if omitted. |
| `--subject-col <COL>` | *Inferred* | Subject ID column (defaults to `--id-col` value). |
| `--alpha <ALPHA>` | `0.05` | Alpha level for 90% confidence interval ($1 - 2\alpha$). |
| `--lower-limit <VAL>` | `0.80` | Regulatory bioequivalence lower bound (default 80.00%). |
| `--upper-limit <VAL>` | `1.25` | Regulatory bioequivalence upper bound (default 125.00%). |
| `--joint` | `false` | Evaluate simultaneous bivariate (AUC & Cmax) Hotelling $F$-test. |
| `--bootstrap` | `false` | Compute Studentized wild bootstrap-t empirical confidence intervals. |
| `--bootstrap-replicates <N>` | `1000` | Number of wild bootstrap-t resampling iterations. |
| `--bootstrap-seed <SEED>` | `20260824` | Random seed for bootstrap reproducibility. |
| `--sensitivity` | `false` | Compute closed-form sample leverage derivatives ($\partial \text{GMR}/\partial C_{i,t}$). |
| `--engine <ENGINE>` | `tensor` | Engine: `tensor` (whole-batch) or `reference` (scalar loop). |
| `--format <FORMAT>` | `table` | Output presentation format: `table`, `csv`, `json`. |
| `--output <PATH>` | `stdout` | Output destination file path. |

### Example Recipes

```bash
# Standard 2x2 Crossover Bioequivalence:
opnca bioequivalence --input clinical_crossover.csv --design two-by-two

# Replicated 2x4 with RSABE, Joint Bivariate TOST, and Wild Bootstrap:
opnca bioequivalence \
  --input replicated_study.csv \
  --design replicated-two-by-four \
  --joint \
  --bootstrap \
  --bootstrap-replicates 5000 \
  --format table

# Export Decision Sensitivity and Influential Sample Leverage to CSV:
opnca bioequivalence \
  --input clinical_crossover.csv \
  --design two-by-two \
  --sensitivity \
  --format csv \
  --output be_decision_sensitivity.csv
```

---

## 7. `opnca outliers`

Runs multi-tiered statistical, trajectory, scalar metric, crossover delta, and Leave-One-Timepoint-Out (LOTO) leverage outlier screening.

### Syntax
```bash
opnca outliers --input <FILE> [OPTIONS]
```

### Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `--input <PATH>` | *Required* | Path to input concentration-time dataset. |
| `--zscore-threshold <VAL>` | `3.0` | Standard deviation fence threshold ($Z$-score). |
| `--mad-threshold <VAL>` | `3.0` | Median Absolute Deviation robust fence multiplier. |
| `--iqr-multiplier <VAL>` | `1.5` | Tukey boxplot interquartile range multiplier. |
| `--dixon-alpha <VAL>` | `0.05` | Dixon $Q$-test significance alpha level. |
| `--grubbs-alpha <VAL>` | `0.05` | Grubbs maximum studentized residual test alpha. |
| `--max-curvature <VAL>` | `50.0` | Discrete acceleration / kinetic curvature cutoff ($\Delta^2 C/\Delta t^2$). |
| `--trajectory-quantile <VAL>` | `0.90` | Regularized Mahalanobis distance quantile threshold for whole curves. |
| `--metrics <METRICS>` | `auclast,cmax` | Comma-separated list of metrics to screen across profiles. |
| `--loto-sensitivity <BOOL>`| `true` | Compute Leave-One-Timepoint-Out (LOTO) exposure impact and derivatives. |
| `--design <DESIGN>` | `None` | Optional crossover design (e.g. `two-by-two`) for within-subject delta screening. |
| `--engine <ENGINE>` | `tensor` | Execution engine: `tensor` or `reference`. |
| `--format <FORMAT>` | `table` | Output format: `table`, `csv`, `json`. |
| `--output <PATH>` | `stdout` | Output destination file path. |

### Example Recipes

```bash
# Screen observations and trajectory Mahalanobis distances:
opnca outliers --input study_data.csv --trajectory-quantile 0.95

# Custom point fences and LOTO sensitivity impact:
opnca outliers \
  --input study_data.csv \
  --zscore-threshold 2.5 \
  --mad-threshold 2.5 \
  --iqr-multiplier 1.5 \
  --max-curvature 30.0 \
  --metrics auclast,cmax \
  --loto-sensitivity true \
  --format table

# Export flagged outlier summary to JSON:
opnca outliers --input study_data.csv --format json --output outlier_report.json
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

---

## 8. `opnca morph` / `opnca morphometry`

Executes Bayesian Cohort Morphometry, continuous Riemannian geodesic flows, and latent shape manifold sampling (TNO-Morph).

### Syntax
```bash
opnca morph --input <FILE> --output-dir <DIR> [OPTIONS]
```

### Morphometry Options

| Flag | Default | Description |
|---|:---:|---|
| `--base-smoothing-penalty <F64>` | `12.0` | Base Riemannian curvature smoothness penalty $\lambda_0$. |
| `--cohort-feature-relaxation <F64>`| `0.85` | Relaxation factor $\alpha_{\text{relax}}$ reducing smoothing near cohort-supported features. |
| `--correlation-length-scale <F64>` | `0.20` | Matérn-5/2 spatial correlation length $\rho$ spanning continuous domain progress $[0, 1]$. |
| `--prior-smoothing-scale <F64>` | `0.10` | Functional proposal variance scale along manifold tangent spaces. |
| `--mcmc-step-size <F64>` | `0.15` | MCMC random-walk step scale $\epsilon$. |
| `--mcmc-draws <USIZE>` | `20` | Number of MCMC posterior shape draws retained. |
| `--assay-cv <F64>` | `0.05` | Expected analytical assay coefficient of variation. |
| `--spike-z-threshold <F64>` | `3.5` | Outlier z-score threshold for isolated spike rejection. |
| `--cohort-evidence-threshold <F64>` | `0.20` | Evidence threshold above which secondary features are confirmed. |
| `--blq-penalty-weight <F64>` | `1.0` | One-sided Tobit barrier weight for BLQ observations. |
| `--dense-points <USIZE>` | `100` | Number of query points per profile for dense continuous trajectories. |
| `--output-dir <PATH>` | `None` | Directory to write `morphometry_exposures.csv`, `morphometry_curves.csv`, and `morphometry_attributions.json`. |

