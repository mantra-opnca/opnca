---
layout: default
title: "8. CLI Reference & Recipes"
description: "Comprehensive command-line interface documentation for calculate, explain, validate, benchmark, and bundle."
parent: "User Guide"
nav_order: 8
---

> Research use only. opnca is a research tool. It has not been validated for clinical, diagnostic, or regulatory use; verifying that its results are accurate and suitable for your application is your responsibility. See [Intended use]({{ '/' | relative_url }}#intended-use).

## Command Overview

The `opnca` CLI provides eighteen subcommands (`mcp` only in builds with the `mcp` feature, which includes the release binaries):

```
opnca <COMMAND> [OPTIONS]

Commands:
  calculate             Compute whole-batch NCA metrics from tabular data
  tensors               Export the aligned analysis tensors (values, times, masks) as .npz + JSON manifest
  bioequivalence        Clinical bioequivalence and comparative bioavailability decision analysis
  outliers              Multi-tiered point, trajectory, metric, and crossover outlier screening
  explain               Inspect candidate frontiers and rule rejection reasons for a profile
  validate              Execute differential testing against analytical and reference engines
  benchmark             Run multi-condition performance and scaling benchmarks
  bundle                Generate complete self-contained reproducibility bundles
  morphometry           Bayesian cohort morphometry, geodesic flows, and shape manifolds
  cqt                   Concentration-QTc (C-QT) modeling and ICH E14 evaluation
  dose-proportionality  Gough/Smith/Hummel power-model dose proportionality analysis
  metabolite            Metabolite-to-parent ratio, MIST screening, kinetics, unbound (fu) exposure
  fim                   Information-geometric FIM diagnostics and base model identification
  sampling-design       Propose sampling times from prior PK expectations, N, and metric weights
  review                Record or show the scientific review of a workspace plan
  evidence              List, review, publish and verify the curated evidence corpus
  run                   Verify an exported run bundle (digests, bindings, offline replay)
  mcp                   Serve the Model Context Protocol server over stdio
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
| `--integration <METHOD>`| `linear-up-log-down` | Exposure method: `linear`, `linear-up-log-down` (rising segments linear, declining log), or `log-down` (log on every positive, unequal segment, rising ones included; see the exposure guide). |
| `--iv-bolus-c0 <POLICY>` | `back-extrapolate` | IV-bolus profiles with no sample at the dose time: `back-extrapolate` adds the dose-time-to-first-sample area from a log-linear $C_0$ (first two samples) and flags `c0_back_extrapolated`; `none` integrates from the first sample only and flags `leading_area_missing` (with a stderr warning naming the profiles). Also accepted by `bioequivalence` and `outliers`. |
| `--aumc-linear-rule <RULE>` | `trapezoid-on-moment` | Linear-segment AUMC formula: `trapezoid-on-moment` (trapezoid on the sampled $t\,C$ points; Phoenix/PKNCA convention) or `exact-piecewise-linear` (exact $\int t\,C(t)\,dt$ of the linear interpolant). Log segments unaffected. |
| `--config <PATH>` | `None` | Optional path to a TOML configuration file. |
| `--diagnostics <PATH>` | `None` | Optional path to write detailed JSON diagnostics. |
| `--group-summary <PATH>` | `None` | Write descriptive statistics of every metric by the full tuple of `--group-col` values (one overall group without them) to a `.csv` or `.json` file (`opnca-group-summary/v1`). Each estimand, imputation sensitivity variant and unit is summarised separately; only `ok` results contribute, and every other status is counted. |

### Column Mapping Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--id-col <NAME>` | `USUBJID` | Subject/profile ID column name. |
| `--time-col <NAME>` | `ACTUAL_TIME` | Actual elapsed time column name. |
| `--nominal-time-col <NAME>` | `None` | Nominal sampling time column name. |
| `--conc-col <NAME>` | `CONC` | Concentration column name. |
| `--dose-col <NAME>` | `DOSE` | Dose column name. |
| `--route-col <NAME>` | `ROUTE` | Administration route column name. Required values per profile, read from its first retained (non-excluded) row; see [Route values](03_data_formats.md#route-values). |
| `--lloq-col <NAME>` | `None` | Lower Limit of Quantification column name. |
| `--blq-col <NAME>` | `None` | BLQ indicator column name. |
| `--missing-col <NAME>` | `None` | Missing sample indicator column name. |
| `--excluded-col <NAME>` | `None` | Excluded sample indicator column name. |
| `--interval-col <NAME>` | `None` | Per-row dosing interval (tau) column; read from each profile's first retained (non-excluded) row. Enables steady-state metrics. Conflicts with `--tau`. |
| `--tau <HOURS>` | `None` | Scalar dosing interval applied to every profile. Enables steady-state metrics. Conflicts with `--interval-col`. |
| `--group-col <NAME>` | `None` | Grouping column (repeatable): profile metadata such as cohort, arm or dose, written after `profile_id` in the results and used by `--group-summary`. Each value must be constant within a profile; a blank or `NA` value is its own (missing) group. Grouping never changes an estimate or a provenance hash. See [Data Formats](03_data_formats.md). |

### Unit Label Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--concentration-unit <LABEL>` | `ng/mL` | Label for concentration values. |
| `--time-unit <LABEL>` | `h` | Label for time values. |
| `--dose-unit <LABEL>` | `mg` | Label for dose values. |

These declare the units your input is already in; they are labels only. opnca does not
convert, parse or check them, never infers them from column names or values, and never
rescales a number. You are responsible for supplying every value of a role in one
consistent unit, and for making the dose and concentration conventions compatible before
you interpret clearance, volume or dose-normalised metrics (opnca labels the ratio faithfully and does not correct it). If your source has a unit column with
more than one value, convert the data first.

Labels are trimmed, must not be empty, must not contain control characters or newlines, and
may be at most 64 characters. Case and Unicode (such as `µ`) are kept as typed. An invalid
label stops the command before any file is read, and the error names the flag.

```bash
opnca calculate --input study.csv --metrics cmax,auclast,lambda_z,cl_f --output out.csv \
  --concentration-unit "nmol/L" --time-unit day --dose-unit "µg/kg"
# unit column: nmol/L, nmol/L*day, 1/day, µg/kg/(nmol/L*day)
```

Derived labels are composed from the three you declare (`C` concentration, `T` time, `D` dose):
concentration metrics `C`; time metrics `T`; AUC `C*T`; AUMC `C*T^2`; $\lambda_z$ `1/T`;
clearance `D/(C*T)`; volume `D/C`; dose-normalised $C_{\max}$ `C/D` and AUC `C*T/D`;
percentages `%`; dimensionless ratios empty. Urine amount excreted is labelled with the dose
label; the three-label model does not validate urine concentration or volume dimensions.

Units are input metadata, not a scientific setting. They are not part of the configuration
file or the analysis settings, so changing only the labels leaves every estimate and the
`plan_hash` unchanged and changes the `input_hash`. The flags are accepted by `calculate`,
`tensors` and `explain`. `bioequivalence`, `outliers` and `morphometry` take no unit flags
because their output carries no unit labels. The MCP server is separate: it converts declared
source units to `ng/mL`, `h` and `mg` with an explicit `convert_units` step.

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

### BLQ Policy Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--blq-policy <MODE>` | `conventional` | Terminal-phase BLQ handling: `conventional` (deterministic substitution) or `censored-lognormal` (model-assisted censored MLE; see [BLQ and missing data](07_blq_and_missing.html#2-model-assisted-censored-terminal-likelihood)). |
| `--blq-predose <MODE>` | `zero` | `exclude`, `zero`, `half-lloq`, or `lloq-over-sqrt2`. |
| `--blq-postdose <MODE>` | `exclude` | Same choices, applied to non-terminal postdose BLQ. |
| `--blq-terminal <MODE>` | `exclude` | Same choices, applied to terminal-phase BLQ. |
| `--missing-policy <MODE>` (alias `--missingness`) | `exclude-and-bridge` | `exclude-and-bridge`, `exclude-no-bridge`, or `multiple-imputation`. Only this flag turns on multiple imputation; `--blq-policy` does not (see [Chapter 7]({{ '/guide/07_blq_and_missing.html' | relative_url }})). |

### Censored-Lognormal Terminal Flags (active when `--blq-policy censored-lognormal`)

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--censored-shortlist-size <N>` | `4` | Top-K adjusted-R² OLS candidates prescreened before likelihood fitting. |
| `--censored-tile-size <N>` | `2` | Candidates fit per batched-optimizer tile (bounds live memory, not arithmetic order). |
| `--censored-min-observed <N>` | `3` | Minimum quantifiable points required for a candidate to be fit at all. |
| `--censored-criterion <CRIT>` | `bic` | Model-selection criterion across fitted candidates: `aic`, `aicc`, or `bic`. |
| `--censored-max-iterations <N>` | `100` | Bounded-BFGS iteration cap per candidate fit. |
| `--include-observed-only` | `true` | Also emit the conventional observed-only row alongside the model-assisted one. |

### Multiple-Imputation Flags (active when `--missing-policy multiple-imputation`)

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--imputation-replicates <N>` | `50` | Number of counter-addressed imputation replicates drawn per profile/sensitivity scenario. |
| `--imputation-seed <SEED>` | `20260824` | Seed for the counter-addressed draw index; results are reproducible independent of replicate tile width or thread count. |
| `--imputation-tile-size <N>` | `8` | Replicates materialized per completed-data tile (bounds peak memory to `O(N·T·D·R_tile)`). |
| `--imputation-sensitivity-shifts <LIST>` | `0` | Comma-separated log-scale MNAR delta shifts applied to genuinely missing cells only (never to BLQ cells). |
| `--imputation-max-iterations <N>` | `100` | Bounded-optimizer iteration cap for the occasion-lognormal fit. |

---

## 2. `opnca explain`

Shows the terminal-phase candidate table, the selection rules and the reason each
candidate was not selected for one profile. It reads the same columns and accepts the same
BLQ, missingness, integration and terminal options as `calculate`
(`--nominal-time-col`, `--lloq-col`, `--blq-col`, `--missing-col`, `--excluded-col`,
`--blq-predose|postdose|terminal`, `--missing-policy`, `--integration` and the
`--terminal-*` flags), so the profile is prepared exactly as in a calculation. It also accepts the unit label flags
(`--concentration-unit`, `--time-unit`, `--dose-unit`) so one command line works across
`calculate`, `tensors` and `explain`; `explain` itself prints no unit text.

```bash
opnca explain \
  --input clinical_data.csv \
  --profile SUBJ-042 \
  --lloq-col LLOQ --blq-col BLQ \
  --show candidate-table,selection-rules,quality-flags
```

The production selection comes from the tensor engine, as in `calculate`. Because the
tensor engine selects the suffix with a linear scan that never builds a candidate table,
the table comes from the independently implemented reference engine, which prepares the
same data with its own code; the output states whether the two selections agree.
`--format json` returns the same content as JSON.

---

## 3. `opnca validate`

Executes internal differential verification and layer checks:

```bash
# Run all internal analytical fixtures and reference engine comparisons:
opnca validate

# Validate against external PKNCA comparison fixtures:
opnca validate --fixtures validation/pknca-fixtures

# Run the fixed-seed assay-censoring simulation assessment:
opnca validate --censoring-simulation --simulation-replicates 256 --censoring-report validation/censoring/report.json

# Run the fixed-seed missing-data sensitivity assessment:
opnca validate --imputation-simulation --imputation-simulation-profiles 256 --imputation-report validation/imputation/report.json
```

### Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--fixtures <DIR>` | `None` | Run Layer-1/Layer-3 fixture files (analytical or PKNCA-comparison JSON) from this directory. |
| `--report <PATH>` | `None` | Write a machine-readable JSON summary of the fixture run. |
| `--censoring-simulation` | `false` | Run the deterministic assay-censoring (OLS vs. censored-MLE) simulation assessment. |
| `--simulation-replicates <N>` | `256` | Simulation replicate count. |
| `--simulation-seed <SEED>` | `20260824` | Simulation seed. |
| `--censoring-report <PATH>` | `None` | Write the censoring-simulation JSON report here. |
| `--imputation-simulation` | `false` | Run the deterministic missing-data (MAR/MNAR) robustness assessment. |
| `--imputation-simulation-profiles <N>` | `256` | Simulated profile count. |
| `--imputation-simulation-replicates <N>` | `32` | Imputation replicates per simulated profile. |
| `--imputation-simulation-seed <SEED>` | `20260824` | Simulation seed. |
| `--imputation-report <PATH>` | `None` | Write the imputation-simulation JSON report here. |
| `--sampling-design-simulation` | `false` | Run the deterministic sampling-design self-simulation NCA-recovery calibration study (optimized vs. naive evenly-spaced designs). |
| `--sampling-design-simulation-replicates <N>` | `200` | Simulated replicate profiles per (route, weight preset, N, design) cell. |
| `--sampling-design-simulation-n-samples <LIST>` | `4,6,8` | Comma-separated sample-count values to sweep. |
| `--sampling-design-simulation-seed <SEED>` | `20260904` | Simulation seed. |
| `--sampling-design-report <PATH>` | `None` | Write the sampling-design calibration JSON report here. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/validate.gif' | relative_url }}" alt="Terminal recording of opnca validate running the internal analytical and differential fixture battery." width="700" loading="lazy">
</details>

---

## 4. `opnca benchmark`

Runs a wall-clock harness across the three fairness-matched conditions
(`reference:refit` / `reference:rolling` / `tensor`) at CLI-specified profile/sample
sizes. This is a quick smoke-check and does not replace the Criterion benchmarks; see
`benches/README.md` for the statistical measurements.

```bash
opnca benchmark --engines tensor,reference --profiles 32,128 --samples 12,24 --iterations 10
```

### Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--engines <LIST>` | `tensor,reference` | Engines to include in the matrix. |
| `--reference-terminal <LIST>` | `refit,rolling` | Reference-engine terminal modes to include. |
| `--threads <N>` | `1` | Thread count; primary comparisons should stay at 1 per the benchmark-fairness invariants. |
| `--profiles <LIST>` | `32,128` | Profile-count (`N`) values to sweep. |
| `--samples <LIST>` | `12,24` | Sample-count (`T`) values to sweep. |
| `--suite <LIST>` | `terminal` | Which benchmark suite(s) to run. |
| `--iterations <N>` | `10` | Repeated timing runs per condition (mean ± simple spread). |
| `--report <PATH>` | `None` | Write a JSON report of the run. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/benchmark.gif' | relative_url }}" alt="Terminal recording of opnca benchmark comparing tensor and reference execution across a small profile/sample sweep." width="700" loading="lazy">
</details>

---

## 5. `opnca bundle`

Generates a reproducibility manifest for the whole workspace (fixture
checksums, canonical execution plan hashes, environment metadata, and pinned
simulation-report status). Unlike the other subcommands, it takes no
`--input` or `--metrics`:

```bash
# Generate the manifest:
opnca bundle --output reproducibility/bundle_manifest.json

# Verify an existing manifest against the current workspace state:
opnca bundle --verify --manifest reproducibility/bundle_manifest.json
```

### Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--output <PATH>` | `reproducibility/bundle_manifest.json` | Where to write the generated manifest. |
| `--verify` | `false` | Verify fixture checksums and plan hashes in an existing manifest against workspace files, instead of generating a new one. |
| `--manifest <PATH>` | `reproducibility/bundle_manifest.json` | Manifest path to verify against, when `--verify` is set. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/bundle.gif' | relative_url }}" alt="Terminal recording of opnca bundle generating the workspace reproducibility manifest." width="700" loading="lazy">
</details>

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
| `--design <DESIGN>` | `two-by-two` | Study design: `two-by-two`, `replicated-two-by-four`, `parallel`, `williams-four-by-four`. Ignored when `--design-file` is given. |
| `--design-file <PATH>` | *None* | YAML custom design description (see [guide §12.7](12_bioequivalence_and_statistical_engine.html#7-custom-study-designs---design-file)); overrides `--design` and switches to the general fixed-effects crossover ANOVA engine for arbitrary sequence/period/treatment layouts. |
| `--test-treatment <CODE>` | *All non-reference* | Comma-separated treatment code(s) to compare against the design file's reference treatment. Only valid with `--design-file`. |
| `--metrics <METRICS>` | `auclast,cmax` | Comma-separated exposure metrics to evaluate (`auclast`, `cmax`; other metrics are rejected). |
| `--integration <RULE>` | `linear-up-log-down` | AUC integration rule, shared with `calculate` (`linear`, `log-down`, `linear-up-log-down`). Every rule, `log-down` included, selects the same `AUClast` that `calculate` reports. `Cmax` is unaffected. |
| `--lloq-col`, `--blq-col`, `--missing-col`, `--excluded-col <COL>` | *None* | Optional LLOQ/BLQ/missing/excluded columns, handled by the BLQ and missingness policies below exactly as in `calculate`. |
| `--blq-predose`, `--blq-postdose`, `--blq-terminal <RULE>` | `zero`, `exclude`, `exclude` | Conventional BLQ handling applied before exposure is computed. |
| `--missing-policy <POLICY>` | `exclude-and-bridge` | `exclude-and-bridge` or `exclude-no-bridge` (`multiple-imputation` is a model-assisted estimand and is rejected). |
| `--period-col <COL>` | `PERIOD` | Period column name. |
| `--treatment-col <COL>`| `TREATMENT` | Treatment arm column name (e.g. `R`, `T`). |
| `--sequence-col <COL>` | *Inferred* | Optional sequence column (e.g. `RT`, `TR`). Inferred from period treatments if omitted. Ignored when `--design-file` is given (sequences are validated against the file instead). |
| `--subject-col <COL>` | *Inferred* | Subject ID column (defaults to `--id-col` value). |
| `--alpha <ALPHA>` | `0.05` | Alpha level for the TOST 90% confidence interval ($1 - 2\alpha$). |
| `--lower-limit <VAL>` | `0.80` | Regulatory bioequivalence lower bound (default 80.00%). |
| `--upper-limit <VAL>` | `1.25` | Regulatory bioequivalence upper bound (default 125.00%). |
| `--rba-alpha <ALPHA>` | `0.05` | Two-sided significance level for the conventional (rBA-style) difference-from-zero CI/p-value (see [guide §12.8](12_bioequivalence_and_statistical_engine.html#8-relative-bioavailability-rba-conventional-difference-from-zero-testing)); this is independent of `--alpha`'s TOST role. |
| `--joint` | `false` | Evaluate simultaneous bivariate (AUC & Cmax) Hotelling $F$-test. Not supported with `--design-file`. |
| `--bootstrap` | `false` | Compute Studentized wild bootstrap-t empirical confidence intervals. Not supported with `--design-file`. |
| `--bootstrap-replicates <N>` | `1000` | Number of wild bootstrap-t resampling iterations. |
| `--bootstrap-seed <SEED>` | `20260824` | Random seed for bootstrap reproducibility. |
| `--sensitivity` | `false` | Compute closed-form sample leverage derivatives ($\partial \text{GMR}/\partial C_{i,t}$). Not supported with `--design-file`. |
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

# Custom (e.g. 3-sequence partial replicate) design via --design-file, with the
# conventional rBA difference-from-zero CI at a 95% two-sided level:
opnca bioequivalence \
  --input custom_trial.csv \
  --design-file custom_design.yaml \
  --rba-alpha 0.05 \
  --format table
```

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/bioequivalence.gif' | relative_url }}" alt="Terminal recording of opnca bioequivalence running a 2x2 crossover TOST bioequivalence analysis." width="700" loading="lazy">
</details>

---

## 7. `opnca outliers`

Runs multi-tiered statistical, trajectory, scalar metric, crossover delta, Leave-One-Timepoint-Out (LOTO) leverage, and design-independent cohort bias-sensitivity outlier screening.

### Syntax
```bash
opnca outliers --input <FILE> [OPTIONS]
```

### Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `--input <PATH>` | *Required* | Path to input concentration-time dataset. |
| `--lloq-col <COL>` | `None` | Optional lower limit of quantification column. |
| `--blq-col <COL>` | `None` | Optional below-limit-of-quantification (boolean) column. |
| `--missing-col <COL>` | `None` | Optional missing-observation (boolean) column. |
| `--excluded-col <COL>` | `None` | Optional analytical-exclusion (boolean) column. |
| `--group-col <NAME>` | `None` | Comparison-group column (repeatable). The cohort-relative checks (Tier 1 point fences, Tier 2 trajectory shape, Tier 3 parameter fences, Tier 5 cohort bias) are fitted separately within each group (the tuple of values) instead of across the whole file. Each value must be constant within a profile; a blank or `NA` value is its own (missing) group. A group under 3 profiles is reported as not screened for trajectory shape (2 for cohort bias), never pooled. Kinetic curvature and Tier 4 are within-profile and unchanged. Output rows gain `stratum` and `stratum_n_profiles`, and a per-group status table is added. Rejected together with `--period-col`/`--treatment-col`. See [Outlier Detection, Comparing within groups](11_outlier_detection_and_sensitivity.md#comparing-within-groups). |
| `--scale <SCALE>` | `identity` | Scale for Tier 1/2/3 screening statistics: `identity` or `log`. Under `log`, a non-positive (true zero or BLQ) point is excluded from that run's fence-fitting, never flagged. |
| `--zscore-threshold <VAL>` | `3.0` | Standard deviation fence threshold ($Z$-score). |
| `--mad-threshold <VAL>` | `3.0` | Median Absolute Deviation robust fence multiplier. |
| `--iqr-multiplier <VAL>` | `1.5` | Tukey boxplot interquartile range multiplier. |
| `--dixon-alpha <VAL>` | `0.05` | Dixon $Q$-test significance alpha level. |
| `--grubbs-alpha <VAL>` | `0.05` | Grubbs maximum studentized residual test alpha. |
| `--max-curvature <VAL>` | `50.0` | Kinetic curvature cutoff on each profile's own second difference, in the units of the screening scale. It is a fixed raw-scale threshold, so it is dose/scale sensitive and `--group-col` does not normalize it (use `--scale log` or `0` to disable). |
| `--trajectory-quantile <VAL>` | `0.90` | Regularized Mahalanobis distance quantile threshold for whole curves. |
| `--metrics <METRICS>` | `auclast,cmax` | Comma-separated list of metrics to screen across profiles (`auclast`, `cmax`, `clast`, `tmax`; `aucinf_obs`/`lambda_z` are rejected). Crossover-delta screening covers `auclast`/`cmax`; LOTO and bias sensitivity cover `auclast`/`cmax`/`tmax`. |
| `--integration <RULE>` | `linear-up-log-down` | AUC integration rule for every AUC-based quantity (metric screen, crossover deltas, LOTO swing/impacts, derivatives), shared with `calculate`. |
| `--blq-predose`, `--blq-postdose`, `--blq-terminal <RULE>` | `zero`, `exclude`, `exclude` | Conventional BLQ handling applied before exposure is computed (Tier 1/2 point rules still screen the raw observations). |
| `--missing-policy <POLICY>` | `exclude-and-bridge` | `exclude-and-bridge` or `exclude-no-bridge` (`multiple-imputation` is rejected). |
| `--loto-sensitivity <BOOL>`| `true` | Compute Leave-One-Timepoint-Out (LOTO) exposure impact and derivatives. |
| `--bias-sensitivity <BOOL>`| `true` | Compute design-independent cohort geometric/arithmetic mean bias-sensitivity per metric (Tier 5); it requires no crossover design, unlike `opnca bioequivalence --sensitivity`. |
| `--design <DESIGN>` | `None` | Optional crossover design (e.g. `two-by-two`) for within-subject delta screening. |
| `--engine <ENGINE>` | `tensor` | Execution engine: `tensor` or `reference`. |
| `--format <FORMAT>` | `table` | Output format: `table`, `csv`, `json`. |
| `--output <PATH>` | `stdout` | Output destination file path. |

### Example Recipes

```bash
# Screen observations and trajectory Mahalanobis distances:
opnca outliers --input study_data.csv --trajectory-quantile 0.95

# Custom point fences, log-scale statistics with BLQ handling, and LOTO/bias sensitivity:
opnca outliers \
  --input study_data.csv \
  --blq-col BLQ \
  --scale log \
  --zscore-threshold 2.5 \
  --mad-threshold 2.5 \
  --iqr-multiplier 1.5 \
  --max-curvature 30.0 \
  --metrics auclast,cmax,tmax \
  --loto-sensitivity true \
  --bias-sensitivity true \
  --format table

# Export flagged outlier summary to JSON:
opnca outliers --input study_data.csv --format json --output outlier_report.json
```

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/outliers.gif' | relative_url }}" alt="Terminal recording of opnca outliers screening a small cohort and flagging a deliberately elevated point." width="700" loading="lazy">
</details>

---

## TOML Configuration File Example (`plan.toml`)

Instead of passing many CLI flags, you can write the analysis settings in a TOML file
and pass it with `--config`. The config does not cover which metrics to compute:
`--metrics` is always a CLI flag, and its token spelling matches the CSV/JSON output column
names (lowercase, e.g. `auclast`, `cl_f`). Every value must match the exact token
spelling of its parser (lowercase, hyphenated where noted). There is no `[numerical]`
section; time-origin centering is applied unconditionally.

A config fixes every setting it contains. A CLI flag may add a setting the config leaves
unset (for example `--exposure-engine` or `--chunk-size`); a flag that repeats a config
value prints a note, and a flag that contradicts the config is an error. Unknown keys and
settings that would have no effect are errors rather than being ignored. Two schema
versions are accepted:

- `schema_version = 1` keeps its historical defaults for keys it leaves out
  (`terminal.adjusted_r2_tolerance = 0`, `terminal.require_positive_lambda = false`, and a
  `[censored]` section's `exclude_tmax = true`), so existing v1 files give the same
  results as before. Its `[engine]` `name` and `reference_terminal` are honoured. The keys
  `integration.bridge_missing` and `integration.actual_time_required` are accepted for
  compatibility but read by no engine, and a section that does not apply (for example
  `[imputation]` without multiple imputation) has no effect; both print a `note:`.
- `schema_version = 2` uses the same defaults as the CLI flags and the MCP server, has no
  inert keys, rejects a section that would have no effect, and adds `[engine] exposure`
  and `[blq] analysis` (`conventional` or `censored-lognormal`). Every key is optional.

A schema version 1 example:

```toml
schema_version = 1

[engine]
name = "tensor"

[integration]
method = "linear-up-log-down"
bridge_missing = true
actual_time_required = true
aumc_linear_rule = "trapezoid-on-moment"  # or "exact-piecewise-linear"
iv_bolus_c0 = "back-extrapolate"          # or "none"

[terminal]
min_points = 3
adjusted_r2_tolerance = 0.0001
exclude_tmax = true
require_positive_lambda = true
min_adjusted_r2 = 0.85
compatibility = "pknca"

[blq]
predose = "zero"
postdose = "exclude"
terminal = "exclude"

[missingness]
policy = "exclude-and-bridge"

[route]
require_identifiable_systemic_volume = true
```

The equivalent `schema_version = 2` file only lists what differs from the defaults:

```toml
schema_version = 2

[terminal]
exclude_tmax = true
min_adjusted_r2 = 0.85
```

Run with:
```bash
opnca calculate --input data.csv \
  --metrics cmax,tmax,auclast,lambda_z,half_life,aucinf_obs,cl_f,vz_f \
  --config plan.toml --output results.csv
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
| `--base-smoothing-penalty <F64>` | `16.0` | Base Riemannian curvature smoothness penalty $\lambda_0$. |
| `--cohort-feature-relaxation <F64>`| `0.85` | Relaxation factor $\alpha_{\text{relax}}$ reducing smoothing near cohort-supported features. |
| `--correlation-length-scale <F64>` | `0.20` | Matérn-5/2 spatial correlation length $\rho$ spanning continuous domain progress $[0, 1]$. |
| `--prior-smoothing-scale <F64>` | `0.10` | Functional proposal variance scale along manifold tangent spaces. |
| `--mcmc-step-size <F64>` | `0.12` | MCMC random-walk step scale $\epsilon$. |
| `--mcmc-draws <USIZE>` | `20` | Number of MCMC posterior shape draws retained. |
| `--assay-cv <F64>` | `0.10` | Expected analytical assay coefficient of variation. |
| `--spike-z-threshold <F64>` | `3.5` | Outlier z-score threshold for isolated spike rejection. |
| `--cohort-evidence-threshold <F64>` | `0.20` | Evidence threshold above which secondary features are confirmed. |
| `--blq-penalty-weight <F64>` | `1.0` | One-sided Tobit barrier weight for BLQ observations. |
| `--dense-points <USIZE>` | `100` | Number of query points per profile for dense continuous trajectories. |
| `--output-dir <PATH>` | `None` | Directory to write `morphometry_exposures.csv`, `morphometry_curves.csv`, and `morphometry_attributions.json`. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/morphometry.gif' | relative_url }}" alt="Terminal recording of opnca morphometry running Bayesian cohort morphometry on a small synthetic cohort." width="700" loading="lazy">
</details>

## 9. `opnca cqt`

Concentration-QTc (C-QT) modeling: the Garnett et al. (2018) white-paper linear
mixed-effects model, joint pooled active/placebo model, rate-correction-method
sensitivity, diagnostics, and positive-control assay sensitivity. See
[Chapter 15]({{ '/guide/15_regulatory_research_modules.html' | relative_url }}) for
the full walkthrough and R equivalent.

### Syntax
```bash
opnca cqt --input <FILE> --therapeutic-cmax <F64> [OPTIONS]
```

### Options

| Flag | Default | Description |
|---|:---:|---|
| `--mode <MODE>` | `observations` | `observations`, `joint`, `raw-qt`, or `assay-sensitivity`. |
| `--input <PATH>` | required | Input CSV; row schema depends on `--mode` (see Chapter 15). |
| `--id-col` / `--concentration-col` / `--delta-qtc-col` / `--time-col` | `SUBJECT_ID` / `CONCENTRATION` / `DELTA_QTC` / `TIME` | Column names for `observations` mode. |
| `--treatment-active-col` | `TREATMENT_ACTIVE` | Column name for `joint` mode. |
| `--from-placebo-pair` | `false` | Read `--active-delta-qtc-col`/`--placebo-delta-qtc-col` and subtract before fitting `observations` mode. |
| `--baseline-input <PATH>` | `None` | Baseline QT/RR CSV; optional diagnostic input for `observations`/`joint`, required for `raw-qt`. |
| `--alpha <F64>` | `0.05` | Significance level (90% 2-sided CI / 95% 1-sided upper bound). |
| `--target-threshold-ms <F64>` | `10.0` | ICH E14 regulatory threshold. |
| `--random-slope` | `false` | Fit a random-intercept-and-slope model via EM. Not combinable with `--categorical-time`. |
| `--categorical-time` | `false` | Add categorical nominal-time dummy fixed effects. |
| `--time-bin-tolerance-hours <F64>` | `0.5` | Nominal-time bin tolerance for `--categorical-time`. |
| `--therapeutic-cmax <F64>` | required (`observations`/`joint`) | Cmax to evaluate the model at. |
| `--supratherapeutic-cmax <F64>` | `None` | Optional second Cmax evaluation. |
| `--delta-delta-cmax` | `false` | Evaluate placebo-corrected ΔΔQTc(C) = slope·C instead of the plain fitted line. |
| `--include-intercept` | `false` | Include the intercept in `--delta-delta-cmax` predictions. |
| `--diagnostics <BOOL>` | `true` | Run linearity/hysteresis/baseline-correction diagnostics. |
| `--rate-correction-methods <LIST>` | `fridericia,bazett,framingham,hodges` | `raw-qt` mode's comparator methods. |
| `--cmax <F64>` | required (`raw-qt`) | Cmax to evaluate ICH E14 at under each rate-correction method. |
| `--assay-lower-bound-ms <F64>` | `5.0` | `assay-sensitivity` mode's lower-bound threshold. |
| `--assay-alpha <F64>` | `0.05` | `assay-sensitivity` mode's significance level. |
| `--output <PATH>` | `None` | Write to a file instead of stdout. |
| `--format <FORMAT>` | `table` | `table`, `csv`, or `json`. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/cqt.gif' | relative_url }}" alt="Terminal recording of opnca cqt fitting the concentration-QTc model and evaluating the ICH E14 decision." width="700" loading="lazy">
</details>

## 10. `opnca dose-proportionality`

Gough/Smith/Hummel power-model dose proportionality: strict and liberal Hummel
decisions, local elasticity / non-proportionality-onset curvature, and a
pure-error lack-of-fit test. See
[Chapter 15]({{ '/guide/15_regulatory_research_modules.html' | relative_url }}).

### Syntax
```bash
opnca dose-proportionality --input <FILE> [OPTIONS]
```

### Options

| Flag | Default | Description |
|---|:---:|---|
| `--input <PATH>` | required | CSV of (subject_id, dose, metric_value) rows. |
| `--id-col` / `--dose-col` / `--metric-value-col` | `SUBJECT_ID` / `DOSE` / `METRIC_VALUE` | Column names. |
| `--lower-limit` / `--upper-limit` | `0.80` / `1.25` | Strict (dose-ratio-dependent) equivalence bounds. |
| `--alpha <F64>` | `0.05` | Strict decision's confidence-interval significance level. |
| `--liberal-lower-limit` / `--liberal-upper-limit` | `0.5` / `2.0` | Hummel et al. (2009) exploratory-Phase-1 fixed bounds. |
| `--min-dose` / `--max-dose <F64>` | observed min/max | Dose span the regulatory decision is evaluated over. |
| `--curvature-tolerance <F64>` | `0.08` | Local-elasticity "is this segment proportional" tolerance. |
| `--lack-of-fit-alpha <F64>` | `0.05` | Lack-of-fit F-test significance level. |
| `--output <PATH>` | `None` | Write to a file instead of stdout. |
| `--format <FORMAT>` | `table` | `table`, `csv`, or `json`. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/dose_proportionality.gif' | relative_url }}" alt="Terminal recording of opnca dose-proportionality fitting the power model and evaluating Hummel decisions." width="700" loading="lazy">
</details>

## 11. `opnca metabolite`

Metabolite-to-parent exposure ratio (MPR) and ICH M3(R2)/FDA-MIST screening,
flip-flop / rate-limiting kinetics diagnosis, and linear/saturable unbound ($f_u$)
exposure. See
[Chapter 15]({{ '/guide/15_regulatory_research_modules.html' | relative_url }}).

### Syntax
```bash
opnca metabolite --mode <MODE> --input <FILE> [OPTIONS]
```

### Options

| Flag | Default | Description |
|---|:---:|---|
| `--mode <MODE>` | `ratio` | `ratio`, `kinetics`, `unbound-linear`, or `unbound-saturable`. |
| `--input <PATH>` | required | Row schema depends on `--mode` (see Chapter 15). |
| `--id-col` | `SUBJECT_ID` | Subject identifier column, all modes. |
| `--parent-auc-col` / `--metabolite-auc-col` / `--parent-cmax-col` / `--metabolite-cmax-col` / `--parent-mw-col` / `--metabolite-mw-col` / `--parent-dose-col` | `PARENT_AUC` / `METABOLITE_AUC` / `PARENT_CMAX` / `METABOLITE_CMAX` / `PARENT_MW` / `METABOLITE_MW` / `PARENT_DOSE` | `ratio` mode columns. |
| `--alpha <F64>` | `0.05` | Significance level (90% CIs). |
| `--mist <BOOL>` | `true` | Also run the ICH M3(R2)/FDA-MIST disproportionate-metabolite screen. |
| `--mist-threshold <F64>` | `0.10` | MIST threshold fraction. |
| `--auc-basis <BASIS>` | `steady-state-tau` | `last`, `inf`, or `steady-state-tau` (the regulatory-defined basis). |
| `--profile-input <PATH>` | `None` | Optional companion CSV (time, parent_conc, metabolite_conc) for pointwise MPR sensitivity. |
| `--lambda-z-parent-col` / `--lambda-z-metabolite-col` | `LAMBDA_Z_PARENT` / `LAMBDA_Z_METABOLITE` | `kinetics` mode columns. |
| `--flip-flop-rel-tol <F64>` | `0.10` | Relative rate-constant difference classified as formation-rate-limited. |
| `--total-auc-col` / `--total-cmax-col` / `--fu-col` / `--fu-cv-percent-col` / `--fu-n-replicates-col` / `--fu-method-col` / `--dose-col` / `--vss-col` | `TOTAL_AUC` / `TOTAL_CMAX` / `FU` / `FU_CV_PERCENT` / `FU_N_REPLICATES` / `FU_METHOD` / `DOSE` / `VSS` | `unbound-linear` mode columns. |
| `--time-col` / `--total-concentration-col` | `TIME` / `TOTAL_CONCENTRATION` | `unbound-saturable` mode columns, one profile per subject. |
| `--kd` / `--bmax <F64>` | required (`unbound-saturable`) | Langmuir 1-site binding parameters. |
| `--kd-cv-percent` / `--bmax-cv-percent <F64>` | `None` | Optional Kd/Bmax precision; when both are given, a delta-method AUC-u CI is added. |
| `--output <PATH>` | `None` | Write to a file instead of stdout. |
| `--format <FORMAT>` | `table` | `table`, `csv`, or `json`. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/metabolite.gif' | relative_url }}" alt="Terminal recording of opnca metabolite --mode ratio computing MW-adjusted MPR and the MIST screen." width="700" loading="lazy">
</details>

## 12. `opnca fim` / `opnca compartmental`

Information-geometric Fisher Information Matrix (FIM) diagnostics, compositional
structural base model identification, and cohort IIV screening. See
[Chapter 16]({{ '/guide/16_fim_compartmental_analysis.html' | relative_url }}).

### Syntax
```bash
opnca fim --input <FILE> [OPTIONS]
```

### Options

| Flag | Default | Description |
|---|:---:|---|
| `--input <PATH>` | required | Path to concentration-time CSV. |
| `--mode <MODE>` | `cohort` | Analysis mode: `cohort`, `profile`, or `initial-estimates` (`ie`). |
| `--id-col` / `--time-col` / `--conc-col` | `USUBJID` / `ACTUAL_TIME` / `CONC` | Observation column names. |
| `--dose-col` / `--route-col` | `DOSE` / `ROUTE` | Metadata column names (with optional fallback `--dose` / `--route`). |
| `--infusion-duration <F64>` | `None` | Infusion duration in hours (required for IV infusion). |
| `--error-model <MODEL>` | `lognormal` | Error model: `lognormal` (with M3 BLQ censoring), `additive`, `proportional`, `combined`. |
| `--sigma <F64>` | `0.10` | Log-residual standard deviation for lognormal error. |
| `--model <SPEC>` | `None` | Filter candidate pool or specify target structure. Composable keyword grammar; see [Chapter 16's full vocabulary]({{ '/guide/16_fim_compartmental_analysis.html#--model-spec-keyword-vocabulary' | relative_url }}) (e.g. `1-comp-oral`, `2-comp-iv`, `savic`). |
| `--export-ie` | `false` | Export copy-paste-ready NONMEM, Monolix, Pumas, and nlmixr2 initial estimate syntax blocks. |
| `--min-coverage <F64>` | `0.80` | Minimum cohort coverage fraction required for model selection. |
| `--delta-gic <F64>` | `2.0` | Delta-GIC margin for alternative model consideration. |
| `--iiv-min-subjects <USIZE>` | `6` | Minimum subjects with successful fits for IIV recommendation. |
| `--iiv-alpha <F64>` | `0.05` | Cochran's Q test significance level for parameter heterogeneity. |
| `--iiv-min-i-squared <F64>` | `25.0` | Minimum I-squared inconsistency percentage for IIV recommendation. |
| `--output <PATH>` | `None` | Write to a file instead of stdout. |
| `--format <FORMAT>` | `table` | `table`, `csv`, or `json`. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/fim.gif' | relative_url }}" alt="Terminal recording of opnca fim evaluating base model candidates and generating initial estimate syntax blocks." width="700" loading="lazy">
</details>

## 13. `opnca sampling-design`

Proposes optimal sampling times from prior PK expectations, an explicit
sample-count constraint, and exposure-metric weights. See
[Chapter 17]({{ '/guide/17_optimal_sampling_design.html' | relative_url }}).

### Syntax
```bash
opnca sampling-design (--priors-csv <FILE> | --dose <F64> --clearance <F64> --volume <F64>) --n-samples <USIZE> [OPTIONS]
```

### Options

| Flag | Default | Description |
|---|:---:|---|
| `--priors-csv <PATH>` | `None` | CSV of prior PK scenarios: `dose,clearance,volume,ka,bioavailability` (blank `ka` = IV bolus). Mutually exclusive with the single-scenario flags below. |
| `--dose` / `--clearance` / `--volume` <F64> | `None` | Single-scenario PK parameters (mutually exclusive with `--priors-csv`). |
| `--ka <F64>` | `None` | Single-scenario absorption rate constant; omit for IV bolus. |
| `--bioavailability <F64>` | `1.0` | Single-scenario bioavailability fraction. |
| `--n-samples <USIZE>` | required | Number of sampling times to propose. |
| `--min-time` / `--max-time <F64>` | `0` / `24` | Sampling window bounds. |
| `--min-spacing <F64>` | `0.25` | Minimum spacing between adjacent proposed sample times. |
| `--weight-auc <F64>` | `1.0` | Weight on AUC-estimation accuracy. |
| `--weight-cmax <F64>` | `0.0` | Weight on the Cmax/Tmax-capture proxy term; `0` disables it. |
| `--weight-terminal <F64>` | `0.0` | Weight on the terminal-phase sample-spread proxy term; `0` disables it. |
| `--max-iterations <USIZE>` | `100` | Adam optimizer iteration budget. |
| `--learning-rate <F64>` | `0.05` | Adam optimizer learning rate. |
| `--output <PATH>` | `None` | Write to a file instead of stdout. |
| `--format <FORMAT>` | `table` | `table`, `csv`, or `json`. |

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/sampling_design.gif' | relative_url }}" alt="Terminal recording of opnca sampling-design proposing sample times from multiple prior PK scenarios with AUC, Cmax, and terminal-spread weights." width="700" loading="lazy">
</details>

## 14. `opnca tensors`

Exports the aligned `[profile, time]` tensors an analysis consumes (concentration,
actual time, optional nominal time / LLOQ, and the observation-state masks) without
calculating any metric. See [Chapter 18]({{ '/guide/18_analysis_tensor_export.html' | relative_url }}).

### Syntax
```bash
opnca tensors --input <FILE> [--output analysis-tensors.npz] [--stage input|prepared|both] [OPTIONS]
```

### Options

| Flag | Default | Description |
|---|:---:|---|
| `--input <PATH>` | required | Input CSV (same parser and column flags as `calculate`). |
| `--output <PATH>` | `analysis-tensors.npz` | Output `.npz`; the manifest is written beside it as `<stem>.manifest.json`. |
| `--stage <STAGE>` | `both` | `input` (as parsed), `prepared` (after BLQ/missingness policy, plus effective masks), or `both` (two separate snapshots). |
| `--fields <LIST>` | all | Comma-separated fields to export; unselected tensors are never copied. |
| `--engine <ENGINE>` | `tensor` | Engine that prepares the `prepared` stage (`tensor` or `reference`); both export identical arrays. |
| `--config <PATH>` | `None` | TOML config; only `[blq]` and `[missingness]` are used. Censored or multiple-imputation configs are rejected. |
| `--id-col`, `--time-col`, `--conc-col`, `--dose-col`, `--route-col` | as `calculate` | Column mapping. |
| `--nominal-time-col`, `--lloq-col`, `--blq-col`, `--missing-col`, `--excluded-col` | `None` | Optional columns, as in `calculate`. |
| `--blq-predose`, `--blq-postdose`, `--blq-terminal` | `zero` / `exclude` / `exclude` | Deterministic BLQ rules (`exclude`, `zero`, `half-lloq`, `lloq-over-sqrt2`). |
| `--missing-policy <POLICY>` | `exclude-and-bridge` | `exclude-and-bridge` or `exclude-no-bridge`. |
| `--concentration-unit`, `--time-unit`, `--dose-unit` | `ng/mL` / `h` / `mg` | Unit labels recorded in the manifest (`metadata.units`); labels only, no conversion. See [Unit Label Flags](#unit-label-flags). |

---

## 15. `opnca review`

Records a scientific review decision on a plan created through the MCP server, or shows
its status. Decisions require an interactive terminal and a typed confirmation of the plan
digest, so a script or an agent cannot record one. The reviewer is recorded as the local
user (and git `user.name`) with `identity_verified: false`; this is not an electronic
signature.

```bash
opnca review approve --workspace /path/to/study --plan pl_… --note "settings checked against SAP 6.3"
opnca review reject  --workspace /path/to/study --plan pl_… --note "BLQ rule differs from the protocol"
opnca review status  --workspace /path/to/study --plan pl_…
```

A decision binds the plan, dataset, mapping, settings, evidence digest and build; if any
of them changes, the status of later runs is `unverified`. See
[MCP Server]({{ '/guide/19_mcp_server.html' | relative_url }}).

---

## 16. `opnca evidence`

Maintains the curated evidence corpus served by the MCP server.

| Command | Purpose |
|---|---|
| `opnca evidence list [--state proposed]` | Claims with their review state and type, and the corpus digest |
| `opnca evidence review --claim <ID> --state reviewed\|withdrawn\|superseded --reviewer <NAME> --note <TEXT>` | Record a review decision (interactive terminal only) |
| `opnca evidence publish --version <V>` | Write an immutable bundle manifest with a semantic diff to the previous one |
| `opnca evidence verify [--version <V>]` | Check the corpus against a published bundle, or print its current digest |

All commands take `--corpus <DIR>` (default: the corpus in the source tree).

---

## 17. `opnca run verify`

Verifies a run bundle exported by the MCP server's `export_run`: every file digest, the
consistency of the recorded hashes (raw file, dataset chain, plan, settings, mapping,
artifacts, reviews), the build and evidence identity, and an offline replay that
re-imports, re-prepares and re-executes the run and compares values, statuses, flags and
estimands. The exit status is 1 when verification fails.

```bash
opnca run verify exports/run_… [--no-replay] [--tolerance 1e-12] [--format text|json]
```

---

## 18. `opnca mcp`

Serves the Model Context Protocol server over standard input and output for one client.
Available in release binaries and in builds with `--features mcp`.

```bash
opnca mcp --workspace /path/to/study [--governance exploration|primary] \
  [--max-input-mb 256] [--max-rows 5000000] [--run-timeout-s 900] [--max-concurrent-runs 1]
```

The server, its tools and its safety model are described in
[MCP Server]({{ '/guide/19_mcp_server.html' | relative_url }}).
