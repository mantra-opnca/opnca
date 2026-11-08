---
layout: default
title: "1. Getting Started"
description: "Installation, building from source, and running your first whole-batch NCA in 5 minutes."
parent: "User Guide"
nav_order: 1
---

> Research use only. opnca is a research tool. It has not been validated for clinical, diagnostic, or regulatory use; verifying that its results are accurate and suitable for your application is your responsibility. See [Intended use]({{ '/' | relative_url }}#intended-use).

## Installation & Setup

`opnca` is built in Rust (2021 edition) and can be used as a standalone command-line tool, as a Rust library, or through R package bindings.

### Prerequisites
- Rust toolchain: install `rustc` and `cargo` via [rustup.rs](https://rustup.rs/):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```
- R toolchain: required only for the optional R package.

---

### Building the CLI from Source

Clone the repository and build the release binary:

```bash
git clone https://github.com/mantra-opnca/opnca.git
cd opnca
cargo build --release
```

The compiled binary is placed at `target/release/opnca`, and the installation can be verified with:

```bash
./target/release/opnca --version
# Output: opnca 0.1.3
```

Optionally, the binary can be installed onto the `$PATH` (e.g. `~/.cargo/bin`):
```bash
cargo install --path crates/opnca-cli
```

---

### Installing R Bindings

To install the native R package from the local repository:

```R
# In R:
install.packages("bindings/r", repos = NULL, type = "source")
library(opnca)
```

---

## 5-Minute Quickstart

This section runs a complete noncompartmental analysis on a standard pharmacokinetic dataset (e.g., the 12-subject theophylline single-dose oral data, of which one profile is shown).

### 1. Prepare Input Data (`theoph_sample.csv`)

Create a CSV file with subject IDs, actual sampling times, concentrations, doses, and routes:

```csv
USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE
1,0.00,0.00,4.02,extravascular
1,0.25,2.84,4.02,extravascular
1,0.57,6.57,4.02,extravascular
1,1.12,10.50,4.02,extravascular
1,2.02,9.66,4.02,extravascular
1,3.82,8.58,4.02,extravascular
1,5.10,8.36,4.02,extravascular
1,7.03,7.47,4.02,extravascular
1,9.05,6.89,4.02,extravascular
1,12.12,5.94,4.02,extravascular
1,24.37,3.28,4.02,extravascular
```

### 2. Execute `opnca calculate`

Run `opnca calculate` specifying the desired metrics:

```bash
opnca calculate \
  --input theoph_sample.csv \
  --metrics cmax,tmax,auclast,lambda_z,half_life,aucinf_obs,cl_f \
  --integration linear-up-log-down \
  --output results.csv \
  --format csv
```

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/calculate.gif' | relative_url }}" alt="Terminal recording of opnca calculate running on the theophylline quickstart sample and printing the resulting CSV." width="700" loading="lazy">
</details>

### 3. Inspect the Output (`results.csv`)

The generated `results.csv` is a captured run of the command above, with one row per profile, metric and estimand variant in the `opnca-results/v4` envelope. Most columns after the first several are empty for a plain `observed_only` row, since they carry model-assisted or imputation provenance (fitted model identity, optimizer convergence, replicate counts, pooled variance, and so on) that is populated only when `--blq-policy censored-lognormal` or `--missing-policy multiple-imputation` is used (see [Chapter 7]({{ '/guide/07_blq_and_missing.html' | relative_url }})):

```csv
profile_id,metric,estimand,value,unit,status,flags,engine,backend,structural_cells,missing_cells,excluded_cells,blq_cells,blq_substituted_cells,blq_excluded_cells,bridged_gaps,unbridged_gaps,model, ...(censored/imputation provenance columns, empty here)...
1,cmax,observed_only,10.5,ng/mL,ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
1,tmax,observed_only,1.12,h,ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
1,auclast,observed_only,147.14224853700375,ng/mL*h,ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
1,lambda_z,observed_only,0.04845699696577492,1/h,ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
1,half_life,observed_only,14.304377571096982,h,ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
1,aucinf_obs,observed_only,214.8311315752295,ng/mL*h,ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
1,cl_f,observed_only,0.018712371761595816,mg/(ng/mL*h),ok,,tensor,ndarray-cpu,0,0,0,0,0,0,0,0,,...
```

If your data are in other (internally consistent) units, declare them so the results are labelled correctly. The values are not converted; only the `unit` column changes:

```bash
opnca calculate --input data.csv --metrics cmax,auclast,cl_f --output results.csv \
  --concentration-unit "nmol/L" --time-unit day --dose-unit "µg/kg"
```

The `unit` column then reads `nmol/L`, `nmol/L*day` and `µg/kg/(nmol/L*day)`. See [Data Formats]({{ '/guide/03_data_formats.html' | relative_url }}) for the rules and for what the labels do not do.

---

## Explaining Terminal Slope Selection

To see why specific points were chosen for $\lambda_z$ on profile `1`, run `opnca explain`:

```bash
opnca explain \
  --input theoph_sample.csv \
  --profile 1 \
  --metric lambda_z \
  --show candidate-table,selection-rules,quality-flags
```

This prints the evaluated candidate suffixes with their adjusted $R^2$ values, the selection rules, the reason each candidate was not selected, and the production selection, as in the captured output below:

```text
explain: profile=1 metric=lambda_z (production selection from the tensor engine; candidate table from the reference engine (RollingSufficientStatistics) on its own preparation of the same data, shown as a secondary diagnostic)

candidate-table (10 eligible point(s), 8 candidate(s)):
  start_t       n   lambda_z     adj_r2       r2   selected
  0.2500       10   0.026214   0.096338 0.196745           
  0.5700        9   0.041803   0.796906 0.822293           
  1.1200        8   0.048660   0.996534 0.997029           
  2.0200        7   0.047786   0.998562 0.998801           
  3.8200        6   0.047514   0.998413 0.998730           
  5.1000        5   0.048174   0.999423 0.999567           
  7.0300        4   0.047876   0.999416 0.999611           
  9.0500        3   0.048457   0.999999 1.000000        <--

selection-rules (compatibility=Pknca):
  min_points = 3
  adjusted_r2_tolerance = 0.0001
  min_adjusted_r2 = None
  min_half_life_span = None
  max_auc_extrapolated_pct = None
  require_positive_lambda = true
  exclude_tmax = false
  start_t=0.2500   n=10   -> adjusted_r2=0.096338 more than 0.0001 below the best (0.999999)
  start_t=0.5700   n=9    -> adjusted_r2=0.796906 more than 0.0001 below the best (0.999999)
  start_t=1.1200   n=8    -> adjusted_r2=0.996534 more than 0.0001 below the best (0.999999)
  start_t=2.0200   n=7    -> adjusted_r2=0.998562 more than 0.0001 below the best (0.999999)
  start_t=3.8200   n=6    -> adjusted_r2=0.998413 more than 0.0001 below the best (0.999999)
  start_t=5.1000   n=5    -> adjusted_r2=0.999423 more than 0.0001 below the best (0.999999)
  start_t=7.0300   n=4    -> adjusted_r2=0.999416 more than 0.0001 below the best (0.999999)
  start_t=9.0500   n=3    -> selected

quality-flags:
  production selection (tensor engine): start_t=9.0500 n=3 lambda_z=0.048457
  half_life=14.304378 pct_auc_extrapolated_obs=31.5079
  reference candidate table agrees with the production selection: yes
  warning high_extrapolation: 31.5% of AUCinf is extrapolated (20% is a common review threshold, not an opnca rule)
```

The selected 3-point tail (start_t=9.05) has the highest adjusted $R^2$, and every longer suffix falls more than the 0.0001 tolerance below it, so the PKNCA-compatible rule cannot prefer a longer one. The winning candidate is thus not necessarily the one that would be chosen by eye, and `opnca explain` reports the exact values behind the selection, along with the warning that 31.5% of AUCinf is extrapolated.

---

## Next Steps

- Core concepts and the execution model, in [Core Concepts & Architecture]({{ '/guide/02_core_concepts.html' | relative_url }}).
- Column formats and observation masks, in [Input Data Formats & Masks]({{ '/guide/03_data_formats.html' | relative_url }}).
- Terminal slope selection rules and PKNCA compatibility, in [Terminal Slope Selection]({{ '/guide/04_terminal_slope.html' | relative_url }}).
- Multi-tiered screening, in [Outlier Detection & Sensitivity]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }}).
- Bioequivalence analysis, in [Bioequivalence & Statistical Engine]({{ '/guide/12_bioequivalence_and_statistical_engine.html' | relative_url }}).
