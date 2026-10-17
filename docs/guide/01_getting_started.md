---
layout: default
title: "1. Getting Started"
description: "Installation, building from source, and running your first whole-batch NCA in 5 minutes."
parent: "User Guide"
nav_order: 1
---

> **Research use only.** opnca is a research tool. It has not been validated for clinical, diagnostic, or regulatory use; verifying that its results are accurate and suitable for your application is your responsibility. See [Intended use]({{ '/' | relative_url }}#intended-use).

## Installation & Setup

`opnca` is built in Rust (2021 edition) and can be used as a standalone high-performance command-line tool, as a Rust library, or through R package bindings.

### Prerequisites
- **Rust toolchain**: install `rustc` and `cargo` via [rustup.rs](https://rustup.rs/):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```
- **R toolchain**: required only for the optional R package.

---

### Building the CLI from Source

Clone the repository and build the release binary:

```bash
git clone https://github.com/mantra-opnca/opnca.git
cd opnca
cargo build --release
```

The compiled binary will be located at `target/release/opnca`. You can verify the installation by running:

```bash
./target/release/opnca --version
# Output: opnca 0.1.3
```

Optionally, copy or link it to your `$PATH` (e.g. `~/.cargo/bin` or `/usr/local/bin`):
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

Let's run a complete noncompartmental analysis on a standard pharmacokinetic dataset (e.g., 12-subject Theophylline single-dose oral data).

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

The generated `results.csv` is a real, verified capture from running the command above
(see `docs/assets/tapes/calculate.tape`) — one row per profile/metric/estimand variant,
in the current `opnca-results/v4` envelope. Most columns beyond the first several stay
empty for a plain `observed_only` row; they carry model-assisted/imputation provenance
(fitted model identity, optimizer convergence, replicate counts, pooled variance, …)
only when `--blq-policy censored-lognormal` or `--missing-policy multiple-imputation`
is used (see [Chapter 7]({{ '/guide/07_blq_and_missing.html' | relative_url }})):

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

---

## Explaining Terminal Slope Selection

If you want to understand *why* specific points were chosen for $\lambda_z$ on profile `1`, run `opnca explain`:

```bash
opnca explain \
  --input theoph_sample.csv \
  --profile 1 \
  --metric lambda_z \
  --show candidate-table,selection-rules,quality-flags
```

This will print the evaluated candidate suffix frontier, adjusted $R^2$ values, decaying-slope checks, and the final selection verdict. This is a real, verified capture
(see `docs/assets/tapes/explain.tape`), not a hand-typed example:

```text
explain: profile=1 metric=lambda_z (candidate frontier via reference-engine RollingSufficientStatistics enumeration for display; `calculate`'s production numbers always come from the tensor engine)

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
  min_adjusted_r2 = None
  min_half_life_span = None
  max_auc_extrapolated_pct = None
  require_positive_lambda = true
  start_t=0.2500   n=10   -> eligible
  start_t=0.5700   n=9    -> eligible
  start_t=1.1200   n=8    -> eligible
  start_t=2.0200   n=7    -> eligible
  start_t=3.8200   n=6    -> eligible
  start_t=5.1000   n=5    -> eligible
  start_t=7.0300   n=4    -> eligible
  start_t=9.0500   n=3    -> eligible

quality-flags:
  selected candidate: n=3 lambda_z=0.048457
  half_life=14.304378 pct_auc_extrapolated_obs=31.5079
```

The selected 3-point tail (start_t=9.05) beats the visually "smoother" 6-point candidate
on adjusted $R^2$ by a very thin margin — a good illustration of why `opnca explain`
exists: the winning candidate isn't always the one a human would eyeball as best, and
the tool shows the exact numbers behind the tie-break.

---

## Next Steps

- Explore the **[Core Concepts & Architecture]({{ '/guide/02_core_concepts.html' | relative_url }})** to understand how `opnca` vectorizes computations without outer loops.
- Learn about column formats and observation masks in **[Input Data Formats & Masks]({{ '/guide/03_data_formats.html' | relative_url }})**.
- See how terminal slope selection rules and PKNCA compatibility are formalized in **[Terminal Slope Selection]({{ '/guide/04_terminal_slope.html' | relative_url }})**.
- Perform multi-tiered screening in **[Outlier Detection & Sensitivity]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }})**.
- Run complete clinical trials in **[Bioequivalence & Statistical Engine]({{ '/guide/12_bioequivalence_and_statistical_engine.html' | relative_url }})**.
