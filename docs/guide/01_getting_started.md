---
layout: default
title: "1. Getting Started"
description: "Installation, building from source, and running your first whole-batch NCA in 5 minutes."
---

## Installation & Setup

`opnca` is built in Rust (2021 edition) and can be used as a standalone high-performance command-line tool, as a Rust library, or through R package bindings.

### Prerequisites
- **Rust Toolchain**: `rustc` and `cargo` (>= 1.75). Install via [rustup.rs](https://rustup.rs/):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```
- **Operating System**: macOS, Linux, or Windows (x86_64 or ARM64 / Apple Silicon).

---

### Building the CLI from Source

Clone the repository and build the release binary:

```bash
git clone https://github.com/jprybylski/opnca.git
cd opnca
cargo build --release
```

The compiled binary will be located at `target/release/opnca`. You can verify the installation by running:

```bash
./target/release/opnca --version
# Output: opnca 0.1.0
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

### 3. Inspect the Output (`results.csv`)

The generated `results.csv` contains tidy, self-describing output rows with full parameter values, units, status flags, and execution provenance:

```csv
profile_id,metric,value,unit,status,quality_flags,estimand,engine,backend,plan_hash
1,Cmax,10.5,ng/mL,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
1,Tmax,1.12,h,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
1,AucLast,148.92,ng*h/mL,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
1,LambdaZ,0.0483,1/h,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
1,HalfLife,14.35,h,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
1,AucInfObs,216.84,ng*h/mL,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
1,ClOverF,0.0185,L/h,Ok,,ObservedOnly,tensor,ndarray,d9a8f27b...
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

This will print the evaluated candidate suffix frontier, adjusted $R^2$ values, decaying-slope checks, and the final selection verdict:

```text
explain: profile=1 metric=lambda_z

candidate-table (9 eligible point(s), 7 candidate(s)):
  start_t         n     lambda_z     adj_r2       r2   selected
  0.5700          9     0.038102   0.841029 0.860897           
  1.1200          8     0.042109   0.920145 0.931553           
  2.0200          7     0.045812   0.971204 0.976003           
  3.8200          6     0.048310   0.998120 0.998496        <--
  5.1000          5     0.048201   0.997210 0.998140           
  7.0300          4     0.048911   0.994012 0.996008           
  9.0500          3     0.047802   0.991102 0.995551           

selection-rules (compatibility=Pknca):
  min_points = 3
  best adjusted R² = 0.998120 (start_t = 3.82, n = 6)
  selected candidate: n=6 lambda_z=0.048310 half_life=14.35
```

---

## Next Steps

- Explore the **[Core Concepts & Architecture](/guide/02_core_concepts.html)** to understand how `opnca` vectorizes computations without outer loops.
- Learn about column formats and observation masks in **[Input Data Formats & Masks](/guide/03_data_formats.html)**.
- See how terminal slope selection rules and PKNCA compatibility are formalized in **[Terminal Slope Selection](/guide/04_terminal_slope.html)**.
- Perform multi-tiered screening in **[Outlier Detection & Sensitivity](/guide/11_outlier_detection_and_sensitivity.html)**.
- Run complete clinical trials in **[Bioequivalence & Statistical Engine](/guide/12_bioequivalence_and_statistical_engine.html)**.
