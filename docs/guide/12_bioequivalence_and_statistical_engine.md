---
layout: default
title: "12. Bioequivalence & Statistical Engine"
description: "Direct tensor-native TOST bioequivalence, algebraic equivalence to Linear Mixed-Effects (LME) ANOVA, Joint Bivariate TOST, RSABE, and Studentized Wild Bootstrap-t."
parent: "User Guide"
nav_order: 12
---

## Overview

In pharmaceutical development and generic drug approvals, Bioequivalence (BE) and relative Bioavailability (rBA) studies assess whether test and reference drug formulations release the active ingredient into systemic circulation at equivalent rates and extents.

Traditionally, pharmacokineticists compute scalar NCA metrics ($AUC, C_{\max}$) in one software package and export them to external linear mixed-effects (LME) tools (e.g. SAS `PROC MIXED` or R `nlme`/`lme4`) to perform Two One-Sided Tests (TOST).

`opnca` includes an integrated, **tensor-native statistical engine** that evaluates bioequivalence directly over whole-batch exposure tensors in microseconds without external software or iterative mixed-model fitting.

```mermaid
flowchart LR
    CONC["Concentration Tensor<br/>(N × T)"] --> EXP["Exposure Integration<br/>(AUC_last, Cmax)"] --> PROJ["Orthogonal Projection<br/>Contrast d = ½(Y₁ - Y₀)"]

    PROJ --> TOST["Standard 90% CI TOST<br/>(Exact LME Equivalence)"]
    PROJ --> JOINT["Joint Bivariate TOST<br/>(Simultaneous AUC+Cmax)"]
    PROJ --> BOOT["Studentized Bootstrap<br/>(Bootstrap-t Pivot)"]

    style CONC fill:#eef2ff,stroke:#6366f1
    style PROJ fill:#fef3c7,stroke:#d97706
```

---

## 1. Supported Study Designs (`CrossoverDesignSpec`)

`opnca` natively supports standard clinical trial crossover and parallel configurations:

1. **Standard $2\times 2$ Crossover (`TwoByTwo`)**:
   2 sequences ($RT$, $TR$) across 2 dosing periods.
2. **Replicated $2\times 4$ Crossover (`ReplicatedTwoByFour`)**:
   Full replicate designs ($RTRT$, $TRTR$) or $2\times 3$ partial replicate designs ($RTR$, $TRT$) for highly variable drugs.
3. **Williams $4\times 4$ Balanced Crossover (`WilliamsFourByFour`)**:
   4 sequences and 4 periods for comparing multiple formulation candidates.
4. **Two-Arm Parallel Design (`Parallel`)**:
   Independent reference and test cohort evaluations.

Beyond these four, an arbitrary sequence/period/treatment design — any number of
sequences, periods, or treatment codes — is supported via `CrossoverDesignType::Custom`
and a declared design description; see [§7, Custom Study
Designs](#7-custom-study-designs---design-file) below. `WilliamsFourByFour` is itself
implemented on top of that same general engine (not a fifth closed-form formula), since
a genuine 4x4 Williams square needs real period/sequence adjustment rather than
collapsing to a plain two-arm comparison.

```rust
use opnca_types::{CrossoverDesignSpec, CrossoverDesignType};

let design = CrossoverDesignSpec {
    design_type: CrossoverDesignType::TwoByTwo,
    sequences: vec!["RT".into(), "TR".into()],
    subject_sequence: vec![0, 1, 0, 1 /* ... */],
    profile_period: vec![0, 1, 0, 1 /* ... */],
    profile_treatment: vec!["R".into(), "T".into(), "T".into(), "R".into() /* ... */],
    profile_subject: vec![0, 0, 1, 1 /* ... */],
};
```

---

## 2. Mathematical Equivalence: Tensor Projections vs Classical LME ANOVA

### The Regulatory Mixed-Effects Model
In a standard $2\times 2$ crossover trial on log-transformed exposure $Y = \ln(\text{Metric})$:

$$\ln(Y_{ijk}) = \mu + \text{Seq}_i + S_{k(i)} + \text{Period}_j + \text{Treat}_{(ij)} + \epsilon_{ijk}$$

where $S_{k(i)} \sim \mathcal{N}(0, \sigma_b^2)$ is between-subject variation and $\epsilon_{ijk} \sim \mathcal{N}(0, \sigma_w^2)$ is intra-subject residual error.

### The Tensor Orthogonal Contrast Reduction
Let within-subject half-differences be $d_{ik} = \frac{1}{2}(\ln Y_{i,1,k} - \ln Y_{i,0,k})$:
- For Sequence 0 ($R \to T$): $E[d_{0k}] = \frac{1}{2}\Delta_{\text{Period}} + \frac{1}{2}\theta$
- For Sequence 1 ($T \to R$): $E[d_{1k}] = \frac{1}{2}\Delta_{\text{Period}} - \frac{1}{2}\theta$

Subtracting sequence sample means eliminates period and subject effects identically:

$$\hat{\theta} = \bar{d}_0 - \bar{d}_1 = \ln(\widehat{\text{GMR}})$$

The intra-subject residual Mean Square Error ($\text{MSE}_{\text{ANOVA}}$) is directly recovered by the pooled half-difference variance:

$$\text{MSE}_{\text{ANOVA}} = s_w^2 = 2 s_d^2 = \frac{2 \sum_{i=0}^1 \sum_{k=1}^{n_i} (d_{ik} - \bar{d}_i)^2}{n_0 + n_1 - 2}$$

The standard error of the treatment difference is:

$$\text{SE}(\hat{\theta}) = \sqrt{s_d^2 \left(\frac{1}{n_0} + \frac{1}{n_1}\right)} = \sqrt{\text{MSE}_{\text{ANOVA}} \left(\frac{1}{2 n_0} + \frac{1}{2 n_1}\right)}$$

The degrees of freedom are $\nu = n_0 + n_1 - 2$.

> **Note:** Integration test `crates/opnca-validation/tests/lme_equivalence.rs` verifies that this closed-form tensor projection matches textbook ANOVA Sum-of-Squares decomposition and SAS/R output to $< 10^{-12}$ relative precision.
{: .note }

---

## 3. Running Bioequivalence Analyses

### 1. Standard Two One-Sided Tests (TOST)

```rust
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_tensor_engine::bioequivalence::evaluate_bioequivalence;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BioequivalenceCriteria, MetricId};

let criteria = BioequivalenceCriteria::default(); // 80.00% to 125.00%, alpha = 0.05
let engine = TensorEngine::new(NdarrayBackend);
let exposure = ExposureSpec::default(); // linear-up/log-down, calculate's BLQ/missingness defaults
let be_auc = evaluate_bioequivalence(&engine, &batch, &design, &criteria, MetricId::AucLast, &exposure)?;

println!("GMR: {:.4} (90% CI: [{:.4}, {:.4}])", be_auc.geometric_mean_ratio, be_auc.ci_lower, be_auc.ci_upper);
println!("Intra-subject CV (CVw): {:.2}%", be_auc.intra_subject_cv * 100.0);
println!("Bioequivalent: {}", be_auc.is_be_regulatory);
```

### 2. Joint Bivariate TOST (Simultaneous $AUC$ and $C_{\max}$)
Many bioequivalence decisions require both AUC and $C_{\max}$ to meet their respective
criteria. `evaluate_joint_bioequivalence` additionally computes a joint bivariate
confidence ellipse and Hotelling $T^2$ diagnostic:

```rust
use opnca_tensor_engine::bioequivalence::evaluate_joint_bioequivalence;

let joint_be = evaluate_joint_bioequivalence(&batch, &design, &criteria)?;
println!("Joint Bioequivalence Passed: {}", joint_be.joint_passed);
println!("AUC/Cmax Correlation: {:.3}", joint_be.correlation_auc_cmax);
```

### 3. Calibrated Studentized Wild Bootstrap-$t$
`wild_bootstrap_bioequivalence` implements whole-tensor Rademacher residual resampling
with Studentized pivots ($T^* = \frac{\hat{\theta}^* - \hat{\theta}}{\text{SE}^*}$). Its
validity still depends on the fitted model and bootstrap assumptions:

```rust
use opnca_tensor_engine::bioequivalence::wild_bootstrap_bioequivalence;

let boot_be = wild_bootstrap_bioequivalence(
    &batch,
    &design,
    &criteria,
    MetricId::AucLast,
    10_000, // 10,000 bootstrap replicates
    42,     // Seed
)?;

println!("Bootstrap 90% CI: [{:.4}, {:.4}]", boot_be.bootstrap_ci_lower, boot_be.bootstrap_ci_upper);
println!("Bootstrap Passed: {}", boot_be.bootstrap_passed);
```

---

## 4. Highly Variable Drugs: RSABE Scaling

When intra-subject variability exceeds $30\%$ ($CV_w > 0.30$), standard unscaled $80.00–125.00\%$ limits require impractically large sample sizes.

For the built-in replicated design, `opnca` implements a reference-scaled average
bioequivalence criterion with configurable constants. Users are responsible for
selecting the procedure and constants required by the applicable guidance:

- **Scaled Acceptance Criterion**:
  $$(\bar{Y}_T - \bar{Y}_R)^2 - \theta_{\text{regulatory}} s_{wR}^2 \le 0$$
- **Point Estimate Constraint**: GMR must remain within $[0.80, 1.25]$.

---

### Exposure used by the BE statistics

The per-profile `AUC_last` and `Cmax` that feed the BE contrast come from the same exposure
path as `calculate`: conventional BLQ/missingness handling (`--blq-*`, `--missing-policy`,
with `calculate`'s defaults), then the exposure kernel under `--integration` (default
`linear-up-log-down`). The BE log-contrast therefore equals the treatment contrast of the
per-profile `AUClast` that `opnca calculate` reports for the same data and options. Each engine
uses its own independent exposure integration (the reference engine does not borrow the tensor
kernel), and the validation suite checks both against plan execution under every integration
rule. `Cmax` does not depend on the integration rule. Only `auclast` and `cmax` are supported;
other metrics (e.g. `aucinf_obs`) are rejected rather than silently analysed as `AUClast`.
`--integration linear` reproduces results from releases before this was fixed (issue #56).

---

## 5. Decision Sensitivity & Leverage Heatmaps

`compute_decision_sensitivity` computes analytical Jacobians $\frac{\partial \text{GMR}}{\partial C_{i,p,t}}$ and $\frac{\partial \text{CI}\_{\text{width}}}{\partial C\_{i,p,t}}$, generating decision leverage rankings that show which specific samples exerted the strongest influence on the trial's outcome.

The exposure derivative follows the integration rule actually used: for a linear segment each endpoint contributes $h/2$; for a log segment (declining under `linear-up-log-down`; any positive, unequal pair under `log-down`, so $q < 0$ on a rising segment) $E = h(c_i - c_j)/\ln(c_i/c_j)$ the derivatives are $h\,g(q)$ and $h\,g(-q)$ with $q = \ln(c_i/c_j)$ and $g(q) = (e^{-q} - 1 + q)/q^2$, which tends to $1/2$ as $q \to 0$ (continuous across the linear/log boundary). Neighbours are the adjacent *usable* points, so BLQ/missing cells are handled consistently with the integration. Cells flagged BLQ in the input carry zero sensitivity (their value is policy-substituted, not observed). `d_ci_width_d_conc` is the exact derivative of the ratio-scale CI width, including the standard error's dependence on each concentration. Near $C = 0$ the log rule is discontinuous, so derivatives are large there. Sensitivity is defined for the 2x2 design only.

This is specifically the **crossover/GMR treatment-contrast** case — it requires a
`CrossoverDesignSpec` (a 2-sequence paired design) and reports leverage on the treatment
ratio. It is *not* the only bias-sensitivity tool this project provides: for a single-arm
cohort, a non-2-sequence design, or any metric whose natural summary isn't a treatment
ratio (e.g. Tmax, summarized arithmetically), see
`compute_cohort_mean_sensitivity` in [Chapter 11, Tier 5]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }})
— it answers the same "does this observation materially bias the reported result?"
question, design-independently, for any batch.

---

## 6. Practical Execution: CLI & R Interface

The built-in bioequivalence workflows are available through both the CLI and R package;
the limitations for custom designs are described below.

### 0. Expected Input Shape

`opnca bioequivalence` reads an ordinary long-format CSV: one row per subject/period/timepoint, with `PERIOD` and `TREATMENT` columns identifying the crossover design (`--period-col`/`--treatment-col` if your columns are named differently). Here is a small excerpt from the CLI example below's own fixture (`docs/assets/data/be_2x2_sample.csv`, a reproducible synthetic 2x2 crossover generated by `scripts/generate_be_2x2_sample.py` — subject `be-01`'s two periods, one on Reference and one on Test):

```csv
USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,PERIOD,TREATMENT
be-01,0.00,0.000,50.0,extravascular,1,R
be-01,0.50,1.617,50.0,extravascular,1,R
be-01,1.00,2.557,50.0,extravascular,1,R
be-01,2.00,3.176,50.0,extravascular,1,R
...
be-01,0.00,0.000,50.0,extravascular,2,T
be-01,0.50,1.840,50.0,extravascular,2,T
be-01,1.00,3.038,50.0,extravascular,2,T
be-01,2.00,3.629,50.0,extravascular,2,T
...
```

### 1. Command-Line Interface (`opnca bioequivalence`)

```bash
# Standard 2x2 Crossover Bioequivalence:
opnca bioequivalence \
  --input crossover_trial.csv \
  --design two-by-two \
  --period-col PERIOD \
  --treatment-col TREATMENT \
  --metrics auclast,cmax

# Full Replicated 2x4 with RSABE, Joint Bivariate TOST, and Wild Bootstrap:
opnca bioequivalence \
  --input replicated_trial.csv \
  --design replicated-two-by-four \
  --period-col PERIOD \
  --treatment-col TREATMENT \
  --joint \
  --bootstrap \
  --bootstrap-replicates 2000 \
  --sensitivity \
  --format table

# Export detailed summary table to CSV:
opnca bioequivalence \
  --input crossover_trial.csv \
  --design two-by-two \
  --format csv \
  --output be_summary.csv
```

### 2. R Package Interface (`opnca_bioequivalence`)

```R
library(opnca)

# 1. Load clinical dataset:
study_data <- read.csv("crossover_trial.csv")

# 2. Run bioequivalence in a single batch-level call:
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
  bootstrap_replicates = 1000L,
  sensitivity = TRUE,
  engine = "tensor"
)

# 3. View structured clinical results:
print(be_fit)

# Extract standard summary table:
df_summary <- as.data.frame(be_fit)

# Inspect Joint Bivariate outcome:
print(be_fit$joint)

# Inspect Studentized wild bootstrap distribution:
print(be_fit$bootstrap)

# Inspect sample leverage rankings:
head(be_fit$sensitivity)
```

---

## 7. Custom Study Designs (`--design-file`)

The four built-in `CrossoverDesignType` variants cover the common regulatory designs,
but not every study fits them — a 3-sequence partial replicate, an unbalanced
3-treatment comparison, or any other arbitrary sequence/period/treatment layout. For
these, declare the design explicitly in a small YAML file and pass `--design-file`
instead of `--design`.

The schema deliberately mirrors the study-design vocabulary used by the sibling
`miepower` simulation tool (`treatments`, `sequences: [{name, treatments}]`) — a design
YAML written for that tool's simulation-only fields (`subjects`, `dosing`,
`washout_hours`, `sampling`, `dropout`, `missing_samples`, per-sequence `allocation`) is
accepted as-is; opnca reads only the fields it needs and ignores the rest. The one
opnca-specific addition is `reference_treatment`, which names which declared treatment
code is the comparator; when omitted it defaults to the first treatment listed
(matching the convention of always listing the reference first):

```yaml
schema_version: "1"
name: partial_replicate_3seq
treatments: [R, T]
reference_treatment: R
sequences:
  - name: TRR
    treatments: [T, R, R]
  - name: RTR
    treatments: [R, T, R]
  - name: RRT
    treatments: [R, R, T]
```

Each subject's realized, period-ordered treatment sequence (from `--period-col`/
`--treatment-col`, exactly as with the built-in designs) is validated against these
declared `sequences` — a subject whose sequence matches none of them is a data error,
reported by name, not silently dropped or mis-binned. No `SEQUENCE` CSV column is
needed: sequence membership is derived entirely from each subject's own period/
treatment rows.

Estimation uses a general fixed-effects crossover ANOVA (intercept + treatment +
subject-within-sequence, for subjects contributing more than one comparison-relevant
period + period, fit by ordinary least squares) instead of a closed-form per-design
formula — the same "conventional ANOVA method" family as §2's $2\times2$ derivation,
generalized to any number of sequences/periods. It degrades correctly to a plain
two-sample comparison when every subject contributes only one period (a parallel-style
sequence), and is independently implemented in both the tensor and reference engines
(`crossover_anova` module in each crate) for differential testing. Reference-scaled BE
(RSABE) is not available on this path; it always reports standard ABE against
`--lower-limit`/`--upper-limit`, and `--joint`/`--bootstrap`/`--sensitivity` are not yet
supported for custom designs.

When a design declares more than one non-reference treatment, every non-reference
treatment is compared against the reference by default (one summary row per metric per
comparison) — narrow this with `--test-treatment`:

```bash
# All non-reference treatments (here, both T and X) vs R, for both metrics:
opnca bioequivalence \
  --input custom_trial.csv \
  --design-file custom_design.yaml \
  --metrics auclast,cmax

# Only T vs R:
opnca bioequivalence \
  --input custom_trial.csv \
  --design-file custom_design.yaml \
  --test-treatment T \
  --metrics auclast,cmax
```

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/bioequivalence_custom.gif' | relative_url }}" alt="Terminal recording of opnca bioequivalence --design-file running the general crossover ANOVA engine on a 3-sequence partial-replicate design." width="700" loading="lazy">
</details>

In R, pass the same file path via `design_file`:

```R
be_fit <- opnca_bioequivalence(
  data = study_data,
  id = "USUBJID",
  period = "PERIOD",
  treatment = "TREATMENT",
  design_file = "custom_design.yaml",
  metrics = c("auclast", "cmax")
)
```

---

## 8. Relative Bioavailability (rBA): Conventional Difference-from-Zero Testing

TOST answers "is the test formulation equivalent to the reference, within
`[lower_limit, upper_limit]`?" — a one-sided-pair equivalence test at `--alpha` (90% CI
by convention, since two one-sided tests at level $\alpha$ correspond to a
$100(1-2\alpha)\%$ two-sided interval). A relative-bioavailability (rBA) comparison
instead asks the conventional question, "does the estimated difference significantly
differ from zero?" — an ordinary two-sided hypothesis test, using its own two-sided
significance level (independent of `--alpha`, since a two-sided test at the same
$\alpha$ needs a $100(1-\alpha)\%$ interval, not $100(1-2\alpha)\%$).

Both are reported side by side: every `BioequivalenceSummary` carries the existing TOST
fields (`ci_lower`/`ci_upper`/`p_value_tost`/`is_be_regulatory`) alongside the
difference-from-zero fields (`rba_ci_lower`/`rba_ci_upper`/`p_value_difference`/
`is_significantly_different`), computed from the same fitted log-difference,
standard error, and degrees of freedom — the "same analytical machinery," just a
different summary layered on top, controlled by `--rba-alpha` (default 0.05, giving a
95% two-sided CI):

```bash
opnca bioequivalence \
  --input crossover_trial.csv \
  --design two-by-two \
  --rba-alpha 0.05 \
  --metrics auclast,cmax
```

```
Conventional Difference-from-Zero (rBA-style)
95% Confidence Interval  : [0.7885, 1.1848] ([78.85%, 118.48%])
Two-sided p-value (H0: no difference): 6.66923e-1
Significantly Different (alpha=0.050): NO
```

In R, `rba_alpha` is a parameter on `opnca_bioequivalence()` with the same default; the
resulting `summaries` data frame carries the same additional columns as the CLI's CSV
output.
