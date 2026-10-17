---
layout: default
title: "12. Bioequivalence & Statistical Engine"
description: "Direct tensor-native TOST bioequivalence, algebraic equivalence to Linear Mixed-Effects (LME) ANOVA, Joint Bivariate TOST, RSABE, and Studentized Wild Bootstrap-t."
parent: "User Guide"
nav_order: 12
---

## Overview

In pharmaceutical development and generic drug approval, bioequivalence (BE) and relative bioavailability (rBA) studies assess whether test and reference formulations release the active ingredient into systemic circulation at equivalent rates and extents.

Traditionally, scalar NCA metrics ($AUC, C_{\max}$) are computed in one software package and exported to an external linear mixed-effects (LME) tool (e.g. SAS `PROC MIXED` or R `nlme`/`lme4`) to perform the Two One-Sided Tests (TOST).

`opnca` includes an integrated, tensor-native statistical engine that evaluates bioequivalence directly over whole-batch exposure tensors. It uses closed-form projections or ordinary least squares in place of an iterative mixed-model fit, so no export to external software is needed.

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

`opnca` supports the standard clinical trial crossover and parallel configurations:

1. `TwoByTwo`:
   Standard $2\times 2$ crossover with 2 sequences ($RT$, $TR$) across 2 dosing periods.
2. `ReplicatedTwoByFour`:
   Full replicate designs ($RTRT$, $TRTR$) or $2\times 3$ partial replicate designs ($RTR$, $TRT$), typically used for highly variable drugs.
3. `WilliamsFourByFour`:
   Williams $4\times 4$ balanced crossover with 4 sequences and 4 periods for comparing multiple formulation candidates.
4. `Parallel`:
   Two-arm parallel design with independent reference and test cohorts.

Beyond these four, any sequence/period/treatment design (with any number of
sequences, periods, or treatment codes) is supported through `CrossoverDesignType::Custom`
and a declared design description; see [§7, Custom Study
Designs](#7-custom-study-designs---design-file) below. `WilliamsFourByFour` is itself
implemented on the same general engine and not as a fifth closed-form formula, since
a 4x4 Williams square requires real period and sequence adjustment and cannot
collapse to a plain two-arm comparison.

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
Let the within-subject half-differences be $d_{ik} = \frac{1}{2}(\ln Y_{i,1,k} - \ln Y_{i,0,k})$:
- For Sequence 0 ($R \to T$): $E[d_{0k}] = \frac{1}{2}\Delta_{\text{Period}} + \frac{1}{2}\theta$
- For Sequence 1 ($T \to R$): $E[d_{1k}] = \frac{1}{2}\Delta_{\text{Period}} - \frac{1}{2}\theta$

Subtracting the sequence sample means removes the period and subject effects:

$$\hat{\theta} = \bar{d}_0 - \bar{d}_1 = \ln(\widehat{\text{GMR}})$$

The intra-subject residual Mean Square Error ($\text{MSE}_{\text{ANOVA}}$) is recovered from the pooled half-difference variance:

$$\text{MSE}_{\text{ANOVA}} = s_w^2 = 2 s_d^2 = \frac{2 \sum_{i=0}^1 \sum_{k=1}^{n_i} (d_{ik} - \bar{d}_i)^2}{n_0 + n_1 - 2}$$

The standard error of the treatment difference is:

$$\text{SE}(\hat{\theta}) = \sqrt{s_d^2 \left(\frac{1}{n_0} + \frac{1}{n_1}\right)} = \sqrt{\text{MSE}_{\text{ANOVA}} \left(\frac{1}{2 n_0} + \frac{1}{2 n_1}\right)}$$

The degrees of freedom are $\nu = n_0 + n_1 - 2$.

> The closed-form tensor projection is checked in the validation suite against the textbook ANOVA sum-of-squares decomposition and against SAS and R output.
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
confidence ellipse and a Hotelling $T^2$ diagnostic:

```rust
use opnca_tensor_engine::bioequivalence::evaluate_joint_bioequivalence;

let joint_be = evaluate_joint_bioequivalence(&batch, &design, &criteria)?;
println!("Joint Bioequivalence Passed: {}", joint_be.joint_passed);
println!("AUC/Cmax Correlation: {:.3}", joint_be.correlation_auc_cmax);
```

### 3. Calibrated Studentized Wild Bootstrap-$t$
`wild_bootstrap_bioequivalence` implements whole-tensor Rademacher residual resampling
with Studentized pivots ($T^* = \frac{\hat{\theta}^* - \hat{\theta}}{\text{SE}^*}$). Its
validity depends on the fitted model and the bootstrap assumptions:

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

When intra-subject variability exceeds $30\%$ ($CV_w > 0.30$), the standard unscaled $80.00–125.00\%$ limits typically require impractically large sample sizes.

For the built-in replicated design, `opnca` implements a reference-scaled average
bioequivalence criterion with configurable constants. The procedure and constants
required by the applicable guidance must be selected by the user.

- Scaled acceptance criterion:
  $$(\bar{Y}_T - \bar{Y}_R)^2 - \theta_{\text{regulatory}} s_{wR}^2 \le 0$$
- Point estimate constraint: the GMR must remain within $[0.80, 1.25]$.

---

### Exposure used by the BE statistics

The per-profile `AUC_last` and `Cmax` that feed the BE contrast come from the same exposure
path as `calculate`: conventional BLQ/missingness handling (`--blq-*`, `--missing-policy`,
with the defaults of `calculate`), then the exposure kernel under `--integration` (default
`linear-up-log-down`). The BE log-contrast therefore equals the treatment contrast of the
per-profile `AUClast` that `opnca calculate` reports for the same data and options. Each engine
uses its own independent exposure integration (the reference engine does not borrow the tensor
kernel), and the validation suite checks both against plan execution under every integration
rule. `Cmax` does not depend on the integration rule. Only `auclast` and `cmax` are supported,
and other metrics (e.g. `aucinf_obs`) are rejected rather than analysed as `AUClast`.
`--integration linear` selects the linear trapezoidal rule for the exposure integration.

---

## 5. Decision Sensitivity & Leverage Heatmaps

`compute_decision_sensitivity` computes analytical Jacobians $\frac{\partial \text{GMR}}{\partial C_{i,p,t}}$ and $\frac{\partial \text{CI}\_{\text{width}}}{\partial C\_{i,p,t}}$, generating decision leverage rankings that show which samples exerted the strongest influence on the outcome of the trial.

The exposure derivative follows the integration rule actually used. For a linear segment each endpoint contributes $h/2$. For a log segment (declining under `linear-up-log-down`, or any positive, unequal pair under `log-down`, so that $q < 0$ on a rising segment) with exposure $E = h(c_i - c_j)/\ln(c_i/c_j)$, the derivatives are $h\,g(q)$ and $h\,g(-q)$ with $q = \ln(c_i/c_j)$ and $g(q) = (e^{-q} - 1 + q)/q^2$, which tends to $1/2$ as $q \to 0$ (continuous across the linear/log boundary). Neighbours are the adjacent usable points, so BLQ and missing cells are handled consistently with the integration. Cells flagged BLQ in the input carry zero sensitivity, because their value is policy-substituted and not observed. `d_ci_width_d_conc` is the exact derivative of the ratio-scale CI width, including the dependence of the standard error on each concentration. Near $C = 0$ the log rule is discontinuous, so the derivatives are large there. Sensitivity is defined for the 2x2 design only.

This is specifically the crossover/GMR treatment-contrast case: it requires a
`CrossoverDesignSpec` (a 2-sequence paired design) and reports leverage on the treatment
ratio. For a single-arm cohort, a non-2-sequence design, or a metric whose natural summary
is not a treatment ratio (e.g. Tmax, summarized arithmetically),
`compute_cohort_mean_sensitivity` in [Chapter 11, Tier 5]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }})
addresses the same question of whether an observation materially biases the reported result,
independent of design, for any batch.

---

## 6. Practical Execution: CLI & R Interface

The built-in bioequivalence workflows are available through both the CLI and the R package;
the limitations for custom designs are described under Custom Study Designs below.

### 0. Expected Input Shape

`opnca bioequivalence` reads an ordinary long-format CSV with one row per subject, period and timepoint, and `PERIOD` and `TREATMENT` columns that identify the crossover design (`--period-col` and `--treatment-col` when the columns are named differently). A small excerpt from the fixture used in the CLI example below (`docs/assets/data/be_2x2_sample.csv`, a reproducible synthetic 2x2 crossover) shows subject `be-01` in two periods, one on Reference and one on Test:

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

The four built-in `CrossoverDesignType` variants cover the common regulatory designs, although some studies fit none of them, such as a 3-sequence partial replicate, an unbalanced 3-treatment comparison, or another arbitrary sequence/period/treatment layout. For these, the design is declared explicitly in a small YAML file that is passed with `--design-file` in place of `--design`.

The schema mirrors the study-design vocabulary of the sibling `miepower` simulation tool (`treatments`, `sequences: [{name, treatments}]`), so a design YAML written for that tool, including its simulation-only fields (`subjects`, `dosing`, `washout_hours`, `sampling`, `dropout`, `missing_samples`, and per-sequence `allocation`), is accepted as is; `opnca` reads only the fields it needs and ignores the rest. The single `opnca`-specific addition is `reference_treatment`, which names the comparator among the declared treatment codes and defaults to the first treatment listed when omitted (matching the convention of listing the reference first):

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

The realized, period-ordered treatment sequence of each subject (from `--period-col`/
`--treatment-col`, as with the built-in designs) is validated against the declared
`sequences`. A subject whose sequence matches none of them produces a data error that
names the subject, and the subject is neither dropped silently nor mis-binned. No
`SEQUENCE` CSV column is needed, since sequence membership is derived from the period and
treatment rows of each subject.

Estimation uses a general fixed-effects crossover ANOVA (intercept, treatment,
subject-within-sequence for subjects contributing more than one comparison-relevant
period, and period, fitted by ordinary least squares) in place of a closed-form per-design
formula. It belongs to the same conventional ANOVA family as the $2\times2$ derivation in §2,
generalized to any number of sequences and periods, and it reduces to a plain
two-sample comparison when every subject contributes only one period (a parallel-style
sequence). The tensor and reference engines implement it independently, so that the two
can be compared in differential testing. Reference-scaled BE (RSABE) is not available on
this path, which always reports standard ABE against `--lower-limit`/`--upper-limit`, and
`--joint`, `--bootstrap` and `--sensitivity` are not supported for custom designs.

When a design declares more than one non-reference treatment, every non-reference
treatment is compared against the reference by default (one summary row per metric per
comparison), and `--test-treatment` narrows this:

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

In R, the same file path is passed as `design_file`:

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

TOST asks whether the test formulation is equivalent to the reference within
`[lower_limit, upper_limit]`. It is a pair of one-sided tests at `--alpha`, conventionally
reported as a 90% CI because two one-sided tests at level $\alpha$ correspond to a
$100(1-2\alpha)\%$ two-sided interval. A relative bioavailability (rBA) comparison
instead asks the conventional question of whether the estimated difference differs
significantly from zero. This is an ordinary two-sided hypothesis test with its own
two-sided significance level, independent of `--alpha`, since a two-sided test at the same
$\alpha$ needs a $100(1-\alpha)\%$ interval and not a $100(1-2\alpha)\%$ one.

Both are reported side by side. Every `BioequivalenceSummary` carries the TOST
fields (`ci_lower`/`ci_upper`/`p_value_tost`/`is_be_regulatory`) alongside the
difference-from-zero fields (`rba_ci_lower`/`rba_ci_upper`/`p_value_difference`/
`is_significantly_different`), computed from the same fitted log-difference,
standard error, and degrees of freedom. The rBA summary is controlled by
`--rba-alpha` (default 0.05, giving a 95% two-sided CI):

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

In R, `rba_alpha` is a parameter of `opnca_bioequivalence()` with the same default, and the
resulting `summaries` data frame carries the same additional columns as the CLI CSV
output.
