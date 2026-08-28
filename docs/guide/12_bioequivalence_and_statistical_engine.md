---
layout: default
title: "12. Bioequivalence & Statistical Engine"
description: "Direct tensor-native TOST bioequivalence, algebraic equivalence to Linear Mixed-Effects (LME) ANOVA, Joint Bivariate TOST, RSABE, and Studentized Wild Bootstrap-t."
---

## Overview

In pharmaceutical development and generic drug approvals, Bioequivalence (BE) and relative Bioavailability (rBA) studies assess whether test and reference drug formulations release the active ingredient into systemic circulation at equivalent rates and extents.

Traditionally, pharmacokineticists compute scalar NCA metrics ($AUC, C_{\max}$) in one software package and export them to external linear mixed-effects (LME) tools (e.g. SAS `PROC MIXED` or R `nlme`/`lme4`) to perform Two One-Sided Tests (TOST).

`opnca` includes an integrated, **tensor-native statistical engine** that evaluates bioequivalence directly over whole-batch exposure tensors in microseconds without external software or iterative mixed-model fitting.

```
                    TENSOR BIOEQUIVALENCE PIPELINE
 ┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
 │ Concentration Tensor   │ ───► │ Exposure Integration   │ ───► │ Orthogonal Projection  │
 │ (N × T)                │      │ (AUC_last, Cmax)       │      │ Contrast d = ½(Y₁ - Y₀)│
 └────────────────────────┘      └────────────────────────┘      └───────────┬────────────┘
                                                                             │
    ┌────────────────────────────────────────────────────────────────────────┴──────────┐
    ▼                                        ▼                                          ▼
 ┌────────────────────────┐               ┌────────────────────────┐                 ┌────────────────────────┐
 │ Standard 90% CI TOST   │               │ Joint Bivariate TOST   │                 │ Studentized Bootstrap  │
 │ (Exact LME Equivalence)│               │ (Simultaneous AUC+Cmax)│                 │ (Bootstrap-t Pivot)    │
 └────────────────────────┘               └────────────────────────┘                 └────────────────────────┘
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

> [!NOTE]
> Integration test `crates/opnca-validation/tests/lme_equivalence.rs` verifies that this closed-form tensor projection matches textbook ANOVA Sum-of-Squares decomposition and SAS/R output to $< 10^{-12}$ relative precision.

---

## 3. Running Bioequivalence Analyses

### 1. Standard Two One-Sided Tests (TOST)

```rust
use opnca_tensor_engine::bioequivalence::evaluate_bioequivalence;
use opnca_types::{BioequivalenceCriteria, MetricId};

let criteria = BioequivalenceCriteria::default(); // 80.00% to 125.00%, alpha = 0.05
let be_auc = evaluate_bioequivalence(&batch, &design, &criteria, MetricId::AucLast)?;

println!("GMR: {:.4} (90% CI: [{:.4}, {:.4}])", be_auc.geometric_mean_ratio, be_auc.ci_lower, be_auc.ci_upper);
println!("Intra-subject CV (CVw): {:.2}%", be_auc.intra_subject_cv * 100.0);
println!("Bioequivalent: {}", be_auc.is_be_regulatory);
```

### 2. Joint Bivariate TOST (Simultaneous $AUC$ and $C_{\max}$)
Under regulatory rules, both $AUC$ and $C_{\max}$ must meet bioequivalence simultaneously. `evaluate_joint_bioequivalence` computes the joint bivariate confidence ellipse and Hotelling $T^2$ test:

```rust
use opnca_tensor_engine::bioequivalence::evaluate_joint_bioequivalence;

let joint_be = evaluate_joint_bioequivalence(&batch, &design, &criteria)?;
println!("Joint Bioequivalence Passed: {}", joint_be.joint_passed);
println!("AUC/Cmax Correlation: {:.3}", joint_be.correlation_auc_cmax);
```

### 3. Calibrated Studentized Wild Bootstrap-$t$
For non-parametric, distribution-free confidence intervals, `wild_bootstrap_bioequivalence` implements whole-tensor Rademacher residual resampling with Studentized pivots ($T^* = \frac{\hat{\theta}^* - \hat{\theta}}{\text{SE}^*}$):

```rust
use opnca_tensor_engine::bioequivalence::wild_bootstrap_bioequivalence;

let boot_be = wild_bootstrap_bioequivalence(
    &batch,
    &design,
    &criteria,
    MetricId::AucLast,
    10_000, // 10,000 bootstrap replicates (<10ms)
    42,     // Seed
)?;

println!("Bootstrap 90% CI: [{:.4}, {:.4}]", boot_be.bootstrap_ci_lower, boot_be.bootstrap_ci_upper);
println!("Bootstrap Passed: {}", boot_be.bootstrap_passed);
```

---

## 4. Highly Variable Drugs: RSABE Scaling

When intra-subject variability exceeds $30\%$ ($CV_w > 0.30$), standard unscaled $80.00–125.00\%$ limits require impractically large sample sizes.

`opnca` implements **Reference-Scaled Average Bioequivalence (RSABE)** per FDA and EMA guidelines:

- **Scaled Acceptance Criterion**:
  $$(\bar{Y}_T - \bar{Y}_R)^2 - \theta_{\text{regulatory}} s_{wR}^2 \le 0$$
- **Point Estimate Constraint**: GMR must remain within $[0.80, 1.25]$.

---

## 5. Decision Sensitivity & Leverage Heatmaps

`compute_decision_sensitivity` computes analytical Jacobians $\frac{\partial \text{GMR}}{\partial C_{i,p,t}}$ and $\frac{\partial \text{CI}_{\text{width}}}{\partial C_{i,p,t}}$, generating decision leverage rankings that show which specific samples exerted the strongest influence on the trial's outcome.

---

## 6. Practical Execution: CLI & R Interface

Users do not need to write Rust code or recompile crates to perform bioequivalence analyses. Both the CLI and R package provide full turnkey bioequivalence decision analysis.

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

