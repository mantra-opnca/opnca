---
layout: default
title: "7. BLQ & Missingness Handling"
description: "Deterministic substitutions, model-assisted censored likelihood, and occasion-lognormal multiple imputation."
parent: "User Guide"
nav_order: 7
---

## Overview

Handling values below the lower limit of quantification (BLQ) and missing observations is critical in pharmacokinetic analysis.

`opnca` provides three rigorous handling paradigms:
1. **Conventional Deterministic Policy**: Standard industry substitution rules.
2. **Censored Terminal Likelihood**: Model-assisted log-normal survival/Tobit estimation for $\lambda_z$.
3. **Occasion-Lognormal Multiple Imputation**: Statistical imputation with retained replicate axes.

> **Scientific Integrity Constraint**: Model-assisted or imputed estimates are **never** silently substituted into standard output columns. They are labeled with explicit `Estimand` tags (`ModelAssisted`, `MultipleImputation`) and dedicated quality flags.
{: .important }

---

## 1. Conventional Deterministic Policy

Under the conventional policy, BLQ observations are transformed based on their position relative to dosing:

| Position | Option | Behavior |
| :--- | :--- | :--- |
| **Predose BLQ** | `zero` (Default) | Set to $0.0$ so integration starts cleanly from origin. |
| | `exclude` | Dropped from calculation. |
| **Postdose BLQ** | `exclude` (Default)| Dropped before trapezoidal integration. |
| | `half-lloq` | Replaced with $LLOQ / 2$. |
| | `lloq-over-sqrt2`| Replaced with $LLOQ / \sqrt{2}$. |
| **Terminal BLQ** | `exclude` (Default)| Excluded from OLS terminal slope regression. |
| | `zero` | Set to $0.0$. |

### The Mask Taxonomy

Every observation cell carries one orthogonal state, and only that state (plus its
position relative to dosing) decides what happens to it — there's no fallback ordering
to remember, just this lookup:

```mermaid
flowchart LR
    OBS["observed"] --> KEEP["used as-is"]

    BLQ["blq"] --> POS{"position?"}
    POS -->|predose| BLQ_PRE["zero (default) / exclude"]
    POS -->|postdose, non-terminal| BLQ_POST["exclude (default) /<br/>half-lloq / lloq-over-sqrt2"]
    POS -->|terminal| BLQ_TERM["exclude (default) / zero"]

    MISS["missing"] --> BRIDGE{"missingness policy?"}
    BRIDGE -->|"exclude-and-bridge (default)"| BR["linear / log-linear<br/>interpolation across the gap"]
    BRIDGE -->|exclude-no-bridge| NOBR["gap breaks the<br/>integration segment"]
    BRIDGE -->|multiple-imputation| IMP["drawn from the fitted<br/>occasion model (see below)"]

    EXCL["excluded"] --> ALWAYS["always dropped —<br/>takes precedence over a<br/>simultaneous BLQ state"]

    STRUCT["structural"] --> PAD["dense-array padding,<br/>never a real sample"]
```

`missing` and `blq` are never simultaneous raw states on the same cell — a cell is one
or the other, never both — and an explicit `excluded` always wins over a coincident BLQ
call.

### Missing Sample Bridging
When internal scheduled samples are missing:
- **`exclude-and-bridge` (Default)**: Linear or log-linear interpolation directly connects the adjacent valid observations across the gap.
- **`exclude-no-bridge`**: The gap is treated as unusable, truncating integration segments.

---

## 2. Model-Assisted Censored Terminal Likelihood

When the terminal elimination phase contains multiple BLQ observations, ordinary least squares (OLS) on observed points alone introduces upward slope bias.

`opnca` provides a **censored log-normal likelihood** estimator for the terminal phase:

$$\ln(C_j) \sim \mathcal{N}\left(\alpha - \lambda_z (t_j - t_{\text{anchor}}), \, \sigma^2\right)$$

### The Likelihood Function
For observed quantifiable points ($C_j > LLOQ$) and censored points ($C_j \le LLOQ$):

$$\mathcal{L}(\alpha, \lambda_z, \sigma) = \prod_{j \in \text{Obs}} \frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(y_j - \mu_j)^2}{2\sigma^2}\right) \times \prod_{j \in \text{Cens}} \Phi\left(\frac{\ln(LLOQ) - \mu_j}{\sigma}\right)$$

Where $\Phi(\cdot)$ is the standard normal cumulative distribution function.

### Candidate Selection via Information Criteria
The optimal candidate window is chosen by minimizing a penalized criterion across all candidate suffix tiles:
- **AIC**: $-2\ln\mathcal{L} + 2k$
- **AICc**: $\text{AIC} + \frac{2k(k+1)}{n - k - 1}$
- **BIC** (Default): $-2\ln\mathcal{L} + k \ln(n)$

```bash
opnca calculate \
  --input data.csv \
  --metrics lambda_z,aucinf_obs \
  --blq-policy censored-lognormal \
  --censored-criterion bic \
  --output censored_results.csv
```

---

## 3. Occasion-Lognormal Multiple Imputation

For sparse sampling or high-BLQ datasets, `opnca` includes an **Occasion-Lognormal Multiple Imputation** engine:

1. Fits a whole-batch log-normal mixed model to quantifiable observations.
2. Draws $R$ independent counter-addressed pseudo-random imputation replicates from the truncated conditional predictive distribution below $LLOQ$:
   $$C_{ij}^{(r)} \sim \text{Truncated-Lognormal}\left(\hat{\mu}_{ij}, \hat{\sigma}^2, [0, LLOQ]\right)$$
3. Computes the complete NCA tensor operator graph on each replicate tensor $[N \times T \times R]$.
4. Evaluates Rubin's rules to pool estimates and within-/between-replicate variances.
5. Emits transparent sensitivity shifts for Missing Not at Random (MNAR) scenario testing.

```bash
opnca calculate \
  --input data.csv \
  --metrics cmax,auclast,lambda_z \
  --missing-policy multiple-imputation \
  --imputation-replicates 50 \
  --imputation-seed 20260827 \
  --output imputed_results.csv
```

`--missing-policy` (alias `--missingness`) selects the imputation path — not `--blq-policy`,
which only chooses between `conventional` and `censored-lognormal` terminal handling.
Combining `--missing-policy multiple-imputation` with `--blq-policy censored-lognormal`
also imputes BLQ cells from the fitted occasion model rather than leaving them under the
conventional BLQ policy.

```mermaid
flowchart TB
    A["Fit one whole-batch occasion-lognormal<br/>model across the cohort (once)"] --> B["Form logical<br/>[profile, sensitivity, replicate, time]<br/>completed-data tensor"]
    B --> C["Observed cells preserved bit-for-bit;<br/>missing cells drawn from the fitted model;<br/>opted-in BLQ cells drawn truncated below LLOQ"]
    C --> D["Flatten one replicate tile to a single<br/>[lane, time] batch"]
    D --> E["Run the ordinary production tensor graph<br/>once per tile — never once per profile/replicate"]
    E --> F["Online Welford pooling across replicates"]
    F --> G["Estimand::MultipleImputation row<br/>+ MultipleImputationEstimate flag<br/>(conventional row retained separately)"]
```

Randomness is counter-addressed by `(seed, profile, time, absolute replicate index)`
rather than drawn from a mutable generator, so pooled results are exactly invariant to
replicate tile width and thread scheduling.
