---
layout: default
title: "7. BLQ & Missingness Handling"
description: "Deterministic substitutions, model-assisted censored likelihood, and occasion-lognormal multiple imputation."
---

## Overview

Handling values below the lower limit of quantification (BLQ) and missing observations is critical in pharmacokinetic analysis.

`opnca` provides three rigorous handling paradigms:
1. **Conventional Deterministic Policy**: Standard industry substitution rules.
2. **Censored Terminal Likelihood**: Model-assisted log-normal survival/Tobit estimation for $\lambda_z$.
3. **Occasion-Lognormal Multiple Imputation**: Statistical imputation with retained replicate axes.

> [!IMPORTANT]
> **Scientific Integrity Constraint**: Model-assisted or imputed estimates are **never** silently substituted into standard output columns. They are labeled with explicit `Estimand` tags (`ModelAssisted`, `MultipleImputation`) and dedicated quality flags.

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

### Missing Sample Bridging
When internal scheduled samples are missing:
- **`exclude-and-bridge` (Default)**: Linear or log-linear interpolation directly connects the adjacent valid observations across the gap.
- **`exclude-no-bridge`**: The gap is treated as unusable, truncating integration segments.

---

## 2. Model-Assisted Censored Terminal Likelihood

When the terminal elimination phase contains multiple BLQ observations, ordinary least squares (OLS) on observed points alone introduces upward slope bias.

`opnca` provides an exact **Censored Log-Normal Likelihood** estimator for the terminal phase:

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
  --blq-policy censored-likelihood \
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
  --blq-policy multiple-imputation \
  --imputation-replicates 50 \
  --imputation-seed 20260827 \
  --output imputed_results.csv
```
