---
layout: default
title: "4. Terminal Slope (λz) Selection"
description: "Reverse centered-moment scans, PKNCA compatibility, two-stage selection rules, and explainability."
---

## Overview

Terminal elimination rate constant ($\lambda_z$) estimation is the most computationally demanding and scientifically nuanced component of Noncompartmental Analysis.

In `opnca`, terminal slope rules and candidate selection are implemented via an **exact, rules-matched mathematical formulation** that replaces $O(T^2)$ per-profile refitting loops with $O(T)$ batch-wide reverse scans, while maintaining strict mathematical parity with standard tools such as PKNCA.

---

## 1. Candidate Generation: Reverse Centered-Moment Scans

For each profile, let $t_j$ be actual collection times and $y_j = \ln(C_j)$ be the natural logarithms of quantifiable concentrations.

### Time-Origin Centering
To prevent catastrophic floating-point cancellation on large absolute timestamps (e.g. clinical trial day-time offsets), `opnca` anchors time to each profile's own last eligible sampling point:

$$t'_j = t_j - t_{\text{anchor}}, \quad \text{where } t_{\text{anchor}} = t_{\text{last\_eligible}}$$

### Running Centered-Moment Accumulators
Rather than repeatedly evaluating sums for each candidate suffix, `opnca` accumulates running centered moments in a single backward pass (using the online Welford/Chan/Pébay update):

$$\left(n, \mu_t, \mu_y, M_{tt}, M_{ty}, M_{yy}\right)$$

Where:
- $n$: Number of points in the suffix.
- $\mu_t, \mu_y$: Running sample means of centered time $t'$ and log-concentration $y$.
- $M_{tt} = \sum (t'_j - \mu_t)^2 = Q_{xx}$
- $M_{ty} = \sum (t'_j - \mu_t)(y_j - \mu_y) = Q_{xy}$
- $M_{yy} = \sum (y_j - \mu_y)^2 = Q_{yy}$

From these centered moments, the ordinary least-squares parameters for any candidate suffix are obtained directly:

$$\text{Slope } \beta = \frac{M_{ty}}{M_{tt}}, \qquad \lambda_z = -\beta$$

$$\text{Intercept } \alpha = \mu_y - \beta \mu_t$$

$$\text{Residual Sum of Squares } SSE = M_{yy} - \frac{M_{ty}^2}{M_{tt}}$$

$$R^2 = 1 - \frac{SSE}{M_{yy}}, \qquad R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - 2} \quad (n > 2)$$

This evaluates all potential terminal suffixes across all profiles in $O(NT)$ linear work.

---

## 2. Candidate Filtering Rules

Before candidate selection, every suffix is evaluated against standard pharmacokinetic eligibility filters:

| Filter | Policy Field | Default | Description |
| :--- | :--- | :---: | :--- |
| **Minimum Points** | `min_points` | `3` | Suffixes must contain at least $n_{\min}$ points. |
| **Exclude $T_{\max}$** | `exclude_tmax` | `false` | When true, points at or before $C_{\max}/T_{\max}$ are excluded. |
| **Positive $\lambda_z$** | `require_positive_lambda` | `true` | Elimination rate must be decaying ($\beta < 0 \implies \lambda_z > 0$). |
| **Minimum $R^2_{\text{adj}}$** | `min_adjusted_r2` | `None` | Optional threshold (e.g. $R^2_{\text{adj}} \ge 0.85$). |
| **Minimum Half-Life Span**| `min_half_life_span` | `None` | Span divided by half-life: $(t_{\text{last}} - t_{\text{start}}) / t_{1/2}$. |
| **Max AUC Extrapolated** | `max_auc_extrapolated_pct` | `None` | Max percentage of extrapolated AUC ($\%AUC_{\text{extra}} \le 20\%$). |

---

## 3. PKNCA Compatibility vs Sign-First Selection

A critical distinction in terminal slope algorithms is **the order in which the sign filter and the adjusted-$R^2$ filter are applied**. `opnca` explicitly supports two distinct modes:

```
                  All Candidate Suffixes (n ≥ min_points)
                                     │
           ┌─────────────────────────┴─────────────────────────┐
           ▼                                                   ▼
┌─────────────────────────────────────┐     ┌─────────────────────────────────────┐
│ CompatibilityMode::Pknca (Default)  │     │   CompatibilityMode::SignFirst      │
├─────────────────────────────────────┤     ├─────────────────────────────────────┤
│ 1. Find global best R²adj (R*)      │     │ 1. Filter decaying slopes (λz > 0)  │
│    across ALL candidates (even if   │     │    FIRST.                           │
│    the slope is non-decaying!).     │     │                                     │
│ 2. Keep candidates with:            │     │ 2. Find best R²adj (R*) among the   │
│    - λz > 0 (decaying slope)        │     │    decaying candidates.             │
│    - R²adj ≥ R* - ε_tol (ε = 1e-4)  │     │ 3. Keep candidates with:            │
│ 3. If best fit was non-decaying and │     │    - R²adj ≥ R* - ε_tol             │
│    no decaying fit is in tolerance, │     │ 4. Guarantees a decaying candidate  │
│    λz is unreportable (NaN).        │     │    is chosen if any exists.         │
└─────────────────────────────────────┘     └─────────────────────────────────────┘
```

### Why PKNCA Compatibility Mode Matters
In pharmacokinetic data, if the highest adjusted $R^2$ candidate occurs during a rising absorption phase (positive slope), PKNCA's documented rule treats the profile's terminal phase as contaminated/unreliable. It will **not** silently fall back to an inferior decaying tail if that tail is outside `adjusted_r2_tolerance` ($10^{-4}$).

`opnca` defaults to `CompatibilityMode::Pknca` to guarantee exact numerical matching with validated R PKNCA workflows.

---

## 4. Deterministic Lexicographic Tie-Breaking

When multiple candidate suffixes fall within the tolerance band ($R^2_{\text{adj}} \ge R^*_{\text{adj}} - \varepsilon_{\text{tol}}$) and satisfy all filters, `opnca` selects the final candidate via a strict 3-tier deterministic ordering:

1. **Maximize Point Count ($n$)**: Longest terminal phase is preferred (highest degrees of freedom).
2. **Maximize Adjusted $R^2$ ($R^2_{\text{adj}}$)**: Best goodness of fit among equal point counts.
3. **Earliest Start Time**: Prefer earlier start point as the final deterministic tie-breaker.

---

## 5. Diagnostic Metrics

Once a candidate suffix is selected, `opnca` computes 13 derived diagnostics:

- **Half-Life**: $t_{1/2} = \frac{\ln(2)}{\lambda_z}$
- **Terminal Span**: $t_{\text{span}} = t_{\text{last}} - t_{\text{start}}$
- **Number of Half-Lives**: $n_{\text{half\_lives}} = \frac{t_{\text{span}}}{t_{1/2}}$
- **Observed Clast Extrapolation**:
  $$AUC_{\infty,\text{obs}} = AUC_{\text{last}} + \frac{C_{\text{last}}}{\lambda_z}$$
  $$AUMC_{\infty,\text{obs}} = AUMC_{\text{last}} + \frac{t_{\text{last}} C_{\text{last}}}{\lambda_z} + \frac{C_{\text{last}}}{\lambda_z^2}$$
- **Predicted Clast Extrapolation**:
  $$\hat{C}_{\text{last}} = \exp(\alpha + \beta (t_{\text{last}} - t_{\text{anchor}}))$$
  $$AUC_{\infty,\text{pred}} = AUC_{\text{last}} + \frac{\hat{C}_{\text{last}}}{\lambda_z}$$
- **Percent Extrapolated AUC**:
  $$\%AUC_{\text{extra},\text{obs}} = 100 \times \frac{AUC_{\infty,\text{obs}} - AUC_{\text{last}}}{AUC_{\infty,\text{obs}}}$$

---

## 6. Inspecting Selection with `opnca explain`

To audit the entire candidate frontier for a specific profile, use the `explain` subcommand:

```bash
opnca explain \
  --input study_data.csv \
  --profile SUBJ-101 \
  --metric lambda_z \
  --show candidate-table,selection-rules,quality-flags
```

### Example Explain Output:
```text
explain: profile=SUBJ-101 metric=lambda_z

candidate-table (8 eligible point(s), 6 candidate(s)):
  start_t         n     lambda_z     adj_r2       r2   selected
  0.5000          8     0.052109   0.912401 0.924915           
  1.0000          7     0.058312   0.965102 0.970950           
  2.0000          6     0.061201   0.998412 0.998730        <--
  4.0000          5     0.061189   0.998395 0.998796           
  8.0000          4     0.060950   0.995012 0.996675           
  12.000          3     0.062100   0.991024 0.995512           

selection-rules (compatibility=Pknca):
  min_points = 3
  best adjusted R² = 0.998412
  tolerance band [0.998312, 0.998412]
  selected candidate: n=6 (start_t=2.00, lambda_z=0.061201, half_life=11.33 h)
```
