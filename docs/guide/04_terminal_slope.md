---
layout: default
title: "4. Terminal Slope (λz) Selection"
description: "Reverse centered-moment scans, PKNCA compatibility, two-stage selection rules, and explainability."
parent: "User Guide"
nav_order: 4
---

## Overview

Terminal elimination rate constant ($\lambda_z$) estimation is typically the most computationally demanding and scientifically nuanced component of Noncompartmental Analysis.

For ordinary least-squares suffix selection, `opnca` replaces naïve $O(T^2)$ repeated
refits with an $O(T)$ reverse scan of centered sufficient statistics. Compatibility
mode implements PKNCA's documented candidate-selection policy, and cross-tool agreement
is assessed on explicit fixtures since it cannot be assumed for every possible policy or input.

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
- $M_{tt} = \sum (t'\_j - \mu_t)^2 = Q\_{xx}$
- $M_{ty} = \sum (t'\_j - \mu_t)(y_j - \mu_y) = Q\_{xy}$
- $M_{yy} = \sum (y_j - \mu_y)^2 = Q_{yy}$

From these centered moments, the ordinary least-squares parameters for any candidate suffix are obtained directly:

$$\text{Slope } \beta = \frac{M_{ty}}{M_{tt}}, \qquad \lambda_z = -\beta$$

$$\text{Intercept } \alpha = \mu_y - \beta \mu_t$$

$$\text{Residual Sum of Squares } SSE = M_{yy} - \frac{M_{ty}^2}{M_{tt}}$$

$$R^2 = 1 - \frac{SSE}{M_{yy}}, \qquad R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - 2} \quad (n > 2)$$

This evaluates all potential terminal suffixes across all profiles in $O(NT)$ linear work.

### One Backward Pass vs. Refitting Every Suffix

```mermaid
flowchart TB
    subgraph NAIVE["Naive refit — O(T²) per profile"]
        direction LR
        n1["suffix @ t5"] -.fit OLS from scratch.-> n1f["(n,λz,R²)"]
        n2["suffix @ t4"] -.fit OLS from scratch.-> n2f["(n,λz,R²)"]
        n3["suffix @ t3"] -.fit OLS from scratch.-> n3f["(n,λz,R²)"]
        n4["suffix @ t2"] -.fit OLS from scratch.-> n4f["(n,λz,R²)"]
    end

    subgraph SCAN["Reverse centered-moment scan — O(T) per profile"]
        direction LR
        s5["t5: (n=1, μt, μy, 0, 0, 0)"] --> s4["t4: merge t4 into moments"]
        s4 --> s3["t3: merge t3 into moments"]
        s3 --> s2["t2: merge t2 into moments"]
        s2 --> s1["t1: merge t1 into moments"]
    end

    s5 -.retained as candidate.-> c5["(n=1,λz,R²)"]
    s4 -.retained as candidate.-> c4["(n=2,λz,R²)"]
    s3 -.retained as candidate.-> c3["(n=3,λz,R²)"]
    s2 -.retained as candidate.-> c2["(n=4,λz,R²)"]

    style NAIVE fill:#fee2e2,stroke:#dc2626
    style SCAN fill:#dcfce7,stroke:#16a34a
```

Every raw time position yields its terminal-suffix candidate as a by-product of one backward pass over the profile, whereas the naive approach shown first repeats the full fit for every candidate suffix. This is the linear (rather than naively quadratic) terminal-candidate generation described in §7 of the specification. The benchmark suite compares it under three conditions (`reference:refit`, `reference:rolling` and `tensor`) so that the mathematical reformulation can be separated from the effect of tensor execution.

---

## 2. Candidate Filtering Rules

Before candidate selection, every suffix is evaluated against standard pharmacokinetic eligibility filters:

| Filter | Policy Field | Default | Description |
| :--- | :--- | :---: | :--- |
| Minimum Points | `min_points` | `3` | Suffixes must contain at least $n_{\min}$ points. |
| Exclude $T_{\max}$ | `exclude_tmax` | `false` | When true, points at or before $C_{\max}/T_{\max}$ are excluded. |
| Positive $\lambda_z$ | `require_positive_lambda` | `true` | Elimination rate must be decaying ($\beta < 0 \implies \lambda_z > 0$). |
| Minimum $R^2_{\text{adj}}$ | `min_adjusted_r2` | `None` | Optional threshold (e.g. $R^2_{\text{adj}} \ge 0.85$). |
| Minimum Half-Life Span | `min_half_life_span` | `None` | Span divided by half-life: $(t_{\text{last}} - t_{\text{start}}) / t_{1/2}$. |
| Max AUC Extrapolated | `max_auc_extrapolated_pct` | `None` | Max percentage of extrapolated AUC ($\%AUC_{\text{extra}} \le 20\%$). |

---

## 3. PKNCA Compatibility vs Sign-First Selection

Terminal slope algorithms differ in the order in which the sign filter and the adjusted-$R^2$ filter are applied, and `opnca` supports both orders as two modes:

```mermaid
flowchart TB
    START["All Candidate Suffixes<br/>(n ≥ min_points)"]

    subgraph PKNCA["CompatibilityMode::Pknca (Default)"]
        direction TB
        P1["1. Find global best R²adj (R*)<br/>across ALL candidates<br/>(even if the slope is non-decaying!)"]
        P2["2. Keep candidates with:<br/>λz > 0 (decaying slope)<br/>R²adj ≥ R* − ε_tol (ε = 1e-4)"]
        P3["3. If best fit was non-decaying and<br/>no decaying fit is in tolerance,<br/>λz is unreportable (NaN)"]
        P1 --> P2 --> P3
    end

    subgraph SIGNFIRST["CompatibilityMode::SignFirst"]
        direction TB
        S1["1. Filter decaying slopes<br/>(λz > 0) FIRST"]
        S2["2. Find best R²adj (R*)<br/>among the decaying candidates"]
        S3["3. Keep candidates with:<br/>R²adj ≥ R* − ε_tol"]
        S4["4. Guarantees a decaying candidate<br/>is chosen if any exists"]
        S1 --> S2 --> S3 --> S4
    end

    START --> PKNCA
    START --> SIGNFIRST

    style PKNCA fill:#dcfce7,stroke:#16a34a
    style SIGNFIRST fill:#eef2ff,stroke:#6366f1
```

### Why PKNCA Compatibility Mode Matters
In pharmacokinetic data, if the highest adjusted $R^2$ candidate occurs during a rising absorption phase (positive slope), PKNCA's documented rule treats the profile's terminal phase as contaminated/unreliable. Thus the rule does not silently fall back to an inferior decaying tail when that tail is outside `adjusted_r2_tolerance` ($10^{-4}$).

`opnca` defaults to `CompatibilityMode::Pknca` so its eligibility and tie-breaking
rules follow the documented PKNCA policy. Numerical agreement is assessed against versioned PKNCA fixtures.

---

## 4. Deterministic Lexicographic Tie-Breaking

When multiple candidate suffixes fall within the tolerance band ($R^2\_{\text{adj}} \ge R^*\_{\text{adj}} - \varepsilon_{\text{tol}}$) and satisfy all filters, `opnca` selects the final candidate by a deterministic 3-tier ordering:

1. Maximize point count ($n$), since the longest terminal phase has the most degrees of freedom.
2. Maximize adjusted $R^2$ ($R^2_{\text{adj}}$) among candidates with equal point counts.
3. Prefer the earliest start time as the final tie-breaker.

---

## 5. Diagnostic Metrics

Once a candidate suffix is selected, `opnca` computes derived diagnostics:

- Half-Life: $t_{1/2} = \frac{\ln(2)}{\lambda_z}$
- Terminal Span: $t_{\text{span}} = t_{\text{last}} - t_{\text{start}}$
- Number of Half-Lives: $n_{\text{half\_lives}} = \frac{t_{\text{span}}}{t_{1/2}}$
- Observed Clast Extrapolation:
  $$AUC_{\infty,\text{obs}} = AUC_{\text{last}} + \frac{C_{\text{last}}}{\lambda_z}$$
  $$AUMC_{\infty,\text{obs}} = AUMC_{\text{last}} + \frac{t_{\text{last}} C_{\text{last}}}{\lambda_z} + \frac{C_{\text{last}}}{\lambda_z^2}$$
- Predicted Clast Extrapolation:
  $$\hat{C}_{\text{last}} = \exp(\alpha + \beta (t_{\text{last}} - t_{\text{anchor}}))$$
  $$AUC_{\infty,\text{pred}} = AUC_{\text{last}} + \frac{\hat{C}_{\text{last}}}{\lambda_z}$$
- Percent Extrapolated AUC:
  $$\%AUC_{\text{extra},\text{obs}} = 100 \times \frac{AUC_{\infty,\text{obs}} - AUC_{\text{last}}}{AUC_{\infty,\text{obs}}}$$

---

## 6. Inspecting Selection with `opnca explain`

The `explain` subcommand reports the entire candidate frontier for a specific profile:

```bash
opnca explain \
  --input docs/assets/data/theoph_sample.csv \
  --profile 1 \
  --metric lambda_z \
  --show candidate-table,selection-rules,quality-flags
```

### Example Explain Output

The output below was captured against the theophylline sample from
[Chapter 1]({{ '/guide/01_getting_started.html' | relative_url }}):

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

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/explain.gif' | relative_url }}" alt="Terminal recording of opnca explain printing the candidate frontier, selection rules, and quality flags for a profile." width="700" loading="lazy">
</details>
