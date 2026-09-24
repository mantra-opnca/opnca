---
layout: default
title: "16. FIM Compartmental Analysis & Base Model Identification"
description: "Information-geometric FIM diagnostics, compositional structural base model identification, and cohort IIV screening."
parent: "User Guide"
nav_order: 16
---

## Overview

Nonlinear mixed-effects (NLME) population pharmacokinetic modeling traditionally requires an analyst to manually explore candidate structural models, evaluate numerical identifiability, assess parameter curvature, and specify initial parameter estimates for iterative optimization.

`opnca fim` and `opnca_fim()` provide an automated, **information-geometric first pass** that screens candidate compartmental pharmacokinetic model structures directly from concentration-time data. Operating across a compositional manifold of differential equations, `opnca` fits candidate structures using Riemannian natural gradient flows, assesses local identifiability via the Fisher Information Matrix (FIM), ranks candidates using the **Geometric Information Criterion (GIC)**, screens for **Inter-Individual Variability (IIV)** using Cochran's $Q$ and $I^2$ meta-analytic heterogeneity statistics, and exports ready-to-run initial estimate syntax blocks for **NONMEM**, **Monolix**, **Pumas**, and **nlmixr2**.

<details>
<summary>🎬 Watch a live run</summary>

<img src="{{ '/assets/img/fim.gif' | relative_url }}" alt="Terminal recording of opnca fim evaluating base model candidates and generating initial estimate syntax blocks." width="700" loading="lazy">

</details>

---

## 1. Information-Geometric Framework

### The Fisher Information Metric & Riemannian Manifold

Given parameter vector $\theta \in \Theta$, the statistical manifold of compartmental models is endowed with the Riemannian Fisher Information metric tensor:

$$g_{ij}(\theta) = \mathbb{E}_{\theta} \left[ \frac{\partial \ell(y; \theta)}{\partial \theta_i} \frac{\partial \ell(y; \theta)}{\partial \theta_j} \right] = J(\theta)^T \Sigma^{-1}(\theta) J(\theta)$$

where $J(\theta) = \frac{\partial \hat{y}(\theta)}{\partial \theta}$ is the sensitivity Jacobian of model-predicted concentrations with respect to parameters, and $\Sigma(\theta)$ is the observation covariance matrix.

### Riemannian Natural Gradient Optimization

Standard Euclidean gradient descent $\theta_{k+1} = \theta_k - \eta \nabla_\theta \mathcal{L}$ fails on ill-conditioned pharmacokinetic parameter spaces because step lengths depend on arbitrary parameter scaling. `opnca` optimizes candidate models along the steepest ascent direction on the Riemannian manifold using the **natural gradient**:

$$\tilde{\nabla}_\theta \mathcal{L} = g^{-1}(\theta) \nabla_\theta \mathcal{L}$$

$$\theta_{k+1} = \theta_k - \eta \, \tilde{\nabla}_\theta \mathcal{L}$$

Inversion of the Fisher Information Matrix guarantees scale-invariant parameter steps and rapid convergence even near parameter boundaries.

### Geometric Information Criterion (GIC)

Standard criteria (AIC, BIC) penalize only the raw parameter count $p$, ignoring whether parameters are practically identifiable or collinear. `opnca` ranks candidate models via the **Geometric Information Criterion (GIC)**:

$$\text{GIC} = -2 \ln \hat{L} + \ln \left( \frac{\det g(\hat{\theta})}{(2\pi)^p} \right) + \text{Tr}\left( g^{-1}(\hat{\theta}) H(\hat{\theta}) \right)$$

where $H(\hat{\theta})$ is the Hessian of the negative log-likelihood. Models with unidentifiable parameters or collinear sensitivities incur large log-determinant volume penalties, preventing overparameterization without arbitrary heuristic filtering.

### Bates-Watts Curvature Measures

To evaluate whether the linear Fisher Information approximation is reliable for asymptotic confidence intervals, `opnca` calculates Bates-Watts intrinsic curvature ($\gamma^{\text{int}}$) and parameter-effects curvature ($\gamma^{\text{par}}$):

- **Intrinsic Curvature ($\gamma^{\text{int}}$)**: Measures intrinsic bending of the expectation surface in data space. If $\gamma^{\text{int}} < 1 / (2 \sqrt{F_{p, n-p; \alpha}})$, the model manifold is sufficiently planar for linear inference.
- **Parameter-Effects Curvature ($\gamma^{\text{par}}$)**: Measures non-uniformity of coordinate lines on the manifold, guiding parameter reparameterizations (e.g. log-transforms).

---

## 2. Compositional Model Space

`opnca` defines a flexible grammar of compartmental models spanning up to **144 oral** and **12 intravenous** model topologies:

```mermaid
flowchart LR
    ROUTE["Route<br/>(IV / Infusion / Oral)"] --> DISP

    subgraph DISP["Disposition"]
        direction TB
        D1["1-Compartment"]
        D2["2-Compartment"]
        D3["3-Compartment"]
    end

    DISP --> ELIM

    subgraph ELIM["Elimination / EHR"]
        direction TB
        E1["Linear Clearance"]
        E2["Michaelis-Menten"]
        E3["Mass-Balanced EHR"]
    end

    ELIM --> OUT["Output"]

    subgraph ABS["Oral Absorption (route must be oral)"]
        direction TB
        A1["First-Order / Lagged"]
        A2["Zero-Order / Mixed Zero-First"]
        A3["Parallel / Saturable (MM)"]
        A4["1 to 4 Stage Transit Cascades"]
        A5["Savic Analytical Gamma Transit"]
    end

    ABS --> DISP

    style ROUTE fill:#eef2ff,stroke:#6366f1
    style OUT fill:#fef3c7,stroke:#d97706
```

### Supported Topologies

| Component | Options Supported |
|---|---|
| **Administration Route** | Intravenous Bolus, IV Infusion (fixed duration $T_{\text{inf}}$), Oral / Extravascular |
| **Disposition Compartments** | 1-Compartment ($V_1$), 2-Compartment ($V_1, V_2, Q$), 3-Compartment ($V_1, V_2, V_3, Q_1, Q_2$) |
| **Elimination Kinetics** | Linear Clearance ($CL$), Saturable Michaelis-Menten ($V_{\max}, K_m$) |
| **Enterohepatic Recirculation** | Mass-balanced biliary reservoir ($k_{\text{bile}}, k_{\text{recirc}}, \tau_{\text{gallbladder}}$) |
| **Oral Absorption** | First-order ($k_a$), Lagged first-order ($k_a, t_{\text{lag}}$), Zero-order ($T_{k0}$), Mixed zero/first-order ($f_{\text{zo}}, T_{k0}, k_a$), Parallel absorption ($f_1, k_{a1}, k_{a2}$), Saturable absorption ($V_{\max,a}, K_{m,a}$), 1–4 stage transit cascades ($k_{\text{tr}}, n$), Savic analytical gamma transit ($k_{\text{tr}}, \text{NNT}$) |

### `--model <SPEC>` Keyword Vocabulary

`--model`/`--target` is not a fixed enum — it's a case-insensitive, substring-matching
grammar (`_` and `-` are interchangeable) that composes freely into one string, e.g.
`2-comp-iv-mm` or `1-comp-oral-lag-savic`. Any axis left out of the string falls back
to its default (or, for route, to the profile's/cohort's own recorded route). Every
keyword below is matched directly against `opnca`'s model-spec parser:

| Axis | Keywords | Selects |
|---|---|---|
| **Route** | `iv-bolus`, `ivbolus`, `-iv` | IV bolus |
| | `infusion` | IV infusion |
| | `oral`, `extravascular`, `-po` | Oral / extravascular |
| **Disposition** | `3-comp`, `3c`, `three-comp` | 3-compartment |
| | `2-comp`, `2c`, `two-comp` | 2-compartment |
| | *(none of the above)* | 1-compartment (default) |
| **Elimination** | `michaelis`, `mm`, `saturable-elim` | Michaelis-Menten |
| | *(none of the above)* | Linear clearance (default) |
| **Enterohepatic Recirculation** | `ehr`, `biliary`, `recirc` | Mass-balanced biliary reservoir |
| | *(none of the above)* | None (default) |
| **Oral Absorption** (route must be oral) | `lag` | Lagged first-order |
| | `parallel` | Parallel first-order |
| | `saturable-abs`, `saturable-absorption` | Saturable |
| | `double-peak`, `doublepeak` | Double peak |
| | `zero-order`, `zo` | Zero-order |
| | `mixed` | Mixed zero/first-order |
| | `transit-1`/`1-transit` … `transit-4`/`4-transit` | 1–4 stage transit cascade |
| | `savic`, `gamma-transit`, `gamma` | Savic analytical gamma transit |
| | *(none of the above)* | First-order (default) |

For example, `--model "2-comp-oral-lag"` targets a 2-compartment oral model with
lagged first-order absorption and linear elimination; `--model "iv-mm"` targets a
1-compartment IV-bolus model with Michaelis-Menten elimination.

---

## 3. Observation Error & BLQ Handling

`opnca fim` models residual error under four selectable likelihood structures:

- **Lognormal (`lognormal`, default)**: Multiplicative error on positive observations with rigorous **M3-style left-censoring** for below-quantification (BLQ) or zero observations:
  $$\ell(y_i \mid \hat{y}_i) = \begin{cases} -\ln(y_i \sigma_{\log} \sqrt{2\pi}) - \frac{(\ln y_i - \ln \hat{y}_i)^2}{2\sigma_{\log}^2} & \text{if } y_i > \text{LLOQ} \\ \ln \Phi\left( \frac{\ln \text{LLOQ} - \ln \hat{y}_i}{\sigma_{\log}} \right) & \text{if } y_i \le \text{LLOQ} \text{ or } y_i = 0 \end{cases}$$
- **Additive (`additive`)**: Constant Gaussian variance $\sigma_{\text{add}}^2$ on concentration.
- **Proportional (`proportional`)**: Error proportional to predicted concentration $\sigma_{\text{prop}}^2 \hat{y}_i^2$.
- **Combined (`combined`)**: Dual additive and proportional variance $\sigma_{\text{add}}^2 + \sigma_{\text{prop}}^2 \hat{y}_i^2$.

---

## 4. Cohort Synthesis & Cochran's $Q$ / $I^2$ IIV Screening

When run on a multi-subject dataset (`--mode cohort`), `opnca` performs whole-cohort structural synthesis:

1. **Candidate Coverage & Support**: Evaluates convergence and delta-GIC across all subjects. The cohort-recommended structure must achieve $\ge 80\%$ (configurable via `--min-coverage`) successful fits and minimum average GIC.
2. **Meta-Analytic Parameter Synthesis**: Computes typical values (fixed effects) by inverse-variance or log-transformed inverse-variance weighting of subject estimates:
   $$\hat{\theta}_{\text{cohort}} = \exp\left( \frac{\sum_i w_i \ln \hat{\theta}_i}{\sum_i w_i} \right), \quad w_i = \frac{1}{\widehat{\text{SE}}(\ln \hat{\theta}_i)^2}$$
3. **Cochran's $Q$ & $I^2$ Heterogeneity Test**: Evaluates whether between-subject dispersion reflects true biological Inter-Individual Variability (IIV) versus random estimation noise:
   $$Q = \sum_{i=1}^k w_i (\hat{\theta}_i - \bar{\theta}_w)^2, \quad I^2 = \max\left( 0, \frac{Q - (k - 1)}{Q} \right) \times 100\%$$
   An IIV random effect ($\omega^2$) is recommended if:
   - Subject count $k \ge 6$
   - Cochran's $Q$ test $p < 0.05$ (statistically significant heterogeneity)
   - Inconsistency index $I^2 \ge 25\%$ (moderate to substantial true heterogeneity)
   - Apparent between-subject CV $\ge 10\%$ (practical clinical variability)

---

## 5. Model-Free NCA-Anchored Initialization

Before running natural gradient iterations, `opnca` anchors parameters using model-free Noncompartmental Analysis (NCA):

- **Clearance ($CL_{\text{anchor}}$)**: Computed from trapezoidal $D / \text{AUC}\_{\infty}$ (or $D / \text{AUC}\_{\text{last}}$).
- **Volume of Distribution ($V_{z,\text{anchor}}$)**: Computed from $CL / \lambda_z$.
- **Absorption Rate ($k_{a,\text{anchor}}$)**: Estimated from $C_{\max}, T_{\max}$, and $\lambda_z$ inversion.

These NCA anchors ensure natural gradient iterations start in the neighborhood of true physiological values.

---

## 6. CLI Reference (`opnca fim`)

```bash
# Whole-cohort structural identification, candidate ranking, and IIV screening
opnca fim --input cohort_pk.csv --mode cohort --export-ie

# Single-subject candidate ranking with FIM condition number and curvature diagnostics
opnca fim --input theoph.csv --mode profile --profile-id "SUBJ-1"

# Generate robust initial estimate blocks for a specific model structure
opnca fim --input theoph.csv --mode initial-estimates --model "1-comp-oral"

# Emit results in JSON or CSV format
opnca fim --input cohort_pk.csv --mode cohort --format json --output cohort_fim.json
```

### CLI Flag Reference

| Flag | Default | Description |
|---|---|---|
| `--input <PATH>` | *(required)* | Path to concentration-time CSV |
| `--mode <MODE>` | `cohort` | Analysis mode: `cohort`, `profile`, or `initial-estimates` (`ie`) |
| `--id-col <NAME>` | `USUBJID` | Subject identifier column |
| `--time-col <NAME>` | `ACTUAL_TIME` | Sampling time column |
| `--conc-col <NAME>` | `CONC` | Concentration column |
| `--dose-col <NAME>` | `DOSE` | Dose column (or fallback `--dose <F64>`) |
| `--route-col <NAME>` | `ROUTE` | Administration route column (or fallback `--route <ROUTE>`) |
| `--infusion-duration <F64>` | `None` | Infusion duration in hours (required for IV infusion) |
| `--error-model <MODEL>` | `lognormal` | Error model: `lognormal`, `additive`, `proportional`, `combined` |
| `--sigma <F64>` | `0.10` | Log-residual standard deviation for lognormal likelihood |
| `--model <SPEC>` | `None` | Filter candidate pool or specify target structure. Composable keyword grammar — see [§2's full vocabulary](#--model-spec-keyword-vocabulary) above (e.g. `1-comp-oral`, `2-comp-iv`, `savic`) |
| `--export-ie` | `false` | Emit copy-paste-ready NONMEM, Monolix, Pumas, and nlmixr2 syntax blocks |
| `--min-coverage <F64>` | `0.80` | Minimum cohort coverage fraction required for model selection |
| `--delta-gic <F64>` | `2.0` | Delta-GIC margin for alternative model consideration |
| `--format <FMT>` | `table` | Output format: `table`, `csv`, or `json` |
| `--output <PATH>` | `None` | Write formatted output to file |

---

## 7. R Package Reference (`opnca_fim()`)

```r
library(opnca)

df <- read.csv("cohort_pk.csv")

# Whole-cohort base model identification and IIV screening
fit <- opnca_fim(
  df,
  id = "USUBJID",
  time = "ACTUAL_TIME",
  concentration = "CONC",
  dose = "DOSE",
  route = "ROUTE",
  mode = "cohort",
  export_ie = TRUE
)

# Print summary table and syntax blocks
print(fit)

# Inspect population parameter estimates and IIV recommendations
fit$cohort_parameters
#   parameter typical_value ci_lower ci_upper  bsv_pct cochran_q i_squared_pct iiv_recommended
# 1      CL_F        0.1455   0.1245   0.1701 19.21947    104.48      95.21440            TRUE
# 2      V1_F        0.9107   0.7584   1.0935 22.21877     55.04      90.91587            TRUE
# 3        KA        1.7998   1.2738   2.5430 40.32491     37.21      86.56337            TRUE

# Access ready-to-use nlmixr2 ini({}) block
cat(fit$initial_estimates$nlmixr2)
# ini({
#   t_cl_f <- 0.145513
#   t_v1_f <- 0.910665
#   t_ka <- 1.799805
# })

# Access NONMEM $THETA block
cat(fit$initial_estimates$nonmem)
# $THETA  0.145513  ; CL_F
# $THETA  0.910665  ; V1_F
# $THETA  1.799805  ; KA
```

---

## 8. Exported Initial Estimate Syntax Blocks

`opnca fim` generates formatted initial estimate blocks directly compatible with standard pharmacometric modeling suites:

### nlmixr2 (`ini({})`)
```r
# nlmixr2 screening initial values (ini block); confirm in an NLME fit
ini({
  t_cl_f <- 0.145513
  t_v1_f <- 0.910665
  t_ka <- 1.799805
})
```

### NONMEM (`$THETA`)
```fortran
; NONMEM screening initial values; confirm in an NLME fit
$THETA  0.145513  ; CL_F
$THETA  0.910665  ; V1_F
$THETA  1.799805  ; KA
```

### Monolix (`[POPULATION]`)
```ini
; Monolix screening initial values; confirm in an NLME fit
CL_F = 0.145513
V1_F = 0.910665
KA = 1.799805
```

### Pumas (`@init`)
```julia
; Pumas screening initial values; confirm in an NLME fit
@init begin
    CL_F = 0.145513
    V1_F = 0.910665
    KA = 1.799805
@end
```

---

## 9. Regulatory Screening Disclaimer

> **Important Regulatory & Modeling Note**: `opnca fim` provides an information-geometric structural and IIV screening recommendation from independent subject fits and meta-analytic synthesis, **not a full nonlinear mixed-effects population fit**. Parameter estimates, between-subject variabilities, and residual error magnitudes serve as robust, data-grounded initial values. Always confirm final structural choices, typical values, covariance structures ($\Omega$), and standard errors in population modeling software (NONMEM, Monolix, Pumas, nlmixr2) before regulatory submission.
