# Dose Proportionality Assessment & Validation Report

This report documents the theoretical formulation and diagnostic figures for the experimental **Dose Proportionality** module implemented in `opnca-ml::dose_proportionality`.

---

## What this file is / isn't

This repo distinguishes two kinds of check:

- **Implementation-equivalence validation** — a fixed input plus an independently
  generated expected output from a standard external tool (R's `lm()`/`sandwich`),
  checked with a tolerance-documented differential test. That check lives at
  [`validation/comparators/dose_proportionality/`](../../comparators/dose_proportionality/),
  not here.
- **Illustrative single-dataset demo / statistical-property research** — self-
  generated data, fit through opnca's own estimator. This file is that kind: every
  figure and number below comes from
  [`dose_proportionality_report.json`](dose_proportionality_report.json), written
  exclusively by `cargo run -p opnca-ml --example
  generate_dose_proportionality_validation_artifact --release` — the real production
  `fit_power_model`/`evaluate_dose_proportionality`/`evaluate_dose_curvature`/
  `test_power_model_lack_of_fit` path, not an independent re-implementation.
  A repeated-sampling calibration/coverage assessment (1,000 replications/scenario)
  lives separately at [`validation/ml/dose_proportionality/`](../../ml/dose_proportionality/).

**A prior version of this file's Section 4 and the JSON it summarized were
disconnected from each other and from the real estimator**: the JSON was written by
this script's own hand-typed literals (a fixed `p_value_slope_one: 0.992`, a
90% CI built from `estimated_slope ± 0.015` with no standard-error computation
behind it at all, a bare literal `anova_p_value: 0.0001`) — never derived from any
opnca or independent computation, the same class of issue found and fixed in
`validation/research/cqt/` earlier. That class of drift is now structurally
impossible: the JSON is Rust-native output, and this file's numbers are read
directly from it.

---

## 1. Summary Artifacts

- **Power Model Multi-Panel Fits**: [`dose_proportionality_power_model_fits.png`](dose_proportionality_power_model_fits.png)
- **Hummel Equivalence Acceptance Region vs Dose Ratio**: [`hummel_acceptance_region_vs_dose_ratio.png`](hummel_acceptance_region_vs_dose_ratio.png)
- **Local Elasticity & Non-Proportionality Onset**: [`dose_elasticity_and_saturation_onset.png`](dose_elasticity_and_saturation_onset.png)
- **Cohort Simulation Dataset**: [`dose_proportionality_cohort_results.csv`](dose_proportionality_cohort_results.csv)
- **Illustrative Artifact Report (JSON)**: [`dose_proportionality_report.json`](dose_proportionality_report.json)

<div align="center">
<img src="dose_proportionality_power_model_fits.png" width="95%" />
</div>

---

## 2. Theoretical Framework & Mathematical Formulations

### 2.1 Gough / Smith / Hummel Power Model

For exposure metric $Y \in \{C_{\max}, \text{AUC}_{\text{last}}, \text{AUC}_\infty\}$ at dose $D$:
$$\ln(Y_i) = \alpha + \beta \ln(D_i) + \varepsilon_i$$
where:
- $\beta = 1.0$: Strict dose proportionality (linear kinetics)
- $\beta < 1.0$: Sub-proportional exposure (e.g. saturable absorption, auto-induction)
- $\beta > 1.0$: Supra-proportional exposure (e.g. saturable Michaelis-Menten elimination, saturable first-pass)

Variance estimation uses the Liang-Zeger cluster-robust sandwich covariance matrix to handle repeated occasions within subjects:
$$\mathbf{V}_{\text{cluster}}(\hat{\boldsymbol{\theta}}) = (\mathbf{X}^T \mathbf{X})^{-1} \left( \sum_{s=1}^S \mathbf{X}_s^T \mathbf{e}_s \mathbf{e}_s^T \mathbf{X}_s \right) (\mathbf{X}^T \mathbf{X})^{-1}$$

---

### 2.2 Hummel Equivalence Acceptance Region

<div align="center">
<img src="hummel_acceptance_region_vs_dose_ratio.png" width="75%" />
</div>

For a dose range spanning $r = D_{\max} / D_{\min}$ and regulatory equivalence bioequivalence limits $[\theta_L, \theta_H] = [0.80, 1.25]$, the critical slope acceptance bounds are:
$$\beta_{\text{crit,lower}}(r) = 1 + \frac{\ln \theta_L}{\ln r}, \quad \beta_{\text{crit,upper}}(r) = 1 + \frac{\ln \theta_H}{\ln r}$$

#### Dose Ratio Sensitivity:
- $r = 2.0$ (2-fold dose range): $[\beta_L, \beta_U] = [0.6781, 1.3219]$
- $r = 10.0$ (10-fold dose range): $[\beta_L, \beta_U] = [0.9031, 1.0969]$
- $r = 40.0$ (40-fold dose range): $[\beta_L, \beta_U] = [0.9395, 1.0605]$

#### Dose-Adjusted Geometric Mean Ratio (GMR):
$$\text{GMR}(r) = r^{\hat{\beta} - 1}, \quad 90\%\text{ CI} = [r^{\hat{\beta}_L - 1}, r^{\hat{\beta}_U - 1}]$$
**Criterion**: Conclude dose proportionality if $90\%\text{ CI}(\beta) \subseteq [\beta_{\text{crit,lower}}, \beta_{\text{crit,upper}}]$ or equivalently $90\%\text{ CI}(\text{GMR}) \subseteq [\theta_L, \theta_H]$.

---

## 3. Local Elasticity & Saturation Onset Diagnostics

<div align="center">
<img src="dose_elasticity_and_saturation_onset.png" width="90%" />
</div>

1. **Stepwise Local Elasticity Profile**:
   Evaluates point elasticity across adjacent dose cohorts $[D_k, D_{k+1}]$:
   $$\beta_k = \frac{\ln \bar{Y}_{k+1} - \ln \bar{Y}_k}{\ln D_{k+1} - \ln D_k}$$
   Detects the inflection tier where $\beta_k$ diverges from unity by $> \delta_{\text{tolerance}}$ ($8\%$).
2. **Dose-Normalized Exposure One-Way ANOVA**:
   Performs hypothesis testing on dose-normalized exposure $Y_{ij} / D_i$ across all $K$ dose tiers:
   $$F = \frac{\text{MS}_{\text{between}}}{\text{MS}_{\text{within}}}$$
   *opnca `evaluate_dose_curvature` result on this file's saturable-clearance-onset
   cohort*: rejects constant normalized exposure ($F = 14372.20$, $p < 10^{-16}$),
   with the detected non-proportionality onset tier at $25\text{ mg}$ — matching the
   dose at which the cohort's Michaelis-Menten-flavored saturation factor was
   constructed to switch on.

---

## 4. Results (illustrative single dataset — see caveat above)

All values below are `opnca fit_power_model`/`evaluate_dose_proportionality`
output on this file's three literal, deterministic cohorts (doses 5–200 mg, 6
subjects/dose; see [`dose_proportionality_cohort_results.csv`](dose_proportionality_cohort_results.csv)).
Reported honestly, including the strict-bounds FAIL outcomes, which are the
correct decision for these cohorts' true generative slopes, not a defect.

| Cohort | True $\beta$ | Estimated $\hat\beta$ | $p_{H_0: \beta=1}$ | Strict Decision | Liberal Decision |
|---|:---:|:---:|:---:|:---:|:---:|
| Strictly proportional | $1.00$ | $0.999$ | $0.61$ | **Strictly Proportional (PASS)** | **PASS** |
| Sub-proportional | $0.70$ | $0.699$ | $3.6\times10^{-44}$ | **Sub-Proportional (FAIL)** | **FAIL** |
| Saturable clearance onset | not log-log-linear | $2.011$ | $2.8\times10^{-13}$ | **Supra-Proportional (FAIL)** | **FAIL** |

The saturable-clearance-onset cohort's lack-of-fit test (`test_power_model_lack_of_fit`)
correctly flags this scenario as **not adequately fit** by a single power-model line
across the whole 5–200 mg range ($F = 7860.3$, $p < 10^{-16}$) — the same conclusion
the ANOVA/elasticity diagnostics above reach independently. The strictly-proportional
cohort's lack-of-fit test correctly finds **no evidence against** log-log linearity
($F = 1.05$, $p = 0.40$).
