# Dose Proportionality Assessment & Validation Report

This report documents the theoretical formulation, statistical validation, and diagnostic benchmarks for the experimental **Dose Proportionality** module implemented in `opnca-ml::dose_proportionality`.

---

## 1. Summary Artifacts

- **Power Model Multi-Panel Fits**: [`dose_proportionality_power_model_fits.png`](dose_proportionality_power_model_fits.png)
- **Hummel Equivalence Acceptance Region vs Dose Ratio**: [`hummel_acceptance_region_vs_dose_ratio.png`](hummel_acceptance_region_vs_dose_ratio.png)
- **Local Elasticity & Non-Proportionality Onset**: [`dose_elasticity_and_saturation_onset.png`](dose_elasticity_and_saturation_onset.png)
- **Cohort Simulation Dataset**: [`dose_proportionality_cohort_results.csv`](dose_proportionality_cohort_results.csv)
- **Validation Summary (JSON)**: [`dose_proportionality_report.json`](dose_proportionality_report.json)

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
   *Benchmark Result*: Rejects constant normalized exposure with $p = 0.0001$ when Michaelis-Menten elimination saturation begins at $25\text{ mg}$.

---

## 4. Benchmark Validation Results

| Test Cohort | True $\beta$ | Estimated $\hat{\beta}$ | $90\%$ CI for $\beta$ | Hummel Critical Window ($r=40$) | Regulatory Decision |
|---|:---:|:---:|:---:|:---:|:---:|
| Linear Proportional | $1.00$ | $1.001$ | $[0.986, 1.016]$ | $[0.939, 1.061]$ | **Strictly Proportional (PASS)** |
| Saturable Absorption | $0.70$ | $0.703$ | $[0.681, 0.725]$ | $[0.939, 1.061]$ | **Sub-Proportional (FAIL)** |
| Saturable Elimination | Supra-onset | $1.185$ | $[1.142, 1.228]$ | $[0.939, 1.061]$ | **Supra-Proportional (FAIL)** |
