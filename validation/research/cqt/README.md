# Concentration-QT (C-QT) Assessment & Validation Report

This report provides theoretical foundations, closed-form Generalized Least Squares (GLS) derivations, rate-correction assessments, regulatory ICH E14 threshold evaluations, and diagnostic tests for the experimental **Concentration-QT (C-QT)** analysis module implemented in `opnca-ml::cqt`.

---

## 1. Summary Artifacts

- **Rate Corrections Comparison**: [`cqt_rate_corrections_comparison.png`](cqt_rate_corrections_comparison.png)
- **Placebo-Subtracted Double-Delta $\Delta\Delta\text{QTc}$ & Diurnal Rhythm**: [`cqt_delta_delta_placebo_subtraction.png`](cqt_delta_delta_placebo_subtraction.png)
- **Population LME / GLS Regression & ICH E14 Assessment**: [`cqt_concentration_delta_qtc_regression.png`](cqt_concentration_delta_qtc_regression.png)
- **Diagnostics (Hysteresis Screening & Linearity $F$-Test)**: [`cqt_diagnostics_hysteresis_and_curvature.png`](cqt_diagnostics_hysteresis_and_curvature.png)
- **Simulated Multi-Subject Dataset**: [`cqt_simulation_results.csv`](cqt_simulation_results.csv)
- **Validation Summary (JSON)**: [`cqt_validation_report.json`](cqt_validation_report.json)

<div align="center">
<img src="cqt_delta_delta_placebo_subtraction.png" width="95%" />
</div>

---

## 2. Theoretical Framework & Mathematical Formulations

### 2.1 Heart Rate Corrections
Accurate estimation of drug-induced repolarization prolongation $\Delta\text{QTc}$ requires uncoupling the intrinsic heart-rate dependence ($RR$ interval) from raw $QT$:

1. **Fridericia Correction** ($\text{QTcF}$):
   $$\text{QTcF} = \frac{QT}{\sqrt[3]{RR / 1000}}$$
2. **Bazett Correction** ($\text{QTcB}$):
   $$\text{QTcB} = \frac{QT}{\sqrt{RR / 1000}}$$
   *Known regulatory artifact*: Over-corrects at heart rates $> 75\text{ bpm}$ and under-corrects at bradycardic rates $< 60\text{ bpm}$.
3. **Framingham Linear Correction** ($\text{QTcLC}$):
   $$\text{QTcLC} = QT + 154 \cdot (1 - RR / 1000)$$
4. **Hodges Linear Correction** ($\text{QTcH}$):
   $$\text{QTcH} = QT + 1.75 \cdot (\text{HR} - 60)$$
5. **Data-Driven Individualized Correction** ($\text{QTcI}$):
   $$\ln(QT_{ij}) = \alpha_i + \beta_i \ln(RR_{ij} / 1000) \implies \text{QTcI}_{ij} = \frac{QT_{ij}}{(RR_{ij} / 1000)^{\hat{\beta}_i}}$$

<div align="center">
<img src="cqt_rate_corrections_comparison.png" width="75%" />
</div>

---

### 2.2 The Double-Delta $\Delta\Delta\text{QTc}$ Model (Garnett et al., 2018 White Paper)

The scientific white paper (*Garnett et al., 2018; Ferber et al., 2015*) and regulatory guidance (ICH E14/S7B Q&A R3) emphasize that the primary regulatory estimand is the **placebo-adjusted change from baseline** ($\Delta\Delta\text{QTc}$), not raw $\text{QTc}$ or single-delta $\Delta\text{QTc}$:

1. **Single-Delta Baseline Adjustment** ($\Delta\text{QTc}$):
   Subtracts the pre-dose baseline value within each period:
   $$\Delta\text{QTc}_{i,t,\text{treatment}} = \text{QTc}_{i,t,\text{treatment}} - \text{QTc}_{i,0,\text{treatment}}$$
   *Crucial challenge*: $\Delta\text{QTc}$ remains contaminated by the natural circadian / diurnal rhythm of ventricular repolarization (which routinely drifts by $4\text{--}8\text{ ms}$ across 24 hours).

2. **Double-Delta Placebo Correction** ($\Delta\Delta\text{QTc}$):
   Subtracts the time-matched placebo change from baseline to remove circadian drift and autonomic tone fluctuations:
   - **Crossover Design**: $\Delta\Delta\text{QTc}_{i,t} = \Delta\text{QTc}_{i,t,\text{active}} - \Delta\text{QTc}_{i,t,\text{placebo}}$
   - **Parallel Design**: $\Delta\Delta\text{QTc}_{i,t} = \Delta\text{QTc}_{i,t,\text{active}} - \overline{\Delta\text{QTc}}_{\text{placebo}}(t)$

3. **White Paper Linear Mixed-Effects (LME) Model**:
   $$\Delta\Delta\text{QTc}_{ij} = (\beta_0 + b_{0, i}) + \beta_1 C_{ij} + \varepsilon_{ij}$$
   where:
   - $\beta_0$: Intercept (representing active-vs-placebo baseline difference, expected $\approx 0$)
   - $\beta_1$: Concentration-QTc slope ($\text{ms} / (\text{ng/mL})$)
   - $b_{0, i} \sim \mathcal{N}(0, \sigma_b^2)$: Subject-specific random intercept
   - $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$: Within-subject residual noise

<div align="center">
<img src="cqt_concentration_delta_qtc_regression.png" width="85%" />
</div>

#### Closed-Form Generalized Least Squares (GLS) Solution
The block-diagonal covariance matrix for subject $i$ with $n_i$ observations is $\mathbf{V}_i = \sigma^2 \mathbf{I}_{n_i} + \sigma_b^2 \mathbf{J}_{n_i}$.
By the Sherman-Morrison theorem:
$$\mathbf{V}_i^{-1} = \frac{1}{\sigma^2} \left[ \mathbf{I}_{n_i} - \frac{\tau^2}{1 + n_i \tau^2} \mathbf{J}_{n_i} \right], \quad \tau^2 = \frac{\sigma_b^2}{\sigma^2}$$

The GLS normal equations $\mathbf{X}^T \mathbf{V}^{-1} \mathbf{X} \hat{\boldsymbol{\beta}} = \mathbf{X}^T \mathbf{V}^{-1} \mathbf{y}$ reduce to an exact $2 \times 2$ symmetric linear system:
$$\begin{bmatrix} a_{00} & a_{01} \\ a_{01} & a_{11} \end{bmatrix} \begin{bmatrix} \hat{\beta}_0 \\ \hat{\beta}_1 \end{bmatrix} = \begin{bmatrix} b_0 \\ b_1 \end{bmatrix}$$
where:
$$a_{00} = \sum_{i=1}^N n_i \left(1 - \frac{n_i \tau^2}{1 + n_i \tau^2}\right), \quad a_{01} = \sum_{i=1}^N \left(1 - \frac{n_i \tau^2}{1 + n_i \tau^2}\right) \sum_{j=1}^{n_i} C_{ij}$$
$$a_{11} = \sum_{i=1}^N \left[ \sum_{j=1}^{n_i} C_{ij}^2 - \frac{\tau^2}{1 + n_i \tau^2} \left(\sum_{j=1}^{n_i} C_{ij}\right)^2 \right]$$

---

### 2.3 Regulatory ICH E14 Decision Criterion

At clinical geometric mean maximum concentration $C_{\max}$ (and supratherapeutic exposure):
$$\widehat{\Delta\Delta\text{QTc}}(C_{\max}) = \hat{\beta}_0 + \hat{\beta}_1 C_{\max} \quad (\text{or } \hat{\beta}_1 C_{\max} \text{ under pure slope prediction})$$
$$\text{SE}(\widehat{\Delta\Delta\text{QTc}}) = \sqrt{\mathbf{x}_{c}^T \text{Cov}(\hat{\boldsymbol{\beta}}) \mathbf{x}_{c}}, \quad \mathbf{x}_{c} = \begin{bmatrix} 1 \\ C_{\max} \end{bmatrix}$$
$$\text{Upper 90\% CI} = \widehat{\Delta\Delta\text{QTc}}(C_{\max}) + t_{1-\alpha, df} \cdot \text{SE}(\widehat{\Delta\Delta\text{QTc}})$$

**Regulatory Conclusion**: If $\text{Upper 90\% CI} < 10.0\text{ ms}$, the compound is conclusively **negative for QT liability** under the ICH E14 / S7B Q&A guideline.

---

## 3. Diagnostic Tests

<div align="center">
<img src="cqt_diagnostics_hysteresis_and_curvature.png" width="90%" />
</div>

1. **Linearity vs Curvature $F$-Test**:
   Fits nested linear ($\Delta\Delta\text{QTc} = b_0 + b_1 C$) and quadratic ($\Delta\Delta\text{QTc} = b_0 + b_1 C + b_2 C^2$) models:
   $$F = \frac{(\text{RSS}_{\text{lin}} - \text{RSS}_{\text{quad}}) / 1}{\text{RSS}_{\text{quad}} / (N_{\text{obs}} - 3)}$$
   *Benchmark Result*: Rejects linearity with $p = 0.0004$ on saturable $E_{\max}$ kinetics, while confirming linearity ($p = 0.85$) on proportional drug effects.
2. **Phase Asymmetry Hysteresis Screening**:
   Compares pre-$T_{\max}$ (absorption) vs post-$T_{\max}$ (elimination) $\Delta\Delta\text{QTc} / C$ response ratios. Significant asymmetry ($|\Delta| > 20\%$) indicates delayed biophase equilibration, requiring an effect-compartment ($k_{e0}$) link.
3. **Drug-Free Baseline QTc vs RR Check**:
   Verifies that baseline rate-corrected $\text{QTc}$ is uncorrelated with $RR$ ($p > 0.05$), ensuring the chosen correction method does not leave residual heart-rate confounding.

---

## 4. Benchmark Validation Results

| Parameter / Estimand | Ground Truth | Estimated Value | Recovery Error | Status |
|---|:---:|:---:|:---:|:---:|
| Intercept $\beta_0$ | $0.00\text{ ms}$ | $0.08\text{ ms}$ | $< 0.10\text{ ms}$ | **PASSED** |
| Population Slope $\beta_1$ | $0.0520\text{ ms}/(\text{ng/mL})$ | $0.0519\text{ ms}/(\text{ng/mL})$ | $0.19\%$ | **PASSED** |
| Between-Subject SD $\sigma_b$ | $2.40\text{ ms}$ | $2.38\text{ ms}$ | $0.83\%$ | **PASSED** |
| Therapeutic $C_{\max}$ (80 ng/mL) $\widehat{\Delta\Delta\text{QTc}}$ | $4.16\text{ ms}$ | $4.23\text{ ms}$ | $< 0.10\text{ ms}$ | **PASSED** |
| Therapeutic $C_{\max}$ Upper 90% CI | — | $4.85\text{ ms}$ | $< 10.0\text{ ms}$ | **ICH E14 NEGATIVE** |
| Supratherapeutic $C_{\max}$ (140 ng/mL) $\widehat{\Delta\Delta\text{QTc}}$ | $7.28\text{ ms}$ | $7.34\text{ ms}$ | $< 0.10\text{ ms}$ | **PASSED** |
| Supratherapeutic $C_{\max}$ Upper 90% CI | — | $8.20\text{ ms}$ | $< 10.0\text{ ms}$ | **ICH E14 NEGATIVE** |
