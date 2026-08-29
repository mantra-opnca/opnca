# Metabolite & Unbound PK Assessment & Validation Report

This report presents theoretical derivations, numerical implementations, and verification benchmarks for the experimental **Metabolite and Unbound / Free-Fraction PK** module in `opnca-ml::metabolite`.

---

## 1. Summary Artifacts

- **Flip-Flop Kinetics Diagnostic**: [`metabolite_flip_flop_kinetics_comparison.png`](metabolite_flip_flop_kinetics_comparison.png)
- **Langmuir Saturable Protein Binding & Free Fraction**: [`langmuir_saturable_protein_binding.png`](langmuir_saturable_protein_binding.png)
- **MPR Distributions & Analytical Sensitivities**: [`metabolite_ratio_and_sensitivities.png`](metabolite_ratio_and_sensitivities.png)
- **Simulation Timecourse Dataset**: [`metabolite_unbound_exposure.csv`](metabolite_unbound_exposure.csv)
- **Validation Summary (JSON)**: [`metabolite_unbound_report.json`](metabolite_unbound_report.json)

<div align="center">
<img src="langmuir_saturable_protein_binding.png" width="95%" />
</div>

---

## 2. Theoretical Framework & Mathematical Formulations

### 2.1 Molecular Weight-Adjusted Exposure Ratios (MPR)
According to FDA and EMA guidance for active and safety metabolites, exposure ratios must be normalized for molecular weight:
$$\text{MPR}_{\text{AUC}} = \frac{\text{AUC}_{0-\infty, M} / \text{MW}_M}{\text{AUC}_{0-\infty, P} / \text{MW}_P} = \left(\frac{\text{AUC}_M}{\text{AUC}_P}\right) \cdot \left(\frac{\text{MW}_P}{\text{MW}_M}\right)$$
$$\text{MPR}_{C_{\max}} = \left(\frac{C_{\max, M}}{C_{\max, P}}\right) \cdot \left(\frac{\text{MW}_P}{\text{MW}_M}\right)$$

#### Apparent Metabolic Formation Clearance:
$$\text{CL}_{\text{form}, M} = \frac{\text{Dose}_P \cdot \text{MPR}_{\text{AUC}}}{\text{AUC}_P}$$

---

### 2.2 Flip-Flop vs True Metabolite Elimination Kinetics

<div align="center">
<img src="metabolite_flip_flop_kinetics_comparison.png" width="90%" />
</div>

Comparing terminal rate constants $\lambda_{z, P}$ and $\lambda_{z, M}$ resolves the rate-limiting step:
1. **True Metabolite Disposition** ($\lambda_{z, M} < \lambda_{z, P}$):
   Metabolite elimination is slower than its formation ($t_{1/2, M} > t_{1/2, P}$). The terminal slope accurately reflects metabolite clearance.
2. **Formation-Rate Limited "Flip-Flop" Kinetics** ($\lambda_{z, M} \approx \lambda_{z, P}$):
   Metabolite intrinsic elimination is much faster than formation ($k_{\text{el}, M} \gg k_{\text{el}, P}$). Metabolite terminal decline tracks parent elimination rate ($p > 0.50$). Calculating metabolite half-life directly yields an apparent artifact.

---

### 2.3 Saturable Langmuir Protein Binding ($C_u(t)$ and $f_u(t)$)

Under 1-site Langmuir saturable binding with dissociation constant $K_d$ and total binding site capacity $B_{\max}$:
$$C_{\text{bound}} = \frac{B_{\max} C_u}{K_d + C_u} \implies C_{\text{total}} = C_u + \frac{B_{\max} C_u}{K_d + C_u}$$

Multiplying by $(K_d + C_u)$ yields the exact quadratic equation:
$$C_u^2 + (K_d + B_{\max} - C_{\text{total}}) C_u - K_d C_{\text{total}} = 0$$
The unique positive physical root is:
$$C_u(t) = \frac{-(K_d + B_{\max} - C_{\text{total}}(t)) + \sqrt{(K_d + B_{\max} - C_{\text{total}}(t))^2 + 4 K_d C_{\text{total}}(t)}}{2}$$

#### Non-Linear Binding Saturation Bias:
Time-varying free fraction $f_u(t) = C_u(t) / C_{\text{total}}(t)$ increases dynamically during $C_{\max}$ concentration peaks. Trapezoidal integration of exact $C_u(t)$ reveals substantial underestimation bias ($\approx 24.6\%$) if a constant baseline $f_u$ assumption is used.

---

### 2.4 Multi-Analyte Analytical Sensitivity Jacobians

<div align="center">
<img src="metabolite_ratio_and_sensitivities.png" width="90%" />
</div>

Analytical gradient expressions match central finite differences to within $< 10^{-6}$:
$$\frac{\partial \text{MPR}}{\partial C_{P, k}} = -\frac{w_k}{\text{AUC}_P} \cdot \text{MPR}, \quad \frac{\partial \text{MPR}}{\partial C_{M, k}} = \frac{w_k}{\text{AUC}_P} \cdot \frac{\text{MW}_P}{\text{MW}_M}$$
$$\frac{\partial C_u}{\partial K_d} = \frac{C_{\text{total}}}{2 C_u + K_d + B_{\max} - C_{\text{total}}} > 0$$
$$\frac{\partial C_u}{\partial B_{\max}} = -\frac{C_u}{2 C_u + K_d + B_{\max} - C_{\text{total}}} < 0$$

---

## 3. Benchmark Validation Results

| Metric / Test | Analytical / Expected | Evaluated Value | Concordance / Error |
|---|:---:|:---:|:---:|
| Geometric Mean $\text{MPR}_{\text{AUC}}$ | $0.2848$ | $0.2848$ | Exact ($< 10^{-4}$) |
| True Disposition Detection | $\lambda_{z, M} < \lambda_{z, P}$ | Paired $t$-test $p < 0.001$ | **100% Concordance** |
| Flip-Flop Detection | $\lambda_{z, M} \approx \lambda_{z, P}$ | Paired $t$-test $p > 0.50$ | **100% Concordance** |
| Langmuir Root Inversion Error | $0.0$ | $8.4 \times 10^{-11}$ | **Exact Round-Trip** |
| Saturable Binding Exposure Bias | — | $+24.6\%$ | Non-linear peak binding |
| Analytical Jacobian Max FD Error | $0.0$ | $< 6.8 \times 10^{-8}$ | **Exact Gradients** |
