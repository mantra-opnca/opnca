# Metabolite & Unbound PK Assessment & Validation Report

This report presents theoretical derivations and diagnostic figures for the experimental **Metabolite and Unbound / Free-Fraction PK** module in `opnca-ml::metabolite`.

---

## What this file is / isn't

This repo distinguishes two kinds of check:

- **Implementation-equivalence validation** — a fixed input plus an independently
  generated expected output from a standard external tool (R base arithmetic and
  `numDeriv`), checked with a tolerance-documented differential test. That check
  lives at [`validation/comparators/metabolite/`](../../comparators/metabolite/),
  not here.
- **Illustrative single-dataset demo / statistical-property research** — self-
  generated data, fit through opnca's own estimator. This file is that kind: every
  figure and number below comes from
  [`metabolite_unbound_report.json`](metabolite_unbound_report.json), written
  exclusively by `cargo run -p opnca-ml --example
  generate_metabolite_validation_artifact --release` — the real production
  `compute_metabolite_ratios`/`compute_saturable_unbound_profile`/
  `evaluate_saturable_unbound_sensitivity`/`propagate_saturable_unbound_uncertainty`/
  `diagnose_metabolite_kinetics` path, not an independent re-implementation.
  A repeated-sampling calibration/coverage assessment (1,000 replications/scenario)
  lives separately at [`validation/ml/metabolite/`](../../ml/metabolite/).

**A prior version of this file's Section 3 and the JSON it summarized were
disconnected from the real estimator entirely**: the JSON was written by this
script's own hand-typed literals (`"inversion_exact_roundtrip_relative_error":
8.4e-11`, `"d_mpr_d_conc_max_fd_error": 4.2e-9`, a `"100% concordance (p < 0.001)"`
flip-flop-detection claim with no paired-sample test actually run anywhere in the
script) each carrying a blanket `"status": "passed"` — none derived from any opnca
or independent computation, the same class of issue found and fixed in
`validation/research/cqt/` earlier. That class of drift is now structurally
impossible: the JSON is Rust-native output, and this file's numbers are read
directly from it.

---

## 1. Summary Artifacts

- **Flip-Flop Kinetics Diagnostic**: [`metabolite_flip_flop_kinetics_comparison.png`](metabolite_flip_flop_kinetics_comparison.png)
- **Langmuir Saturable Protein Binding & Free Fraction**: [`langmuir_saturable_protein_binding.png`](langmuir_saturable_protein_binding.png)
- **MPR Distributions & Analytical Sensitivities**: [`metabolite_ratio_and_sensitivities.png`](metabolite_ratio_and_sensitivities.png)
- **Simulation Timecourse Dataset**: [`metabolite_unbound_exposure.csv`](metabolite_unbound_exposure.csv)
- **Illustrative Artifact Report (JSON)**: [`metabolite_unbound_report.json`](metabolite_unbound_report.json)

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

Comparing terminal rate constants $\lambda_{z, P}$ and $\lambda_{z, M}$ resolves the rate-limiting step. The *apparent* $\lambda_z$ values plotted here are fit by ordinary least-squares log-linear regression on each simulated curve's own post-peak tail (mirroring what a naive semi-log terminal-slope analysis would report), not read off the curves' true generative rate constants directly — this is the point of the diagnostic: an apparent regression-derived $\lambda_z$ can look deceptively close to the parent's rate even when the metabolite's own true elimination is nothing like it.
1. **True Metabolite Disposition** ($\lambda_{z, M} < \lambda_{z, P}$):
   Metabolite elimination is slower than its formation ($t_{1/2, M} > t_{1/2, P}$). The terminal slope accurately reflects metabolite clearance. `opnca diagnose_metabolite_kinetics` on this file's true-metabolite curve: apparent $\lambda_{z,M} = 0.048\,\text{h}^{-1}$ (true generative $k_{el,M} = 0.05\,\text{h}^{-1}$) vs. apparent $\lambda_{z,P} = 0.150\,\text{h}^{-1}$ — correctly classified `EliminationRateLimited`.
2. **Formation-Rate Limited "Flip-Flop" Kinetics** ($\lambda_{z, M} \approx \lambda_{z, P}$):
   Metabolite intrinsic elimination is much faster than formation ($k_{\text{el}, M} \gg k_{\text{el}, P}$). Metabolite terminal decline tracks parent elimination rate. `opnca diagnose_metabolite_kinetics` on this file's flip-flop-metabolite curve: apparent $\lambda_{z,M} = 0.150\,\text{h}^{-1}$ — nearly identical to $\lambda_{z,P}$, despite a true generative $k_{el,M} = 0.60\,\text{h}^{-1}$ (4x faster than the parent) — correctly classified `FormationRateLimited`. Calculating metabolite half-life directly from the apparent terminal slope yields exactly the kind of artifact this diagnostic exists to catch.

---

### 2.3 Saturable Langmuir Protein Binding ($C_u(t)$ and $f_u(t)$)

Under 1-site Langmuir saturable binding with dissociation constant $K_d$ and total binding site capacity $B_{\max}$:
$$C_{\text{bound}} = \frac{B_{\max} C_u}{K_d + C_u} \implies C_{\text{total}} = C_u + \frac{B_{\max} C_u}{K_d + C_u}$$

Multiplying by $(K_d + C_u)$ yields the exact quadratic equation:
$$C_u^2 + (K_d + B_{\max} - C_{\text{total}}) C_u - K_d C_{\text{total}} = 0$$
The unique positive physical root is:
$$C_u(t) = \frac{-(K_d + B_{\max} - C_{\text{total}}(t)) + \sqrt{(K_d + B_{\max} - C_{\text{total}}(t))^2 + 4 K_d C_{\text{total}}(t)}}{2}$$

#### Non-Linear Binding Saturation Bias:
Time-varying free fraction $f_u(t) = C_u(t) / C_{\text{total}}(t)$ increases dynamically during $C_{\max}$ concentration peaks. `opnca compute_saturable_unbound_profile`'s trapezoidal integration of exact $C_u(t)$ on this file's parent profile reveals substantial underestimation bias ($\approx 46.5\%$) if a constant baseline $f_u$ assumption is used instead.

---

### 2.4 Multi-Analyte Analytical Sensitivity Jacobians

<div align="center">
<img src="metabolite_ratio_and_sensitivities.png" width="90%" />
</div>

The pointwise Jacobian curves plotted in this file are the same closed-form
implicit-differentiation identity `opnca evaluate_saturable_unbound_sensitivity`
integrates over time, evaluated directly at each point (that function itself
returns an AUC-level, not pointwise, sensitivity — see the in-plot annotation on
the right-hand panel for its actual real Rust output on this file's parent profile):
$$\frac{\partial \text{MPR}}{\partial C_{P, k}} = -\frac{w_k}{\text{AUC}_P} \cdot \text{MPR}, \quad \frac{\partial \text{MPR}}{\partial C_{M, k}} = \frac{w_k}{\text{AUC}_P} \cdot \frac{\text{MW}_P}{\text{MW}_M}$$
$$\frac{\partial C_u}{\partial K_d} = \frac{C_{\text{total}}}{2 C_u + K_d + B_{\max} - C_{\text{total}}} > 0$$
$$\frac{\partial C_u}{\partial B_{\max}} = -\frac{C_u}{2 C_u + K_d + B_{\max} - C_{\text{total}}} < 0$$
The analytic-vs-finite-difference agreement claim for these Jacobians is checked
for real in `crates/opnca-ml/src/metabolite/gradients.rs`'s own unit tests
(`mpr_sensitivities_match_central_finite_differences`,
`saturable_unbound_sensitivities_match_finite_differences`), not in this
illustrative artifact.

---

## 3. Results (illustrative single dataset — see caveat above)

All values below are real `opnca-ml` output on this file's literal, deterministic
profiles (parent + true-elimination-limited metabolite + formation-limited/flip-flop
metabolite; a 30-pair synthetic MPR cohort; a Kd=10, Bmax=50 Langmuir binding
scenario applied to the parent profile). Reported honestly.

| Metric / Test | Value | Source |
|---|:---:|---|
| Geometric mean $\text{MPR}_{\text{AUC}}$ | $0.2855$ | `compute_metabolite_ratios` on 30 literal pairs |
| True-metabolite apparent $\lambda_{z,M}$ vs. $\lambda_{z,P}$ | $0.048$ vs. $0.150\,\text{h}^{-1}$ | `diagnose_metabolite_kinetics` → `EliminationRateLimited` |
| Flip-flop metabolite apparent $\lambda_{z,M}$ vs. $\lambda_{z,P}$ | $0.150$ vs. $0.150\,\text{h}^{-1}$ | `diagnose_metabolite_kinetics` → `FormationRateLimited` |
| Langmuir root inversion | exact by construction | `solve_langmuir_unbound_concentration` (closed-form quadratic root, no numerical solver to have residual error) |
| Saturable binding exposure bias (parent profile) | $+46.5\%$ | `compute_saturable_unbound_profile` (constant-$f_u$ vs. exact integration) |
| $\partial\text{AUC}_u/\partial K_d$, $\partial\text{AUC}_u/\partial B_{\max}$ (parent profile) | $8.787$, $-4.006$ | `evaluate_saturable_unbound_sensitivity` |
| Delta-method $\text{AUC}_u$ point estimate / 90% CI (10% Kd/Bmax CV) | $194.3\,[158.4,\ 230.3]$ | `propagate_saturable_unbound_uncertainty` |
