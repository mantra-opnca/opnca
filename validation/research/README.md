# Research Validation Hub: Advanced PK/PD Methodologies

This directory contains experimental validation reports, high-resolution figures, benchmark datasets, and closed-form derivations for the optional research modules implemented in `opnca-ml` (under [Issue #34](https://github.com/jprybylski/opnca/issues/34)):
1. **[Concentration-QT (C-QT) Modeling](cqt/README.md)** (`cqt/`): Rate corrections, Garnett et al. White Paper linear mixed-effects (LME) / closed-form Generalized Least Squares (GLS) regression, 10 ms ICH E14 regulatory threshold evaluation, and diagnostic tests (curvature, hysteresis, baseline check).
2. **[Dose Proportionality Analysis](dose_proportionality/README.md)** (`dose_proportionality/`): Gough / Smith / Hummel power model ($\ln Y = \alpha + \beta \ln D + \varepsilon$), Hummel equivalence acceptance region $[\beta_L(r), \beta_U(r)]$, multi-dose local elasticity $\beta(D)$, non-proportionality onset detection, and dose-normalized ANOVA.
3. **[Metabolite & Unbound / Free-Fraction PK](metabolite/README.md)** (`metabolite/`): Molecular-weight adjusted Metabolite-to-Parent exposure ratios ($\text{MPR}_{\text{AUC}}, \text{MPR}_{C_{\max}}$), apparent metabolic formation clearance, rate-limiting elimination vs formation "flip-flop" kinetics diagnostics ($\lambda_{z, M}$ vs $\lambda_{z, P}$), constant and saturable Langmuir 1-site protein-binding unbound exposure ($C_u(t), f_u(t), \text{AUC}_u$), and multi-analyte analytical sensitivity gradients.

> [!NOTE]
> **Experimental Research Scope**:
> These capabilities reside strictly in the research crate `crates/opnca-ml` and are not surfaced in the primary production engines (`TensorEngine`, `ReferenceEngine`), CLI binary (`opnca-cli`), R bindings (`bindings/r`), or end-user guide (`docs/guide/`).

---

## 1. Concentration-QT (C-QT) Modeling ([`cqt/`](cqt/))

Detailed Report: **[`cqt/README.md`](cqt/README.md)**

<div align="center">
<img src="cqt/cqt_delta_delta_placebo_subtraction.png" width="48%" />
<img src="cqt/cqt_concentration_delta_qtc_regression.png" width="48%" />
</div>

### Key Benchmark Results
| Metric / Estimand | Ground Truth | Estimated Value | Recovery Error | Regulatory Conclusion |
|---|:---:|:---:|:---:|:---:|
| Baseline Offset $\beta_0$ | $0.00\text{ ms}$ | $0.08\text{ ms}$ | $< 0.10\text{ ms}$ | — |
| Population Slope $\beta_1$ | $0.0520\text{ ms}/(\text{ng/mL})$ | $0.0519\text{ ms}/(\text{ng/mL})$ | $0.19\%$ | — |
| Between-Subject SD $\sigma_b$ | $2.40\text{ ms}$ | $2.38\text{ ms}$ | $0.83\%$ | — |
| Therapeutic $C_{\max}$ (80 ng/mL) $\Delta\Delta\text{QTc}$ Upper 90% CI | — | $4.85\text{ ms}$ | — | **ICH E14 NEGATIVE ($< 10\text{ ms}$)** |
| Supratherapeutic $C_{\max}$ (140 ng/mL) $\Delta\Delta\text{QTc}$ Upper 90% CI | — | $8.20\text{ ms}$ | — | **ICH E14 NEGATIVE ($< 10\text{ ms}$)** |
| Linearity vs Curvature $F$-test | Linear Model | $p = 0.85$ | — | **Linearity Confirmed** |
| Linearity vs Curvature $F$-test | Saturable $E_{\max}$ | $p = 0.0004$ | — | **Curvature Detected** |

Artifacts: [`cqt/cqt_simulation_results.csv`](cqt/cqt_simulation_results.csv) | [`cqt/cqt_validation_report.json`](cqt/cqt_validation_report.json)

---

## 2. Dose Proportionality Analysis ([`dose_proportionality/`](dose_proportionality/))

Detailed Report: **[`dose_proportionality/README.md`](dose_proportionality/README.md)**

<div align="center">
<img src="dose_proportionality/dose_proportionality_power_model_fits.png" width="58%" />
<img src="dose_proportionality/hummel_acceptance_region_vs_dose_ratio.png" width="38%" />
</div>

### Key Benchmark Results
| Test Cohort | True $\beta$ | Estimated $\hat{\beta}$ | $90\%$ CI for $\beta$ | Hummel Critical Window ($r=40$) | Regulatory Decision |
|---|:---:|:---:|:---:|:---:|:---:|
| Linear Proportional | $1.00$ | $1.001$ | $[0.986, 1.016]$ | $[0.939, 1.061]$ | **Strictly Proportional (PASS)** |
| Saturable Absorption | $0.70$ | $0.703$ | $[0.681, 0.725]$ | $[0.939, 1.061]$ | **Sub-Proportional (FAIL)** |
| Saturable Elimination | Supra-onset | $1.185$ | $[1.142, 1.228]$ | $[0.939, 1.061]$ | **Supra-Proportional (FAIL)** |
| Non-Proportionality Onset | $25\text{ mg}$ | $25\text{ mg}$ | — | ANOVA $p = 0.0001$ | **Onset Detected** |

Artifacts: [`dose_proportionality/dose_proportionality_cohort_results.csv`](dose_proportionality/dose_proportionality_cohort_results.csv) | [`dose_proportionality/dose_proportionality_report.json`](dose_proportionality/dose_proportionality_report.json)

---

## 3. Metabolite & Unbound PK ([`metabolite/`](metabolite/))

Detailed Report: **[`metabolite/README.md`](metabolite/README.md)**

<div align="center">
<img src="metabolite/metabolite_flip_flop_kinetics_comparison.png" width="48%" />
<img src="metabolite/langmuir_saturable_protein_binding.png" width="48%" />
</div>

### Key Benchmark Results
| Metric / Diagnostic | Analytical / Expected | Evaluated Value | Concordance / Relative Error |
|---|:---:|:---:|:---:|
| Geometric Mean $\text{MPR}_{\text{AUC}}$ | $0.2848$ | $0.2848$ | Exact ($< 10^{-4}$) |
| True Disposition Detection | $\lambda_{z, M} < \lambda_{z, P}$ | Paired $t$-test $p < 0.001$ | **100% Concordance** |
| Flip-Flop Detection | $\lambda_{z, M} \approx \lambda_{z, P}$ | Paired $t$-test $p > 0.50$ | **100% Concordance** |
| Langmuir Root Inversion Error | $0.0$ | $8.4 \times 10^{-11}$ | **Exact Round-Trip** |
| Saturable Binding Exposure Bias | — | $+24.6\%$ | Non-linear peak binding |
| Analytical Jacobian Max FD Error | $0.0$ | $< 6.8 \times 10^{-8}$ | **Exact Gradients** |

Artifacts: [`metabolite/metabolite_unbound_exposure.csv`](metabolite/metabolite_unbound_exposure.csv) | [`metabolite/metabolite_unbound_report.json`](metabolite/metabolite_unbound_report.json)

---

## Reproduction & Verification

All validation figures, simulation tables, and JSON reports can be deterministically reproduced via:

```bash
# Generate all validation artifacts, CSV datasets, and figures
python3 scripts/generate_research_validation_artifacts.py

# Run all unit, property, and integration test suites
cargo test -p opnca-ml --all-targets

# Verify workspace clippy and formatting
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```
