# Metabolite/Unbound calibration/coverage assessment

**What this file is, and isn't.** This project distinguishes two kinds of check:
**implementation-equivalence validation** — a fixed input plus an independently
generated expected output from a standard external tool, checked with a
tolerance-documented differential test, which confirms opnca's *code* agrees with a
standard implementation — versus **statistical-property research** (this file): a
self-generated known-truth Monte Carlo simulation checking whether *the method* is a
well-calibrated estimator. This file is the latter. It cannot, by construction, catch
an implementation bug that is internally self-consistent, since it never runs an
independent codebase. For the former, see
[`../../comparators/metabolite/`](../../comparators/metabolite/), which checks
`compute_metabolite_ratios`/`compute_constant_unbound_exposure_with_uncertainty`/
`propagate_saturable_unbound_uncertainty` against independent R hand-arithmetic and
`numDeriv` numerical differentiation.

`calibration_assessment.json` is the fixed-seed output of `cargo run -p opnca-ml --example run_metabolite_calibration --release`.

Synthetic-ground-truth simulation in the style of Phase 8's `opnca_validation::censoring`, Phase 9's `opnca_validation::imputation`, and this crate's own `morphometry::calibration`/`cqt::calibration` precedent: data are generated from *known* true parameters, evaluated through the real production estimators (`compute_metabolite_ratios`, `evaluate_mist_disproportionate_metabolite`, `compute_constant_unbound_exposure_with_uncertainty`, `propagate_saturable_unbound_uncertainty`), and bias/coverage/error rates are reported against the known truth — honestly, whatever the number turns out to be. Seed 20260829, 1000 replications/scenario. See `crates/opnca-ml/src/metabolite/calibration.rs` for the exact implementation and this report's own `assumptions` field for full caveats.

## 1. Metabolite-to-parent ratio (MPR) and ICH M3(R2)/FDA-MIST disproportionate-metabolite flag

| Scenario | True MPR | True fraction | True disproportionate | MPR bias | MPR CI coverage | MIST decision error rate |
|---|---:|---:|---|---:|---:|---:|
| small_low_cv_clearly_below | 0.030 | 0.029 | no | -0.0000 | 89.8% | 0.0% |
| small_low_cv_just_below | 0.090 | 0.083 | no | +0.0002 | 91.0% | 0.0% |
| small_low_cv_just_above | 0.130 | 0.115 | yes | -0.0003 | 90.2% | 0.1% |
| small_low_cv_clearly_above | 0.300 | 0.231 | yes | -0.0001 | 88.8% | 0.0% |
| small_high_cv_clearly_below | 0.030 | 0.029 | no | +0.0005 | 91.2% | 0.0% |
| small_high_cv_just_below | 0.090 | 0.083 | no | +0.0015 | 89.7% | 23.9% |
| small_high_cv_just_above | 0.130 | 0.115 | yes | +0.0025 | 91.6% | 6.5% |
| small_high_cv_clearly_above | 0.300 | 0.231 | yes | +0.0041 | 90.9% | 0.0% |
| large_low_cv_clearly_below | 0.030 | 0.029 | no | +0.0000 | 91.5% | 0.0% |
| large_low_cv_just_below | 0.090 | 0.083 | no | +0.0001 | 89.9% | 0.0% |
| large_low_cv_just_above | 0.130 | 0.115 | yes | +0.0001 | 90.4% | 0.0% |
| large_low_cv_clearly_above | 0.300 | 0.231 | yes | -0.0002 | 89.5% | 0.0% |
| large_high_cv_clearly_below | 0.030 | 0.029 | no | +0.0001 | 89.9% | 0.0% |
| large_high_cv_just_below | 0.090 | 0.083 | no | +0.0004 | 89.5% | 11.1% |
| large_high_cv_just_above | 0.130 | 0.115 | yes | +0.0007 | 90.8% | 0.1% |
| large_high_cv_clearly_above | 0.300 | 0.231 | yes | -0.0005 | 91.4% | 0.0% |

## 2a. Linear (constant) fu unbound exposure

| Scenario | AUC_u bias | AUC_u CI coverage |
|---|---:|---:|
| low_cv_few_replicates | +0.0101 | 90.4% |
| low_cv_many_replicates | +0.0014 | 90.3% |
| high_cv_few_replicates | -0.0075 | 90.9% |
| high_cv_many_replicates | +0.0031 | 91.7% |

## 2b. Saturable (Langmuir Kd/Bmax) unbound exposure

| Scenario | AUC_u bias | AUC_u CI coverage |
|---|---:|---:|
| moderate_kd_bmax_precision | +0.0242 | 89.0% |
| poor_kd_bmax_precision | +2.2516 | 86.9% |

## 2c. Saturable-binding misspecification: naive Cmax-representative constant fu vs. full saturable integration

Across 1000 randomized one-compartment Bateman profiles under one fixed, meaningfully saturating Langmuir binding relationship (Kd=10, Bmax=50), approximating unbound exposure with a single fu measured at Cmax (a common real-world simplification) produced a mean bias of **+24.02%** in AUC_u relative to full saturable integration truth (range 5.91% to 39.66%).

## Assumptions

- MPR/MIST calibration assumes equal parent/metabolite molecular weight (so the molecular-weight-adjusted MPR reduces to the raw AUC ratio) and per-subject lognormal noise around a known true population MPR; the MIST decision is evaluated against arithmetic-mean estimated cohort-level steady-state AUCs, representing what a real CSR would report as population exposure.
- Linear-fu calibration holds total AUC/Cmax at known fixed constants and only simulates fu measurement replicate noise, since compute_constant_unbound_exposure_with_uncertainty propagates fu's uncertainty specifically, not total-exposure NCA uncertainty.
- Saturable-binding calibration simulates noisy Kd/Bmax point estimates (as an analyst would obtain from their own binding assay) around known true values, and checks whether propagate_saturable_unbound_uncertainty's delta-method CI covers the AUC_u computed from the true (not noisy) Kd/Bmax on the same concentration profile.
- The saturable-misspecification assessment is a bias demonstration, not a coverage check: it quantifies how far a naive Cmax-representative constant-fu approximation drifts from full saturable integration truth, across randomized one-compartment Bateman profile shapes under one fixed, meaningfully saturating Kd/Bmax.

