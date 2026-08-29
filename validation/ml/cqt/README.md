# C-QTc linear mixed-effects model calibration/coverage assessment

`calibration_assessment.json` is the fixed-seed output of `cargo run -p opnca-ml --example run_cqt_calibration --release`.

Synthetic-ground-truth simulation in the style of Phase 8's `opnca_validation::censoring` and Phase 9's `opnca_validation::imputation` assessments, and this crate's own `morphometry::calibration` precedent: cohorts are generated from a *known* true intercept/slope/variance-component random-intercept model, fit through the real production `fit_cqt_model`/`predict_delta_delta_qtc` path, and coverage/decision-accuracy are computed against the *known* truth (never the noisy simulated observations). Seed 20260829, 30 subjects/cohort, 1000 replications/scenario, nominal 95% CI (alpha=0.05), evaluated at cmax=100.

The 16-scenario matrix crosses sampling density (sparse: 3 concentration levels; dense: 6), between-subject variance (`sigma_between` 1.0 vs. 4.0), and true-effect regime (null; near-threshold, ~9.5ms at Cmax; clearly-safe, ~3ms; clearly-unsafe, ~20ms). See `crates/opnca-ml/src/cqt/calibration.rs` for the exact implementation and this report's own `assumptions`/`coverage_definition` fields for the full caveats — in particular, this assessment calibrates the base random-intercept-only model only; the random-slope EM path and the categorical-time-covariate path are not separately covered by a scenario-matrix sweep (documented follow-up gap; both have their own parameter-recovery unit tests instead).

## Results (seed 20260829, 30 subjects, 1000 replications/scenario)

Nominal CI coverage target: 95%. Reported honestly — no number below was adjusted after the fact.

| Scenario | True ΔΔQTc@Cmax (ms) | True label | CI coverage | Decision accuracy | Type I error | Power | Fit failures |
|---|---:|---|---:|---:|---:|---:|---:|
| sparse_low_var_null | 0.00 | negative (safe) | 90.5% | 100.0% | 0.0% | - | 0 |
| sparse_low_var_near_threshold | 9.50 | negative (safe) | 88.8% | 35.6% | 64.4% | - | 0 |
| sparse_low_var_clearly_safe | 3.00 | negative (safe) | 90.1% | 100.0% | 0.0% | - | 0 |
| sparse_low_var_clearly_unsafe | 20.00 | positive (unsafe) | 89.9% | 100.0% | - | 100.0% | 0 |
| sparse_high_var_null | 0.00 | negative (safe) | 89.7% | 100.0% | 0.0% | - | 0 |
| sparse_high_var_near_threshold | 9.50 | negative (safe) | 90.3% | 33.3% | 66.7% | - | 0 |
| sparse_high_var_clearly_safe | 3.00 | negative (safe) | 90.3% | 100.0% | 0.0% | - | 0 |
| sparse_high_var_clearly_unsafe | 20.00 | positive (unsafe) | 90.2% | 100.0% | - | 100.0% | 0 |
| dense_low_var_null | 0.00 | negative (safe) | 89.1% | 100.0% | 0.0% | - | 0 |
| dense_low_var_near_threshold | 9.50 | negative (safe) | 90.1% | 44.4% | 55.6% | - | 0 |
| dense_low_var_clearly_safe | 3.00 | negative (safe) | 90.3% | 100.0% | 0.0% | - | 0 |
| dense_low_var_clearly_unsafe | 20.00 | positive (unsafe) | 90.3% | 100.0% | - | 100.0% | 0 |
| dense_high_var_null | 0.00 | negative (safe) | 90.9% | 100.0% | 0.0% | - | 0 |
| dense_high_var_near_threshold | 9.50 | negative (safe) | 89.2% | 44.7% | 55.3% | - | 0 |
| dense_high_var_clearly_safe | 3.00 | negative (safe) | 90.5% | 100.0% | 0.0% | - | 0 |
| dense_high_var_clearly_unsafe | 20.00 | positive (unsafe) | 90.7% | 100.0% | - | 100.0% | 0 |

## Assumptions

- the generative process is exactly random-intercept-only (subject random intercepts b_i ~ N(0, sigma_between^2), independent residual noise ~ N(0, sigma_residual^2), delta_qtc = true_intercept + true_slope * concentration + b_i + noise), matching CqtModelConfig{random_slope: false, time_covariate: TimeCovariateMode::None} exactly — this isolates estimator/CI calibration from generative-model-adequacy questions, not a claim that real C-QTc data always follow this exact structure
- the random-slope EM path and the categorical-time-covariate path are NOT separately calibrated by this scenario-matrix sweep (documented follow-up gap); they have their own unit-test parameter-recovery checks in cqt/model.rs instead
- predictions use predict_delta_delta_qtc(.., include_intercept = false), the standard delta-delta convention: the true target is true_slope * cmax, not true_intercept + true_slope * cmax
- the nominal two-sided CI level is 95% (alpha = 0.05, so the CI itself uses a 2-tailed alpha of 0.05 per predict_cqt's own convention); well-calibrated scenarios should show ci_coverage_rate near that nominal level

## Coverage definition

empirical coverage: the fraction of replications (each an independently re-simulated cohort at the scenario's true parameters) whose ICH E14 confidence interval at Cmax covers the scenario's true mean ΔΔQTc; decision_accuracy/type_i_error_rate/power are computed from the same replications' ich_e14_negative flag against the scenario's true label
