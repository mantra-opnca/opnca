# Dose proportionality (power model) calibration/coverage assessment

**What this file is, and isn't.** This project distinguishes two kinds of check:
**implementation-equivalence validation** — a fixed input plus an independently
generated expected output from a standard external tool, checked with a
tolerance-documented differential test, which confirms opnca's *code* agrees with a
standard implementation — versus **statistical-property research** (this file): a
self-generated known-truth Monte Carlo simulation checking whether *the method* is a
well-calibrated estimator. This file is the latter. It cannot, by construction, catch
an implementation bug that is internally self-consistent, since it never runs an
independent codebase. For the former, see
[`../../comparators/dose_proportionality/`](../../comparators/dose_proportionality/),
which checks `fit_power_model` against R's `lm()` (OLS point estimate) and R's
`sandwich::vcovCL` plus an independent Python re-derivation (cluster-robust SE).

`calibration_assessment.json` is the fixed-seed output of `cargo run -p opnca-ml --example run_dose_proportionality_calibration --release`.

Synthetic-ground-truth simulation in the style of Phase 8/9's calibration assessments and this crate's own `morphometry::calibration`/`cqt::calibration` precedent: cohorts are generated from a *known* true power-model alpha/beta (or, for the lack-of-fit scenarios, a known Michaelis-Menten saturable curve), fit through the real production `fit_power_model`/`evaluate_dose_proportionality`/`test_power_model_lack_of_fit` path, and coverage/error rates are computed against the *known* truth. Seed 20260829, 1000 replications/scenario. See `crates/opnca-ml/src/dose_proportionality/calibration.rs` for the exact implementation and this report's own `assumptions` field for the full caveats.

## Proportionality scenarios: beta CI coverage and decision error rates

Reported honestly — no number below was adjusted after the fact. `declared_proportional_rate` is a **power** estimate (higher is better) when `true_beta_within_bounds=true`, and a **Type I error / false-positive-rate** estimate (lower is better) when `true_beta_within_bounds=false` — determined directly from each preset's bounds formula against the scenario's known true beta, not hand-labeled per scenario.

| Scenario | True beta | Beta CI coverage (nominal) | Strict: within bounds? | Strict declared-proportional rate | Liberal: within bounds? | Liberal declared-proportional rate |
|---|---:|---:|:---:|---:|:---:|---:|
| beta_exactly_one_low_variance_parallel | 1.000 | 89.1% (90%) | true | 99.9% | true | 100.0% |
| beta_exactly_one_low_variance_repeated_subject | 1.000 | 94.3% (90%) | true | 99.9% | true | 100.0% |
| beta_exactly_one_high_variance_parallel | 1.000 | 90.2% (90%) | true | 11.1% | true | 100.0% |
| beta_exactly_one_high_variance_repeated_subject | 1.000 | 96.5% (90%) | true | 17.8% | true | 100.0% |
| beta_just_outside_strict_low_variance_parallel | 1.150 | 89.4% (90%) | false | 0.0% | true | 100.0% |
| beta_just_outside_strict_low_variance_repeated_subject | 1.150 | 94.8% (90%) | false | 0.0% | true | 100.0% |
| beta_just_outside_strict_high_variance_parallel | 1.150 | 89.6% (90%) | false | 0.9% | true | 91.6% |
| beta_just_outside_strict_high_variance_repeated_subject | 1.150 | 96.4% (90%) | false | 0.0% | true | 96.1% |
| beta_clearly_outside_both_low_variance_parallel | 1.500 | 92.8% (90%) | false | 0.0% | false | 0.0% |
| beta_clearly_outside_both_low_variance_repeated_subject | 1.500 | 93.2% (90%) | false | 0.0% | false | 0.0% |
| beta_clearly_outside_both_high_variance_parallel | 1.500 | 90.0% (90%) | false | 0.0% | false | 0.0% |
| beta_clearly_outside_both_high_variance_repeated_subject | 1.500 | 96.5% (90%) | false | 0.0% | false | 0.0% |

## Lack-of-fit scenarios

`rejection_rate` is the fraction of replications where the pure-error F-test flagged evidence against log-log linearity (`adequate_fit=false`). For the power-law scenario this approximates the test's false-positive rate (should sit near the configured `lack_of_fit_alpha`); for the Michaelis-Menten scenario it approximates the test's power to detect genuine misspecification (higher is better).

| Scenario | Shape | Rejection rate | n | Undefined |
|---|---|---:|---:|---:|
| power_law_adequate | power_law | 5.1% | 1000 | 0 |
| michaelis_menten_misspecified | michaelis_menten | 100.0% | 1000 | 0 |

## Assumptions

- proportionality scenarios generate log-normal exposures from a known true power-model alpha/beta, with independent between-subject and residual log-scale noise; the 'repeated_subject' design shares one subject-level random effect across every dose that subject receives, the 'parallel' design draws an independent effect per unique subject
- declared_proportional_rate under strict/liberal bounds is a power estimate when the scenario's true beta genuinely falls inside that preset's acceptance region for the tested dose ratio (true_beta_within_bounds=true), and a Type I error / false-positive-rate estimate otherwise (true_beta_within_bounds=false) — determined directly from the bounds formula against the known true beta, not hand-labeled
- lack-of-fit scenarios use a fixed replicate design (n_per_dose subjects at each of 4 dose levels, no between-subject random effect) so the test's own replicate-structure requirement is always satisfiable; rejection_rate under the power-law scenario approximates the test's false-positive rate, under the Michaelis-Menten scenario it approximates the test's power to detect genuine misspecification
- the group_observations_by_dose helper this module uses (shared with curvature analysis and the lack-of-fit test itself) groups by exact IEEE-754 dose bit pattern; every scenario here uses a small fixed set of literal dose values shared across all replications, so grouping is always exact
- reported honestly per this project's established convention: no scenario was redesigned after the fact to make a disappointing number look better
