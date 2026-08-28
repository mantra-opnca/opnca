# Cohort Morphometry (TNO-Morph) MCMC calibration/coverage assessment

`calibration_assessment.json` is the fixed-seed output of:

```bash
cargo run -p opnca-cli -- validate \
  --morphometry-simulation \
  --morphometry-simulation-cohort-size 48 \
  --morphometry-simulation-draws 500 \
  --morphometry-simulation-seed 20260828 \
  --morphometry-report validation/ml/morphometry/calibration_assessment.json
```

Unlike the other files in this directory (`*_morphometry_report.json`, produced by
`examples/evaluate_morphometry_datasets.rs` against real public PK datasets with no
known ground truth), this assessment is a **synthetic-ground-truth simulation**, in the
style of Phase 8's `opnca_validation::censoring` and Phase 9's
`opnca_validation::imputation` assessments: profiles are generated from a *known*
noiseless latent one- or two-peak Bateman (absorption/elimination) curve plus
independent multiplicative lognormal assay noise, `CohortShapeDictionary`/
`CohortShapeSampler` are run exactly as production does, and coverage is the fraction of
cases where the *known* truth (never the noisy observation) falls inside the produced
credible interval. See `crates/opnca-ml/src/morphometry/calibration.rs` for the exact
implementation and the `assumptions`/`coverage_definition` fields inside the JSON itself
for the full caveats.

The 8-scenario matrix crosses sample density (sparse: 6 points over 24h: dense: 13
points), assay CV (5% vs. 20%), and curve shape (monophasic vs. a biphasic curve with an
added delayed secondary bump). Point-level (dense within-support query grid) coverage is
assessed at three nominal probabilities (80/90/95%); exposure-metric (Cmax/Tmax/AUC-last)
coverage is assessed at 95% — the probability the production dataset-evaluation example
and R plotting script actually configure (see the note below).

## Results (seed 20260828, cohort=48, draws=500)

| Scenario | Assay CV | N samples | Point cov. @90% | Point cov. @95% | Cmax cov. @95% | Tmax cov. @95% | AUC-last cov. @95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse, monophasic | 5% | 6 | 94.2% | 97.9% | 87.5% | 64.6% | 72.9% |
| sparse, biphasic | 5% | 6 | 78.0% | 83.0% | 75.0% | 47.9% | 66.7% |
| sparse, monophasic | 20% | 6 | 52.1% | 57.7% | 54.2% | 27.1% | 68.8% |
| sparse, biphasic | 20% | 6 | 50.5% | 57.5% | 41.7% | 33.3% | 27.1% |
| dense, monophasic | 5% | 13 | 96.2% | 98.1% | 93.8% | 37.5% | 70.8% |
| dense, biphasic | 5% | 13 | 94.7% | 97.0% | 93.8% | 52.1% | 72.9% |
| dense, monophasic | 20% | 13 | 58.3% | 63.8% | 50.0% | 25.0% | 43.8% |
| dense, biphasic | 20% | 13 | 48.1% | 54.2% | 56.2% | 37.5% | 62.5% |

**This is not calibrated.** Following this project's own established practice (Phase 8:
"Post-selection asymptotic Wald coverage was poor throughout"; Phase 9: reported bias
honestly across mechanisms), the finding here is reported plainly rather than softened:

- At low assay noise (5% CV) with a simple monophasic curve, point-level coverage is
  close to nominal (94-98% against 90/95% targets). Under high assay noise (20% CV) or a
  more complex biphasic shape, point-level coverage collapses well below nominal — as low
  as ~48-58% at a stated 90-95% probability.
- Exposure-metric coverage is uniformly poor, in every scenario including the easiest
  (low-noise, monophasic, dense sampling). **Tmax coverage is the worst offender**
  (25-65% against a nominal 95%) in every single scenario — the posterior credible
  interval for time-to-peak is not trustworthy as stated anywhere in this matrix.
  Cmax and AUC-last coverage are better but still routinely well under 95% (as low as
  27-56%).
- There is no clear monotonic relationship between sample density and coverage for the
  exposure metrics — dense sampling helps point-level coverage but does not reliably fix
  exposure-metric undercoverage.

This directly contradicts the publication's prior claim
(`publication/chapters/05_empirical_results.qmd`, "Calibrated Credible Intervals") that
MCMC posterior draws "provide organic 90% credible envelopes ... (±5-8%)" — that claim
was never backed by a computed coverage number and has been corrected to cite this
assessment instead.

**A second, independent bug this assessment surfaced**: the publication claimed a "90%"
credible envelope, but the actual generating pipeline
(`examples/evaluate_morphometry_datasets.rs` and `scripts/generate_morphometry_artifacts.R`)
both configure `interval_probability: 0.95` — a real 90%-vs-95% mismatch between what was
claimed and what was actually produced, independent of whether the interval is well
calibrated. Both the code's actual configured value and the publication text now
consistently say 95%.

## Scope

This assessment isolates posterior-interval calibration itself: there is no
missingness, BLQ, or dosing/route heterogeneity in the synthetic profiles (those are
separately tested elsewhere). Ground truth is computed by fine-grid trapezoidal
integration/max-search on the known noiseless latent curve (`truth_grid_points: 4001`
by default), not from the noisy simulated observations an ad hoc pre-assessment check
had compared against.

`draws=500` and `cohort_size=48` are smaller than the production default
(`mcmc_draws: 1000` in `evaluate_morphometry_datasets.rs`) — chosen for tractability
across an 8-scenario sweep, the same precedent Phase 8 (256 replications) and Phase 9
(256 profiles) already established. The whole 8-scenario sweep runs in about two
seconds on the development machine; there is room to scale this up if a future session
wants tighter per-scenario confidence.
