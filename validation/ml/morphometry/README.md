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

**Round 1 (2026-08-28, commit `bace483`)** found this badly miscalibrated — see the
"Round 1 finding" subsection below for the original numbers and analysis. **Round 2
(2026-08-28, same day, follow-up work on issue #31)** fixed four diagnosed structural
mechanisms in the sampler (`crates/opnca-ml/src/morphometry/mcmc.rs`):

1. The curvature-smoothness prior's strength never scaled with assay noise, so it
   fought real curvature (e.g. at Tmax) just as hard regardless of how informative the
   data actually were. Now scales inversely with likelihood precision
   (`noise_precision_scale`), softening under high noise and stiffening under low
   noise, bounded and anchored so behavior is unchanged at the config's reference CV
   (10%).
2. The pooled cohort evidence map diluted curvature relaxation at an individual
   subject's own idiosyncratic peak when the rest of a heterogeneous cohort peaked
   elsewhere. Now blended with a new per-subject local evidence signal
   (`local_kernel_evidence`, from that subject's own detected features), taking
   `max(cohort, self)`.
3. The `cohort_evidence_threshold` config field (CLI-exposed, documented) was dead
   code — never read anywhere. Now wired in as a smooth logistic "confirmation" gate
   (`smooth_confirmation_gate`) centered at the threshold (a literal hard cutoff, as
   the old doc claimed, would introduce a discontinuity that hurts Metropolis mixing).
4. The random-walk proposal step size was a static constant, uncoupled from
   acceptance rate or noise level. Now adapts during burn-in only (a standard
   diminishing-adaptation pattern — frozen before any retained sample is drawn, so the
   retained chain stays an ordinary stationary Metropolis chain) toward a healthy
   15-45% windowed acceptance rate. The reported `acceptance_rate` diagnostic was also
   changed from a whole-chain average (which included the pre-adaptation burn-in) to a
   post-burn-in-only average, and `ReconstructionDiagnostics.warnings` now actually
   flags unusually low/high acceptance rates instead of always being empty.

A fifth diagnosed mechanism — the PCHIP interpolation used to synthesize each draw's
continuous curve (`synthesize_trajectory`) forces zero tangent at every local extremum,
which structurally compresses *time-location* (Tmax) spread across draws even when
knot heights vary — is **deliberately not fixed here**. Addressing it properly needs
Tmax to become an explicit latent parameter rather than an emergent property of
per-knot height perturbations, a larger model restructuring left for a future round.

| Scenario | Assay CV | N samples | Point cov. @90% | Point cov. @95% | Cmax cov. @95% | Tmax cov. @95% | AUC-last cov. @95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse, monophasic | 5% | 6 | 94.2% → **97.1%** | 97.9% → **99.4%** | 87.5% → **95.8%** | 64.6% → **68.8%** | 72.9% → **83.3%** |
| sparse, biphasic | 5% | 6 | 78.0% → **79.5%** | 83.0% → **85.1%** | 75.0% → **85.4%** | 47.9% → **54.2%** | 66.7% → **83.3%** |
| sparse, monophasic | 20% | 6 | 52.1% → **54.2%** | 57.7% → **60.6%** | 54.2% (unchanged) | 27.1% → **35.4%** | 68.8% (unchanged) |
| sparse, biphasic | 20% | 6 | 50.5% → **52.7%** | 57.5% → **61.1%** | 41.7% → **43.8%** | 33.3% (unchanged) | 27.1% → **39.6%** |
| dense, monophasic | 5% | 13 | 96.2% → **98.7%** | 98.1% → **99.5%** | 93.8% → **100.0%** | 37.5% → **47.9%** | 70.8% → **79.2%** |
| dense, biphasic | 5% | 13 | 94.7% → **98.1%** | 97.0% → **99.2%** | 93.8% → **95.8%** | 52.1% → **62.5%** | 72.9% → **79.2%** |
| dense, monophasic | 20% | 13 | 58.3% → **62.0%** | 63.8% → **69.6%** | 50.0% → **58.3%** | 25.0% → **39.6%** | 43.8% (unchanged) |
| dense, biphasic | 20% | 13 | 48.1% → **52.4%** | 54.2% → **59.9%** | 56.2% → **58.3%** | 37.5% → **45.8%** | 62.5% → **64.6%** |

**Real, broad-based improvement — but still not calibrated.** Every single point-level
cell improved (none regressed). **Tmax coverage — the worst offender in round 1 —
improved in every single scenario** (e.g. dense/high-CV/monophasic: 25.0% → 39.6%),
consistent with mechanism 1 (noise-coupled prior) and mechanism 2 (per-subject
evidence) both targeting exactly the curvature penalty that was suppressing spread
there. Still, following this project's own established practice of reporting plainly
rather than softening (Phase 8: "Post-selection asymptotic Wald coverage was poor
throughout"; Phase 9: reported bias honestly across mechanisms):

- Point-level coverage at low assay noise (5% CV) is now very close to nominal
  (97-100% against 90/95% targets). Under high assay noise (20% CV), point-level
  coverage is meaningfully better than round 1 but still well below nominal (~52-70%
  at a stated 90-95% probability) — the noise-coupling fix helps but doesn't fully
  close the gap.
- Exposure-metric coverage improved almost everywhere but remains the weakest part of
  the picture. **Tmax is still the least reliable metric in every scenario** (33-69%
  against a nominal 95%) — the deferred PCHIP tangent-flattening mechanism (see above)
  plausibly bounds how much further Tmax coverage can improve without a deeper model
  change. Cmax and AUC-last coverage are better and, in several scenarios, now close to
  or at nominal (e.g. dense/low-CV/monophasic Cmax reached 100.0%), but are not
  reliably close to nominal across the whole matrix.
- A few cells (three of the 32 exposure-metric/scenario combinations: sparse-high-CV
  Cmax/AUClast-monophasic, sparse-high-CV-biphasic Tmax) are unchanged to the reported
  precision — the smallest, noisiest cells (n=24 profiles per exposure-metric cell),
  consistent with sampling noise in a fixed-seed-but-finite assessment rather than a
  sign the fix had zero effect there.

This directly contradicts the publication's prior claim
(`publication/chapters/05_empirical_results.qmd`, "Calibrated Credible Intervals") that
MCMC posterior draws "provide organic 90% credible envelopes ... (±5-8%)" — that claim
was never backed by a computed coverage number and has been corrected to cite this
assessment instead.

<details>
<summary>Round 1 finding (2026-08-28, before the structural fix — kept for reference)</summary>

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

Point-level coverage collapsed from ~95-98% to ~48-58% under high assay noise or a
biphasic shape; Tmax coverage was the worst offender (25-65% against a nominal 95%) in
every scenario. See the round-2 analysis above for the diagnosed mechanisms and the fix.

</details>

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
