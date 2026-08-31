# Cohort morphometry calibration assessment

`calibration_assessment.json` is a fixed-seed synthetic-ground-truth assessment of
the experimental cohort morphometry sampler:

```bash
cargo run -p opnca-cli -- validate \
  --morphometry-simulation \
  --morphometry-simulation-cohort-size 48 \
  --morphometry-simulation-draws 500 \
  --morphometry-simulation-seed 20260828 \
  --morphometry-report validation/ml/morphometry/calibration_assessment.json
```

Profiles are generated from known noiseless one- or two-peak Bateman curves with
multiplicative lognormal assay noise. Coverage is evaluated against those latent
curves, not against noisy observations. The eight scenarios cross sparse/dense
sampling, 5%/20% assay CV, and monophasic/biphasic shapes. Pointwise coverage is
measured at 80%, 90%, and 95%; Cmax, Tmax, and AUC-last coverage is measured at 95%.

The current sampler couples smoothness strength to assay noise, combines cohort and
subject-local feature evidence, applies the configured evidence threshold through a
smooth gate, and adapts proposal scale during burn-in. A prior baseline lacking those
mechanisms is retained in the comparison columns below.

## Results

| Scenario | Assay CV | Samples | Point 90% baseline → current | Point 95% baseline → current | Cmax 95% baseline → current | Tmax 95% baseline → current | AUC-last 95% baseline → current |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse, monophasic | 5% | 6 | 94.2% → 97.1% | 97.9% → 99.4% | 87.5% → 95.8% | 64.6% → 68.8% | 72.9% → 83.3% |
| sparse, biphasic | 5% | 6 | 78.0% → 79.5% | 83.0% → 85.1% | 75.0% → 85.4% | 47.9% → 54.2% | 66.7% → 83.3% |
| sparse, monophasic | 20% | 6 | 52.1% → 54.2% | 57.7% → 60.6% | 54.2% → 54.2% | 27.1% → 35.4% | 68.8% → 68.8% |
| sparse, biphasic | 20% | 6 | 50.5% → 52.7% | 57.5% → 61.1% | 41.7% → 43.8% | 33.3% → 33.3% | 27.1% → 39.6% |
| dense, monophasic | 5% | 13 | 96.2% → 98.7% | 98.1% → 99.5% | 93.8% → 100.0% | 37.5% → 47.9% | 70.8% → 79.2% |
| dense, biphasic | 5% | 13 | 94.7% → 98.1% | 97.0% → 99.2% | 93.8% → 95.8% | 52.1% → 62.5% | 72.9% → 79.2% |
| dense, monophasic | 20% | 13 | 58.3% → 62.0% | 63.8% → 69.6% | 50.0% → 58.3% | 25.0% → 39.6% | 43.8% → 43.8% |
| dense, biphasic | 20% | 13 | 48.1% → 52.4% | 54.2% → 59.9% | 56.2% → 58.3% | 37.5% → 45.8% | 62.5% → 64.6% |

The changes improved every pointwise cell in this fixed-seed comparison, but the
current intervals are not uniformly calibrated. Under 20% assay noise, pointwise
coverage remains well below nominal. Tmax is the weakest endpoint in every scenario,
with 33–69% coverage against a nominal 95%.

One structural limitation is that PCHIP interpolation gives zero tangent at local
extrema, compressing the distribution of peak location across height-only
perturbations. Addressing Tmax coverage likely requires peak time to become an explicit
latent quantity rather than another tuning change.

## Scope

- There is no missingness, BLQ, dosing, or route heterogeneity in this assessment.
- Ground truth uses a 4,001-point grid over the latent curve.
- The 48-profile cohorts and 500 draws are smaller than some dataset-evaluation runs.
- The public-dataset `*_morphometry_report.json` files have no known latent truth and
  therefore do not provide coverage evidence.
- The JSON `assumptions` and `coverage_definition` fields are authoritative for the
  simulation configuration.
