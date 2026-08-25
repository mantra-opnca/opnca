# Phase 8 assay-censoring assessment

`phase8_assessment.json` is the fixed-seed output of:

```bash
cargo run -p opnca-cli -- validate \
  --censoring-simulation \
  --simulation-replicates 256 \
  --simulation-seed 20260824 \
  --censoring-report validation/censoring/phase8_assessment.json
```

The simulation uses nine samples two hours apart, true lambda-z 0.25/h, independent
normal log-concentration residuals with sigma 0.20, a correctly specified
monoexponential decline, and fixed known LLOQs. It has no non-assay missingness,
within-profile residual correlation, or model misspecification. OLS uses the highest
adjusted-R² quantifiable suffix from the same bounded prescreen; censored MLE selects
among the top four prescreened suffixes by BIC.

| LLOQ | Censored | OLS bias | OLS RMSE | OLS 95% Wald coverage | MLE bias | MLE RMSE | MLE 95% Wald coverage | MLE selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0% | 0.00741 | 0.04157 | 68.4% | 0.00802 | 0.04728 | 55.1% | 100.0% |
| 1.5 | 6.6% | -0.00313 | 0.04236 | 63.7% | 0.00567 | 0.04301 | 59.0% | 100.0% |
| 3.0 | 21.2% | -0.00277 | 0.04847 | 60.9% | 0.00019 | 0.05695 | 46.1% | 100.0% |
| 6.0 | 36.7% | -0.00535 | 0.05219 | 66.0% | -0.00026 | 0.05306 | 51.8% | 99.6% |
| 12.0 | 52.5% | -0.01683 | 0.06192 | 75.1% | -0.00580 | 0.05878 | 64.7% | 94.1% |

Coverage is conditional on a finite positive variance estimate. OLS uses its ordinary
regression variance; censored MLE uses the inverse finite-difference observed
information for intercept, slope, and log sigma on the selected suffix. Neither
interval accounts for suffix prescreening/selection, and the poor measured coverage
must not be presented as calibrated inferential performance. The assessment supports
only the narrower finding that censored fitting reduced bias and slightly reduced RMSE
at the highest censoring level, with a lower selection rate; it does not establish
uniform superiority.

Per LLOQ scenario, work is `O(NT)` for centered OLS moments, `O(NTK)` for bounded
top-K retention when K varies, and `O(NKTI)` for tiled censored fitting. Candidate
tiling bounds the live working set but does not change arithmetic order.

`terminal_blq.csv` and `phase8.toml` are a small executable presentation fixture:

```bash
cargo run -p opnca-cli -- calculate \
  --input validation/censoring/terminal_blq.csv \
  --lloq-col LLOQ \
  --blq-col BLQ \
  --config validation/censoring/phase8.toml \
  --metrics lambda_z,half_life,aucinf_obs \
  --output model-assisted.json
```

The result contains distinct `observed_only` and `model_assisted` rows. Assisted rows
carry `model_assisted_estimate` and `blq_censored_likelihood` plus the full fitted-model
and optimizer provenance.
