# Phase 9 multiple-imputation assessment

`phase9_assessment.json` is the fixed-seed output of:

```bash
cargo run -p opnca-cli -- validate \
  --imputation-simulation \
  --imputation-simulation-profiles 256 \
  --imputation-simulation-replicates 32 \
  --imputation-simulation-seed 20260824 \
  --imputation-report validation/imputation/phase9_assessment.json
```

The simulation compares individual actual-time linear AUC-last with a conventional
observed-only bridge analysis and occasion-lognormal multiple imputation. It retains
32 imputation draws and three log-scale missing-value sensitivity shifts (`-0.5`, `0`,
`0.5`) as explicit axes. The same counter-addressed standard-normal draw is used for a
cell across shifts, so differences are sensitivity contrasts rather than RNG noise.

| Mechanism | Missing | Shift | MI bias | MI RMSE | Between-dispersion coverage |
|---|---:|---:|---:|---:|---:|
| Gaussian MAR | 20.3% | -0.5 | -25.46 | 38.48 | 33.2% |
| Gaussian MAR | 20.3% | 0.0 | -0.52 | 16.70 | 93.8% |
| Gaussian MAR | 20.3% | 0.5 | 40.61 | 56.90 | 48.0% |
| Heavy-tail MAR | 19.7% | -0.5 | -23.91 | 37.03 | 52.7% |
| Heavy-tail MAR | 19.7% | 0.0 | 0.37 | 19.10 | 95.3% |
| Heavy-tail MAR | 19.7% | 0.5 | 40.41 | 58.12 | 80.9% |
| Low-concentration MNAR | 30.3% | -0.5 | -25.83 | 36.23 | 42.2% |
| Low-concentration MNAR | 30.3% | 0.0 | 13.15 | 28.56 | 88.3% |
| Low-concentration MNAR | 30.3% | 0.5 | 77.43 | 98.06 | 33.2% |

The zero-shift model is nearly unbiased in the Gaussian-MAR and heavy-tail-MAR cases,
but it remains positively biased under outcome-dependent MNAR missingness. A negative
shift changes that conclusion materially, illustrating sensitivity rather than
identifying the missing values. These cases do not establish robustness to every
covariance, schedule, or missingness misspecification.

Coverage uses `mean +/- 1.96 sqrt((1 + 1/R) B)`, where `B` is only the observed
between-imputation variance. No complete-data within-imputation variance exists for
these NCA outputs, so this is not a full Rubin variance and the measured values are a
diagnostic, not calibrated inferential coverage.

The logical completed-data shape is `[profile, sensitivity, replicate, time]`.
Replicate tiles are flattened to one whole-batch engine call and pooled online.
Counter-addressed draws make the result independent of tile width/order. Live
completed-data memory is `O(N T D R_tile)`, while arithmetic remains `O(N T D R)` plus
metric work. Phase 8's terminal-candidate fitting independently remains bounded by its
candidate tile, so selecting both mechanisms never requires a full candidate-by-
replicate-by-time materialization.

`occasion_missing.csv` and `phase9.toml` are an executable CLI/R fixture:

```bash
cargo run -p opnca-cli -- calculate \
  --input validation/imputation/occasion_missing.csv \
  --nominal-time-col NOMINAL_TIME \
  --missing-col MISSING \
  --config validation/imputation/phase9.toml \
  --metrics cmax,auclast,lambda_z,half_life \
  --output multiple-imputation.json
```

Each requested metric has one `observed_only` row and one explicitly labeled
`multiple_imputation` row per sensitivity shift. The latter records seed, replicate
and tile counts, shift, modified-cell counts, fit status, and transparent uncertainty
provenance.
