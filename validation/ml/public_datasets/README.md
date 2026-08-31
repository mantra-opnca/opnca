# Public PK datasets for opnca-ml validation

This directory holds reproducible R-package extractions and normalized, long-form
`opnca` inputs for four public pharmacokinetic datasets. The source values are
preserved beside the normalized inputs; no concentrations are imputed, resampled, or
reconstructed.

Regenerate everything with package versions recorded in [`manifest.json`](manifest.json):

```sh
Rscript scripts/extract_opnca_ml_public_datasets.R validation/ml/public_datasets
```

`npde` may need to be installed separately. The extraction used `npde` 3.5,
`nlmixr2data` 2.0.10, `nlme` 3.1-169, and R 4.6.1. The CSVs are derived from the
named package datasets; consult the recorded package licenses and upstream citations
before redistributing them independently of this validation context.

## Files and readiness

| Dataset | Normalization | Current use | Clean ML Evaluation |
|---|---|---|---|
| `warfarin/` | Oral route, package dose amount, covariates retained | Observed NCA and single-dose oral ML validation | Evaluated ($N=32$, log-RMSE: 0.770, $C_{\text{max}}$ ratio: 0.912, $\text{AUC}_{\text{last}}$ ratio: 1.060, $\text{AUC}_\infty$ ratio: 1.475) |
| `mavoglurant/` | `ID` + `OCC` IV-infusion profiles; dose events joined; infusion duration retained | Observed NCA and IV infusion ML validation | Evaluated ($N=198$, log-RMSE: 0.654, $C_{\text{max}}$ ratio: 0.537, $\text{AUC}_{\text{last}}$ ratio: 1.127, $\text{AUC}_\infty$ ratio: 1.042) |
| `cefamandole/` | Minutes converted to hours; 15 mg/kg IV dose retained | Observed NCA and IV bolus ML validation | Evaluated ($N=6$, log-RMSE: 0.319, $C_{\text{max}}$ ratio: 0.646, $\text{AUC}_{\text{last}}$ ratio: 0.990, $\text{AUC}_\infty$ ratio: 0.983) |
| `indometh/` | IV route retained; unknown dose represented by an explicit zero sentinel | Observed NCA and IV bolus ML validation | Evaluated ($N=6$, log-RMSE: 0.118, $C_{\text{max}}$ ratio: 0.940, $\text{AUC}_{\text{last}}$ ratio: 0.990, $\text{AUC}_\infty$ ratio: 1.076) |

Each dataset has a verbatim `source.csv` (or `source_events.csv` for mavoglurant), an
`opnca_input.csv`, and observed-only NCA outputs produced independently by the tensor
and rolling reference engines. Some directories also retain reconstruction-evaluation
tables from separate experiments. The observed NCA reproduction command deliberately
requests only dose-independent metrics:

```sh
cargo run -p opnca-cli -- calculate \
  --input validation/ml/public_datasets/warfarin/opnca_input.csv \
  --metrics cmax,tmax,clast,tlast,auclast,aumclast,lambda_z,half_life,aucinf_obs \
  --output validation/ml/public_datasets/warfarin/nca_results.csv \
  --format csv
```

The same command was run for all four directories and repeated with `--engine
reference`. Reproduce both runs and their numerical comparison with:

```sh
cargo build -p opnca-cli
Rscript scripts/run_opnca_ml_public_validation.R \
  validation/ml/public_datasets target/debug/opnca
```

The machine-readable outcome of that observed-data check is
[`validation_summary.json`](validation_summary.json). It is an ingestion and
observed-NCA smoke test, not a reconstruction-performance report. Reconstruction
tables and plots elsewhere in these directories came from separate experimental runs;
no trained checkpoint is committed, so the extraction/check script alone cannot
regenerate those inference results.

The current generic CSV loader assigns default unit metadata instead of consuming
source-unit columns. Consequently, the NCA values are on each source dataset's numeric
scale, but the `unit` field in the generated result CSVs is not source-aware. The
source units in `manifest.json` and the normalization notes above are authoritative.

## Important qualifications

- `npde::warfarin`: `npde` 3.5 contains 247 observations across 32 subjects, while
  its help page still says 251. The extracted object—not the stale documented count—is
  retained. Sampling is unequal and reaches 120 hours; weight, age, and sex are kept.
- `nlmixr2data::mavoglurant`: the distributed 2,678-row object has 120 subjects, 198
  `ID`/`OCC` profiles, 198 dose events, and 2,427 usable concentration records. Every
  dose has a positive infusion rate. The
  [public nlmixr2 PBPK vignette](https://github.com/nlmixr2/nlmixr2/blob/main/vignettes/mavoglurant.Rmd)
  doses the venous-blood compartment and labels concentrations as ng/mL. This object
  is therefore treated as the 120-subject IV disposition dataset, not the separate
  pooled oral IR/MR food-effect dataset described in the associated publication.
  Food condition is not applicable to these IV infusions; formulation is not encoded
  and is treated as constant within this validation dataset. The PBPK model's broader
  information requirements are met mostly by weight-derived physiological equations
  and fixed model assumptions, rather than additional formulation fields on each row.
- `nlme::Cefamandole`: all six subjects have 14 samples. Concentration units of
  mcg/mL are numerically identical to mg/L. Because weights are absent, the documented
  15 mg/kg dose is not converted to a total amount.
- `datasets::Indometh`: the R object documents an IV injection but supplies no dose.
  `DOSE=0` exists only because the current CSV boundary requires a numeric field. It
  must never be used for clearance, volume, or dose-normalized metrics.

The complete machine-readable audit, checksums, row counts, blockers, and package
license metadata are in [`manifest.json`](manifest.json).
