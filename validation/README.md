# Validation

The validation tree stores reproducible evidence for the production NCA engines and
the optional research modules. A passing comparison establishes only the property
named by that comparison; it is not a blanket validation claim.

## Evidence categories

| Location | Purpose |
|---|---|
| `analytical/` | Exact-answer fixtures derived from closed-form concentration-time profiles. |
| `randomized/` | Locator for tensor/reference property tests implemented in `crates/opnca-validation/tests/`. |
| `pknca-fixtures/` | Versioned scientific-comparator fixtures generated independently from PKNCA. |
| `comparators/` | Fixed-input implementation-equivalence checks against independent R or Python calculations. |
| `censoring/` | Fixed-seed assay-censoring assessment and executable example. |
| `imputation/` | Fixed-seed missing-data sensitivity assessment and executable example. |
| `statistical/` | Bioequivalence and outlier simulation evidence. |
| `ml/` | Calibration, dataset, reconstruction, morphometry, and FIM evidence for `opnca-ml`. |
| `research/` | Illustrative deterministic reports for experimental clinical-pharmacology modules. |
| `reports/` | Outputs produced by the reproducibility and benchmark commands. |

Three distinctions matter when reading these files:

1. Analytical and implementation-equivalence checks ask whether an implementation
   reproduces a known result or an independent implementation.
2. Calibration studies repeatedly simulate from known truth and measure bias,
   coverage, error rates, or model-selection behavior.
3. Illustrative research reports exercise a method on a fixed dataset. They are useful
   examples but do not estimate repeated-sampling performance or establish external
   implementation equivalence.

PKNCA fixtures are scientific correctness comparators, not performance baselines.
PKNCA source is not vendored because of its AGPL-3 license.

## Reproduction

Run the principal checked-in workflow from the repository root:

```bash
./reproducibility/reproduce_all.sh
```

Individual directories document narrower commands and any R package requirements.
The Rust test suite covers the analytical fixtures and differential comparisons:

```bash
cargo test --workspace
```

Machine-readable JSON and CSV files are the source for reported numbers. Where a
README is generated from a report, its generator is named in the README and should be
edited instead of hand-editing the rendered values.
