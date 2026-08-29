# Dose proportionality implementation-equivalence validation

Unlike [`../../ml/dose_proportionality/`](../../ml/dose_proportionality/) (a
self-simulation calibration/coverage study), this directory is a real
implementation-equivalence check: fixed, literal, non-random datasets are fit
independently by standard external tools and the results are compared directly
against `opnca_ml::dose_proportionality::fit_power_model`
(`crates/opnca-ml/tests/dose_proportionality_comparator_equivalence.rs`).

Two scenarios, mirroring `fit_power_model`'s own two internal branches
(`crates/opnca-ml/src/dose_proportionality/power_model.rs`):

- **Parallel-group (plain OLS)**: 24 subjects, one observation per subject at one of
  four doses (10/25/50/100). Fit via base R `lm(log(metric) ~ log(dose))`
  (`generate_dose_proportionality_comparator.R`). Point estimate and SE agree with
  opnca to better than `1e-6` relative — the expected result, since OLS is OLS on
  both sides.
- **Repeated-subject (cluster-robust sandwich SE)**: 6 subjects, each dosed at all
  four levels. The point estimate (β=0.9510) again agrees with R's `lm()` to
  `1e-6`. The interesting part is the SE: opnca's cluster-robust branch computes an
  uncorrected (CR0, no small-sample multiplier) Liang-Zeger sandwich, **floored at
  the naive homoskedastic-OLS SE**
  (`cluster_var.max(naive_var)` in `power_model.rs`). Checked against **two
  independent sources**: R's `sandwich::vcovCL(type="HC0", cadjust=FALSE)` (the
  documented uncorrected-sandwich combination — verified by hand against the raw
  Cameron-Gelbach-Miller matrix formula, which reproduces `vcovCL`'s number exactly)
  and a from-scratch Python re-derivation of the same formula
  (`generate_dose_proportionality_cluster_robust_comparator.py`, no `statsmodels` —
  confirmed unavailable in this environment). Both agree with each other to `1e-6`.

**A real, honest finding, not a bug**: on this fixed repeated-subject dataset, the
naive-OLS floor actually binds — the raw cluster sandwich SE (0.004128) is *smaller*
than the naive SE (0.010729), so opnca's reported `se_beta` equals the naive value,
not the sandwich value. This was investigated, not assumed: a per-subject effect that
is roughly constant across that subject's own dose levels is nearly orthogonal to the
slope score in a balanced repeated-measures design (the within-cluster deviations
`x_i - mean_x` sum to nearly zero across a subject's own fixed dose set), so clustering
can legitimately *shrink*, not inflate, the slope's SE relative to naive OLS here. The
Rust test (`repeated_subject_scenario_se_matches_the_floored_sandwich_formula_from_two_independent_sources`)
checks opnca's `se_beta` against `max(sandwich_se, naive_se)` — the whole documented
formula, floor included — not the raw sandwich value alone, and separately asserts
that the floor is indeed what's active on this fixture (so a future change to the
fixture that stops triggering the floor would fail loudly rather than silently testing
something else).

Regenerate with `Rscript generate_dose_proportionality_comparator.R` (needs the
`sandwich` package — `install.packages("sandwich")`) and
`python3 generate_dose_proportionality_cluster_robust_comparator.py` (both
deterministic, no seed needed — every input value is literal), then
`cargo test -p opnca-ml --test dose_proportionality_comparator_equivalence`.
