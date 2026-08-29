# validation/pknca-fixtures/

Versioned PKNCA comparison fixtures (spec §14.5, §14.1 Layer 3) — the external
scientific-correctness comparator, **not** a performance baseline (spec §12.7). Pin the
PKNCA version in fixture metadata. PKNCA is AGPL-3: do not vendor or redistribute its
source here — fixtures are independently generated comparison data plus independently
implemented `opnca` formulas, kept clearly separate from PKNCA's own code.

Scenario matrix from spec §14.5: complete single-dose IV, complete extravascular,
unequal actual times, multiple partial intervals, predose/terminal BLQ, missing internal
samples, multiple-dose steady state, sparse composite design.

Implemented comparator fixtures:

- `conventional_blq_missing.json`: generated with PKNCA 0.12.1 using predose BLQ
  kept as zero, terminal BLQ dropped, an internal `NA` bridged, and
  linear-up/log-down integration. Regenerate with
  `R_LIBS=/path/to/pknca/library Rscript validation/pknca-fixtures/generate_conventional_blq_missing.R`.
  The JSON records the comparator version and is accepted by `opnca validate
  --fixtures validation/pknca-fixtures`.
- `tobit_censored_terminal.json`: **implementation-equivalence validation** (not a
  self-simulation calibration — see `validation/ml/{cqt,dose_proportionality,
  metabolite}/README.md` for that distinction) for Phase 8's censored-lognormal
  local terminal regression (`opnca-likelihood::fit_local_censored`), against
  PKNCA's Tobit half-life method (`hl_method = "tobit"`, "equivalent to using
  Beal's M3 method" per PKNCA's own vignette). Both engines fit the identical
  statistical model (`log(C) = intercept - lambda_z * time`, raw uncentered time,
  left-censored normal likelihood below `log(lloq)`) to the identical
  manually-selected six-point terminal window (4 quantifiable + 2 genuine BLQ
  points) — isolating "does the optimizer converge to the same MLE" from any
  difference in the two engines' automatic terminal-window-selection heuristics,
  which are not the same algorithm and were deliberately not compared here.
  Checked in `crates/opnca-likelihood/tests/pknca_tobit_equivalence.rs`: intercept,
  slope, sigma, and half-life all agree to well under 0.1% relative — tighter than
  the single-digit-percent band expected a priori from the two engines using
  different optimizers/parameterizations for the same model.
  **This feature is pre-release**: `hl_method = "tobit"` is not in any tagged
  PKNCA release as of generation time — it exists only on the `humanpred/pknca`
  GitHub `main` branch (dev version `0.12.1.9000`). Regenerate with the pinned
  commit named in `generate_tobit_censored_terminal.R`'s header comment:
  `Rscript -e 'remotes::install_github("humanpred/pknca", ref="<pinned commit>")'`
  then `Rscript validation/pknca-fixtures/censored_terminal/generate_tobit_censored_terminal.R`.
  Deliberately lives in its own `censored_terminal/` subdirectory, not the flat
  top level: `opnca validate --fixtures`'s `Fixture` schema targets plain
  conventional-metric expected values, not a censored-regression fit, and
  `run_fixture_dir` reads every top-level `.json` in this directory non-recursively
  — a subdirectory keeps this fixture out of that scan. Checked by its own
  standalone Rust test instead
  (`crates/opnca-likelihood/tests/pknca_tobit_equivalence.rs`).

The rest of the scenario matrix remains to be added as the corresponding opnca input
and metric surfaces become available; this directory must never be used for timing.
