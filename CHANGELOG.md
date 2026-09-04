# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-09-04

Initial release.

### Added

- A tensor-native noncompartmental analysis (NCA) engine expressing whole-batch
  computation over concentration, actual sampling time, observation-state masks,
  and dose/route/interval metadata, paired with an independently implemented
  profile-wise reference engine for differential validation.
- Exposure and extrema metrics, partial intervals, terminal-slope selection and
  extrapolation, clearance, volume, steady-state, and urine metrics.
- Explicit scientific policies for BLQ observations, missing samples, censored
  terminal likelihoods, and multiple imputation.
- Bioequivalence analysis for built-in and custom crossover designs, relative
  bioavailability summaries, and outlier/sensitivity diagnostics, including
  log-scale screening and design-independent bias sensitivity.
- Cohort morphometry: information-geometric structural screening, robust initial
  parameter estimates, and shape-space (SRVF) trajectory analysis.
- Regulatory research modules: concentration-QTc (C-QTc) modeling and diagnostics,
  dose-proportionality assessment (power model, Hummel criteria, lack-of-fit),
  and metabolite/unbound PK analysis (MIST screening, free-fraction propagation).
- A command-line interface (`opnca`) and an R package over the same batch-level
  Rust core.
- A separate, feature-gated `opnca-ml-research` crate preserving Burn/Flex-based
  neural-reconstruction and tensor-backend experiments as documented negative
  results (issues #18/#19); excluded from the default build graph.
