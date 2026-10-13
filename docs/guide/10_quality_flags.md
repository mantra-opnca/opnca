---
layout: default
title: "10. Quality Flags & Diagnostics"
description: "Complete taxonomy of ResultStatus codes, QualityFlag variants, estimand tags, and provenance metadata."
parent: "User Guide"
nav_order: 10
---

## Overview

In clinical and regulatory PK analysis, silent calculation failures or ambiguous data substitutions are unacceptable.

`opnca` embeds **uncompromising provenance and quality tracking** into every single output record. Every result row contains:
- A numeric estimate (`value`).
- A status code (`status`).
- A list of quality flags (`quality_flags`).
- An estimand classification (`estimand`).
- A deterministic plan hash (`plan_hash`).

---

## Result Status Codes (`ResultStatus`)

| Status Code | Meaning | Value Field |
| :--- | :--- | :---: |
| **`Ok`** | Metric successfully calculated according to scientific policy. | Finite `f64` |
| **`NotIdentifiable`** | Metric cannot be mathematically identified for this dosing route (e.g. systemic $V_{ss}$ under extravascular administration). | `NaN` |
| **`InsufficientData`**| Not enough quantifiable observations (e.g. fewer than 3 points for terminal slope). | `NaN` |
| **`Failed`** | Numerical optimization non-convergence or invalid mathematical state. | `NaN` |

---

## Quality Flags Taxonomy (`QualityFlag`)

`opnca` defines a fixed set of explicit, non-overlapping quality flag variants (the complete list is the `QualityFlag` enum in `opnca-types`), grouped here into functional categories:

### 1. Data Integrity & Sampling Flags
- **`NonIncreasingActualTime`**: Actual collection timestamps were not strictly monotonically increasing.
- **`DuplicateTimeResolved`**: Multiple observations recorded at the same nominal or actual time point were resolved via policy.
- **`NoQuantifiableObservation`**: All concentration measurements in the profile were zero, missing, or BLQ.
- **`InsufficientQuantifiableInformation`**: Insufficient observations to form basic trapezoidal segments.

### 2. Missingness & BLQ Handling Flags
- **`MissingSegmentBridged`**: An internal missing observation was linearly or log-linearly bridged across the gap.
- **`MissingSegmentNotBridged`**: An internal missing sample resulted in an unbridged, truncated integration segment.
- **`BlqSubstituted`**: One or more BLQ values were substituted with deterministic values ($0, LLOQ/2, LLOQ/\sqrt{2}$).
- **`BlqCensoredLikelihood`**: Terminal elimination was estimated using a model-assisted censored likelihood function.

### 3. Terminal Slope Selection & Filtering Flags
- **`TerminalInsufficientPoints`**: Fewer than `min_points` eligible observations remained in the terminal phase.
- **`TerminalNonDescending`**: The best-fit candidate suffix had a non-decaying (positive) slope ($\beta \ge 0$).
- **`TerminalLowAdjustedR2`**: Candidate rejected because adjusted $R^2$ fell below `min_adjusted_r2`.
- **`TerminalHighExtrapolation`**: Candidate rejected because $\%AUC_{\text{extra}}$ exceeded `max_auc_extrapolated_pct`.
- **`TerminalNonConverged`**: Numerical optimization for censored slope estimation failed to reach convergence.

### 4. Route & Urinalysis Flags
- **`RouteMetricNotIdentifiable`**: Systemic clearance or volume was requested for an extravascular or incomplete route.
- **`C0BackExtrapolated`** (`c0_back_extrapolated`): IV-bolus profile with no sample at the dose time. The area from the dose time to the first sample was added using a log-linear $C_0$ extrapolated from the first two samples. Attached to `auclast`, `aumclast`, `aucinf_*`, `aumcinf_*`, `pct_auc_extrapolated`, `cl`, `vz`, `vss`, `mrt_*` and `auclast_dose_normalized`. The estimand stays `observed_only`; the flag is what distinguishes the extrapolated area.
- **`LeadingAreaMissing`** (`leading_area_missing`): IV-bolus profile with no sample at the dose time whose dose-time-to-first-sample area was **not** added (`--iv-bolus-c0 none`, or $C_0$ not estimable because the first two samples are not strictly declining and positive). Those metrics are biased: AUC low, CL/Vz/Vss high. The CLI prints a warning naming these profiles. Also attached to steady-state `auctau`, `cavgss` and `racc_auc` when the leading area is not part of the partial-interval integral.
- **`UrineCollectionIncomplete`**: Urine collection interval had missing volume or incomplete flag, halting recovery metrics.

### 5. Model-Assisted & Imputation Estimand Flags
- **`ModelAssistedEstimate`**: Load-bearing flag indicating the estimate was derived from a parametric model fit rather than observed data alone.
- **`MultipleImputationEstimate`**: Load-bearing flag indicating the estimate was pooled across Monte Carlo imputation replicates.
- **`PartialImputationReplicates`**: One or more imputation replicates failed to converge during pooling.
- **`LikelihoodSeparation`**: Tobit likelihood parameter optimization encountered boundary separation.
- **`LikelihoodBoundaryLimited`**: Optimization parameter estimates hit bound limits.

---

## Estimand Classifications (`Estimand`)

To prevent model-assisted values from ever being confounded with raw observations:

1. **`ObservedOnly`**: Standard noncompartmental metrics computed strictly from observed and deterministic-substituted data.
2. **`ModelAssisted`**: Metrics derived with assistance from parametric likelihood functions (e.g. Tobit terminal $\lambda_z$).
3. **`MultipleImputation`**: Metrics pooled across stochastic replicate draws under Rubin's variance rules.

---

## Provenance & Plan Hash

Every output row produced by `opnca` includes a `plan_hash` field. This is a deterministic 64-character SHA-256 digest generated from the full serialized `ExecutionPlan`:

$$\text{PlanHash} = \text{SHA256}\left(\text{JSON}(\text{ExecutionPlan})\right)$$

The hash identifies the serialized scientific plan and helps detect configuration
drift. Reproducing a result also requires the original input, software version,
toolchain, backend, and relevant external dependencies; `opnca bundle` records those
additional materials.
