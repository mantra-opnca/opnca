---
layout: default
title: "3. Input Data Formats & Masks"
description: "Column naming specifications, actual vs nominal time handling, and orthogonal observation-state masks."
parent: "User Guide"
nav_order: 3
---

## Input Data Standards

`opnca` accepts tabular datasets formatted as CSV or R data frames. Column names can follow standard CDISC SDTM / ADaM conventions or custom user-defined headers mapped via CLI arguments.

### Standard Column Specification

| Column | Default Name | Required | Type | Description |
| :--- | :--- | :---: | :---: | :--- |
| **Subject Identifier** | `USUBJID` | Yes | String / Integer | Unique identifier for each subject or profile occasion. |
| **Actual Time** | `ACTUAL_TIME` | Yes | Float (`f64`) | Actual blood collection elapsed time from dosing (e.g. hours). |
| **Nominal Time** | `NOMINAL_TIME` | Optional | Float (`f64`) | Protocol-scheduled collection time (for grouping/diagnostics). |
| **Concentration** | `CONC` | Yes | Float (`f64`) | Measured analyte concentration (e.g. $\text{ng/mL}, \mu\text{g/mL}$). |
| **Dose Amount** | `DOSE` | Yes* | Float (`f64`) | Administered dose amount (required for clearance, volume, dose-norm). |
| **Administration Route**| `ROUTE` | Yes* | String | Required. `iv-bolus`, `iv-infusion`, or `extravascular`; aliases in the table below. Read from each profile's first row. |
| **Infusion Duration** | `INF_DUR` | Optional | Float (`f64`) | Duration of IV infusion (required for $V_{ss}$ under IV infusion). |
| **Quantification Limit**| `LLOQ` | Optional | Float (`f64`) | Lower Limit of Quantification. |
| **BLQ Indicator** | `BLQ` | Optional | Boolean / Integer | `1` or `true` if observation is below LLOQ. |
| **Missing Indicator** | `MISSING` | Optional | Boolean / Integer | `1` or `true` if scheduled sample was missed. |
| **Excluded Indicator**| `EXCLUDED` | Optional | Boolean / Integer | `1` or `true` if sample is flagged for manual exclusion. |
| **Dosing Interval** | `TAU` | Optional | Float (`f64`) | Dosing interval $\tau$ (select with `--interval-col`, or use `--tau`); enables steady-state metrics. Each profile is one interval, time measured from its dose. |

*\*Note: `DOSE` and `ROUTE` are required when calculating dose-dependent metrics ($CL, V_z, V_{ss}$, dose-normalized $C_{\max}$/$AUC$). Exposure-only metrics ($C_{\max}, T_{\max}, AUC_{\text{last}}$) can run without dose values.*

### Time origin and IV-bolus profiles

`ACTUAL_TIME` is elapsed time from dosing, so the dose time is `0`. An `iv-bolus` profile whose first sample is after `0` has no observed `C0`: by default the area from the dose time to the first sample is added from a back-extrapolated `C0` and the profile is flagged `c0_back_extrapolated` (see [Exposure and PK](05_exposure_and_pk.md)). Supplying a `0` row (observed or BLQ-handled) avoids the extrapolation. `--iv-bolus-c0 none` disables it, flagging `leading_area_missing` instead.

### Route values

`ROUTE` is read from each profile's **first row** (after sorting by time). Matching ignores case and `-`, `_` and spaces; a blank or unrecognised value is an error naming the profile and row, never a default.

| Route | Accepted values |
| :--- | :--- |
| IV bolus | `iv-bolus`, `iv`, `intravenous-bolus`, `bolus` |
| IV infusion | `iv-infusion`, `infusion`, `intravenous-infusion` |
| Extravascular | `extravascular`, `ev`, `po`, `oral` |

The same values apply to `opnca fim` (`--route-col`, or the `--route` fallback) and to SDTM `EXROUTE` input. Other routes (e.g. SC, IM, transdermal) must be recoded to `extravascular` first.

---

## Example CSV Dataset

```csv
USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,LLOQ,BLQ
SUBJ-001,0.00,0.00,100,extravascular,0.05,0
SUBJ-001,0.52,14.2,100,extravascular,0.05,0
SUBJ-001,1.01,28.5,100,extravascular,0.05,0
SUBJ-001,2.05,24.1,100,extravascular,0.05,0
SUBJ-001,4.00,18.3,100,extravascular,0.05,0
SUBJ-001,8.12,9.65,100,extravascular,0.05,0
SUBJ-001,12.03,4.82,100,extravascular,0.05,0
SUBJ-001,24.10,1.21,100,extravascular,0.05,0
SUBJ-001,36.00,0.00,100,extravascular,0.05,1
SUBJ-002,0.00,0.00,100,iv_bolus,0.05,0
SUBJ-002,0.08,98.4,100,iv_bolus,0.05,0
SUBJ-002,0.50,62.1,100,iv_bolus,0.05,0
SUBJ-002,1.00,41.5,100,iv_bolus,0.05,0
SUBJ-002,2.00,29.8,100,iv_bolus,0.05,0
SUBJ-002,4.00,14.6,100,iv_bolus,0.05,0
SUBJ-002,8.00,3.52,100,iv_bolus,0.05,0
SUBJ-002,12.00,0.85,100,iv_bolus,0.05,0
SUBJ-002,24.00,0.00,100,iv_bolus,0.05,1
```

---

## Profile Identifiers & Simulation Batches (Composite Keys)

Every observation in `opnca` belongs to a single concentration-time profile identified by the `USUBJID` / `id` column.

In clinical trial simulations or population PK datasets, profiles are often indexed by multiple design variables (e.g. `SIM_ID`, `TREATMENT_ARM`, `USUBJID`, `OCCASION`). Because the high-performance tensor execution engine ingests a single profile identifier key:
1. **Combine multi-column design keys into a composite ID** prior to calling `opnca` (e.g., `paste(SIM_ID, USUBJID, sep = "_")` in R or `SIM_001_SUBJ_01` in CSV).
2. **Batch the entire simulation panel in a single call**: The engine handles 100,000+ profiles simultaneously without profile-loop overhead.

### Metadata Decoupling & Re-attachment Principle

Non-NCA metadata (e.g., demographic covariates such as `AGE` and `WEIGHT`, trial design factors, or true simulation parameters like `CL_TRUE`) are intentionally decoupled from the numerical tensor graph:
- **During computation**: Only numerical matrices and orthogonal boolean masks cross the FFI boundary to maximize CPU/GPU cache residency and SIMD vector throughput.
- **Post computation**: Output tables are emitted with `profile_id`. Preserved metadata tables are re-joined via standard tabular joins (`left_join(profile_metadata, nca_results, by = "profile_id")` in R/Python) to produce wide summary tables with metrics as columns.

---

## Actual Sampling Time Principle

A central tenet of `opnca` is the **Actual Sampling Time Principle**:

> **Principle**: Irregular actual sampling times are first-class tensor coordinates. Concentrations are never artificially interpolated or resampled onto nominal time grids before NCA integration.

- Linear and logarithmic exposure segments are integrated directly over each profile's actual elapsed time $\Delta t_i = t_{i} - t_{i-1}$.
- When comparing across profiles in the tensor batch, missing or unequal sampling grids are accommodated through dense rectangular layouts with structural masks, avoiding profile re-binning.

---

## Orthogonal Observation-State Masks

Rather than encoding missing values or BLQ points as sentinel floating-point numbers (e.g. `-999.0` or `0.0`), `opnca` decomposes observations into five distinct, orthogonal boolean mask tensors:

```mermaid
flowchart TB
    RAW["Raw Observation Stream"] --> OBS["observed<br/>Valid, finite<br/>concentration"]
    RAW --> BLQ["blq<br/>Below limit of<br/>quantification"]
    RAW --> MISS["missing<br/>Sample missed<br/>or unrecorded"]
    RAW --> EXCL["excluded<br/>User-flagged<br/>manual exclude"]
    RAW --> STRUCT["structural<br/>Dense matrix<br/>grid padding"]

    style RAW fill:#eef2ff,stroke:#6366f1
```

1. **`observed`**: Indicates valid, quantifiable numerical observations ($C > LLOQ$).
2. **`blq`**: Indicates samples where concentration fell below the limit of quantification ($C < LLOQ$).
3. **`missing`**: Indicates planned observation points that were never collected or lost in assay.
4. **`excluded`**: Indicates observations marked by the pharmacokineticist for manual exclusion (e.g., severe vomiting post-oral dose, assay anomaly).
5. **`structural`**: Indicates matrix padding cells in batches where subjects have differing total numbers of samples. Structural cells never enter any calculation.

### Usable Mask Composition

The base usability mask $U_{ij}$ for standard exposure and peak calculations is defined as:

$$U_{ij} = \operatorname{observed}_{ij} \land \neg\operatorname{excluded}_{ij} \land \neg\operatorname{structural}_{ij}$$

This strict separation ensures that BLQ substitution, missing bridging, censored-likelihood models, and multiple imputation operate on explicit, unpolluted observation states.
