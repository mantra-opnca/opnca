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
| Subject Identifier | `USUBJID` | Yes | String / Integer | Unique identifier for each subject or profile occasion. |
| Actual Time | `ACTUAL_TIME` | Yes | Float (`f64`) | Actual blood collection elapsed time from dosing (e.g. hours). |
| Nominal Time | `NOMINAL_TIME` | Optional | Float (`f64`) | Protocol-scheduled collection time (for grouping/diagnostics). |
| Concentration | `CONC` | Yes | Float (`f64`) | Measured analyte concentration, in one consistent unit (labelled `ng/mL` unless you declare another label; see [Units](#units-are-labels-only)). |
| Dose Amount | `DOSE` | Yes* | Float (`f64`) | Administered dose amount (required for clearance, volume, dose-norm). |
| Administration Route | `ROUTE` | Yes* | String | Required. `iv-bolus`, `iv-infusion`, or `extravascular`; aliases in the table below. Read from each profile's first retained (non-excluded) row. |
| Infusion Duration | `INF_DUR` | Optional | Float (`f64`) | Duration of IV infusion (required for $V_{ss}$ under IV infusion). |
| Quantification Limit | `LLOQ` | Optional | Float (`f64`) | Lower Limit of Quantification. |
| BLQ Indicator | `BLQ` | Optional | Boolean / Integer | `1` or `true` if observation is below LLOQ. |
| Missing Indicator | `MISSING` | Optional | Boolean / Integer | `1` or `true` if scheduled sample was missed. |
| Excluded Indicator | `EXCLUDED` | Optional | Boolean / Integer | `1` or `true` if sample is flagged for manual exclusion. |
| Dosing Interval | `TAU` | Optional | Float (`f64`) | Dosing interval $\tau$ (select with `--interval-col`, or use `--tau`); enables steady-state metrics. Each profile is one interval, time measured from its dose. |

\*`DOSE` and `ROUTE` are required when calculating dose-dependent metrics ($CL, V_z, V_{ss}$, dose-normalized $C_{\max}$/$AUC$), whereas exposure-only metrics ($C_{\max}, T_{\max}, AUC_{\text{last}}$) can be calculated without dose values.

### Units are labels only

The CSV has no unit columns. Concentrations, times and doses are read as plain numbers, and the unit labels on the results are declared by you (`--concentration-unit`, `--time-unit`, `--dose-unit`; `units = opnca_units(...)` in R), defaulting to `ng/mL`, `h` and `mg`. opnca does not read units from column names, values or a unit column, does not convert anything, and does not rescale a value.

- Supply every value of a role in one consistent unit. If a source has a unit column with several values (for example ADaM `PCSTRESU`), convert or normalise the data before calling opnca; the first value is never picked silently.
- The label is free text: trimmed, non-empty, no control characters or newlines, at most 64 characters, case and Unicode (such as `µg/L`) kept as typed. It is not canonicalised and not checked for dimensional validity.
- Derived labels are composed from your three labels (AUC `C*T`, clearance `D/(C*T)`, volume `D/C`, and so on), so clearance, volume, renal clearance and dose-normalised metrics are only dimensionally meaningful when your dose and concentration conventions are physically compatible (for example a mass dose with a mass concentration). A mixed mass and molar pairing may be intentional; opnca labels the resulting ratio faithfully and does not correct it.
- Labels are input metadata, not a scientific setting. Changing only the labels leaves every estimate and the `plan_hash` unchanged and changes the `input_hash`.
- The MCP server is different: it accepts a small closed set of declared source units and converts them to `ng/mL`, `h` and `mg` with an explicit `convert_units` step.

### Time origin and IV-bolus profiles

`ACTUAL_TIME` is elapsed time from dosing, so the dose time is `0`. An `iv-bolus` profile whose first sample is after `0` has no observed `C0`: by default the area from the dose time to the first sample is added from a back-extrapolated `C0` and the profile is flagged `c0_back_extrapolated` (see [Exposure and PK](05_exposure_and_pk.md)). Supplying a `0` row (observed or BLQ-handled) avoids the extrapolation. `--iv-bolus-c0 none` disables it, flagging `leading_area_missing` instead.

### Route values

`ROUTE`, `DOSE`, the infusion duration and the dosing interval are read from each profile's first *retained* row: the first row, in time order, that is not flagged in the excluded column. A row flagged as excluded may leave them blank or different (a predose record, or a profile left out of the analysis) without blocking or changing its profile, and a profile whose rows are all excluded is reported as insufficient data (`no_quantifiable_observation`) and left out of cohort-relative screens. Only that first retained row is read; the application's metadata check reports a profile whose retained rows state different values. Matching ignores case and `-`, `_` and spaces; a blank or unrecognised route on that row is an error naming the profile and row, never a default.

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

## Profile Identifiers, Composite Keys and Grouping Columns

Every observation in `opnca` belongs to a single concentration-time profile identified by the `USUBJID` / `id` column. In clinical trial simulations or population PK datasets, profiles are often indexed by several design variables (e.g. `SIM_ID`, `USUBJID`, `OCCASION`). The CLI reads one identifier column, so such keys are combined into a composite ID in the file (e.g. `SIM_001_SUBJ_01`); the R interface accepts several identity columns directly (`id = c("SIM_ID", "USUBJID")`), and the MCP workflow declares them as identity roles in the mapping. In each case the whole panel is submitted as one batch, which the engine processes as whole-batch operators without a loop over profiles.

Study groupings such as cohort, arm or dose level are a different thing: they describe a profile but do not identify it. They are declared as grouping columns (`--group-col` on the CLI, `group_by` in R, `mapping.groups` over MCP), and any number of them may be selected. A grouping column is profile metadata with the following rules:

- Each value must be constant within a profile. A value that changes within a profile is an error, since it usually means the identity columns do not separate the profiles (for example, `ARM` varies within `USUBJID` because `SIM_ID` was not part of the key).
- A blank cell or the exact token `NA` is a missing value. A profile whose value is missing is kept and reported as its own (missing) group, and a note counts such profiles; it is never silently assigned to another group.
- Numeric values are compared and reported in their shortest exact form, so `10`, `10.0` and `1e1` are one group. This keeps a numeric R column and the same values read from a CSV file in the same groups.
- A grouping column may also carry a role. `DOSE`, for example, can be both the dose column and a grouping column; the grouping copy is the source label, not the converted amount.
- Grouping values never enter the batch the engines see. Selecting grouping columns therefore leaves every estimate, `plan_hash` and `input_hash` unchanged.

The selected values are written after `profile_id` in the per-profile results, and grouped summaries use the full tuple of selected values (for example `COHORT x ARM x DOSE`). A grouped summary row is keyed by the group tuple, metric, estimand, imputation sensitivity variant and unit, so observed-only, model-assisted and multiple-imputation results are never pooled. Only results with status `ok` and a finite value contribute to the statistics (`n`, mean, SD, CV%, geometric mean and CV% over strictly positive values, median, minimum, maximum); every other status is counted in its own column (`n_not_identifiable`, `n_insufficient_data`, `n_failed`), together with `n_profiles`, `n_contributing`, `n_flagged` and `n_positive`. An `ok` result without a finite value is counted as failed. The CLI, the MCP server and the R package compute these summaries with the same implementation (`opnca_io::grouping`), so their group labels, counts and values agree.

Grouping columns also select the comparison groups of outlier screening: `opnca outliers --group-col DOSE` (and `screen_outliers(group_by = )` in R, `outliers.group_by` over MCP) fits the cohort-relative outlier checks within each group instead of across the whole file; see [Outlier Detection, Comparing within groups]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }}#comparing-within-groups). It uses the same validation, missing-group and composite-key rules described above.

Other profile-level metadata that is not used for grouping (demographic covariates, true simulation parameters such as `CL_TRUE`) can still be joined to the results on `profile_id` with a standard tabular join.

---

## Actual Sampling Time Principle

A central tenet of `opnca` is the Actual Sampling Time Principle:

> Irregular actual sampling times are first-class tensor coordinates. Concentrations are never artificially interpolated or resampled onto nominal time grids before NCA integration.

- Linear and logarithmic exposure segments are integrated directly over each profile's actual elapsed time $\Delta t_i = t_{i} - t_{i-1}$.
- When profiles are compared within the tensor batch, missing or unequal sampling grids are accommodated by dense rectangular layouts with structural masks, so profiles are not re-binned.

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

1. `observed`: Indicates valid, quantifiable numerical observations ($C > LLOQ$).
2. `blq`: Indicates samples where concentration fell below the limit of quantification ($C < LLOQ$).
3. `missing`: Indicates planned observation points that were never collected or lost in assay.
4. `excluded`: Indicates observations marked by the pharmacokineticist for manual exclusion (e.g., severe vomiting post-oral dose, assay anomaly).
5. `structural`: Indicates matrix padding cells in batches where subjects have differing total numbers of samples. Structural cells never enter any calculation.

### Usable Mask Composition

The base usability mask $U_{ij}$ for standard exposure and peak calculations is defined as:

$$U_{ij} = \operatorname{observed}_{ij} \land \neg\operatorname{excluded}_{ij} \land \neg\operatorname{structural}_{ij}$$

This separation allows BLQ substitution, missing bridging, censored-likelihood models, and multiple imputation to operate on explicit observation states.
