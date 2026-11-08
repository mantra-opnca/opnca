---
layout: default
title: "11. Outlier Detection & Metric Sensitivity"
description: "Multi-tiered outlier detection across concentration observations, trajectory covariance, scalar metrics (dAUC, dCmax), analytical decision leverage, and design-independent cohort bias sensitivity."
parent: "User Guide"
nav_order: 11
---

## Overview

Pharmacokinetic datasets frequently contain anomalous data points that arise from assay interference, transcription errors, enterohepatic recirculation, or erratic gastric emptying. In noncompartmental analysis (NCA), treating every outlier as a scalar univariate deviation at an isolated time point ignores kinetic context and may lead to exclusion decisions that are difficult to defend to a regulator.

`opnca` implements a multi-tiered, tensor-native outlier and sensitivity framework that evaluates anomalies at five levels:

```mermaid
flowchart TB
    T1["TIER 1: POINT-LEVEL OBSERVATIONS<br/>Cross-subject distribution fences (Z-Score, MAD, IQR, Dixon Q, Grubbs)<br/>+ Local continuous kinetic curvature (Δ²C_{i,p,t})"]
    T2["TIER 2: WHOLE-TRAJECTORY COVARIANCE<br/>Regularized Mahalanobis distance D_M(C_i, μ) across the sampling grid"]
    T3["TIER 3: METRIC-LEVEL & PAIRED CROSSOVER DELTAS<br/>Scalar exposure fences (AUC, Cmax) + Within-subject shifts (dAUC, dCmax)"]
    T4["TIER 4: DECISION LEVERAGE & SENSITIVITY GRADIENTS<br/>Leave-One-Timepoint-Out (LOTO) ΔAUC(t) + Analytical Jacobians ∂GMR/∂C"]
    T5["TIER 5: DESIGN-INDEPENDENT COHORT BIAS SENSITIVITY<br/>∂(cohort geometric/arithmetic mean)/∂C — no crossover design required"]

    T1 --> T2 --> T3 --> T4 --> T5
```

Tiers 1-3 accept an `OutlierScale` (`Identity`, the default, or `Log`) as a run-level setting that determines whether raw values or their natural logarithms are screened. Because PK concentration and exposure data are typically approximately log-normal, log-scale screening is usually more informative, and the examples in this chapter use it for concentration-shaped data. A value that cannot be logged (a true zero or a BLQ point) is excluded from the fence-fitting of that run, so it is never flagged and never contaminates the statistics of other points with `-inf` or `NaN`; the caller does not need to pre-filter it. The BLQ, missing, excluded and LLOQ columns must be supplied (`--blq-col` etc. on the CLI, `blq_col` etc. in R) for this exclusion to apply beyond structural padding. When they are omitted, every observed point is screened as it is, on either scale.

---

## Tier 1: Point-Level Statistical & Kinetic Screening

Point-level screening evaluates concentration observations across subjects at each scheduled sampling occasion.

### Configured Outlier Rules (`PointOutlierRule`)

1. `ZScore { threshold }`:
   Flags observations where $|C_{i,p,t} - \bar{C}_t| > \text{threshold} \times s_t$.
2. `RobustMad { threshold }`:
   Median Absolute Deviation distance: $|C_{i,p,t} - \text{median}(C_t)| > \text{threshold} \times 1.4826 \times \text{MAD}_t$. Less sensitive to multiple clustered outliers.
3. `TukeyIqr { multiplier }`:
   Non-parametric boxplot fences: $C_{i,p,t} < Q_1 - k \cdot \text{IQR}$ or $C_{i,p,t} > Q_3 + k \cdot \text{IQR}$ (standard $k = 1.5$ for outliers, $k = 3.0$ for extreme anomalies).
4. `DixonsQ { alpha }`:
   Dixon's Q-test for small sample cohorts ($N \in [3, 30]$), testing whether the gap between the extreme observation and its nearest neighbor is statistically improbable ($Q = \frac{|x_n - x_{n-1}|}{x_n - x_1} > Q_{\text{crit}}$). Critical values are tabulated for $N \le 20$ at $\alpha$ of about 0.01, 0.05 and 0.10; for $20 < N \le 30$ a single fixed approximation per level is used.
5. `Grubbs { alpha }`:
   Maximum studentized residual test for detecting a single significant outlier in normally distributed blood concentrations.
6. `KineticCurvature { max_curvature }`:
   Evaluates the second difference of a point and its two neighbors along the actual time axis, scaled by the squared half-span between the neighbors:
   $$\kappa_{i,p,t} = \frac{\left| C_{t+1} - 2 C_t + C_{t-1} \right|}{\left( \tfrac{1}{2}(t_{t+1} - t_{t-1}) \right)^2}$$
   Identifies physically implausible concentration spikes that violate terminal monoexponential decay, even when the absolute value is within population cross-sectional bounds.
   Under `OutlierScale::Log`, the curvature is evaluated on $\ln C$ instead, which expresses it relative to the expected log-linear terminal decline.

   **This rule is not cohort-relative and not normalized.** It looks at one profile at a time and compares its own second difference with a fixed threshold in the units of the screening scale. On the identity scale the statistic grows in proportion to the concentration level, so one `max_curvature` value cannot suit profiles whose doses differ by an order of magnitude: in an ascending-dose study the higher dose levels exceed it at the absorption phase simply because their concentrations are larger. Grouping (see [Comparing within groups](#comparing-within-groups)) does **not** change this rule, because it has no comparator group. Under the log scale the statistic no longer scales with dose, which is the usual reason to use `--scale log` for dose-ranging data; disabling the rule (`--max-curvature 0` on the CLI, `max_curvature = NULL` in R) is the other option. A normalized-curvature method would be a separate, separately validated scientific policy.

### Running Point Screening

```rust
use opnca_tensor_engine::outliers::screen_observation_outliers;
use opnca_types::{OutlierScale, PointOutlierRule};

let rules = vec![
    PointOutlierRule::ZScore { threshold: 2.5 },
    PointOutlierRule::KineticCurvature { max_curvature: 30.0 },
    PointOutlierRule::DixonsQ { alpha: 0.05 },
];

// Screen on the log scale — a true-zero (predose) or BLQ point is excluded from
// fence-fitting rather than logged, and can never be flagged.
let report = screen_observation_outliers(&batch, &rules, OutlierScale::Log)?;
println!("Flagged {} anomalous points", report.triggers.len());
```

---

## Tier 2: Whole-Trajectory Mahalanobis Distance

Individual points may fall within the cutoffs of their own time points while the overall trajectory is clearly abnormal (e.g. a parallel shift or a delayed absorption lag).

`opnca` therefore computes a regularized whole-trajectory Mahalanobis distance across the $T$-dimensional concentration (or, under `OutlierScale::Log`, log-concentration) coordinate space:

$$D_{M}(C_i) = \sqrt{(C_i - \bar{C})^T (\Sigma + \lambda I)^{-1} (C_i - \bar{C})}$$

where $\Sigma$ is the sample covariance matrix (estimated pairwise, so a missing cell does not drop the whole profile) and $\lambda = 10^{-4}$ is a fixed ridge added to its diagonal as Tikhonov regularization against collinear sampling times. A profile is flagged when its distance exceeds the linear-interpolated `--trajectory-quantile` quantile of the cohort's own distances, so by construction about the top $(1 - q)$ share of any cohort is flagged, whatever the data look like. Treat the Tier 2 flag as a ranking aid for review, not as a test with a stated error rate. A point that cannot be transformed under `Log` scale (a true zero or BLQ) contributes zero deviation, as if it sat exactly at the trajectory mean, so it does not participate in the covariance sum.

```rust
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_tensor_engine::outliers::detect_trajectory_outliers;
use opnca_tensor_engine::TensorEngine;
use opnca_types::OutlierScale;

let engine = TensorEngine::new(NdarrayBackend);
let exposure = ExposureSpec::default(); // the AUC-based quantities below follow this exposure policy

let report = detect_trajectory_outliers(&engine, &batch, 0.90, OutlierScale::Log, &exposure)?; // 90th percentile threshold, log scale
for (idx, &flagged) in report.flagged_profiles.iter().enumerate() {
    if flagged {
        println!("Profile {} has anomalous trajectory (D_M = {:.2})", idx, report.mahalanobis_distance[idx]);
    }
}
```

---

## Tier 3: Metric-Level & Paired Crossover Deltas ($\Delta \text{AUC}, \Delta C_{\max}$)

Anomalies can also be evaluated directly on summary exposure metrics and on within-subject treatment differences.

### 1. Population Metric Outlier Screening
Screens summary metrics ($AUC_{\text{last}}, C_{\max}, \text{AUC}\_{\infty}, \lambda_z, t\_{1/2}, \text{CL}, V_z, T_{\max}$) across subjects.

`opnca outliers` computes the per-profile `AUClast`, `Cmax`, `Clast` and `Tmax` values through the same exposure path as `calculate` (conventional BLQ/missingness handling, then the exposure kernel under `--integration`), so the screened values equal those that `calculate` reports. `aucinf_obs` and `lambda_z` are not computed there and are rejected.

```rust
use opnca_tensor_engine::outliers::screen_metric_outliers;
use opnca_types::{MetricId, OutlierScale, PointOutlierRule};

let rules = vec![PointOutlierRule::TukeyIqr { multiplier: 1.5 }];
let auc_report = screen_metric_outliers(
    &auc_values,
    &profile_ids,
    MetricId::AucLast,
    &rules,
    OutlierScale::Log, // a metric value of 0.0 (e.g. an all-BLQ subject) is excluded, never flagged
)?;
println!("Outlier AUC subjects: {:?}", auc_report.outlier_indices);
```

`Tmax` is also an accepted metric here but is usually screened on the identity scale (see Tier 5 below). Because it is not an exposure quantity, log-scale screening does not carry the same meaning for `Tmax` as it does for AUC, Cmax, lambda_z and Clast.

### 2. Within-Subject Crossover Delta Outliers ($d_{\text{AUC}}, d_{C\max}$)
In a $2\times 2$ or $2\times 4$ crossover study, the individual subject half-differences:
$$d_s = \frac{1}{2}(\ln Y_{s, 1} - \ln Y_{s, 0})$$
eliminate between-subject variability. Centering within sequences yields delta residuals:
$$e_s = d_s - \bar{d}_{\text{seq}(s)}$$

Subjects with extreme $e_s$ may indicate substantial formulation anomalies, subject-by-treatment interactions, or period-specific non-compliance:

```rust
use opnca_tensor_engine::outliers::screen_crossover_delta_outliers;

let delta_report = screen_crossover_delta_outliers(&engine, &batch, &design, MetricId::AucLast, &rules, &exposure)?;
println!("Flagged anomalous delta subjects: {:?}", delta_report.flagged_subjects);
```

---

## Tier 4: Leave-One-Timepoint-Out (LOTO) Leverage & Sensitivity

To quantify how much a single suspected blood draw drives the exposure of a subject or the bioequivalence outcome of the whole trial, `opnca` provides analytical sensitivity and LOTO tools.

### 1. Leave-One-Timepoint-Out (LOTO) Impact
The LOTO impact is the exact algebraic change in $AUC$ and $C_{\max}$ when timepoint $t$ is removed:
$$\Delta \text{AUC}_{i,p}(t) = \text{AUC}_{\text{full}} - \text{AUC}_{(-t)}$$

It is computed under the active integration rule and BLQ/missingness policy (`--integration`, `--blq-*`, `--missing-policy`), with the ordinary-AUC semantics of `calculate`: removing a cell bridges across it only when missing values are bridged. For linear trapezoids with no gaps, the change at interior index $k$ is:
$$\Delta \text{AUC}(t_k) = \frac{1}{2}\left[ (t_{k+1} - t_{k-1}) C_k - (t_{k+1} - t_k) C_{k-1} - (t_k - t_{k-1}) C_{k+1} \right]$$

```rust
use opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto;

let sens = compute_metric_sensitivity_and_loto(&engine, &batch, MetricId::AucLast, &exposure)?;
println!("Profile 0 point derivatives: {:?}", sens.point_derivatives.row(0));
println!("Profile 0 LOTO delta impacts: {:?}", sens.loto_delta_impacts.row(0));
println!("Max leverage time index: {}", sens.max_leverage_time_indices[0]);
```

### 2. Decision Sensitivity Derivatives ($\frac{\partial \text{GMR}}{\partial C_{i,p,t}}$)
The closed-form derivative of the trial Geometric Mean Ratio (GMR) with respect to every blood draw is:

$$\frac{\partial \text{GMR}}{\partial C_{i,p,t}} = \text{GMR} \cdot \left( \pm \frac{1}{2 n_{\text{seq}}} \right) \cdot \frac{1}{Y_{i,p}} \cdot \frac{\partial Y_{i,p}}{\partial C_{i,p,t}}$$

These derivatives form the Decision Sensitivity Heatmap, which identifies the high-leverage points that influence whether a study passes or fails its margins. `compute_decision_sensitivity`
(`opnca-tensor-engine::bioequivalence`, see [Chapter 12, §5]({{ '/guide/12_bioequivalence_and_statistical_engine.html' | relative_url }})) applies specifically to the
crossover/GMR treatment contrast and requires a `CrossoverDesignSpec`. For a
single-arm cohort, a design with other than two sequences, or a metric whose natural summary is not a treatment ratio, Tier 5 below applies instead.

---

## Tier 5: Design-Independent Cohort Bias Sensitivity

The decision sensitivity of Tier 4 describes how much a sample moves the treatment contrast, a question that only makes sense for a paired crossover design. The broader concern, whether an outlier or a decision to exclude or impute it materially biases the reported cohort result, applies equally to a plain cohort summary, independent of study design. `compute_cohort_mean_sensitivity` addresses it for any batch:

- For a metric conventionally summarized as a geometric mean (AUC, Cmax, lambda_z,
  Clast; see [`default_mean_kind_for_metric`]):
  $$\frac{\partial \,\text{GM}}{\partial C_{i,p,t}} = \text{GM} \cdot \frac{1}{N} \cdot \frac{1}{Y_{i,p}} \cdot \frac{\partial Y_{i,p}}{\partial C_{i,p,t}}$$
  This generalizes the GMR Jacobian of Tier 4, with the crossover-contrast weight
  $\pm \frac{1}{2 n_{\text{seq}}}$ replaced by the design-independent $\frac{1}{N}$.
- For a metric conventionally summarized as an arithmetic mean (Tmax):
  $$\frac{\partial \,\text{AM}}{\partial C_{i,p,t}} = \frac{1}{N} \cdot \frac{\partial Y_{i,p}}{\partial C_{i,p,t}}$$

```rust
use opnca_tensor_engine::outliers::compute_cohort_mean_sensitivity;
use opnca_types::MetricId;

// No crossover design required — works on a single-arm cohort.
let bias = compute_cohort_mean_sensitivity(&engine, &batch, MetricId::AucLast, &exposure)?;
println!("Cohort geometric mean AUC = {:.4}", bias.cohort_mean);
for s in bias.top_influential_samples.iter().take(5) {
    println!(
        "  {} @ t={:.2}: d(GM)/d(C) = {:.6} (leverage {:.6})",
        s.profile_id.0, s.actual_time, s.d_gmr_d_conc, s.leverage_score
    );
}
```

Because $\frac{\partial \,\text{GM}}{\partial C_{i,p,t}}$ is inversely proportional to the $Y_{i,p}$ of the profile itself, a point in an unusually large profile has a smaller leverage on the reported geometric mean than the same absolute concentration would have in a typical profile. The geometric mean proportionally dampens the influence of a contributor that is already large, which is a counter-intuitive but genuine property of log-scale summaries.

The per-point derivative of `Tmax` is always `0.0` here, and `top_influential_samples` is correspondingly empty, because Tmax is a selection (the argmax time) and not a smooth function of any single concentration, so no meaningful per-point sensitivity exists. The cohort arithmetic mean itself (`bias.cohort_mean`) is still computed.

Like Tiers 1-3, this tier respects the BLQ, missing and excluded masks of the batch (through the same usable mask as the other tiers) and requires at least 2 profiles. For a geometric-mean metric, every profile must additionally have strictly positive quantifiable exposure.

---

## Comparing within groups

By default every cohort comparison pools all profiles in the file. In an ascending-dose study that compares a 10 mg profile with a 40 mg profile at the same sampling time, so the point fences, the trajectory shape, the parameter fences and the cohort bias summary describe the whole dose range as if it were one population. Selecting one or more **comparison columns** fits those checks separately within each group instead. Pooled analysis remains the default, and with no column selected the output is unchanged.

| Check | Fitted within each group? | Why |
|---|---|---|
| Tier 1 point fences (Z-score, MAD, Tukey IQR, Dixon, Grubbs) | Yes, at each sampling occasion | Cohort-relative |
| Tier 2 trajectory shape (Mahalanobis) | Yes: mean trajectory, covariance and flag cutoff per group | Cohort-relative |
| Tier 3 parameter fences (AUClast, Cmax, ...) | Yes: mean, SD, median, MAD, quartiles per group | Cohort-relative |
| Tier 5 cohort bias sensitivity | Yes: each group has its own mean and its own $1/N$ | Cohort-relative |
| Kinetic curvature | No | Within-profile; no comparator group |
| Tier 4 leave-one-timepoint-out | No | Within-profile; identical to the pooled values |
| Crossover-delta screening | Not supported | Compares each subject across periods; refused together with `--group-col` |

Actual sampling times and the observation-state masks are used as they are, so nothing is remapped to nominal times. Grouping never changes an NCA estimate, a result flag or an integration rule.

### Defining the groups

Any number of columns can be selected; the tuple of their values defines the group, so `--group-col COHORT --group-col ARM` compares within each cohort-by-arm cell. The grouping rules are those of [grouping columns](03_data_formats.html): each value must be constant within a profile (otherwise the command stops and names the profile), `NA` or a blank value is kept as its own `(missing)` group rather than dropped or merged, and numbers are normalised so `10` and `10.0` are one group. A profile is never silently moved into another group.

Each group is labelled by its tuple, for example `DOSE=10` or `COHORT=1, ARM=A`, and every flag, status and sensitivity row carries that label (`stratum`) and the group's profile count (`stratum_n_profiles`). The profile identity in each row (`profile_id`, `profile_index`) is the same as in a pooled run, so an exclusion decision keys to the same profile either way.

### Groups that are too small

A group is never pooled into another to make it large enough. Each tier states what it could not do:

| Tier | Minimum profiles in the group | What you see when it is not met |
|---|---|---|
| Tier 2 trajectory shape | 3 | `insufficient_profiles` status; the group's profiles have an empty distance and are not flagged |
| Tier 5 cohort bias | 2 | `insufficient_profiles` status; no cohort mean for the group |
| Tier 5, geometric-mean metric | every profile has a finite, positive exposure | `exposure_not_quantifiable` status for that group only; the other groups are still computed (a pooled run stops instead) |
| Tier 1 and Tier 3 | per rule and occasion (Z-score and MAD 2, Grubbs 3, Dixon 3 to 30, Tukey IQR 4) | the rule is skipped at that occasion; the group's largest occasion cohort is reported as `max_occasion_cohort` so you can see which rules could run |

A skipped group is **not a clean group**: it was not screened by that tier. The table output says "not screened", and the machine-readable outputs carry the status.

Small groups are statistically weak even when they are screened. A Grubbs or Dixon test on three values flags a modest deviation, and the Tier 2 cutoff is a quantile of the group's own distances, so a group of three always has its farthest profile flagged at the default `--trajectory-quantile 0.90`. Treat flags from groups of fewer than about six profiles as prompts to look at the data, not as findings.

### Counting flags

Three different counts appear in the outputs and they are not interchangeable:

- a **flagged point** is one distinct (profile, sampling occasion) cell;
- a **rule trigger** is one rule firing on a cell, so a cell flagged by three rules is one flagged point and three rule triggers (the detail rows list triggers);
- a **flagged profile** is one distinct profile.

The grouped table header reads "N flagged point(s) from M rule trigger(s)". In the application's run summary `observation_flags` counts rule triggers and `observation_flagged_points` (present when grouped) counts distinct cells. The pooled table header counts flagged points, as it always has.

### Usage

```bash
# Within each dose level; a composite grouping uses several columns:
opnca outliers --input study.csv --scale log --group-col DOSE
opnca outliers --input study.csv --group-col COHORT --group-col ARM --format json
```

```rust
use opnca_io::grouping::read_profile_groups;
use opnca_tensor_engine::outliers_stratified::screen_observation_outliers_stratified;

let groups = read_profile_groups(path, "USUBJID", &["DOSE".to_string()])?;
let ids: Vec<&str> = batch.metadata.profile_ids.iter().map(|p| p.0.as_str()).collect();
let strata = groups.stratum_map(&ids, Some(&["DOSE".to_string()]))?;
let report = screen_observation_outliers_stratified(&batch, &rules, OutlierScale::Log, &strata)?;
for s in &report.strata {
    println!("{}: {} profiles", strata.labels[s.stratum], s.n_profiles);
}
```

<details>
<summary>🎬 Watch a live run</summary>
<img src="{{ '/assets/img/outliers-grouped.gif' | relative_url }}" alt="Terminal recording of opnca outliers comparing within dose levels: three comparison groups, flags labelled with their group, and per-group trajectory and parameter statistics." width="700" loading="lazy">
</details>

Each stratified operator takes a whole stratum as one batch and runs the same batch-wide operator that the pooled screen uses, then writes the results back at the profiles' global indices; there is no loop over individual profiles. The independent `reference` engine has a stratified counterpart of each operator and the two are differentially tested, including the one-group case against the pooled result.

---

## Practical Execution: CLI & R Interface

Screening does not require writing Rust code or recompiling crates, since both the CLI and the R package provide the full multi-tiered screening.

### 1. Command-Line Interface (`opnca outliers`)

```bash
# Multi-tiered screening with custom fences, log-scale statistics, BLQ handling, LOTO
# sensitivity, and design-independent cohort bias sensitivity:
opnca outliers \
  --input clinical_study.csv \
  --blq-col BLQ \
  --missing-col MISSING \
  --scale log \
  --zscore-threshold 3.0 \
  --mad-threshold 3.0 \
  --iqr-multiplier 1.5 \
  --dixon-alpha 0.05 \
  --grubbs-alpha 0.05 \
  --max-curvature 50.0 \
  --trajectory-quantile 0.90 \
  --metrics auclast,cmax,tmax \
  --loto-sensitivity true \
  --bias-sensitivity true \
  --format table

# Export detailed screening reports as JSON or CSV:
opnca outliers --input clinical_study.csv --format json --output outlier_audit.json

# Compare within each dose level instead of across the whole file:
opnca outliers --input clinical_study.csv --group-col DOSE
```

`--scale` defaults to `identity`, and `--scale log` screens Tiers 1-3 on log-concentration and log-metric values instead. `--blq-col`, `--missing-col`, `--excluded-col` and `--lloq-col` supply the same BLQ/missingness columns as the rest of the CLI (`calculate`, `morphometry`, ...). When they are omitted, every observed point is treated as usable.

### 2. R Package Interface (`screen_outliers`)

```R
library(opnca)

# 1. Configure statistical rules:
rules <- point_outlier_rules(
  zscore = 3.0,
  mad = 3.0,
  iqr = 1.5,
  dixon_alpha = 0.05,
  grubbs_alpha = 0.05,
  max_curvature = 50.0
)

# 2. Run multi-tiered screening in a single batch-level call:
outliers <- screen_outliers(
  data = read.csv("clinical_study.csv"),
  blq_col = "BLQ",
  missing_col = "MISSING",
  scale = "log",
  rules = rules,
  trajectory_quantile = 0.90,
  metrics = c("auclast", "cmax", "tmax"),
  loto_sensitivity = TRUE,
  bias_sensitivity = TRUE,
  engine = "tensor"
)

# 3. View structured clinical results:
print(outliers)

# Inspect observation point triggers:
print(outliers$observation_outliers)

# Inspect trajectory Mahalanobis flags:
print(outliers$trajectory_outliers)

# Inspect design-independent cohort bias sensitivity (Tier 5):
print(outliers$bias_sensitivity)

# Inspect high-leverage blood draws:
head(outliers$sensitivity_leverage)
```

---

## Regulatory Governance & Scientific Warning

> Warning: Post-hoc removal of outlier samples deflates error variance and can inflate the Type 1 error.
> Removing data points on the basis of post-hoc distance thresholds truncates the tails of the error distribution, which deflates the estimated intra-subject variance ($\hat{s}_w^2 < \sigma_w^2$) and artificially narrows confidence intervals. Near a regulatory equivalence boundary ($\text{GMR} = 1.25$), this can raise the false-positive rate of bioequivalence conclusions.
{: .warning }

### Regulatory Best Practices
1. Use Tier 1-5 screening to investigate root causes, such as analytical assay contamination or sample mix-ups.
2. Run outlier-masked evaluations only as secondary sensitivity analyses alongside the primary unadjusted dataset.
3. A calculation on an outlier-masked batch receives
   [`QualityFlag::PostHocOutlierExclusion`]({{ '/guide/10_quality_flags.html' | relative_url }}),
   which makes the post-hoc exclusion visible in the result.
