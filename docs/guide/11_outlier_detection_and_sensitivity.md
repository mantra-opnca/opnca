---
layout: default
title: "11. Outlier Detection & Metric Sensitivity"
description: "Multi-tiered outlier detection across concentration observations, trajectory covariance, scalar metrics (dAUC, dCmax), analytical decision leverage, and design-independent cohort bias sensitivity."
parent: "User Guide"
nav_order: 11
---

## Overview

Pharmacokinetic datasets frequently exhibit anomalous data points resulting from assay interference, transcription errors, enterohepatic recirculation, or erratic gastric emptying. In noncompartmental analysis (NCA), treating all outliers as scalar univariate deviations at isolated time points misses kinetic context and risks severe regulatory non-compliance.

`opnca` implements a **multi-tiered, tensor-native outlier and sensitivity framework** that evaluates anomalies at five distinct levels:

```mermaid
flowchart TB
    T1["TIER 1: POINT-LEVEL OBSERVATIONS<br/>Cross-subject distribution fences (Z-Score, MAD, IQR, Dixon Q, Grubbs)<br/>+ Local continuous kinetic curvature (Δ²C_{i,p,t})"]
    T2["TIER 2: WHOLE-TRAJECTORY COVARIANCE<br/>Regularized Mahalanobis distance D_M(C_i, μ) across the sampling grid"]
    T3["TIER 3: METRIC-LEVEL & PAIRED CROSSOVER DELTAS<br/>Scalar exposure fences (AUC, Cmax) + Within-subject shifts (dAUC, dCmax)"]
    T4["TIER 4: DECISION LEVERAGE & SENSITIVITY GRADIENTS<br/>Leave-One-Timepoint-Out (LOTO) ΔAUC(t) + Analytical Jacobians ∂GMR/∂C"]
    T5["TIER 5: DESIGN-INDEPENDENT COHORT BIAS SENSITIVITY<br/>∂(cohort geometric/arithmetic mean)/∂C — no crossover design required"]

    T1 --> T2 --> T3 --> T4 --> T5
```

Tiers 1-3 accept an `OutlierScale` — `Identity` (default) or `Log` — as a run-level
setting: "Screen raw concentrations/metric values, or their natural log?" Log-scale
screening is usually more informative for PK concentration and exposure data (which are
typically approximately log-normal), and is what the rest of this chapter's examples use
for concentration-shaped data. A value that can't be logged (a true zero, or a BLQ point)
is excluded from that screening run's fence-fitting entirely — never flagged, never
corrupting other points' statistics with `-inf`/`NaN` — rather than requiring the caller to
pre-filter it. BLQ/missing/excluded/LLOQ columns must actually be supplied (`--blq-col`
etc. on the CLI, `blq_col` etc. in R) for this exclusion to see anything beyond
structural padding; omitting them means every observed point is screened as-is, on
either scale, exactly as before this option existed.

---

## Tier 1: Point-Level Statistical & Kinetic Screening

Point-level screening evaluates concentration observations across subjects at each scheduled sampling occasion.

### Configured Outlier Rules (`PointOutlierRule`)

1. **`ZScore { threshold }`**:
   Flags observations where $|C_{i,p,t} - \bar{C}_t| > \text{threshold} \times s_t$.
2. **`RobustMad { threshold }`**:
   Median Absolute Deviation distance: $|C_{i,p,t} - \text{median}(C_t)| > \text{threshold} \times 1.4826 \times \text{MAD}_t$. Robust against multiple clustered outliers.
3. **`TukeyIqr { multiplier }`**:
   Non-parametric boxplot fences: $C_{i,p,t} < Q_1 - k \cdot \text{IQR}$ or $C_{i,p,t} > Q_3 + k \cdot \text{IQR}$ (standard $k = 1.5$ for outliers, $k = 3.0$ for extreme anomalies).
4. **`DixonsQ { alpha }`**:
   Dixon's Q-test for small sample cohorts ($N \in [3, 30]$), testing whether the gap between the extreme observation and its nearest neighbor is statistically improbable ($Q = \frac{|x_n - x_{n-1}|}{x_n - x_1} > Q_{\text{crit}}$).
5. **`Grubbs { alpha }`**:
   Maximum studentized residual test for detecting a single significant outlier in normally distributed blood concentrations.
6. **`KineticCurvature { max_curvature }`**:
   Evaluates discrete acceleration / second differences along the actual time axis:
   $$\Delta^2 C_{i,p,t} = \frac{C_{t+1} - C_t}{t_{t+1} - t_t} - \frac{C_t - C_{t-1}}{t_t - t_{t-1}}$$
   Identifies physically implausible concentration spikes that violate terminal monoexponential decay, even when the absolute value is within population cross-sectional bounds.
   Under `OutlierScale::Log`, this is evaluated on $\ln C$ instead — curvature relative to
   the expected log-linear terminal decline, rather than raw concentration curvature.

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

Individual points may fall within isolated timepoint cutoffs while the overall trajectory is severely abnormal (e.g. parallel shifts, delayed absorption lags).

`opnca` computes regularized whole-trajectory Mahalanobis distance across the $T$-dimensional concentration (or, under `OutlierScale::Log`, log-concentration) coordinate space:

$$D_{M}(C_i) = \sqrt{(C_i - \bar{C})^T (\Sigma + \lambda I)^{-1} (C_i - \bar{C})}$$

where $\Sigma$ is the sample covariance matrix and $\lambda = 10^{-6} \text{Tr}(\Sigma)/T$ provides Tikhonov regularization against collinear sampling times. A point that can't be transformed under `Log` scale (a true zero or BLQ) contributes zero deviation — treated as if it sat exactly at the trajectory mean — rather than participating in the covariance sum.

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

Anomalies can also be evaluated directly on summary exposure metrics and within-subject treatment differences.

### 1. Population Metric Outlier Screening
Screens summary metrics ($AUC_{\text{last}}, C_{\max}, \text{AUC}\_{\infty}, \lambda_z, t\_{1/2}, \text{CL}, V_z, T_{\max}$) across subjects:

(`opnca outliers` computes the per-profile `AUClast`, `Cmax`, `Clast` and `Tmax` values it screens through the same exposure path as `calculate` — conventional BLQ/missingness handling, then the exposure kernel under `--integration` — so the screened values equal what `calculate` reports. `aucinf_obs` and `lambda_z` are not computed there and are rejected.)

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

`Tmax` is also an accepted metric here, but by convention (and per Tier 5 below) is
usually screened on the identity scale — it isn't an exposure quantity, so log-scale
screening doesn't carry the same meaning it does for AUC/Cmax/lambda_z/Clast.

### 2. Within-Subject Crossover Delta Outliers ($d_{\text{AUC}}, d_{C\max}$)
In a $2\times 2$ or $2\times 4$ crossover study, individual subject half-differences:
$$d_s = \frac{1}{2}(\ln Y_{s, 1} - \ln Y_{s, 0})$$
eliminate between-subject variability. Centering within sequences yields delta residuals:
$$e_s = d_s - \bar{d}_{\text{seq}(s)}$$

Subjects with extreme $e_s$ indicate profound formulation anomalies, subject-by-treatment interactions, or period-specific non-compliance:

```rust
use opnca_tensor_engine::outliers::screen_crossover_delta_outliers;

let delta_report = screen_crossover_delta_outliers(&engine, &batch, &design, MetricId::AucLast, &rules, &exposure)?;
println!("Flagged anomalous delta subjects: {:?}", delta_report.flagged_subjects);
```

---

## Tier 4: Leave-One-Timepoint-Out (LOTO) Leverage & Sensitivity

To quantify exactly how much a single suspected blood draw drives a subject's exposure or the entire trial's bioequivalence outcome, `opnca` provides analytical sensitivity and LOTO tools.

### 1. Leave-One-Timepoint-Out (LOTO) Impact
Computes the exact algebraic delta on $AUC$ and $C_{\max}$ when timepoint $t$ is removed:
$$\Delta \text{AUC}_{i,p}(t) = \text{AUC}_{\text{full}} - \text{AUC}_{(-t)}$$

This is computed under the active integration rule and BLQ/missingness policy (`--integration`, `--blq-*`, `--missing-policy`), with the ordinary-AUC semantics of `calculate`: removing a cell bridges across it only when missing values are bridged. For linear trapezoids with no gaps, at interior index $k$:
$$\Delta \text{AUC}(t_k) = \frac{1}{2}\left[ (t_{k+1} - t_{k-1}) C_k - (t_{k+1} - t_k) C_{k-1} - (t_k - t_{k-1}) C_{k+1} \right]$$

```rust
use opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto;

let sens = compute_metric_sensitivity_and_loto(&engine, &batch, MetricId::AucLast, &exposure)?;
println!("Profile 0 point derivatives: {:?}", sens.point_derivatives.row(0));
println!("Profile 0 LOTO delta impacts: {:?}", sens.loto_delta_impacts.row(0));
println!("Max leverage time index: {}", sens.max_leverage_time_indices[0]);
```

### 2. Decision Sensitivity Derivatives ($\frac{\partial \text{GMR}}{\partial C_{i,p,t}}$)
Computes the exact closed-form derivative of the trial Geometric Mean Ratio (GMR) w.r.t. every single blood draw:

$$\frac{\partial \text{GMR}}{\partial C_{i,p,t}} = \text{GMR} \cdot \left( \pm \frac{1}{2 n_{\text{seq}}} \right) \cdot \frac{1}{Y_{i,p}} \cdot \frac{\partial Y_{i,p}}{\partial C_{i,p,t}}$$

This generates the **Decision Sensitivity Heatmap**, identifying high-leverage points that control study pass/fail margins. `compute_decision_sensitivity`
(`opnca-tensor-engine::bioequivalence`, see [Chapter 12, §5]({{ '/guide/12_bioequivalence_and_statistical_engine.html' | relative_url }})) is specifically the
**crossover/GMR treatment-contrast** case — it requires a `CrossoverDesignSpec`. For a
single-arm cohort, a non-2-sequence design, or any metric whose natural summary isn't a
treatment ratio, use Tier 5 below instead.

---

## Tier 5: Design-Independent Cohort Bias Sensitivity

Tier 4's decision sensitivity answers "how much does this sample move the *treatment
contrast*?" — a question that only makes sense for a paired crossover design. But the same
underlying concern — *does an outlier, or a decision to exclude/impute it, materially bias
the reported cohort result?* — applies just as well to a plain cohort summary, independent
of study design. `compute_cohort_mean_sensitivity` answers that directly, for any batch:

- For a metric conventionally summarized as a **geometric mean** (AUC, Cmax, lambda_z,
  Clast — see [`default_mean_kind_for_metric`]):
  $$\frac{\partial \,\text{GM}}{\partial C_{i,p,t}} = \text{GM} \cdot \frac{1}{N} \cdot \frac{1}{Y_{i,p}} \cdot \frac{\partial Y_{i,p}}{\partial C_{i,p,t}}$$
  the direct generalization of Tier 4's GMR Jacobian, with the crossover-contrast weight
  $\pm \frac{1}{2 n_{\text{seq}}}$ replaced by the design-independent $\frac{1}{N}$.
- For a metric conventionally summarized as an **arithmetic mean** (Tmax):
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

A real, worth-remembering property of this math: because $\frac{\partial \,\text{GM}}{\partial C_{i,p,t}}$
is *inversely* proportional to the profile's own $Y_{i,p}$, a point that's already part of an
unusually large profile has *smaller* leverage on the reported geometric mean than the same
absolute concentration would have in a typical profile — the geometric mean dampens the
influence of a contributor that's already large, proportionally. This is a genuine, if
counter-intuitive, property of log-scale summaries, not an artifact.

`Tmax`'s own per-point derivative is always `0.0` here (and `top_influential_samples` is
correspondingly empty) — Tmax is a *selection* (the argmax time), not a smooth function of
any single concentration, so there is no meaningful per-point sensitivity to report; the
cohort arithmetic mean itself (`bias.cohort_mean`) is still computed and useful.

Like Tier 1-3, this respects the batch's BLQ/missing/excluded masks (via the same
`usable_mask` every other tier already uses) and requires at least 2 profiles; for a
geometric-mean metric, every profile must have strictly positive quantifiable exposure.

---

## Practical Execution: CLI & R Interface

Users do not need to write Rust code or recompile crates to screen outliers. Both the CLI and R package provide full multi-tiered screening.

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
```

`--scale` defaults to `identity` (unchanged prior behavior) — pass `--scale log` to screen
Tiers 1-3 on log-concentration/log-metric values instead. `--blq-col`/`--missing-col`/
`--excluded-col`/`--lloq-col` wire the same BLQ/missingness columns the rest of the CLI
(`calculate`, `morphometry`, ...) already supports; omitting them means every observed
point is treated as usable, exactly as before these flags existed.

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

> **Warning: Post-hoc removal of outlier samples deflates error variance and inflates Type 1 error.**
> Removing data points based on post-hoc distance thresholds truncates the error distribution tails, deflating estimated intra-subject variance ($\hat{s}_w^2 < \sigma_w^2$) and artificially narrowing confidence intervals. At regulatory equivalence boundaries ($\text{GMR} = 1.25$), this causes false-positive bioequivalence inflation (~7–15%).
{: .warning }

### Regulatory Best Practices:
1. **Root-Cause Investigation**: Use Tier 1–5 screening to identify potential analytical assay contamination or sample mix-ups.
2. **Sensitivity Scenarios Only**: Run outlier-masked evaluations as secondary sensitivity analyses alongside the primary unadjusted dataset.
3. **Automatic Quality Flags**: A calculation on an outlier-masked batch receives
   [`QualityFlag::PostHocOutlierExclusion`]({{ '/guide/10_quality_flags.html' | relative_url }}),
   making the post-hoc exclusion visible in the result.
