---
layout: default
title: "11. Outlier Detection & Metric Sensitivity"
description: "Multi-tiered outlier detection across concentration observations, trajectory covariance, scalar metrics (dAUC, dCmax), and analytical decision leverage."
---

## Overview

Pharmacokinetic datasets frequently exhibit anomalous data points resulting from assay interference, transcription errors, enterohepatic recirculation, or erratic gastric emptying. In noncompartmental analysis (NCA), treating all outliers as scalar univariate deviations at isolated time points misses kinetic context and risks severe regulatory non-compliance.

`opnca` implements a **multi-tiered, tensor-native outlier and sensitivity framework** that evaluates anomalies at four distinct levels:

```
┌─────────────────────────────────────────────────────────────────────────┐
│ TIER 1: POINT-LEVEL OBSERVATIONS                                        │
│ Cross-subject distribution fences (Z-Score, MAD, IQR, Dixon Q, Grubbs)  │
│ + Local continuous kinetic curvature (Δ²C_{i,p,t})                      │
├─────────────────────────────────────────────────────────────────────────┤
│ TIER 2: WHOLE-TRAJECTORY COVARIANCE                                     │
│ Regularized Mahalanobis distance D_M(C_i, μ) across the sampling grid   │
├─────────────────────────────────────────────────────────────────────────┤
│ TIER 3: METRIC-LEVEL & PAIRED CROSSOVER DELTAS                          │
│ Scalar exposure fences (AUC, Cmax) + Within-subject shifts (dAUC, dCmax)│
├─────────────────────────────────────────────────────────────────────────┤
│ TIER 4: DECISION LEVERAGE & SENSITIVITY GRADIENTS                       │
│ Leave-One-Timepoint-Out (LOTO) ΔAUC(t) + Analytical Jacobians ∂GMR/∂C   │
└─────────────────────────────────────────────────────────────────────────┘
```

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

### Running Point Screening

```rust
use opnca_tensor_engine::outliers::screen_observation_outliers;
use opnca_types::PointOutlierRule;

let rules = vec![
    PointOutlierRule::ZScore { threshold: 2.5 },
    PointOutlierRule::KineticCurvature { max_curvature: 30.0 },
    PointOutlierRule::DixonsQ { alpha: 0.05 },
];

let report = screen_observation_outliers(&batch, &rules)?;
println!("Flagged {} anomalous points", report.triggers.len());
```

---

## Tier 2: Whole-Trajectory Mahalanobis Distance

Individual points may fall within isolated timepoint cutoffs while the overall trajectory is severely abnormal (e.g. parallel shifts, delayed absorption lags).

`opnca` computes regularized whole-trajectory Mahalanobis distance across the $T$-dimensional concentration coordinate space:

$$D_{M}(C_i) = \sqrt{(C_i - \bar{C})^T (\Sigma + \lambda I)^{-1} (C_i - \bar{C})}$$

where $\Sigma$ is the sample covariance matrix and $\lambda = 10^{-6} \text{Tr}(\Sigma)/T$ provides Tikhonov regularization against collinear sampling times.

```rust
use opnca_tensor_engine::outliers::detect_trajectory_outliers;

let report = detect_trajectory_outliers(&batch, 0.90)?; // 90th percentile threshold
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
Screens summary metrics ($AUC_{\text{last}}, C_{\max}, \text{AUC}_{\infty}, \lambda_z, t_{1/2}, \text{CL}, V_z$) across subjects:

```rust
use opnca_tensor_engine::outliers::screen_metric_outliers;
use opnca_types::{MetricId, PointOutlierRule};

let rules = vec![PointOutlierRule::TukeyIqr { multiplier: 1.5 }];
let auc_report = screen_metric_outliers(&auc_values, &profile_ids, MetricId::AucLast, &rules)?;
println!("Outlier AUC subjects: {:?}", auc_report.outlier_indices);
```

### 2. Within-Subject Crossover Delta Outliers ($d_{\text{AUC}}, d_{C\max}$)
In a $2\times 2$ or $2\times 4$ crossover study, individual subject half-differences:
$$d_s = \frac{1}{2}(\ln Y_{s, 1} - \ln Y_{s, 0})$$
eliminate between-subject variability. Centering within sequences yields delta residuals:
$$e_s = d_s - \bar{d}_{\text{seq}(s)}$$

Subjects with extreme $e_s$ indicate profound formulation anomalies, subject-by-treatment interactions, or period-specific non-compliance:

```rust
use opnca_tensor_engine::outliers::screen_crossover_delta_outliers;

let delta_report = screen_crossover_delta_outliers(&batch, &design, MetricId::AucLast, &rules)?;
println!("Flagged anomalous delta subjects: {:?}", delta_report.flagged_subjects);
```

---

## Tier 4: Leave-One-Timepoint-Out (LOTO) Leverage & Sensitivity

To quantify exactly how much a single suspected blood draw drives a subject's exposure or the entire trial's bioequivalence outcome, `opnca` provides analytical sensitivity and LOTO tools.

### 1. Leave-One-Timepoint-Out (LOTO) Impact
Computes the exact algebraic delta on $AUC$ and $C_{\max}$ when timepoint $t$ is removed:
$$\Delta \text{AUC}_{i,p}(t) = \text{AUC}_{\text{full}} - \text{AUC}_{(-t)}$$

For linear trapezoids at interior index $k$:
$$\Delta \text{AUC}(t_k) = \frac{1}{2}\left[ (t_{k+1} - t_{k-1}) C_k - (t_{k+1} - t_k) C_{k-1} - (t_k - t_{k-1}) C_{k+1} \right]$$

```rust
use opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto;

let sens = compute_metric_sensitivity_and_loto(&batch, MetricId::AucLast)?;
println!("Profile 0 point derivatives: {:?}", sens.point_derivatives.row(0));
println!("Profile 0 LOTO delta impacts: {:?}", sens.loto_delta_impacts.row(0));
println!("Max leverage time index: {}", sens.max_leverage_time_indices[0]);
```

### 2. Decision Sensitivity Derivatives ($\frac{\partial \text{GMR}}{\partial C_{i,p,t}}$)
Computes the exact closed-form derivative of the trial Geometric Mean Ratio (GMR) w.r.t. every single blood draw:

$$\frac{\partial \text{GMR}}{\partial C_{i,p,t}} = \text{GMR} \cdot \left( \pm \frac{1}{2 n_{\text{seq}}} \right) \cdot \frac{1}{Y_{i,p}} \cdot \frac{\partial Y_{i,p}}{\partial C_{i,p,t}}$$

This generates the **Decision Sensitivity Heatmap**, identifying high-leverage points that control study pass/fail margins.

---

## Practical Execution: CLI & R Interface

Users do not need to write Rust code or recompile crates to screen outliers. Both the CLI and R package provide full multi-tiered screening.

### 1. Command-Line Interface (`opnca outliers`)

```bash
# Multi-tiered screening with custom fences and LOTO sensitivity:
opnca outliers \
  --input clinical_study.csv \
  --zscore-threshold 3.0 \
  --mad-threshold 3.0 \
  --iqr-multiplier 1.5 \
  --dixon-alpha 0.05 \
  --grubbs-alpha 0.05 \
  --max-curvature 50.0 \
  --trajectory-quantile 0.90 \
  --metrics auclast,cmax \
  --loto-sensitivity true \
  --format table

# Export detailed screening reports as JSON or CSV:
opnca outliers --input clinical_study.csv --format json --output outlier_audit.json
```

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
  rules = rules,
  trajectory_quantile = 0.90,
  metrics = c("auclast", "cmax"),
  loto_sensitivity = TRUE,
  engine = "tensor"
)

# 3. View structured clinical results:
print(outliers)

# Inspect observation point triggers:
print(outliers$observation_outliers)

# Inspect trajectory Mahalanobis flags:
print(outliers$trajectory_outliers)

# Inspect high-leverage blood draws:
head(outliers$sensitivity_leverage)
```

---

## Regulatory Governance & Scientific Warning

> [!WARNING]
> **Post-hoc removal of outlier samples deflates error variance and inflates Type 1 error.**
> Removing data points based on post-hoc distance thresholds truncates the error distribution tails, deflating estimated intra-subject variance ($\hat{s}_w^2 < \sigma_w^2$) and artificially narrowing confidence intervals. At regulatory equivalence boundaries ($\text{GMR} = 1.25$), this causes false-positive bioequivalence inflation (~7–15%).

### Regulatory Best Practices:
1. **Root-Cause Investigation**: Use Tier 1–4 screening to identify potential analytical assay contamination or sample mix-ups.
2. **Sensitivity Scenarios Only**: Run outlier-masked evaluations as secondary sensitivity analyses alongside the primary unadjusted dataset.
3. **Automatic Quality Flags**: Any calculation on an outlier-masked batch automatically receives [`QualityFlag::PostHocOutlierExclusion`](file:///Users/jprybylski/opnca/docs/guide/10_quality_flags.html), ensuring full transparency in regulatory submissions.
