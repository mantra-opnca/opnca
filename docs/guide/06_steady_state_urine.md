---
layout: default
title: "6. Steady State & Urinalysis"
description: "Multiple dosing intervals, accumulation ratios, steady-state metrics, and urinary excretion parameters."
parent: "User Guide"
nav_order: 6
---

## Multiple Dosing & Steady-State Metrics

In multiple-dose pharmacokinetic studies, noncompartmental parameters are evaluated across a single dosing interval $\tau$ after steady state has been reached.

### Supplying $\tau$

Steady-state metrics run only when a dosing interval is supplied. Pass a per-row column with `--interval-col TAU` (read from each profile's first retained, non-excluded row), or a single value for every profile with `--tau 12`; the two flags are mutually exclusive. Without either, the steady-state metrics (AUC$\_\tau$, $C\_{\text{avg},ss}$, fluctuation, swing, peak/trough ratio, $R\_{ac}$) are reported as not identifiable.

Each input profile is taken to be one dosing interval at steady state, with time measured from that interval's dose. A longer multi-dose profile is not segmented into intervals.

### 1. Dosing Interval Exposure ($AUC_\tau$)
The area under the concentration-time curve over one full dosing interval $[0, \tau]$ is evaluated with the partial-interval integration described in [Chapter 5]({{ '/guide/05_exposure_and_pk.html' | relative_url }}):

$$AUC_\tau = \int_0^\tau C(t) \, dt$$

### 2. Steady-State Concentration Extremes
- $C_{\max,ss}$: Peak concentration observed within the steady-state interval $[0, \tau]$.
- $C_{\min,ss}$: Trough concentration observed at the end of the interval (predose to next administration).
- Average Steady-State Concentration ($C_{\text{avg},ss}$):
  $$C_{\text{avg},ss} = \frac{AUC_\tau}{\tau}$$

### 3. Fluctuation & Swing Ratios
- Degree of Fluctuation ($\%DF$):
  $$\%DF = 100 \times \frac{C_{\max,ss} - C_{\min,ss}}{C_{\text{avg},ss}}$$
- Percent Swing ($\%\text{Swing}$):
  $$\%\text{Swing} = 100 \times \frac{C_{\max,ss} - C_{\min,ss}}{C_{\min,ss}}$$
- Peak-to-Trough Ratio:
  $$\text{PTR} = \frac{C_{\max,ss}}{C_{\min,ss}}$$

---

## Accumulation Ratio ($R_{\text{acc},AUC}$)

The accumulation ratio quantifies the degree of drug accumulation upon repeated dosing:

$$R_{\text{acc},AUC} = \frac{AUC_{\tau,\text{steady-state}}}{AUC_{\tau,\text{first-dose}}}$$

### Explicit Tensor Joins (No Row Order Assumption)
In `opnca`, matching steady-state profile rows to their corresponding single-dose profile rows is executed through an explicit index gather tensor (`BatchMetadata.first_dose_profile_index`), so no adjacency or sort order of the input rows is assumed.

```
Steady-State Profiles (Occasion 2)           First-Dose Profiles (Occasion 1)
   Row 10: Subj 01 AUC_tau = 180.5   ──────►   Row 01: Subj 01 AUC_tau = 100.2
   Row 11: Subj 02 AUC_tau = 240.0   ──────►   Row 02: Subj 02 AUC_tau = 120.0
                                                
   Result: R_acc = [1.801, 2.000] (computed via batch tensor gather)
```

---

## Urinary Excretion & Renal Clearance

Urinary collection intervals ($u \in U$) typically follow a different schedule than blood plasma samples, and `opnca` thus maintains urinary collection data in an orthogonal structure (`UrineCollectionData`).

```
Urinary Data Tensors (N × U):
 • Concentration:  C_urine
 • Volume:         V_urine
 • Quality Masks:  volume_known, interval_complete
```

### 1. Cumulative Amount Excreted ($Ae$)
Total drug excreted in urine across complete collection intervals:

$$Ae = \sum_{u=1}^U C_{\text{urine},u} \times V_{\text{urine},u}$$

### 2. Fraction of Dose Excreted ($fe$)
Fraction of the administered dose recovered intact in urine:

$$fe = \frac{Ae}{\text{Dose}}$$

### 3. Renal Clearance ($CL_r$)
Calculated by relating urinary excretion to systemic plasma exposure over the matched collection window:

$$CL_r = \frac{Ae}{AUC_{\text{last}}}$$

### Incomplete Collection Handling
If any collection interval is flagged as incomplete (`interval_complete = false`) or has an unknown volume (`volume_known = false`), `opnca` halts the urinary recovery reductions and sets the `QualityFlag::UrineCollectionIncomplete` flag, so that no underestimated clearance value is emitted.
