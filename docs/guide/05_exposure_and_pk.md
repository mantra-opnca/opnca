---
layout: default
title: "5. Exposure & Route Identifiability"
description: "Trapezoidal integration methods, partial interval AUC reuse, and route-conditioned clearance/volume identifiability."
---

## Exposure Integration Methods

`opnca` provides exact whole-batch implementations of exposure integration metrics ($AUC$ and $AUMC$) across all sampling intervals:

$$\Delta t_i = t_i - t_{i-1}, \qquad \Delta C_i = C_i - C_{i-1}$$

### 1. Linear Trapezoidal Rule (`linear`)
Used when concentration is rising, or for entire profiles when strictly linear integration is requested:

$$\Delta AUC_i = \frac{C_{i-1} + C_i}{2} \Delta t_i$$

$$\Delta AUMC_i = \frac{t_{i-1} C_{i-1} + t_i C_i}{2} \Delta t_i$$

### 2. Linear-Up / Log-Down Rule (`linear-up-log-down`, Hybrid Default)
Pharmacokinetic standard rule (e.g. PKNCA, Phoenix WinNonlin):
- **Rising or Flat Segments ($C_i \ge C_{i-1}$)**: Integrated using the linear trapezoidal rule.
- **Declining Segments ($C_i < C_{i-1}$ and $C_i > 0$)**: Integrated using the logarithmic trapezoidal rule:

$$\Delta AUC_i = \frac{C_{i-1} - C_i}{\ln(C_{i-1} / C_i)} \Delta t_i$$

$$\Delta AUMC_i = \frac{t_{i-1} C_{i-1} - t_i C_i}{\ln(C_{i-1} / C_i)} \Delta t_i + \frac{C_{i-1} - C_i}{(\ln(C_{i-1} / C_i))^2} \Delta t_i$$

### Stable Numerical Bridging Functions
When $C_i \approx C_{i-1}$, the direct logarithmic quotient $\frac{C_{i-1} - C_i}{\ln(C_{i-1} / C_i)}$ suffers from floating-point division by near-zero. `opnca` uses numerically stable series expansions ($\phi_1, \phi_2$ bridges) to guarantee machine-precision evaluation across the entire domain.

---

## Partial-Interval AUC ($AUC_{t_1 - t_2}$)

Partial-interval AUCs are required in bioequivalence studies, pediatric dose scaling, and multi-dose regimens.

### Fast Cumulative-Reuse Integration
Rather than re-integrating each profile from scratch for each requested partial interval $[t_1, t_2]$, `opnca` precomputes cumulative exposure prefix tensors in a single forward pass:

$$\text{PrefixAUC}_j = \sum_{k=1}^j \Delta AUC_k$$

For any requested interval $[t_a, t_b]$:
1. Locate boundary indices $j_a, j_b$ via batch vector search (`searchsorted_right_time`).
2. Evaluate boundary bridging interpolation in $O(1)$ time.
3. Compute partial exposure:
   $$AUC_{t_a - t_b} = \text{PrefixAUC}_{j_b} - \text{PrefixAUC}_{j_a} + \text{BoundaryAdjustments}$$

This yields up to **12x higher throughput** over naive re-integration when evaluating multiple partial windows.

---

## Clearance & Distribution Volume Metrics

Primary clearance and volume metrics depend strictly on the **route of administration** and available systemic observations:

```
                            Dosing Route
                                 │
         ┌───────────────────────┴───────────────────────┐
         ▼                                               ▼
┌─────────────────────────────────┐     ┌─────────────────────────────────┐
│        Intravenous (IV)         │     │     Extravascular (Oral, SC)    │
├─────────────────────────────────┤     ├─────────────────────────────────┤
│ Systemic Bioavailability F = 1  │     │ Systemic Bioavailability F < 1  │
│                                 │     │                                 │
│ • Systemic Clearance (CL):      │     │ • Apparent Clearance (CL/F):    │
│   CL = Dose / AUC_inf           │     │   CL/F = Dose / AUC_inf         │
│                                 │     │                                 │
│ • Apparent Volume (Vz):         │     │ • Apparent Volume (Vz/F):       │
│   Vz = CL / λz                  │     │   Vz/F = (CL/F) / λz            │
│                                 │     │                                 │
│ • Steady-State Volume (Vss):    │     │ • Systemic Vss:                 │
│   Vss = CL · MRT_system         │     │   NOT IDENTIFIABLE (Rejected)   │
└─────────────────────────────────┘     └─────────────────────────────────┘
```

### Route-Dependent Identifiability Rules

1. **Intravenous Bolus (`iv_bolus`)**:
   - $CL = \frac{\text{Dose}}{AUC_{\infty,\text{obs}}}$
   - $V_z = \frac{CL}{\lambda_z}$
   - $MRT_{\infty} = \frac{AUMC_{\infty,\text{obs}}}{AUC_{\infty,\text{obs}}}$
   - $V_{ss} = CL \times MRT_{\infty}$

2. **Intravenous Infusion (`iv_infusion`)**:
   - Infusion duration $T_{\text{inf}}$ introduces a zero-order input correction:
   - $MRT_{\text{system}} = MRT_{\infty} - \frac{T_{\text{inf}}}{2}$
   - $V_{ss} = CL \times MRT_{\text{system}}$

3. **Extravascular Dosing (`extravascular`)**:
   - $CL/F = \frac{\text{Dose}}{AUC_{\infty,\text{obs}}}$
   - $V_z/F = \frac{CL/F}{\lambda_z}$
   - **Systemic $V_{ss}$ Restriction**: Under extravascular dosing, systemic $V_{ss}$ cannot be identified without an explicit bioavailability assumption or IV cross-over data. `opnca` flags unidentifiable systemic metrics with `ResultStatus::NotIdentifiable` and `QualityFlag::RouteMetricNotIdentifiable`.

---

## Dose-Normalized Metrics

For dose-proportionality assessments, `opnca` calculates dose-normalized parameters:

- **$C_{\max} / D$**: `CmaxDoseNormalized` $= \frac{C_{\max}}{\text{Dose}}$
- **$AUC_{\text{last}} / D$**: `AucLastDoseNormalized` $= \frac{AUC_{\text{last}}}{\text{Dose}}$
