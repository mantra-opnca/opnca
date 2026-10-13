---
layout: default
title: "5. Exposure & Route Identifiability"
description: "Trapezoidal integration methods, partial interval AUC reuse, and route-conditioned clearance/volume identifiability."
parent: "User Guide"
nav_order: 5
---

## Exposure Integration Methods

`opnca` provides whole-batch implementations of the selected exposure integration
policies for AUC and AUMC across sampling intervals:

$$\Delta t_i = t_i - t_{i-1}, \qquad \Delta C_i = C_i - C_{i-1}$$

### 1. Linear Trapezoidal Rule (`linear`)
Used when concentration is rising, or for entire profiles when strictly linear integration is requested:

$$\Delta AUC_i = \frac{C_{i-1} + C_i}{2} \Delta t_i$$

$$\Delta AUMC_i = \frac{t_{i-1} C_{i-1} + t_i C_i}{2} \Delta t_i$$

That AUMC form is the ordinary trapezoid applied to the sampled $(t, t\,C)$ points —
the convention Phoenix WinNonlin and PKNCA (`aumcintegrate_linear`) use, and
`opnca`'s default (`--aumc-linear-rule trapezoid-on-moment`, R `aumc_linear_rule`,
TOML `[integration] aumc_linear_rule`). It is *not* the exact integral of $t\,C(t)$ for
a linearly interpolated $C$; that is available as the opt-in
`exact-piecewise-linear` rule:

$$\Delta AUMC_i^{\text{exact}} = \frac{\Delta t_i}{6}\left[(2t_{i-1}+t_i)\,C_{i-1} + (t_{i-1}+2t_i)\,C_i\right]$$

The two differ per segment by exactly $\Delta t_i^2\,\Delta C_i / 6$, so they agree
only across constant-concentration segments; under linear-up/log-down the choice
affects every *rising* (absorption-phase) segment, and therefore $AUMC$, $MRT$, and
$V_{ss}$. `validation/pknca-fixtures/aumc_linear_extravascular.json` pins the default
against PKNCA and is documented to fail under the exact rule by that exact gap.
Log-integrated segments are unaffected by this setting.

### 2. Linear-Up / Log-Down Rule (`linear-up-log-down`, Hybrid Default)
Pharmacokinetic standard rule (e.g. PKNCA, Phoenix WinNonlin):
- **Rising or Flat Segments ($C_i \ge C_{i-1}$)**: Integrated using the linear trapezoidal rule.
- **Declining Segments ($C_i < C_{i-1}$ and $C_i > 0$)**: Integrated using the logarithmic trapezoidal rule:

$$\Delta AUC_i = \frac{C_{i-1} - C_i}{\ln(C_{i-1} / C_i)} \Delta t_i$$

$$\Delta AUMC_i = \frac{t_{i-1} C_{i-1} - t_i C_i}{\ln(C_{i-1} / C_i)} \Delta t_i + \frac{C_{i-1} - C_i}{(\ln(C_{i-1} / C_i))^2} \Delta t_i^2$$

This log-segment AUMC is the exact first moment of an exponentially declining segment
and is algebraically identical to PKNCA's `aumcintegrate_log`; it does not depend on
`aumc_linear_rule`.

### 3. Pure Log-Down Rule (`log-down`)
Logarithmic trapezoids on **every** segment whose endpoints are both positive and unequal,
rising segments included; segments with a zero endpoint or equal endpoints stay linear.
The segment formulas are the logarithmic ones above (for a rising segment
$\ln(C_{i-1}/C_i) < 0$, and the quotient is still positive and well defined). It
differs from `linear-up-log-down` exactly through the rising segments, so on a profile
with no rise the two coincide, and on an absorption profile it integrates the rise as an
exponential rather than a straight line.

This rule is `opnca`'s own documented option and has no PKNCA comparator: PKNCA's
`auc.method` offers `linear`, `lin up/log down` and `lin-log`, and none of them
log-integrates a rising segment (checked against PKNCA 0.12.1.9000). It is validated
against closed forms (exact exponential segments) and against the independent reference
engine, not against PKNCA. `AUClast`,
`AUMClast`, `AUC_\infty`, partial AUC, $AUC_\tau$, urine renal clearance and the
dose-normalised exposure, bioequivalence and outlier screening all follow the rule you
select (`--integration`, R `integration`). The partial-interval boundary correction is
always linear, whatever the rule.

### Stable Numerical Bridging Functions
When $C_i \approx C_{i-1}$, the direct logarithmic quotient $\frac{C_{i-1} - C_i}{\ln(C_{i-1} / C_i)}$ suffers from floating-point division by near-zero. `opnca` uses stable series expansions ($\phi_1, \phi_2$ bridges) near that limit and tests the transition numerically.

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

```mermaid
flowchart TB
    ROUTE["Dosing Route"]

    subgraph IV["Intravenous (IV) — Systemic Bioavailability F = 1"]
        direction TB
        IV_CL["Systemic Clearance (CL):<br/>CL = Dose / AUC_inf"]
        IV_VZ["Apparent Volume (Vz):<br/>Vz = CL / λz"]
        IV_VSS["Steady-State Volume (Vss):<br/>Vss = CL · MRT_system"]
    end

    subgraph EXTRA["Extravascular (Oral, SC) — Systemic Bioavailability F < 1"]
        direction TB
        EX_CL["Apparent Clearance (CL/F):<br/>CL/F = Dose / AUC_inf"]
        EX_VZ["Apparent Volume (Vz/F):<br/>Vz/F = (CL/F) / λz"]
        EX_VSS["Systemic Vss:<br/>NOT IDENTIFIABLE (Rejected)"]
    end

    ROUTE --> IV
    ROUTE --> EXTRA

    style IV fill:#dcfce7,stroke:#16a34a
    style EXTRA fill:#fee2e2,stroke:#dc2626
```

### Route-Dependent Identifiability Rules

1. **Intravenous Bolus (`iv_bolus`)**:
   - $CL = \frac{\text{Dose}}{AUC_{\infty,\text{obs}}}$
   - $V_z = \frac{CL}{\lambda_z}$
   - $MRT_{\infty} = \frac{AUMC_{\infty,\text{obs}}}{AUC_{\infty,\text{obs}}}$
   - $V_{ss} = CL \times MRT_{\infty}$
   - **No sample at the dose time**: time is elapsed from dosing, so a profile whose first sample is after $t = 0$ would otherwise lose the area from $0$ to that sample, overstating $CL$, $V_z$ and $V_{ss}$. By default (`--iv-bolus-c0 back-extrapolate`, R `iv_bolus_c0`, TOML `[integration] iv_bolus_c0`) `opnca` back-extrapolates $C_0 = C_1 e^{k t_1}$ with $k = \ln(C_1/C_2)/(t_2 - t_1)$ from the first two samples (requires $C_1 > C_2 > 0$), adds the $(0, C_0) \to (t_1, C_1)$ segment using the profile's integration rule, and flags the affected metrics `c0_back_extrapolated`. With `--iv-bolus-c0 none`, or when $C_0$ is not estimable, the area is omitted, the values stay numeric, the metrics are flagged `leading_area_missing`, and a warning names the profiles. $C_{\max}$, $T_{\max}$ and the terminal fit never use the extrapolated $C_0$. Applies to bolus profiles only, to the fused and APSO exposure paths alike, and to bioequivalence and outlier screening; steady-state $AUC_\tau$ is not extended. See spec §5.8.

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
