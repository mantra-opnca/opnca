---
layout: default
title: "Tensor-Native Specification"
description: "Authoritative scientific theory, operator algebra, tensor execution design, Rust architecture, and validation protocol."
parent: "Specifications & Theory"
nav_order: 1
---

# opnca: Tensor-Native Operator Noncompartmental Analysis

## Scientific theory, tensor execution design, Rust implementation, interfaces, and validation plan

**Software:** `opnca`  
**Proposed methodological name:** Tensor-Native Operator Noncompartmental Analysis, or **TNO-NCA**  
**Document status:** Research and implementation specification  
**Design premise:** A pharmacokinetic profile is an axis of a tensor, not the unit of execution.  
**Core comparison:** A tensor-native Rust engine versus a matched conventional Rust reference engine.

---

## Executive summary

`opnca` should implement noncompartmental analysis as a composition of tensor transformations, scans, masked selections, reductions, gathers, and small batched optimizations. The primary engine should operate on whole populations, sampling schedules, intervals, analytes, and optional imputation replicates as named tensor axes.

The novelty is **not** that Rust is fast, that independent subjects can be processed concurrently, or that an existing subject-by-subject algorithm can be wrapped in a matrix-shaped container. The methodological contribution is replacing profile-driven algorithmic control flow with an explicit tensor-operator calculus that evaluates the same pharmacokinetic estimands across an entire batch.

Some operations, including ordinary trapezoidal AUC, have the same asymptotic work under a good profile-wise implementation and a tensor implementation. Their possible benefits are better memory locality, fused traversal, fewer allocations, reusable intermediate arrays, and compiler-friendly execution. Other operations offer stronger mathematical improvements: evaluating every eligible terminal-regression suffix with reverse cumulative sufficient statistics changes a naïve repeated-fit procedure from approximately $O(NT^2)$ to $O(NT)$ for $N$ profiles and $T$ sampling occasions.

To distinguish these effects honestly, `opnca` should include two execution engines in the same Rust workspace:

1. **`tensor`**, the production-default tensor-native engine.
2. **`reference`**, an independently implemented conventional profile-wise Rust engine, with selectable naïve and optimized terminal-regression modes.

Single-thread, same-language, same-compiler, same-policy comparisons are the primary performance evidence. PKNCA is an external **scientific correctness comparator**, not the primary speed baseline. Its documentation reports prior cross-validation with other established NCA software, which supplies historical context but does not replace independent validation of `opnca`. [PKNCA package reference](https://cran.r-project.org/web/packages/PKNCA/refman/PKNCA.html).

Actual sampling times are first-class tensor data. There is no requirement to infer concentrations at nominal scheduled occasions. Missingness and below-the-limit-of-quantification observations are represented by masks; conventional handling, censored maximum likelihood, and multiple imputation are expressed through tensor operators wherever the underlying statistical model permits.

The proposed delivery is a Rust computational core, a standalone CLI for automation and non-R users, and an R interface built with `extendr`. The initial backend should use contiguous `f64` CPU tensors, most practically `ndarray`, while keeping a narrow backend abstraction for optional future fused runtimes or accelerators.

---

## 1. Scientific scope and falsifiable claims

### 1.1 Central thesis

For a broad and practically important class of NCA estimands, define a batch computation

$$
\mathcal F_{\theta}: (C,A,M,D,Q) \longrightarrow (Y,G),
$$

where:

- $C$ is a concentration tensor.
- $A$ is an actual-time tensor.
- $M$ is a collection of observation-state and eligibility masks.
- $D$ contains dose, route, infusion, interval, and occasion metadata.
- $Q$ contains quantification limits and other assay metadata.
- $\theta$ defines explicit scientific handling and compatibility policies.
- $Y$ is a tensor or collection of tensors containing NCA estimates.
- $G$ contains status codes, quality diagnostics, and provenance.

The proposition is that much of $\mathcal F_{\theta}$ can be expressed through a modest vocabulary of batch-wide operators, with no outer scientific execution loop over individual profiles.

This resembles array programming, in which computation is organized around array transformations and axis-wise operations rather than element-wise orchestration. It does **not** assert that NCA reduces to one ordinary matrix multiplication or that every metric is linear. [Harris et al., *Array programming with NumPy*](https://doi.org/10.1038/s41586-020-2649-2).

### 1.2 Specific hypotheses

The implementation should test, rather than assume, the following hypotheses:

1. Observed and derived NCA metrics can be represented by a shared tensor-operator graph.
2. Actual-time irregularity requires no departure from tensor-native execution.
3. Ordinary missing-value deletion can be represented by masked scans and gather operations without profile compaction loops.
4. All ordinary least-squares terminal suffix candidates can be evaluated from batch-wide reverse sufficient-statistic scans.
5. Many requested partial intervals can reuse cumulative exposure tensors instead of reintegrating the full profile.
6. Explicitly censored likelihoods and multiple-imputation workflows remain tensor-expressible, although they may require iterative optimization and additional axes.
7. Single-thread tensor execution can outperform a matched profile-wise Rust implementation for some workloads, but not necessarily all workloads.
8. Where the same sufficient-statistic mathematics is provided to an optimized profile-wise reference, any remaining difference estimates the value of tensor organization, fusion, and memory behavior.

### 1.3 Scope

Initial scientific coverage should include:

- Dense plasma concentration profiles.
- Linear, logarithmic, and linear-up/log-down exposure integration.
- AUC, AUMC, partial AUC, extrema, and time-index metrics.
- Rules-based terminal slopes, half-life, and extrapolated metrics.
- Intravenous, extravascular, and infusion-dependent derived quantities.
- Multiple-dose and steady-state metrics.
- Urinary recovery and renal-clearance calculations.
- Missingness and BLQ policies, including experimental censored-likelihood methods.
- Composite sparse-sampling AUC and variance where the design supports them.
- Multiple imputation with explicit model and uncertainty reporting.
- Rust, CLI, and R interfaces.

Explicit non-goals include compartmental parameter fitting, universal GPU acceleration, prediction of what concentration would have been at nominal scheduled times, and proprietary software licensing or testing requirements.

---

## 2. Prior work and methodological positioning

NCA methodology already contains weighted sums, piecewise integration, linear regression, sparse-design variance estimators, and censored-data methods. The proposal should not claim to have invented those components.

The plausible contribution is their integration into a single tensor-native computational calculus, together with reproducible operator-graph implementation, explicit complexity analysis, and a fair matched-language reference engine.

Relevant foundations include:

- Array-oriented scientific computing and explicit axis semantics. [Harris et al.](https://doi.org/10.1038/s41586-020-2649-2).
- Prefix sums and scans as reusable algorithmic primitives. [Blelloch, *Prefix Sums and Their Applications*](https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html).
- Practical NCA metric definitions and terminal-selection policies. [PKNCA package reference](https://cran.r-project.org/web/packages/PKNCA/refman/PKNCA.html); [PKNCA half-life calculation](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).
- Variance estimation for sparse and destructive pharmacokinetic sampling. [Bailer, 1988](https://doi.org/10.1007/BF01062139); [Nedelman et al., 1995](https://pubmed.ncbi.nlm.nih.gov/7724473/); [Holder et al., 1999](https://pubmed.ncbi.nlm.nih.gov/10473031/); [Jaki and Wolfsegger, 2012](https://doi.org/10.1002/sim.4386).
- BLQ and missing-data modeling. [Beal, 2001](https://doi.org/10.1023/A:1012299115260); [Barnett et al., 2021](https://doi.org/10.1080/19466315.2019.1701546); [Irby et al., 2021](https://doi.org/10.1002/psp4.12611).

Any publication should state that a literature search did not establish that such a formulation is unprecedented; novelty must ultimately be assessed against comprehensive prior-art review, implementation evidence, and empirical comparisons.

---

## 3. Tensor data model

### 3.1 Named axes

A minimal dense representation is

$$
C,A \in \mathbb R^{N\times T},\qquad
M \in \{0,1\}^{N\times T},
$$

where $N$ indexes profiles and $T$ indexes ordered within-profile sampling occasions.

A richer representation is

$$
C \in \mathbb R^{S\times N\times P\times J\times T\times R},
$$

with optional axes:

| Axis | Meaning | Typical use |
|---|---|---|
| $S$ | Study or schedule bucket | Shape grouping and study metadata |
| $N$ | Subject or analysis profile | Batch computation |
| $P$ | Period, dose interval, or occasion | Crossover and multiple-dose analyses |
| $J$ | Analyte or matrix | Parent/metabolite and matrix comparisons |
| $T$ | Ordered sampling index | Time-axis operators |
| $R$ | Imputation or simulation replicate | Uncertainty propagation |
| $K$ | Requested partial interval | Interval queries |
| $H$ | Terminal candidate | Regression scoring |

Not every dimension should be physically materialized. Singleton axes, broadcasting, views, and shape-specialized execution plans avoid paying for unused structure.

**Invariant:** A subject or profile may be indexed as an axis, but production metric evaluation must be dispatched as an operator on the batch tensor, not as `for profile { calculate_profile(profile) }`.

### 3.2 Actual and nominal times

Let

$$
A_{it} = \tau_{it}+\delta_{it},
$$

where $\tau$ is optional nominal sampling time and $\delta$ is actual timing deviation.

Integration, terminal regression, observed $T_{\max}$, and interval boundary calculations use actual times $A$. Nominal occasions may be retained for labels, schedule grouping, protocol windows, or cohort-level missing-data models, but concentrations are not globally remapped onto nominal times. Relevant actual times should be expressed relative to the applicable dose or analysis origin before calculating temporal moments. Regulatory guidance likewise identifies actual blood-sampling times among the data needed to reproduce pharmacokinetic and statistical analyses. [European Medicines Agency bioequivalence guideline](https://www.ema.europa.eu/en/documents/scientific-guideline/guideline-investigation-bioequivalence-rev1_en.pdf).

Actual times must be strictly increasing over usable observations after duplicate-time policy is applied. A masked padded position has no scientific interpretation and must never enter a denominator, logarithm, candidate fit, or exposure sum.

### 3.3 Orthogonal observation-state masks

Represent states separately:

$$
M^{\mathrm{struct}},\quad M^{\mathrm{obs}},\quad M^{\mathrm{BLQ}},\quad
M^{\mathrm{missing}},\quad M^{\mathrm{excluded}},\quad M^{\mathrm{dose}},\quad
M^{\mathrm{terminal}}.
$$

Definitions should distinguish:

- Structural padding from a genuine missing scheduled sample.
- Observed quantifiable concentration from left-censored BLQ concentration.
- Explicit analytical exclusion from unavailable measurement.
- Predose, infusion, postdose, and terminal-eligible observations.
- Original measurement from single or multiple model-based imputation.

Do not encode all these states as `NaN`. Invalid floating-point values can still be rejected, but semantic state must be represented explicitly because censoring and missingness imply different likelihood contributions.

### 3.4 Dense, bucketed, and segmented layouts

The recommended order is:

1. **Dense masked tensors:** simplest semantics; best first proof of tensor-native execution.
2. **Shape-bucketed dense tensors:** group schedules with comparable lengths or structures when padding is excessive.
3. **Segmented tensors:** consider only if segmented scan, segmented reduction, and segmented gather are genuinely batched backend primitives.

A ragged structure implemented as a `Vec<Profile>` followed by profile-wise loops is not a tensor-native execution backend, even when its inputs originated from a tensor.

The time dimension should generally have unit stride for scan-heavy CPU execution. Alternative layouts should be selected by measurements rather than assumed optimal. The `ndarray` documentation explicitly notes that performance depends on memory layout and recommends higher-order array operations and lockstep traversal. [Rust `ndarray` documentation](https://docs.rs/ndarray/latest/ndarray/).

### 3.5 Shape and memory accounting

A dense `f64` tensor with $N$ profiles and $T$ positions occupies approximately $8NT$ bytes per materialized field. With concentration, actual time, and seven `f64` intermediates, the order is $72NT$ bytes before masks, alignment, outputs, or temporaries.

Therefore tensor-native does not mean eagerly creating every symbolic intermediate. Execution plans should:

- Use borrowed tensor views when possible.
- Fuse elementwise transformations with reductions.
- Reuse work buffers.
- Materialize cumulative exposure only when requested metrics need it.
- Tile over extra candidate or imputation dimensions.
- Release intermediates after their final consumer.
- Measure peak memory together with runtime.

---

## 4. Tensor-operator vocabulary

Let $\mathcal D_t$, $\mathcal P_t$, and $\mathcal R_t$ denote, respectively, difference, forward cumulative scan, and reverse cumulative scan along the time axis.

Required primitive families are:

| Family | Examples | NCA role |
|---|---|---|
| Views and shape | `slice`, `reshape`, `broadcast`, `transpose` | Align axes without copying |
| Elementwise arithmetic | `add`, `mul`, `div`, `log`, `exp`, `expm1` | Integrands and transformations |
| Comparisons | `gt`, `eq`, `is_finite` | Eligibility and quality masks |
| Masked selection | `where`, `masked_fill`, `masked_apply` | BLQ rules and integration branches |
| Time differencing | `diff_time` | Actual interval widths |
| Prefix scans | `cumsum`, `cummax_index` | Cumulative AUC and previous valid samples |
| Reverse scans | `reverse_cumsum`, `reverse_cummax_index` | Terminal candidates and next valid samples |
| Axis reductions | `sum`, `max`, `argmax`, `count`, `any` | AUC, Cmax, flags, and candidate selection |
| Indexed access | `gather`, `scatter`, `searchsorted` | Tmax, endpoint brackets, and imputation |
| Fused kernels | `integrate_reduce`, `reverse_sufficient_scan` | Reduce temporary arrays and passes |
| Batched statistics | `solve_small`, `log_ndtr`, `truncated_sample` | Censored likelihood and imputation |

The graph may contain iteration over global optimization steps, requested operator stages, schedule buckets, or memory tiles. The defining restriction is that production scientific operators consume complete tensors or batches rather than dispatching individual profiles as their execution unit.

Prefix scans are mathematically established primitives rather than an ad hoc optimization. [Blelloch, 1990](https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html).

### 4.1 Explicit operator algebra

For a complete time axis of length $T$, define a first-difference matrix $D\in\mathbb R^{(T-1)\times T}$ and a midpoint matrix $B\in\mathbb R^{(T-1)\times T}$ by

$$
D_{j,j}=-1,\qquad D_{j,j+1}=1,
$$

$$
B_{j,j}=B_{j,j+1}=\frac12,
$$

with all other entries zero. For batch matrices $A,C\in\mathbb R^{N\times T}$,

$$
H=AD^\top,\qquad G=CB^\top,
$$

and the batch linear trapezoidal AUC is

$$
\operatorname{AUC}(A,C)
=\left[(AD^\top)\odot(CB^\top)\right]\mathbf 1_{T-1}.
$$

Consequently, linear AUC is linear in $C$ for fixed $A$, linear in $A$ for fixed $C$, and bilinear in the pair $(A,C)$. It is not jointly linear. Linear AUMC is linear in $C$ but generally quadratic in $A$; logarithmic AUC is nonlinear in $C$ but remains linear in interval widths when segment endpoints and integration branches remain fixed.

For additional batch axes, the time operator acts as an implicit identity-on-batch tensor product, schematically

$$
\mathcal D_t=I_{\mathrm{batch}}\otimes D.
$$

Neither $I_{\mathrm{batch}}\otimes D$ nor the dense matrix $D$ needs to be physically materialized. Backend difference and slice primitives apply the same operator directly.

Similarly, a reverse cumulative sum can be written using the upper-triangular operator

$$
U_{jk}=\mathbf 1\{k\ge j\},\qquad \mathcal R_t(x)=xU^\top.
$$

Materializing $U$ or multiplying by it densely would cost $O(T^2)$, defeating the purpose. A scan implementation applies the same linear operator in $O(T)$ work per profile axis. Thus the operator specification describes mathematical semantics; the backend chooses a structure-exploiting implementation.

Previous-valid-index scans use a different associative monoid: indices are combined by `max`, with a sentinel as the identity. Masked selection, comparisons, logarithms, and candidate argmax are nonlinear operators. The full NCA graph is therefore a composition of linear, bilinear, nonlinear, order-statistic, and masked operators, rather than a claim that the entire analysis is one linear algebra multiplication.

---

## 5. Exposure integration as tensor calculus

### 5.1 Adjacent valid observations

For a complete rectangular profile, define left and right views:

$$
C^- = C_{:,:T-1},\qquad C^+ = C_{:,1:T},
$$

$$
A^- = A_{:,:T-1},\qquad A^+ = A_{:,1:T},\qquad H=A^+-A^-.
$$

For conventional deletion of missing observations, adjacent tensor columns are not necessarily adjacent valid observations. Construct the previous-valid index tensor using an exclusive masked prefix-maximum scan:

$$
J^-_{it}=\max\{s<t:M^{\mathrm{usable}}_{is}=1\},
$$

with a sentinel when no predecessor exists. Then gather

$$
C^-_{it}=\operatorname{gather}_t(C,J^-_{it}),\qquad
A^-_{it}=\operatorname{gather}_t(A,J^-_{it}),
$$

and let the right endpoints be the valid current positions. The resulting segment mask is

$$
V_{it}=M^{\mathrm{usable}}_{it}\land[J^-_{it}\neq\varnothing].
$$

This bridges over missing or excluded values according to the selected scientific policy **without** constructing a new per-subject compact vector and rerunning a per-subject algorithm.

If the policy instead forbids crossing a gap, augment $V$ with a gap-length, schedule-gap, or missing-state constraint.

### 5.2 Linear AUC

The segment exposure tensor is

$$
E^{\mathrm{lin}}
=\operatorname{where}\!\left(V,\;H\odot\frac{C^-+C^+}{2},\;0\right).
$$

All profile AUCs are obtained simultaneously:

$$
\operatorname{AUC}_{\mathrm{last}}
=\operatorname{reduce\_sum}_t(E^{\mathrm{lin}}).
$$

For a shared complete nominal design, the same calculation can be written as a contraction against trapezoidal weights. With profile-specific actual times, the weight tensor differs by profile:

$$
\operatorname{AUC}_i=\sum_t W_{it}C_{it}.
$$

For valid consecutive samples,

$$
W_{i0}=\frac{A_{i1}-A_{i0}}2,
$$

$$
W_{it}=\frac{A_{i,t+1}-A_{i,t-1}}2\quad(0<t<T-1),
$$

$$
W_{i,T-1}=\frac{A_{i,T-1}-A_{i,T-2}}2.
$$

Missingness modifies effective neighboring indices; the scan-and-gather representation remains more general.

### 5.3 Exact actual-time deviation identity

For unchanged concentration values and fixed valid endpoint pairs, write $A=\tau+\delta$. Linear trapezoidal AUC satisfies

$$
\operatorname{AUC}(A,C)-\operatorname{AUC}(\tau,C)
=\frac12\sum_{(r,s)\in\mathcal E}
(C_r+C_s)(\delta_s-\delta_r),
$$

where $\mathcal E$ is the set of valid segments.

This identity is exact. It requires no concentration prediction or interpolation onto nominal sampling occasions. Its tensor version is simply a masked reduction over actual-minus-nominal interval-width differences.

For interior complete-schedule samples, the concentration Jacobian is

$$
\frac{\partial\operatorname{AUC}_i}{\partial C_{it}}=W_{it},
$$

and the interior time Jacobian is

$$
\frac{\partial\operatorname{AUC}_i}{\partial A_{it}}
=\frac{C_{i,t-1}-C_{i,t+1}}2.
$$

These derivatives support timing-sensitivity diagnostics and uncertainty propagation, but they do not imply an unobserved nominal-time concentration.

If concentration and actual-time uncertainty are jointly characterized by a covariance matrix $\Sigma$, the first-order delta-method variance is

$$
\operatorname{Var}(\widehat{\mathrm{AUC}})
\approx J\Sigma J^\top,
$$

where $J$ concatenates the concentration and actual-time Jacobians. This identifies a further optional operator-based uncertainty calculation without changing the observed-time estimand.

### 5.4 Logarithmic integration

For positive declining concentrations, define

$$
q=\log(C^-/C^+),\qquad \lambda=q/H.
$$

The log-trapezoidal segment is

$$
E^{\log}=H\frac{C^--C^+}{\log C^- - \log C^+}
=HC^-\phi_1(q),
$$

where

$$
\phi_1(q)=\frac{1-e^{-q}}q.
$$

Use `expm1`, a stable logarithmic mean, or a short series when $q$ is near zero:

$$
\phi_1(q)=1-\frac q2+\frac{q^2}6-\frac{q^3}{24}+O(q^4).
$$

A linear-up/log-down policy becomes a masked tensor branch:

$$
B^{\log}=V\land(C^->0)\land(C^+>0)\land(C^+<C^-),
$$

$$
E=\operatorname{where}(B^{\log},E^{\log},E^{\mathrm{lin}}).
$$

Backends must ensure that evaluating an inactive branch does not create a domain error, overflow, or invalid quality flag. A safe masked log, sanitized denominator, or explicitly fused masked kernel is preferable to an eager `where(log(nonpositive), ...)` implementation.

For fixed concentration endpoints and fixed branch selection, logarithmic or hybrid AUC also admits an exact timing-deviation identity:

$$
\operatorname{AUC}(A,C)-\operatorname{AUC}(\tau,C)
=\sum_{(r,s)\in\mathcal E}
g(C_r,C_s)(\delta_s-\delta_r),
$$

where $g$ is the arithmetic midpoint for a linear segment and the logarithmic mean for a log-integrated segment. The identity can fail if changing time changes segment eligibility, requested interval boundaries, dose-window rules, or another policy-dependent branch.

### 5.5 First temporal moment and AUMC

Two linear-segment moment rules are defined; which one a run uses is the explicit
`IntegrationPolicy.aumc_linear_rule` setting, recorded in the execution plan.

**Default — trapezoid on the sampled moment curve** (`trapezoid-on-moment`). Standard
NCA tools (Phoenix WinNonlin, PKNCA's `aumcintegrate_linear`) apply the ordinary linear
trapezoid to the sampled points $(A, A\,C)$:

$$
E^{\mathrm{mom,trap}}
=\frac H2\left[A^-C^-+A^+C^+\right].
$$

This is the rule that makes $\mathrm{AUMC}$, $\mathrm{MRT}$, and $V_{ss}$ reproduce
those tools on the same data (`validation/pknca-fixtures/aumc_*.json`), and is the
default for that reason.

**Opt-in — exact moment of the piecewise-linear interpolant**
(`exact-piecewise-linear`). For piecewise-linear concentration, integrate the actual
time-weighted concentration exactly:

$$
E^{\mathrm{mom,lin}}
=\frac H6\left[(2A^-+A^+)C^-+(A^-+2A^+)C^+\right].
$$

The two rules differ per segment by exactly $H^2\,(C^+-C^-)/6$, so they agree only
across constant-concentration segments. Under linear-up/log-down integration the
choice affects every rising segment. The remainder of this section is written for
$E^{\mathrm{mom,lin}}$; the trapezoid rule's algebra (linear in $C$, quadratic in $A$,
bilinear per segment, associative under block merging) is identical in form.

Then

$$
\operatorname{AUMC}_{\mathrm{last}}
=\operatorname{reduce\_sum}_t\left(
\operatorname{where}(V,E^{\mathrm{mom,lin}},0)
\right).
$$

For an exponentially declining segment,

$$
E^{\mathrm{mom,log}}
=A^-E^{\log}+H^2C^-\phi_2(q),
$$

where

$$
\phi_2(q)=\frac{1-(1+q)e^{-q}}{q^2}
=\frac12-\frac q3+\frac{q^2}8+O(q^3).
$$

Actual-time deviations also have an exact AUMC expression. Define

$$
h_0=\tau^+-\tau^-,\quad d=\delta^+-\delta^-,
$$

$$
B_0=(2\tau^-+\tau^+)C^-+(\tau^-+2\tau^+)C^+,
$$

$$
B_\delta=(2\delta^-+\delta^+)C^-+(\delta^-+2\delta^+)C^+.
$$

Then each linear-moment segment satisfies

$$
E^{\mathrm{mom,lin}}(A,C)-E^{\mathrm{mom,lin}}(\tau,C)
=\frac16\left(h_0B_\delta+dB_0+dB_\delta\right).
$$

Again, no nominal-time concentration reconstruction is involved.

### 5.6 Cumulative and partial exposure

Compute the cumulative segment tensor once:

$$
P=\mathcal P_t(E).
$$

For requested interval boundaries $L,U\in\mathbb R^{N\times K}$, locate the last usable observed time at or before each boundary using batched right-sided search, predecessor lookup, or precomputed interval-index tensors:

$$
j_L=\operatorname{searchsorted}_{\mathrm{right}}(A,L)-1,\qquad
j_U=\operatorname{searchsorted}_{\mathrm{right}}(A,U)-1.
$$

With $P_j$ defined as cumulative exposure through observed position $j$, partial exposure is a difference of gathered cumulative exposures plus boundary corrections:

$$
\operatorname{AUC}_{[L,U]}
=\operatorname{gather}(P,j_U)-\operatorname{gather}(P,j_L)
+\Gamma_U-\Gamma_L.
$$

Here $\Gamma_L$ and $\Gamma_U$ are integrals from the respective left bracket times to the requested boundaries. Boundary corrections use the explicitly selected linear or logarithmic segment model only when the requested interval boundary is inside a measured segment. Out-of-support boundaries require a separate, explicitly configured extrapolation or rejection policy. This is ordinary interval endpoint handling; it is not wholesale conversion of observed concentrations to a nominal-time schedule.

For $K$ intervals, reintegrating every profile for every query can cost $O(NKT)$. Prefix exposure plus binary searches costs approximately $O(NT+NK\log T)$, or $O(NT+NK)$ when boundary indices are already known or can be obtained in a batched linear merge.

### 5.7 Threshold duration and other integrals

Time above a threshold $q$ is also segment-local. For linear concentration, form the crossing fraction

$$
r=\frac{q-C^-}{C^+-C^-},
$$

clip valid crossings to $[0,1]$, determine the above-threshold segment fraction with masks, and reduce $H\odot f_{\mathrm{above}}$ over time. Log-linear crossing uses

$$
r=\frac{\log q-\log C^-}{\log C^+-\log C^-}.
$$

Other piecewise-integral metrics can be added by defining a segment kernel and then reusing the same scan and reduction infrastructure.

### 5.8 IV-bolus segment from the dose time

Time is elapsed from dosing, so the dose time is $A=0$. For an intravenous-bolus profile whose first usable sample is at $A_1>0$ (no sample at the dose time), integration that starts at that sample omits $\int_0^{A_1}C\,dt$; $\mathrm{AUC}_{\mathrm{last}}$, $\mathrm{AUMC}_{\mathrm{last}}$, $\mathrm{AUC}_\infty$ and everything derived from them ($CL$, $V_z$, $V_{ss}$, $MRT$, percent extrapolated) would then be biased (area low, $CL$ and volumes high) with nothing in the output to say so.

The default policy (`iv_bolus_c0 = back-extrapolate`) estimates $C_0$ log-linearly from the first two usable samples $(A_1,C_1)$, $(A_2,C_2)$ when $A_2>A_1>0$ and $C_1>C_2>0$:

$$
k=\frac{\ln(C_1/C_2)}{A_2-A_1},\qquad C_0=C_1e^{kA_1},
$$

and adds one extra segment $(0,C_0)\to(A_1,C_1)$, integrated with the profile's own segment rule (linear trapezoid, or the logarithmic rule that applies to a declining segment; the first moment uses the active linear-segment AUMC rule with a zero moment at $A=0$). This is the WinNonlin/PKNCA/NonCompart convention for bolus data. The added area is additive in the AUC/AUMC accumulators, so it is applied identically after the fused, eager and associative (APSO) exposure paths; the associative monoid itself covers observed samples only. $C_0$ is never used for $C_{\max}$, $T_{\max}$, $C_{\mathrm{last}}$ or the terminal regression, which stay observed-only. Extravascular and infusion profiles, and bolus profiles with a usable sample at $A\le 0$, are not affected.

Outcomes are explicit per profile and carried as quality flags on every metric derived from the area from the dose time:

| Situation | Leading area | Flag |
|---|---|---|
| Not IV bolus, or a usable sample at $A\le 0$ | none needed | none |
| Gap, policy `back-extrapolate`, $C_0$ estimable | added | `C0BackExtrapolated` |
| Gap, policy `none`, or $C_0$ not estimable (fewer than two samples, $A_2\le A_1$, $C_2\le 0$, $C_1\le C_2$) | omitted | `LeadingAreaMissing` |

Values remain numeric with status `ok`; the flag is the discriminator and a CLI/R warning names every `LeadingAreaMissing` profile. The extrapolation is a model-based extrapolation of observed data in the same sense as the $\mathrm{AUC}_\infty$ tail, so the estimand remains `ObservedOnly` and the flag distinguishes it; it is not a likelihood-based or imputed estimate. The sensitivity quantities used by bioequivalence decision sensitivity and outlier leave-one-timepoint-out include the leading segment, including the chain rule through $C_0$ and re-estimation of $C_0$ when either of the first two samples is removed. Not covered: steady-state/partial-interval metrics that integrate from the dose time through the partial-AUC path ($\mathrm{AUC}_\tau$, $C_{\mathrm{avg,ss}}$, $R_{\mathrm{ac}}$) are not extended and carry `LeadingAreaMissing` for such profiles; $C_0$ and $T_{\mathrm{lag}}$ remain unsupported metrics.

---

## 6. Recovering standard NCA metrics

### 6.1 Shared operator graph

```mermaid
flowchart TD
    INPUT["Concentration, actual time, masks"] --> SEG["Masked segment kernels"]
    INPUT --> EXT["Masked extrema and gather"]
    INPUT --> TERM["Reverse terminal scans"]
    SEG --> EXPO["AUC, AUMC, cumulative exposure"]
    TERM --> LAM["Terminal slope and diagnostics"]
    EXPO --> DER["Extrapolated and derived metrics"]
    EXT --> DER
    LAM --> DER
    DOSE["Dose, route, interval metadata"] --> DER
```

An execution planner should compute only the graph nodes required by requested metrics and share nodes consumed by multiple outputs.

### 6.2 Observed concentrations and times

| Metric | Tensor expression | Notes |
|---|---|---|
| $C_{\max}$ | $\operatorname{masked\_max}_t(C,M)$ | Tie policy explicit |
| $T_{\max}$ | $\operatorname{gather}_t(A,\operatorname{masked\_argmax}_t C)$ | Usually earliest maximum |
| $C_{\min}$ | $\operatorname{masked\_min}_t(C,M)$ | Interval and state dependent |
| $T_{\min}$ | Gather actual time at selected minimum | Tie policy explicit |
| $C_{\mathrm{last}}$ | Gather at reverse-selected last usable index | Observed or predicted variants distinguished |
| $T_{\mathrm{last}}$ | Gather actual time at last usable index | Actual, not nominal, time |
| $C_0$ | Observed predose value or explicit back-extrapolation | Policy dependent; IV-bolus back-extrapolation feeds the dose-time segment of §5.8 but $C_0$ is not yet a reportable metric |
| $T_{\mathrm{lag}}$ | First eligible positive or quantifiable time | Assay-state rules explicit |

### 6.3 Exposure and terminal metrics

| Metric | Expression |
|---|---|
| $\mathrm{AUC}_{\mathrm{last}}$ | $\sum_t E_t$ |
| $\mathrm{AUC}_{[a,b]}$ | Gathered cumulative exposure plus endpoint corrections |
| $\mathrm{AUC}_{\tau}$ | Partial AUC over a dosing interval |
| $\mathrm{AUMC}_{\mathrm{last}}$ | $\sum_t E_t^{\mathrm{mom}}$ |
| $\lambda_z$ | Negative selected log-concentration slope |
| $t_{1/2}$ | $\log(2)/\lambda_z$ |
| $\mathrm{AUC}_{\infty,\mathrm{obs}}$ | $\mathrm{AUC}\_{\mathrm{last}}+C\_{\mathrm{last}}/\lambda_z$ |
| $\mathrm{AUC}_{\infty,\mathrm{pred}}$ | $\mathrm{AUC}\_{\mathrm{last}}+\widehat C\_{\mathrm{last}}/\lambda_z$ |
| $\%\mathrm{AUC}_{\mathrm{extra}}$ | $100(\mathrm{AUC}\_\infty-\mathrm{AUC}\_{\mathrm{last}})/\mathrm{AUC}_\infty$ |
| $\mathrm{AUMC}_{\infty,\mathrm{obs}}$ | $\mathrm{AUMC}\_{\mathrm{last}}+T\_{\mathrm{last}}C_{\mathrm{last}}/\lambda_z+C_{\mathrm{last}}/\lambda_z^2$ |
| $\mathrm{AUMC}_{\infty,\mathrm{pred}}$ | Same tail expression with $\widehat C_{\mathrm{last}}$ |
| Terminal span | $T_{\mathrm{last}}-T_{\mathrm{first,terminal}}$ |
| Number of terminal half-lives | Terminal span divided by $t_{1/2}$ |

All these outputs are reductions, scans, indexed selections, and elementwise transformations over retained batch axes.

### 6.4 Clearance, volume, and residence metrics

For intravenously administered dose $d$:

$$
CL=\frac d{\mathrm{AUC}_\infty},\qquad
V_z=\frac{CL}{\lambda_z}=\frac d{\lambda_z\mathrm{AUC}_\infty}.
$$

For extravascular dose:

$$
\frac{CL}{F}=\frac d{\mathrm{AUC}_\infty},\qquad
\frac{V_z}{F}=\frac d{\lambda_z\mathrm{AUC}_\infty}.
$$

For an IV bolus without a dose-time sample, $\mathrm{AUC}_\infty$ includes the back-extrapolated dose-time segment of §5.8 by default, and $CL$, $V_z$, $V_{ss}$ carry `C0BackExtrapolated` (or `LeadingAreaMissing` when it could not be added).

The uncorrected residence ratio is

$$
MRT_\infty=\frac{\mathrm{AUMC}_\infty}{\mathrm{AUC}_\infty}.
$$

For an IV bolus, a standard noncompartmental steady-state volume is

$$
V_{ss}=CL\cdot MRT_\infty.
$$

For constant-rate IV infusion of duration $T_{\mathrm{inf}}$, the input-duration-corrected residence time is

$$
MRT_{\mathrm{system}}=MRT_\infty-\frac{T_{\mathrm{inf}}}{2},
$$

and

$$
V_{ss}=CL\cdot MRT_{\mathrm{system}}.
$$

For extravascular input, residence metrics generally include absorption or input contributions; the engine must not present an identifiable systemic $V_{ss}$ unless the route-specific assumptions support it.

### 6.5 Steady-state and multiple-dose metrics

Let $\tau$ denote dosing interval duration:

$$
C_{\mathrm{avg,ss}}=\frac{\mathrm{AUC}_{\tau,ss}}\tau,
$$

$$
\mathrm{Fluctuation}(\%)
=100\frac{C_{\max,ss}-C_{\min,ss}}{C_{\mathrm{avg,ss}}},
$$

$$
\mathrm{Swing}(\%)
=100\frac{C_{\max,ss}-C_{\min,ss}}{C_{\min,ss}},
$$

$$
\mathrm{PeakTroughRatio}=\frac{C_{\max,ss}}{C_{\min,ss}},
$$

$$
R_{\mathrm{acc,AUC}}
=\frac{\mathrm{AUC}_{\tau,ss}}{\mathrm{AUC}_{\tau,\mathrm{first}}}.
$$

Dose, analyte, and occasion matching are explicit tensor joins or gathers, not an assumption that profile rows happen to appear in the correct order.

### 6.6 Urine and recovery metrics

For urine collection intervals with urine concentration $C_u$ and collected volume $V_u$:

$$
\Delta A_e=C_u\odot V_u,\qquad
A_e=\operatorname{reduce\_sum}_t(\Delta A_e),
$$

$$
f_e=\frac{A_e}{d},\qquad
CL_R=\frac{A_e}{\mathrm{AUC}_{\mathrm{plasma,matched}}}.
$$

Interval-wise excretion rates are $\Delta A_e/\Delta t$. Missing collection volume and incomplete collection are distinct quality states; they cannot be silently treated as zero recovery.

### 6.7 Cross-analyte and normalized metrics

Additional retained axes support:

- Dose-normalized $C_{\max}$ and AUC.
- Parent/metabolite AUC or $C_{\max}$ ratios.
- Period-to-period exposure ratios.
- Observed or baseline-adjusted changes where adjustment is prespecified.
- Threshold duration and time to selected concentration events.

Cross-profile matching requires deterministic keys and explicit denominator validity masks.

### 6.8 Limits of the universal-operator claim

Not every conceivable NCA convention reduces to a fixed closed-form tensor expression. Examples include analyst-selected terminal points, robust regression with iterative weight changes, censored terminal models, complex multi-dose reconstruction, and protocol-specific adjudication.

The appropriate claim is therefore: **a wide practical metric library can be expressed as tensor operators plus bounded batched optimization and explicit policy selection**. Human intervention remains human intervention, and statistical iteration remains iteration.

---

## 7. Rules-based terminal-slope optimization

### 7.1 Candidate domain

Define

$$
Y=\operatorname{masked\_log}(C),\qquad X=A.
$$

Construct an eligibility mask $B$ that can include:

- Quantifiable, strictly positive concentration.
- Actual time after last dose or infusion completion.
- Exclusion of $T_{\max}$ and earlier points when required.
- Exclusion of user-marked points.
- Presence within an optional manually restricted terminal window.
- Inclusion only through the last eligible quantifiable sample.

The candidate at start index $j$ consists of eligible positions $t\ge j$ through the selected terminal endpoint. Missing and excluded positions are skipped through the mask; no compact per-profile candidate arrays are required.

PKNCA documents suffix-based half-life selection, exclusion rules, a minimum point count, adjusted-$R^2$ tolerance, and preference for more points among sufficiently similar candidates. Compatibility must be implemented against documented fixtures rather than assumed from a generic regression textbook. [PKNCA half-life calculation](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).

### 7.2 Batched reverse sufficient-statistic scans

Compute six reverse cumulative tensors:

$$
n=\mathcal R_t(B),
$$

$$
S_x=\mathcal R_t(B\odot X),\qquad
S_y=\mathcal R_t(B\odot Y),
$$

$$
S_{xx}=\mathcal R_t(B\odot X^2),\qquad
S_{xy}=\mathcal R_t(B\odot X\odot Y),\qquad
S_{yy}=\mathcal R_t(B\odot Y^2).
$$

Every retained position now represents a terminal suffix candidate for every profile.

The centered sums are

$$
Q_{xx}=S_{xx}-\frac{S_x^2}{n},\qquad
Q_{xy}=S_{xy}-\frac{S_xS_y}{n},\qquad
Q_{yy}=S_{yy}-\frac{S_y^2}{n}.
$$

The ordinary least-squares slope and intercept are

$$
\beta=\frac{Q_{xy}}{Q_{xx}},\qquad
\alpha=\frac{S_y-\beta S_x}{n}.
$$

The residual sum of squares and coefficient of determination are

$$
SSE=Q_{yy}-\frac{Q_{xy}^2}{Q_{xx}},
$$

$$
R^2=1-\frac{SSE}{Q_{yy}},
$$

and for $n>2$,

$$
R^2_{\mathrm{adj}}
=1-(1-R^2)\frac{n-1}{n-2}.
$$

The elimination-rate candidate is

$$
\lambda_z=-\beta.
$$

Compute these as masked tensor operations. Invalid $n$, repeated times, nonpositive $Q_{xx}$, negligible $Q_{yy}$, nonfinite values, or nondecaying slopes produce candidate ineligibility rather than an accidental floating-point result.

### 7.3 Numerical stability of sufficient statistics

The raw identity $S_{xx}-S_x^2/n$ can suffer cancellation when actual timestamps are large relative to within-profile spacing. The recommended mitigations are:

1. Translate each time profile by a shared batch-gathered anchor, such as the last eligible time.
2. Optionally center log concentrations using a shared profile anchor.
3. Use compensated accumulation or pairwise scan variants when needed.
4. Clip tiny negative $SSE$ values caused solely by roundoff, with a documented tolerance.
5. Compare against a high-precision or stable direct-fit reference in adversarial fixtures.

Centering by a per-profile anchor remains tensor-native because the anchor is obtained by a batch reduction/gather and broadcast over time.

### 7.4 Candidate eligibility, score, and deterministic selection

Construct a statistically valid fitted-candidate mask without applying the elimination-slope sign rule:

$$
F_{ij}
=B_{ij}\land(n_{ij}\ge n_{\min})\land(Q_{xx,ij}>0)
\land(Q_{yy,ij}>0)\land Q^{\mathrm{preselection}}_{ij}.
$$

Typical additional rules include:

- Minimum and optional maximum number of points.
- Minimum terminal span.
- Minimum number of observed half-lives, when calculable.
- Minimum adjusted $R^2$.
- Maximum extrapolated AUC percentage.
- Optional requirement for a postpeak start.
- Explicit inclusion or exclusion of BLQ observations.

For PKNCA compatibility and tolerance $\varepsilon$, first compute the best adjusted $R^2$ over fitted candidates **before** rejecting a nondecaying slope:

$$
R^*_{\mathrm{adj},i}
=\operatorname{masked\_max}_j(R^2_{\mathrm{adj},ij},F_{ij}).
$$

Then form the simultaneously positive-and-near-best mask

$$
H_{ij}=F_{ij}\land(\beta_{ij}<0)\land
\left[R^2_{\mathrm{adj},ij}\ge R^*_{\mathrm{adj},i}-\varepsilon\right]
\land Q^{\mathrm{postselection}}_{ij}.
$$

Select by lexicographic tensor reduction:

1. Maximize number of eligible terminal points among $H$.
2. Resolve remaining ties using the configured adjusted-$R^2$ and actual-time ordering.
3. Record start index, end index, count, fitted coefficients, adjusted $R^2$, and all rejected-rule flags.

Under this ordering, if the globally best adjusted-$R^2$ candidate has a nondecaying slope and no positive-elimination candidate falls within tolerance, half-life is unreportable. This matches the documented PKNCA rule. A separately named sign-first compatibility mode may instead compute the maximum over $F_{ij}\land(\beta_{ij}<0)$, but that is a scientifically distinct selection policy. Different rule order can select different terminal points even when the underlying regression mathematics agrees.

### 7.5 Complexity and genuine mathematical improvement

Suppose each profile has $T$ terminal-eligible positions. A conventional repeated-fit procedure examines suffix lengths $3,4,\ldots,T$, giving work proportional to

$$
\sum_{k=3}^{T}k=O(T^2)
$$

per profile and $O(NT^2)$ across the batch.

The reverse-scan method evaluates all suffix sufficient statistics with a fixed number of $O(NT)$ tensor scans, followed by $O(NT)$ elementwise candidate calculations and reductions.

Therefore:

$$
W_{\mathrm{naive}}=O(NT^2),\qquad
W_{\mathrm{suffix\ scan}}=O(NT).
$$

This is a real algorithmic improvement independent of subject-level parallelism.

However, an optimized profile-wise Rust algorithm can also apply the same suffix recurrence and achieve $O(NT)$. Therefore the matched reference engine must support both a naïve repeated-fit mode and a profile-wise sufficient-statistic mode. The first comparison measures the mathematical reformulation; the second measures the additional value, if any, of tensor-wide execution.

### 7.6 Manual and hybrid terminal selection

Manual user overrides become a mask tensor, not a special subject-wise computational path. Provide:

- Explicit include/exclude masks.
- User-defined candidate start or end boundaries.
- An optional exact-selected-point mask.
- A hybrid policy that restricts automated candidate selection to a manually approved window.

Non-suffix arbitrary subsets do not automatically possess the same suffix-scan complexity. The implementation should distinguish suffix-constrained selection from a fully general subset selection problem rather than silently claiming identical guarantees.

### 7.7 Censored terminal regression

For observed positive concentration $c$ with $y=\log c$,

$$
Y_t=\alpha+\beta A_t+\epsilon_t,\qquad
\epsilon_t\sim N(0,\sigma^2).
$$

For an observed quantifiable value, the log-likelihood contribution is

$$
\ell_t^{\mathrm{obs}}
=-\log\sigma-\frac12\left(\frac{y_t-\mu_t}{\sigma}\right)^2
-\frac12\log(2\pi),
$$

where $\mu_t=\alpha+\beta A_t$.

For an observation reported BLQ with limit $L_t$,

$$
\ell_t^{\mathrm{BLQ}}
=\log\Phi\left(\frac{\log L_t-\mu_t}{\sigma}\right).
$$

The batched candidate objective is

$$
\ell_{ih}(\theta)
=\sum_t\left[
M^{\mathrm{obs}}_{iht}\ell^{\mathrm{obs}}_{iht}(\theta)
+M^{\mathrm{BLQ}}_{iht}\ell^{\mathrm{BLQ}}_{iht}(\theta)
\right].
$$

Candidate parameters vary across $h$, so the censored likelihood generally cannot be reduced to the same six parameter-independent suffix sufficient statistics. If every candidate is scored, a candidate-by-time tensor can require $O(NHT)$ work per optimizer iteration and may reach $O(NT^2)$ when $H\approx T$.

This is an important limitation, not a failure of the tensor formulation. Practical strategies include:

- Prescreen candidates using ordinary least squares, then fit a small censored shortlist.
- Tile the candidate axis instead of materializing the entire $N\times H\times T$ tensor.
- Run bounded batched Newton or quasi-Newton iterations with convergence masks.
- Use numerically stable `log_ndtr` and Mills-ratio evaluations.
- Record nonconvergence, separation, and insufficient quantifiable information.
- Compare model-based candidate scores using prespecified likelihood-based criteria rather than pretending ordinary adjusted $R^2$ is unchanged.

PKNCA also documents an emerging Tobit half-life workflow, making this a useful compatibility and research reference rather than an invented conceptual premise. [PKNCA Tobit half-life vignette](https://humanpred.r-universe.dev/articles/PKNCA/v06-half-life-calculation-tobit.html).

---

## 8. Missing values and BLQ observations

### 8.1 State and mechanism taxonomy

Separate three questions:

1. **What was observed?** Quantifiable value, BLQ result, absent sample, failed assay, or structural padding.
2. **What mechanism is plausible?** Missing completely at random, missing at random, or missing not at random.
3. **What analysis policy is intended?** Exclusion, deterministic substitution, interval bounding, censored likelihood, or multiple imputation.

A BLQ result is not equivalent to an absent concentration: it carries the information $0\le C<L$ under the assay interpretation. Bioanalytical quantification and assay validity should be tied to explicit study metadata. [FDA ICH M10 guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/m10-bioanalytical-method-validation-and-study-sample-analysis).

### 8.2 Conventional tensor-native policies

Support explicit policies such as:

- Exclude missing values and bridge neighboring usable observations.
- Do not bridge across excluded values under the no-bridge policy; under exclude-and-bridge, explicitly excluded cells bridge exactly like missing cells. Structural padding is never bridged.
- Predose BLQ as zero, postdose BLQ as excluded.
- BLQ as zero.
- BLQ as $L/2$.
- BLQ as $L/\sqrt 2$.
- First quantifiable and last quantifiable eligibility rules.
- Preserve BLQ values only for censored terminal or likelihood-based analyses.

Deterministic substitution is a tensor `where`; conventional omission is a scan-and-gather operation. Both are batch transformations, but neither substitution choice should be described as statistically unbiased in general.

### 8.3 Why likelihood modeling is a different estimand

When concentrations are replaced by conditional expectations or simulated from a fitted censored distribution, the resulting exposure is no longer strictly the observed-only NCA estimand. It becomes a model-assisted NCA estimand.

Therefore outputs must identify:

- The original observed-only estimate when available.
- The model-assisted estimate.
- The censoring and missingness assumptions.
- Which cells were modified.
- The number of imputation replicates.
- Optimization convergence and distribution diagnostics.

No software architecture can remove nonidentifiability caused by missing-not-at-random observations or unsupported distributional assumptions.

### 8.4 Local log-linear censored maximum likelihood

Within an explicitly defined local neighborhood or terminal region, model

$$
\log C_{it}=\alpha_i+\beta_i A_{it}+\epsilon_{it},\qquad
\epsilon_{it}\sim N(0,\sigma_i^2).
$$

The complete batched censored log-likelihood is

$$
\ell(\Theta)
=\sum_{i,t}
\left[
M^{\mathrm{obs}}_{it}
\log\left\{\frac1{\sigma_i}
\phi\left(\frac{\log C_{it}-\mu_{it}}{\sigma_i}\right)\right\}
+M^{\mathrm{BLQ}}_{it}
\log\Phi\left(\frac{\log L_{it}-\mu_{it}}{\sigma_i}\right)
\right].
$$

The optimizer may update all profile or candidate parameter vectors simultaneously using tensorized gradient, Hessian, and convergence-mask operations. Iterating optimization steps is acceptable; dispatching a separate full optimizer for every profile as the primary production architecture is not the intended tensor-native design.

Very short profiles may not support separate estimation of $(\alpha_i,\beta_i,\sigma_i)$. Allow fixed assay variance, pooled variance, group-level shrinkage, or reject the model as underidentified.

### 8.5 Cohort-level occasion likelihood

For a common nominal occasion used as a statistical grouping label, suppose

$$
Y_{it}=\log C_{it}\sim N(\mu_t,\sigma_t^2).
$$

The occasion-specific censored likelihood is

$$
\ell_t(\mu_t,\sigma_t)
=\sum_i M^{\mathrm{obs}}_{it}
\log\left[\frac1{\sigma_t}
\phi\left(\frac{Y_{it}-\mu_t}{\sigma_t}\right)\right]
+\sum_i M^{\mathrm{BLQ}}_{it}
\log\Phi\left(\frac{\log L_{it}-\mu_t}{\sigma_t}\right).
$$

This is a reduction over the subject axis, with all occasions optimized as a batch. Nominal labels identify comparable assay occasions; the final NCA integration still uses actual sample times.

If actual-time deviations are pharmacokinetically meaningful, allow a covariate-adjusted mean, for example

$$
\mu_{it}=\gamma_t+\eta_t(A_{it}-\tau_t),
$$

without claiming to recover an unobserved concentration at the nominal instant.

### 8.6 Multivariate temporal model

For profiles with sufficiently rich data, consider

$$
Y_i=(\log C_{i1},\ldots,\log C_{iT})^\top
\sim N(X_i\beta,\Sigma_{\psi}).
$$

For a partition into observed and missing coordinates,

$$
\mu_{m\mid o}
=\mu_m+\Sigma_{mo}\Sigma_{oo}^{-1}(y_o-\mu_o),
$$

$$
\Sigma_{m\mid o}
=\Sigma_{mm}-\Sigma_{mo}\Sigma_{oo}^{-1}\Sigma_{om}.
$$

The operator-native path uses batched gather, masked linear algebra, and schedule-pattern bucketing. Unique observation masks for every profile can limit fusion; mask-pattern grouping or approximate structured covariance may be needed.

BLQ coordinates introduce truncated multivariate normal conditioning. Exact high-dimensional integration is generally expensive. Practical implementations should distinguish analytic univariate censoring, low-dimensional numerical integration, approximate conditional methods, and Monte Carlo sampling.

### 8.7 Exact conditional BLQ expectation under a lognormal model

Let

$$
Y=\log C\sim N(\mu,\sigma^2),\qquad C<L.
$$

The conditional mean on the original concentration scale is

$$
\mathbb E[C\mid C<L]
=\exp\left(\mu+\frac{\sigma^2}{2}\right)
\frac{\Phi\left(\frac{\log L-\mu-\sigma^2}{\sigma}\right)}
{\Phi\left(\frac{\log L-\mu}{\sigma}\right)}.
$$

This closed form is a tensor elementwise function of fitted $\mu$, $\sigma$, and $L$. It must be evaluated in log space when either CDF is extremely small.

For ordinary linear AUC with a fixed usable segment graph,

$$
\mathbb E[\mathrm{AUC}\mid\text{data}]
=\sum_t W_t\mathbb E[C_t\mid\text{data}],
$$

because linear trapezoidal AUC is linear in concentrations.

This simplification does not generally extend to $C_{\max}$, $T_{\max}$, log-trapezoidal AUC, terminal point selection, half-life, or ratios. For nonlinear metrics, plug-in conditional means and expected metrics are different estimands.

### 8.8 Multiple imputation as an additional axis

Introduce replicate axis $r=1,\ldots,R$:

$$
C^{(r)}\in\mathbb R^{N\times T\times R}.
$$

For each draw, fill only the eligible missing or censored cells, preserving observed values:

$$
C^{(r)}
=\operatorname{where}\left(M^{\mathrm{obs}},C,\widetilde C^{(r)}\right).
$$

Then run the same production tensor graph with an additional retained axis:

$$
Y^{(r)}=\mathcal F_{\theta}(C^{(r)},A,M^{(r)},D,Q).
$$

For a scalar estimand with complete-data variance $U_r$, Rubin-style pooling gives

$$
\bar Y=\frac1R\sum_rY^{(r)},
$$

$$
\bar U=\frac1R\sum_r U_r,
$$

$$
B=\frac1{R-1}\sum_r(Y^{(r)}-\bar Y)^2,
$$

$$
V_{\mathrm{total}}=\bar U+\left(1+\frac1R\right)B.
$$

When no valid complete-data within-imputation variance exists, report between-imputation dispersion transparently rather than calling it a full inferential variance.

Counter-based or index-addressed random-number generation is preferable so that replicate values remain reproducible across thread counts, tensor tiles, or backend execution order.

### 8.9 Missingness mechanisms and sensitivity

Document the implied assumptions:

- MCAR may support simple complete-case analyses in some settings.
- MAR requires an appropriate model conditional on observed information.
- MNAR is not identified from observed concentration data alone.

For MNAR sensitivity, permit a shift on the log-concentration scale:

$$
Y_{\mathrm{missing}}^{(r,\Delta)}
=Y_{\mathrm{missing}}^{(r)}+\Delta,
$$

with sensitivity scenario $\Delta$ as another retained tensor axis.

BLQ treatment can materially affect NCA estimates, and missing-data models should be evaluated by simulation rather than justified solely by a closed-form implementation. [Beal, 2001](https://doi.org/10.1023/A:1012299115260); [Barnett et al., 2021](https://doi.org/10.1080/19466315.2019.1701546); [Irby et al., 2021](https://doi.org/10.1002/psp4.12611).

### 8.10 Bounds and partial identification

When BLQ only implies $0\le C<L$, a model-free linear-AUC interval can be obtained by setting censored cells to their lower and upper allowable values and applying monotone nonnegative trapezoidal weights.

For metrics with nonlinear terminal selection or logarithmic integration, endpoint substitution does not necessarily produce sharp bounds. The implementation should label simple scenario bounds as such and avoid implying identification that has not been proved.

---

## 9. Sparse and destructive sampling

### 9.1 Composite mean exposure

For cohort means at scheduled occasions,

$$
\bar C_t=\frac{\sum_i M_{it}C_{it}}{\sum_iM_{it}}.
$$

With linear integration weights $w_t$,

$$
\widehat{\mathrm{AUC}}=\sum_t w_t\bar C_t.
$$

When independent subjects contribute to each occasion,

$$
\widehat{\operatorname{Var}}(\widehat{\mathrm{AUC}})
=\sum_t w_t^2\frac{s_t^2}{n_t}.
$$

Where subjects contribute to multiple occasions, covariance terms are needed:

$$
\operatorname{Var}(\widehat{\mathrm{AUC}})
=w^\top\Sigma_{\bar C}w.
$$

These estimators are naturally expressed as reductions, weighted tensor contractions, and covariance operators, subject to the study's sampling and randomization design. [Bailer, 1988](https://doi.org/10.1007/BF01062139); [Nedelman et al., 1995](https://pubmed.ncbi.nlm.nih.gov/7724473/); [Jaki and Wolfsegger, 2012](https://doi.org/10.1002/sim.4386); [PKNCA sparse-sampling vignette](https://cran.r-project.org/web/packages/PKNCA/vignettes/v04-sparse.html).

### 9.2 Actual time and sparse designs

A composite curve defined at nominal occasions and individual observed profiles integrated at their actual times are not automatically the same estimand. For sparse cohorts with meaningful sampling-time deviation:

- Report observed occasion-specific actual-time distributions.
- Define whether the target is a scheduled-occasion composite or an actual-time-adjusted population curve.
- Avoid claiming an exact schedule-based AUC identity when different subjects were sampled at different actual times.
- Treat time-adjusted smoothing or covariate modeling as additional model assumptions.

This distinction is scientific, not an implementation artifact.

---

## 10. Execution architecture and performance theory

### 10.1 What does and does not count as tensor-native

The following is **not** the proposed production architecture:

```rust
for profile in batch.profiles() {
    results.push(calculate_one_profile(profile));
}
```

Changing the loop to a parallel iterator also does not satisfy the methodological objective.

The intended architecture resembles:

```rust
let segments = backend.masked_segments(&batch.time, &batch.conc, &masks)?;
let auc = backend.fused_integrate_reduce(&segments, plan.integration)?;
let terminal = backend.reverse_terminal_sufficient_stats(&batch, &masks)?;
let lambda = backend.select_terminal_candidates(&terminal, &plan.terminal)?;
let derived = metric_graph.evaluate_batch(&auc, &lambda, &batch.metadata)?;
```

Primitive implementations necessarily contain machine-level loops, but their contract and optimization target are whole-array or whole-axis operations. Profile-by-profile control flow is reserved for the explicitly named reference engine.

### 10.2 Complexity comparison

| Workload | Naïve profile reference | Optimized profile reference | Tensor-native target |
|---|---:|---:|---:|
| Single linear AUC | $O(NT)$ | $O(NT)$ | $O(NT)$ |
| Cmax and Tmax | $O(NT)$ | $O(NT)$ | $O(NT)$ |
| Every ordinary terminal suffix | $O(NT^2)$ | $O(NT)$ | $O(NT)$ |
| $K$ partial intervals, direct reintegration | $O(NKT)$ | $O(NT+NK\log T)$ | $O(NT+NK\log T)$ |
| Censored candidate fits, $H$ candidates and $I$ iterations | $O(NHTI)$ | Model dependent | $O(NHTI)$, batched or tiled |
| $R$ multiple imputations | $O(NTR)$ plus metric work | Same asymptotic work | Same asymptotic work with retained replicate axis |

The table intentionally avoids asserting that tensor notation alone changes complexity. It identifies exactly which improvements come from new mathematical reuse and which may come only from improved constants or hardware behavior.

### 10.3 Expected constant-factor mechanisms

Potential tensor advantages include:

- Fewer interpreter or function-dispatch boundaries inside numerical work.
- Contiguous unit-stride access along time.
- Shared computation of actual interval widths.
- Fused integration and reduction without temporary segment arrays.
- Shared cumulative exposure among many requested intervals.
- Fused multi-field reverse sufficient-statistic accumulation.
- Fewer heap allocations and profile-specific temporary vectors.
- Predictable masks and branch behavior.
- SIMD-friendly lockstep traversal.
- Backend-level kernel fusion and deferred execution.

These are hypotheses until measured against optimized Rust code using the same mathematical identities.

### 10.4 Cases where the tensor engine may lose

The tensor engine may underperform when:

- The batch has only a few short profiles.
- Rectangular padding is severe.
- Tensor construction dominates actual computation.
- Requested metrics are trivial and fit in a simple scalar loop.
- Eager array expressions allocate many intermediates.
- Mask operations create extra memory traffic.
- Backend dispatch or accelerator transfer exceeds useful work.
- A complex likelihood destroys the suffix-scan simplification.

These outcomes should be reported, not suppressed. A defensible paper describes the workload region where tensor-native execution helps.

---

## 11. Rust implementation design

### 11.1 Workspace structure

```text
opnca/
  Cargo.toml
  crates/
    opnca-types/
    opnca-policy/
    opnca-backend-api/
    opnca-backend-ndarray/
    opnca-tensor-engine/
    opnca-reference-engine/
    opnca-metric-graph/
    opnca-likelihood/
    opnca-io/
    opnca-validation/
    opnca-cli/
  bindings/
    r/opnca/
  benches/
    auc.rs
    terminal.rs
    partial_intervals.rs
    full_panel.rs
    missingness.rs
  validation/
    analytical/
    pknca-fixtures/
    randomized/
    reports/
```

Keep policy types, units, identifiers, and output contracts independent of either engine. Keep the actual computational algorithms independent enough that differential testing can discover implementation errors.

### 11.2 Shared input contract

```rust
pub struct BatchInput {
    pub concentration: TensorF64,
    pub actual_time: TensorF64,
    pub nominal_time: Option<TensorF64>,
    pub observed: TensorBool,
    pub blq: TensorBool,
    pub missing: TensorBool,
    pub excluded: TensorBool,
    pub lloq: Option<TensorF64>,
    pub layout: AxisLayout,
    pub metadata: BatchMetadata,
}

pub struct BatchMetadata {
    pub profile_ids: Vec<ProfileId>,
    pub dose: TensorF64,
    pub route: Vec<Route>,
    pub infusion_duration: Option<TensorF64>,
    pub interval_bounds: Option<TensorF64>,
    pub units: UnitSpecification,
}
```

Concrete storage can use typed `ndarray` arrays initially. The pseudocode's `TensorF64` and `TensorBool` represent abstractions, not an assumption that an arbitrary dynamic tensor library can always provide every required operation.

### 11.3 Backend primitive contract

```rust
pub trait TensorNcaBackend {
    type FloatTensor;
    type BoolTensor;
    type IndexTensor;
    type Error;

    fn diff_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    fn cumsum_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    fn reverse_cumsum_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    fn previous_valid_index(
        &self,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;

    fn gather_time(
        &self,
        values: &Self::FloatTensor,
        index: &Self::IndexTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    fn masked_sum_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    fn masked_argmax_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;

    fn select(
        &self,
        mask: &Self::BoolTensor,
        when_true: &Self::FloatTensor,
        when_false: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;
}
```

In practice, split primitive capabilities into smaller traits so a backend can implement ordinary integration before offering censored likelihood, accelerator execution, or batched factorization.

### 11.4 Fused scientific kernels

Some scientific kernels deserve first-class backend contracts:

```rust
pub trait FusedNcaKernels: TensorNcaBackend {
    fn integrate_segments(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        policy: IntegrationPolicy,
        requested: ExposureOutputs,
    ) -> Result<ExposureTensorSet<Self>, Self::Error>
    where
        Self: Sized;

    fn reverse_terminal_statistics(
        &self,
        time: &Self::FloatTensor,
        log_conc: &Self::FloatTensor,
        eligible: &Self::BoolTensor,
    ) -> Result<TerminalStatistics<Self>, Self::Error>
    where
        Self: Sized;
}
```

A fused reverse-scan kernel can update $n,S_x,S_y,S_{xx},S_{xy},S_{yy}$ together rather than materializing and scanning six independent temporary tensors. This is both faithful to the operator calculus and often better for memory bandwidth.

### 11.5 Production and reference engine contracts

```rust
pub trait NcaEngine {
    fn name(&self) -> &'static str;

    fn execute(
        &self,
        batch: &BatchInput,
        plan: &ExecutionPlan,
    ) -> Result<BatchResult, NcaError>;
}

pub struct TensorEngine<B> {
    backend: B,
    execution: TensorExecutionSettings,
}

pub struct ReferenceEngine {
    terminal_mode: ReferenceTerminalMode,
    execution: ReferenceExecutionSettings,
}

pub enum ReferenceTerminalMode {
    RefitEachSuffix,
    RollingSufficientStatistics,
}
```

The reference engine is explicitly allowed to iterate over profiles; that is its purpose. The tensor engine must not call the reference engine, dispatch `calculate_profile` internally, or use a profile loop disguised as a tensor abstraction.

### 11.6 Execution plan and dependency graph

```rust
pub struct ExecutionPlan {
    pub metrics: Vec<MetricId>,
    pub integration: IntegrationPolicy,
    pub terminal: TerminalSelectionPolicy,
    pub missingness: MissingnessPolicy,
    pub blq: BlqPolicy,
    pub interval: IntervalPolicy,
    pub route: RoutePolicy,
    pub numerical: NumericalPolicy,
    pub diagnostics: DiagnosticPolicy,
}

pub struct TerminalSelectionPolicy {
    pub min_points: usize,
    pub adjusted_r2_tolerance: f64,
    pub exclude_tmax: bool,
    pub require_positive_lambda: bool,
    pub min_adjusted_r2: Option<f64>,
    pub min_half_life_span: Option<f64>,
    pub max_auc_extrapolated_pct: Option<f64>,
    pub estimator: TerminalEstimator,
    pub compatibility: CompatibilityMode,
}
```

Plans should be serializable, hashable, and embedded in output provenance. A planner computes dependencies once, topologically orders operators, determines which intermediates are required, and chooses fused kernels where they preserve declared semantics.

### 11.7 Backend selection

**Phase 1 recommendation: CPU `ndarray` with `f64`.**

`ndarray` provides multidimensional arrays, views, axis-aware operations, and lockstep array traversal. Its documentation recommends higher-order array methods and `Zip`-style operations, while warning that memory layout affects performance. This fits a first CPU-native proof without requiring a deep-learning runtime. [Rust `ndarray` documentation](https://docs.rs/ndarray/latest/ndarray/).

Implement custom scans and fused kernels where generic array expressions would otherwise allocate too many temporaries. A custom whole-tensor kernel is still tensor-native if its contract operates over complete batched arrays and preserves named-axis semantics.

**Optional future backend: Burn/CubeCL.**

Burn's documented 0.20 release describes unified CPU/GPU kernels, lazy CPU execution, kernel fusion, and a reworked reduction engine. Its own release notes also caution that the CPU backend remains under development and is not uniformly optimized across all operators. Therefore it is a research candidate, not a prerequisite or an assumed performance win. [Burn 0.20 release notes](https://burn.dev/blog/release-0.20.0/).

Any optional backend must demonstrate:

- Native or scientifically acceptable `f64` support on the chosen device.
- Correct masked scans, gathers, reductions, and tie behavior.
- Stable `log`, `expm1`, and normal-log-CDF implementations.
- Reproducible quality flags and documented reduction-order differences.
- A measured advantage after including transfer, compilation, and tensorization overhead.

Consumer GPUs and browser-oriented GPU backends may have limited or poor-performance double precision. No claim of universal GPU viability should be made.

### 11.8 Rust and R interoperability

`extendr` is an appropriate bridge between Rust and R, and it documents optional `ndarray` interoperability. However, R stores ordinary matrices in column-major order, while the recommended CPU tensor layout will often make time the contiguous trailing axis. Zero-copy conversion is therefore conditional on dimensions, strides, ownership, and the chosen layout; it must not be promised universally. [extendr JOSS paper](https://doi.org/10.21105/joss.06394); [extendr ndarray integration](https://extendr.rs/extendr/src/extendr_api/optional/ndarray.rs.html).

The R wrapper should pass grouped columnar data into one batch call rather than invoke Rust separately for each subject. Where layout conversion is necessary, measure and report it separately in end-to-end benchmarks.

### 11.9 Parallelism and accelerator execution

Thread-level parallelism is optional and secondary. Default scientific benchmark comparisons should use one thread for both engines.

Optional later modes may parallelize:

- Whole-tensor kernels.
- Schedule buckets.
- Disjoint scan blocks.
- Imputation replicate tiles.
- Backend-managed reductions.

Calling the R API from Rust worker threads is unsafe unless the operation is specifically documented and arranged to occur on R's main thread. Convert inputs before parallel work and return results afterward.

If optional CPU parallelism is implemented with Rayon, its effect belongs in a separately labeled scaling experiment rather than the primary single-thread algorithm comparison. [Rayon documentation](https://docs.rs/rayon/).

### 11.10 Numerical policies

Require:

- `f64` for regulated or validation-target calculations.
- Explicit treatment of signed zero and nonfinite inputs.
- Stable logarithmic means and small-$q$ expansions.
- Stable normal log-CDF evaluation for BLQ likelihoods.
- Explicit domain masks before logarithms and divisions.
- Defined floating-point tolerances and reduction ordering.
- Optional deterministic scan and sum modes.
- Time-origin centering for terminal sufficient statistics.
- Overflow and underflow diagnostics.
- Unit consistency checks and dose-route-specific validation.

### 11.11 Result and quality model

```rust
pub struct MetricResult {
    pub metric: MetricId,
    pub value: Option<f64>,
    pub unit: Unit,
    pub status: ResultStatus,
    pub flags: Vec<QualityFlag>,
    pub provenance: MetricProvenance,
}

pub enum QualityFlag {
    NonIncreasingActualTime,
    DuplicateTimeResolved,
    NoQuantifiableObservation,
    MissingSegmentBridged,
    MissingSegmentNotBridged,
    BlqSubstituted,
    BlqCensoredLikelihood,
    TerminalInsufficientPoints,
    TerminalNonDescending,
    TerminalLowAdjustedR2,
    TerminalHighExtrapolation,
    TerminalNonConverged,
    ModelAssistedEstimate,
    MultipleImputationEstimate,
    RouteMetricNotIdentifiable,
    C0BackExtrapolated,
    LeadingAreaMissing,
}
```

Quality masks should be computed in batch and gathered or expanded into output records only at the presentation boundary.

---

## 12. Matched Rust reference engine and benchmark design

### 12.1 Purpose of the sister algorithm

The `reference` engine serves three independent purposes:

1. An internal differential-testing oracle written independently from the tensor algorithm.
2. A like-for-like same-language performance comparator.
3. A clear separation between improved mathematics and improved tensor execution.

It must be production-quality Rust, not an intentionally slow straw man.

### 12.2 Fairness invariants

Both engines must use:

- The same Rust toolchain and release optimization settings.
- The same CPU, allocator configuration, operating system, and hardware state.
- The same `f64` numeric type and rounding assumptions.
- The same scientific configuration and compatibility policy.
- The same input records and deterministic preprocessing semantics.
- The same requested metric panel.
- The same quality-flag semantics and output schema.
- The same thread count, primarily one.
- The same validation tolerances.
- The same terminal candidate eligibility and tie-break rules.

Shared low-level stable numerical helper functions are acceptable. Sharing the complete computational implementation would weaken independent differential testing.

### 12.3 Three essential conditions

Benchmark at least these configurations:

| Condition | Implementation | What the comparison isolates |
|---|---|---|
| `reference:refit` | Rust profile loop; separately refit every eligible suffix | Conventional repeated-fit workload |
| `reference:rolling` | Rust profile loop; rolling suffix sufficient statistics | Mathematical optimization without tensor batching |
| `tensor` | Rust whole-batch tensor scans, reductions, gathers, and fused kernels | Tensor organization plus the same mathematical optimization |

The contrasts have distinct interpretations:

$$
S_{\mathrm{math+tensor}}
=\frac{t_{\mathrm{reference:refit}}}{t_{\mathrm{tensor}}},
$$

$$
S_{\mathrm{math\ only}}
=\frac{t_{\mathrm{reference:refit}}}{t_{\mathrm{reference:rolling}}},
$$

$$
S_{\mathrm{tensor\ incremental}}
=\frac{t_{\mathrm{reference:rolling}}}{t_{\mathrm{tensor}}}.
$$

If $S_{\mathrm{tensor\ incremental}}\le 1$, the optimized tensor implementation has not established an additional runtime advantage over equally optimized profile-wise Rust for that workload. The method may still offer declarative structure, reusable execution graphs, or backend portability, but the speed claim must remain appropriately qualified.

### 12.4 Measurement layers

Report these separately:

1. **Numerical kernel only:** batch tensors and conventional profile structures already constructed; outputs retained in memory.
2. **Preparation plus numerical execution:** include sorting, grouping, mask creation, tensorization, and reference-structure construction.
3. **Full application pipeline:** include file reading and output serialization.
4. **R interface pipeline:** separately include R-to-Rust conversion and returned object construction.

If the tensor engine receives prebuilt tensors while the reference engine starts from unsorted records, the comparison is invalid. Each layer must define matched start and stop boundaries.

### 12.5 Benchmark workload matrix

Vary at least:

| Dimension | Suggested values or scenarios |
|---|---|
| Profiles $N$ | 1, 8, 32, 128, 512, 2,048, and larger feasible batches |
| Sampling points $T$ | 6, 12, 24, 48, 96, and dense stress cases |
| Requested intervals $K$ | 1, 4, 16, 64 |
| Terminal candidate count | Few, moderate, nearly all observations |
| Missing proportion | 0%, 5%, 20%, and clustered-gap patterns |
| BLQ proportion | None, predose only, late terminal censoring, mixed |
| Schedule irregularity | Rectangular, moderately padded, heavily padded, bucketed |
| Actual-time deviation | None, mild jitter, substantial nonuniform jitter |
| Requested metrics | AUC only; observed panel; terminal panel; full NCA panel |
| Imputation replicates $R$ | 1, 10, 50 where implemented |
| Thread count | One for primary evidence; matched higher counts secondarily |
| Cache state | Warm and controlled cold-cache scenarios when practical |

### 12.6 Measurements and statistics

Use Criterion or a similarly rigorous Rust benchmark harness for warmup, repeated measurement, and statistical comparison. [Criterion documentation](https://docs.rs/criterion/latest/criterion/).

Collect:

- Wall-clock time and confidence intervals.
- Profiles and samples processed per second.
- Speedup distributions and uncertainty.
- Peak resident and allocated memory.
- Allocation count and total allocated bytes.
- Operator or kernel count.
- Reverse-scan passes and terminal candidate counts.
- Hardware counters, cache misses, or instructions when available.
- Tensorization and profile-structure conversion time.
- CPU model, clock policy, compiler version, optimization flags, and thread count.
- Whether numerical results and quality flags agree.

Document CPU pinning, thermal variability, power management, random seeds, and run ordering when they can materially affect results.

### 12.7 PKNCA's role

Use PKNCA for:

- Metric definition alignment.
- Reference numerical fixtures.
- Terminal candidate eligibility and tie-breaking comparisons.
- BLQ and missing-value policy comparisons where comparable.
- Sparse-design fixture generation.

PKNCA is not the primary speed baseline because a Rust-versus-R comparison conflates language runtime, implementation strategy, interface overhead, and mathematical organization. A user-facing end-to-end comparison may be reported separately if useful, but it must not be presented as evidence of tensor-algorithm superiority.

The package's own reference documents prior cross-validation with other established NCA implementations. No commercial software license, direct proprietary execution, proprietary output fixture, or direct proprietary benchmark is required. [PKNCA package reference](https://cran.r-project.org/web/packages/PKNCA/refman/PKNCA.html).

PKNCA should remain a separately installed validation comparator rather than a production runtime dependency. Because PKNCA is distributed under AGPL-3, project maintainers should review licensing obligations before redistributing its source, packaging it with `opnca`, or incorporating its code; independently implemented formulas and separately generated comparison workflows should remain clearly distinguished. [PKNCA project documentation](https://pknca.humanpredictions.com/).

### 12.8 Performance acceptance criteria

Avoid a universal promised speedup. Appropriate initial criteria are:

1. Demonstrate numerical agreement between all same-policy engines.
2. Empirically confirm quadratic versus linear terminal scaling for naïve versus rolling/tensor candidate enumeration.
3. Identify workload sizes where tensor execution exceeds or fails to exceed optimized reference execution.
4. Report full preparation and memory costs.
5. Explain all substantial differences in terms of measured work, memory behavior, or operator fusion.
6. Ensure production defaults choose the tensor engine even when benchmarks expose workloads requiring further optimization.

---

## 13. Interfaces and user experience

### 13.1 Principles

The same scientific engine should be reachable from Rust, the CLI, and R. Interfaces should make handling policies inspectable, diagnostics reproducible, and model-assisted estimates unmistakable.

The tensor implementation is the normal production path. The reference engine is selectable for verification, benchmarking, and diagnostics, but should be clearly labeled as the comparison engine.

### 13.2 CLI calculation

```bash
opnca calculate \
  --input concentrations.csv \
  --id-col USUBJID \
  --time-col ACTUAL_TIME \
  --conc-col CONC \
  --dose-col DOSE \
  --route-col ROUTE \
  --engine tensor \
  --integration linear-up-log-down \
  --metrics cmax,tmax,auclast,aucinf_obs,lambda_z,half_life \
  --output results.csv
```

Select the independently implemented comparison path explicitly:

```bash
opnca calculate \
  --input concentrations.csv \
  --engine reference \
  --reference-terminal rolling \
  --config analysis.toml \
  --output reference_results.csv
```

### 13.3 CLI terminal and BLQ controls

```bash
opnca calculate \
  --input concentrations.csv \
  --engine tensor \
  --terminal-min-points 3 \
  --terminal-adjusted-r2-tolerance 0.0001 \
  --terminal-exclude-tmax \
  --terminal-min-r2-adjusted 0.90 \
  --blq-policy predose-zero-postdose-exclude \
  --lloq-col LLOQ \
  --diagnostics terminal_candidates.json
```

Experimental model-assisted analysis should require an explicit policy:

```bash
opnca calculate \
  --input concentrations.csv \
  --engine tensor \
  --blq-policy censored-lognormal \
  --missing-policy multiple-imputation \
  --imputation-replicates 50 \
  --imputation-seed 20260824 \
  --include-observed-only \
  --output model_assisted_results.json
```

### 13.4 CLI validation and benchmark commands

```bash
opnca validate \
  --fixtures validation/pknca-fixtures \
  --engines tensor,reference \
  --report validation-report.json
```

```bash
opnca benchmark \
  --engines tensor,reference \
  --reference-terminal refit,rolling \
  --threads 1 \
  --profiles 32,128,512,2048 \
  --samples 12,24,48,96 \
  --suite terminal,partial,full \
  --report benchmark-report.json
```

```bash
opnca explain \
  --input concentrations.csv \
  --profile SUBJ-103 \
  --metric lambda_z \
  --show candidate-table,selection-rules,quality-flags
```

### 13.5 Analysis configuration

```toml
[engine]
name = "tensor"
backend = "ndarray-cpu"
threads = 1
precision = "f64"

[integration]
method = "linear-up-log-down"
bridge_missing = true
actual_time_required = true
iv_bolus_c0 = "back-extrapolate"   # or "none"; IV bolus without a dose-time sample (§5.8)

[terminal]
min_points = 3
adjusted_r2_tolerance = 0.0001
exclude_tmax = true
require_positive_lambda = true
min_adjusted_r2 = 0.90
estimator = "ols"
compatibility = "pknca"

[blq]
predose = "zero"
postdose = "exclude"
terminal = "exclude"

[missingness]
policy = "exclude-and-bridge"

[benchmark]
reference_terminal_modes = ["refit", "rolling"]
primary_threads = 1
include_pknca_timing = false
```

### 13.6 R interface

```r
library(opnca)

fit <- opnca(
  data = pk_data,
  id = "USUBJID",
  time = "ACTUAL_TIME",
  concentration = "CONC",
  dose = "DOSE",
  route = "ROUTE",
  engine = "tensor",
  integration = "linear-up-log-down",
  metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"),
  terminal = terminal_rules(
    min_points = 3L,
    adjusted_r2_tolerance = 1e-4,
    exclude_tmax = TRUE
  )
)

as.data.frame(fit)
diagnostics(fit)
terminal_candidates(fit)
```

Internal same-language comparisons should remain easy to invoke from R:

```r
comparison <- benchmark_opnca(
  data = pk_data,
  engines = c("tensor", "reference"),
  reference_terminal = c("refit", "rolling"),
  threads = 1L,
  include_pknca = FALSE
)

validate_engines(
  data = pk_data,
  engines = c("tensor", "reference"),
  compatibility = "pknca"
)
```

Experimental model-assisted analysis should expose the model:

```r
fit_mi <- opnca(
  data = pk_data,
  id = "USUBJID",
  time = "ACTUAL_TIME",
  concentration = "CONC",
  lloq = "LLOQ",
  engine = "tensor",
  blq = blq_model("censored_lognormal"),
  missing = impute_ml(
    method = "multiple",
    replicates = 50L,
    seed = 20260824L
  ),
  include_observed_only = TRUE
)
```

The exported R function must make one batch-level Rust call for a dataset or a controlled number of calls for explicitly defined schedule buckets; an R-side `lapply` over subjects defeats the design.

### 13.7 Diagnostics and provenance

Expose:

- Actual versus nominal timing summaries without nominal concentration reconstruction.
- Missing, excluded, and BLQ cell counts.
- Which gaps were bridged.
- Segment integration choices.
- Terminal candidate tables and rejection reasons.
- Chosen point count, slope, adjusted $R^2$, and extrapolated fraction.
- Input units, route, dose, and infusion corrections.
- Imputation model, convergence, seed, and replicate count.
- Engine, backend, thread count, plan hash, input hash, and package version. The plan hash covers the calculation specification (metrics and policies); the input hash covers the input batch before any policy is applied.

Diagnostics should be generated from tensor results and indexed at the display boundary, not by re-executing a separate subject-level algorithm.

### 13.8 Automation and formats

Support:

- CSV and, when justified, Apache Arrow or Parquet interchange.
- JSON results and machine-readable validation reports.
- Deterministic process exit codes.
- Configuration files suitable for version control.
- Standard input/output where practical.
- Batch processing without an R installation.
- Stable schema versions and unit metadata.

Rust's `clap` and Serde ecosystems provide conventional building blocks for CLI argument parsing and structured configuration or result serialization, respectively. [clap documentation](https://docs.rs/clap/); [Serde documentation](https://serde.rs/).

---

## 14. Validation strategy

### 14.1 Three independent validation layers

1. **Analytical truth:** manually derived functions and exact integrals.
2. **Internal differential tests:** tensor engine versus independently implemented Rust reference engine.
3. **External scientific comparison:** PKNCA fixtures under explicitly matched handling policies.

Agreement is conditional on equivalent estimands, time conventions, interpolation rules, observation eligibility, and terminal-selection policies. A mismatch in policy is not necessarily a numerical defect, but it must be explained.

### 14.2 Analytical fixtures

Include:

- Constant concentration, with exact linear AUC and AUMC.
- Linear concentration, with exact piecewise-linear AUC and moment.
- Monoexponential decline, with exact log-trapezoidal AUC, terminal slope, and tail.
- Biexponential or absorption/elimination profiles with known qualitative terminal behavior.
- Unequal actual-time spacing and known exact timing-deviation AUC identity.
- Duplicate maxima and deterministic earliest/latest Tmax rules.
- Missing internal positions with bridge versus no-bridge policies.
- Single and multiple partial intervals.
- Known IV bolus versus infusion-duration residence corrections.
- Urinary intervals with exactly known amounts recovered.
- Tail extrapolation with observed versus fitted last concentration.

### 14.3 Operator and algebraic property tests

Test:

- Linear AUC homogeneity in concentration.
- Linear AUC additivity under profile addition when masks and times match.
- Invariance of AUC to a shared translation of all times.
- Correct translation behavior of AUMC.
- Agreement between direct integration and cumulative-difference interval queries.
- Exact actual-minus-nominal AUC identity for fixed endpoint graphs.
- Correct masking of invalid logarithms.
- Agreement between reverse-scan and direct OLS sufficient statistics.
- Deterministic tie-breaking under candidate score ties.
- Shape preservation across retained analyte, occasion, and replicate axes.
- Equality of bucketed and unbucketed tensor results.
- Equality of scalar and tensor engines within documented floating-point tolerance.

### 14.4 Terminal-slope fixtures

Construct explicit cases for:

- Minimum three-point eligibility.
- Exclusion of Tmax.
- Exclusion of infusion-phase points.
- Identical or near-identical adjusted $R^2$ values.
- More-points preference inside the configured tolerance.
- Positive or zero slope rejection.
- BLQ points inside an otherwise usable suffix.
- Nonmonotone concentration sequences.
- Missing internal terminal points.
- Very large absolute timestamp values with small spacing.
- Negligible log-concentration variance.
- Manual inclusion, exclusion, and constrained candidate windows.
- Censored-fit convergence and nonconvergence.

Use PKNCA's documented half-life behavior as the external policy reference. [PKNCA half-life calculation](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).

### 14.5 PKNCA comparison matrix

Generate versioned fixtures for:

| Scenario | Metrics | Important policy controls |
|---|---|---|
| Complete single-dose IV | Observed, AUC, terminal, CL, volumes | Route, integration, terminal rules |
| Complete extravascular | Exposure, terminal, apparent CL and volume | Apparent versus identifiable metrics |
| Unequal actual times | AUC, AUMC, terminal slope | Actual-time semantics |
| Multiple partial intervals | Interval AUC and boundary handling | Interpolation and extrapolation rules |
| Predose and terminal BLQ | Observed and terminal metrics | Explicit BLQ rules |
| Missing internal samples | AUC and candidate selection | Bridging and missingness policy |
| Multiple-dose steady state | AUCtau, Cavg, fluctuation, ratios | Dose interval and occasion matching |
| Sparse composite design | Composite AUC and variance | Sampling design and covariance assumptions |

Pin the PKNCA version in fixture metadata. Direct comparisons to any proprietary NCA software are out of scope and unnecessary.

### 14.6 BLQ and missing-data simulations

Vary:

- One- and multi-exponential concentration shapes.
- Quantification limits and assay variability.
- Fraction and location of BLQ observations.
- Random internal missingness and late monotone dropout.
- MCAR, MAR, and MNAR mechanisms.
- Correct and misspecified lognormal or temporal models.
- Sample size and number of sampling occasions.
- Single versus multiple imputation.
- Terminal candidate censoring severity.

Report bias, variance, root-mean-square error, interval coverage where justified, slope-selection accuracy, convergence rate, and changes in extrapolated fraction.

Conditional-mean substitution should be compared with observed-only analysis, simple BLQ substitution, censored modeling, multiple imputation, and model-free scenarios when applicable. [Barnett et al., 2021](https://doi.org/10.1080/19466315.2019.1701546); [Irby et al., 2021](https://doi.org/10.1002/psp4.12611).

### 14.7 Benchmark validation

The benchmark harness must verify that compared outputs agree before reporting speedups. It should also include deliberately adversarial scenarios that distinguish:

- Tensor-native operators from accidental profile-loop fallback.
- Naïve repeated fitting from rolling sufficient statistics.
- Prebuilt tensors from full tensorization cost.
- Single-thread mathematics from multi-thread scaling.
- Numerical work from file or R-interface overhead.

For terminal candidate scaling, inspect runtime as $T$ grows while holding other factors fixed. The naïve mode should exhibit approximately quadratic growth over a suitable range, whereas rolling and tensor modes should approach linear growth until memory or cache effects dominate.

### 14.8 Reproducibility and audit artifacts

Archive:

- Input fixture versions and content hashes.
- Rust toolchain and package versions.
- PKNCA version and fixture-generation script metadata.
- Configuration policies and plan hashes.
- Hardware details and benchmark settings.
- Metric tolerances and failure justifications.
- Model-based analysis labels and seeds.
- Machine-readable and human-readable validation summaries.

---

## 15. Phased development and decision gates

### Phase 0: Scientific contract and benchmark protocol

Deliver:

- Named-axis definitions and observation-state taxonomy.
- Exact metric formulas and compatibility assumptions.
- Explicit actual-time semantics.
- Tensor-native execution definition and prohibited profile fallback.
- Reference-engine fairness contract.
- Analytical fixtures and benchmark matrix design.

**Gate:** An independent reviewer can tell which claims are mathematical, which are architectural, and which require empirical testing.

### Phase 1: Tensor types, backend primitives, and dense masks

Deliver:

- `opnca-types`, `opnca-policy`, and `opnca-backend-api` crates.
- CPU `ndarray` backend with `f64`.
- Broadcast, mask selection, time-axis difference, prefix/reverse scan, reduction, and gather.
- Previous-valid-index scan for deletion/bridging policies.
- Layout tests and peak-memory instrumentation.

**Gate:** A full batch is processed through tensor primitives with no production profile loop.

### Phase 2: Sister reference engine and differential framework

Deliver:

- Independent profile-wise Rust `reference` engine.
- Shared scientific policy and result contracts.
- Naïve terminal repeated-fit mode.
- Optimized profile-wise rolling-sufficient-statistic mode.
- Randomized tensor-versus-reference differential testing.
- Criterion benchmark harness and matched single-thread configuration.

**Gate:** Both engines compute equivalent simple metrics and benchmark boundaries are demonstrably fair.

### Phase 3: Tensor exposure, moments, extrema, and intervals

Deliver:

- Linear and linear-up/log-down fused exposure kernels.
- Stable log mean and log-moment functions.
- AUMC, extrema, indexed selections, and cumulative exposure.
- Batched partial-interval search and gather.
- Actual-time sensitivity and exact timing-deviation property tests.

**Gate:** Analytical and reference-engine exposure results agree; partial-interval reuse is measurable.

### Phase 4: Tensor terminal scans and extrapolation

Deliver:

- Fused six-field reverse sufficient-statistic scan.
- Batched adjusted-$R^2$ candidate scoring.
- PKNCA-compatible terminal rule and tie handling.
- Half-life, AUC/AUMC infinity, extrapolated fraction, and diagnostics.
- Three-condition terminal benchmarks: reference-refit, reference-rolling, tensor.

**Gate:** All terminal candidates are produced by batch scans, and measured scaling distinguishes quadratic naïve behavior from linear sufficient-statistic behavior.

### Phase 5: Dose, route, urine, and steady-state coverage

Deliver:

- IV and extravascular clearance/volume rules.
- Infusion-duration residence correction.
- AUCtau, steady-state concentrations, fluctuation, swing, and accumulation.
- Urinary amount recovered and renal clearance.
- Cross-analyte and dose-normalized outputs.

**Gate:** Route-specific identifiability rules are correct and unsupported metrics fail with useful quality flags.

### Phase 6: CLI, R frontend, and user diagnostics

Deliver:

- Standalone `opnca calculate`, `validate`, `benchmark`, and `explain` commands.
- Versioned configuration and output schema.
- R package with batch-level `extendr` interface.
- Human-readable terminal diagnostics and quality summaries.
- Independent kernel-only and end-to-end measurements.

**Gate:** Non-R users can run the CLI; R users submit a complete dataset through a batch interface; engine selection and benchmark controls are explicit.

### Phase 7: Conventional BLQ, missingness, and sparse designs

Deliver:

- Orthogonal state masks and deterministic BLQ policies.
- Bridging versus nonbridging missingness semantics.
- Gap and censoring provenance.
- Composite sparse AUC and supported design-specific variance estimators.
- PKNCA fixture comparisons for matched conventional policies.

**Gate:** No missingness path silently compacts each profile and re-enters a profile-wise production algorithm.

### Phase 8: Censored terminal estimation and maximum likelihood

Deliver:

- Stable normal-log-CDF operators.
- Batched censored local and occasion-level likelihoods.
- Candidate prescreening and tiled censored terminal optimization.
- Explicit convergence and identifiability diagnostics.
- Exact lognormal left-censoring conditional expectation.
- Simulation-based assessment under assay censoring.

**Gate:** Model-assisted outputs are labeled; computational complexity and censoring assumptions are reported honestly.

### Phase 9: Multiple imputation and sensitivity scenarios

Deliver:

- Counter-based reproducible imputation draws.
- Retained replicate-axis execution.
- Pooled estimates and transparent uncertainty reporting.
- MNAR sensitivity-shift axis.
- Peak-memory-controlled candidate and replicate tiling.
- Robustness simulations under model misspecification.

**Gate:** Replicate and sensitivity dimensions are tensor axes, and results are reproducible across scheduling and thread settings.

### Phase 10: Optional fused runtime and publication

Deliver:

- Optional experimental backend only after `f64` and operator semantics are verified.
- Backend differential tests.
- CPU-only, backend, and optional accelerator benchmark reports.
- Formal reproducibility bundle.
- Manuscript describing operator algebra, complexity results, limitations, and fair Rust controls.

**Gate:** Any claimed backend acceleration remains valid after including relevant compilation, transfer, and tensorization costs.

---

## 16. Minimum useful release criteria

A first scientifically useful release should provide:

1. Dense `f64` batch tensors with actual-time and semantic-mask support.
2. Production tensor-native linear and linear-up/log-down exposure.
3. AUMC, Cmax/Tmax, Clast/Tlast, and multiple partial intervals.
4. Reverse-scan terminal candidate evaluation and configurable selection rules.
5. Half-life, AUC infinity, AUMC infinity, and extrapolation diagnostics.
6. Dose/route-appropriate clearance and terminal volume.
7. Independent Rust reference engine with both terminal modes.
8. Single-thread like-for-like benchmark harness.
9. Analytical, differential, and PKNCA fixture validation.
10. CLI and batch-oriented R interface.
11. Explicit missing and conventional BLQ policies.
12. User-visible configuration, units, diagnostics, and provenance.

Censored likelihood and multiple imputation can be introduced later as clearly labeled experimental modules rather than delaying a correct tensor-native conventional NCA release.

---

## 17. Risks and mitigations

| Risk | Consequence | Mitigation |
|---|---|---|
| Hidden profile-wise fallback | Invalidates methodological claim | Backend contract tests, code review, operator tracing |
| Weak reference engine | Inflated speedup claims | Independent optimized Rust reference with rolling terminal mode |
| Tensor intermediate explosion | Slow execution and excess memory | Fused kernels, buffer reuse, tiling, peak-memory reporting |
| Severe schedule padding | Poor dense efficiency | Shape bucketing and measured segmented primitives |
| Cancellation in regression statistics | Wrong terminal slope selection | Time-origin centering and high-precision adversarial tests |
| Eager invalid branch evaluation | Domain errors from masked values | Safe masked kernels and explicit domain sanitization |
| Model-assisted estimand confusion | Scientific misinterpretation | Observed-only/model-assisted dual outputs and provenance |
| Missing-not-at-random nonidentifiability | Unsupported inference | Sensitivity scenarios and explicit assumption reporting |
| Censored all-candidate quadratic work | Unexpected performance collapse | Candidate shortlists and candidate-axis tiling |
| GPU double-precision limitations | Incorrect or slow numerical results | Explicit backend capability checks; CPU `f64` default |
| R memory-layout mismatch | Copying erodes interface speed | Layout-aware conversion and separate end-to-end benchmarks |
| Compatibility-rule mismatch | False validation failures | Versioned PKNCA fixtures and explicit rule ordering |
| Tiny batches | Tensor setup dominates | Report crossover sizes and avoid universal speed promises |

---

## 18. Recommended terminology and publication claim

**Software name:** `opnca`.

**Method name:** Tensor-Native Operator Noncompartmental Analysis, abbreviated **TNO-NCA**.

**Production architecture:** a tensor-native NCA operator graph.

**Comparison architecture:** an independently implemented matched Rust profile-wise reference engine.

**Strong, defensible claim:**

> A broad class of NCA calculations can be expressed as an explicit tensor-operator graph over actual sampling times, concentration values, and observation-state masks. For ordinary terminal-phase suffix selection, batch-wide reverse sufficient-statistic scans evaluate all eligible regression candidates in linear rather than naïvely quadratic work. Performance claims can be separated into mathematical reuse and tensor-execution effects by comparison with both naïve and rolling-sufficient-statistic profile-wise Rust reference implementations.

**Claims to avoid:**

- “All NCA metrics are linear matrix multiplications.”
- “A tensor backend guarantees faster execution.”
- “Subject-level parallelism is the methodological novelty.”
- “A Rust-versus-R speed comparison proves an algorithmic advantage.”
- “Censored all-candidate likelihood optimization has the same linear complexity as ordinary least-squares suffix scanning.”
- “Missing values can be recovered without identifying assumptions.”
- “Actual-time handling requires reconstructing concentrations at nominal times.”
- “Every GPU backend supports scientifically appropriate double precision.”

---

## 19. References

1. Harris CR, Millman KJ, van der Walt SJ, et al. Array programming with NumPy. *Nature*. 2020;585:357-362. [https://doi.org/10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

2. Blelloch GE. Prefix sums and their applications. Carnegie Mellon University, technical report CMU-CS-90-190, 1990. [https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html](https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html).

3. PKNCA authors. PKNCA package reference manual. [https://cran.r-project.org/web/packages/PKNCA/refman/PKNCA.html](https://cran.r-project.org/web/packages/PKNCA/refman/PKNCA.html).

4. PKNCA authors. Half-life calculation. [https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).

5. PKNCA authors. Half-life calculation with Tobit regression. [https://humanpred.r-universe.dev/articles/PKNCA/v06-half-life-calculation-tobit.html](https://humanpred.r-universe.dev/articles/PKNCA/v06-half-life-calculation-tobit.html).

6. PKNCA authors. Sparse sampling calculations. [https://cran.r-project.org/web/packages/PKNCA/vignettes/v04-sparse.html](https://cran.r-project.org/web/packages/PKNCA/vignettes/v04-sparse.html).

7. Bailer AJ. Testing for the equality of area under the curves when using destructive measurement techniques. *Journal of Pharmacokinetics and Biopharmaceutics*. 1988. [https://doi.org/10.1007/BF01062139](https://doi.org/10.1007/BF01062139).

8. Nedelman JR, Gibiansky E, Lau DTW. Applying Bailer’s method for AUC confidence intervals to sparse sampling. 1995. [https://pubmed.ncbi.nlm.nih.gov/7724473/](https://pubmed.ncbi.nlm.nih.gov/7724473/).

9. Holder DJ, Hsuan F, Dixit R, Soper K. A method for estimating and testing area under the curve in serial sacrifice, batch, and complete data designs. 1999. [https://pubmed.ncbi.nlm.nih.gov/10473031/](https://pubmed.ncbi.nlm.nih.gov/10473031/).

10. Jaki T, Wolfsegger MJ. Non-compartmental estimation of pharmacokinetic parameters for flexible sampling designs. *Statistics in Medicine*. 2012;31:1059-1073. [https://doi.org/10.1002/sim.4386](https://doi.org/10.1002/sim.4386).

11. Beal SL. Ways to fit a PK model with some data below the quantification limit. *Journal of Pharmacokinetics and Pharmacodynamics*. 2001. [https://doi.org/10.1023/A:1012299115260](https://doi.org/10.1023/A:1012299115260).

12. Barnett HY, Geys H, Jacobs T, Jaki T. Methods for non-compartmental pharmacokinetic analysis with observations below the limit of quantification. *Statistics in Biopharmaceutical Research*. 2021;13:59-70. [https://doi.org/10.1080/19466315.2019.1701546](https://doi.org/10.1080/19466315.2019.1701546).

13. Irby DJ, Ibrahim ME, Dauki AM, et al. Approaches to handling missing or “problematic” pharmacology data: Pharmacokinetics. *CPT: Pharmacometrics & Systems Pharmacology*. 2021;10:291-308. [https://doi.org/10.1002/psp4.12611](https://doi.org/10.1002/psp4.12611).

14. U.S. Food and Drug Administration. M10 Bioanalytical Method Validation and Study Sample Analysis. [https://www.fda.gov/regulatory-information/search-fda-guidance-documents/m10-bioanalytical-method-validation-and-study-sample-analysis](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/m10-bioanalytical-method-validation-and-study-sample-analysis).

15. European Medicines Agency. Guideline on the investigation of bioequivalence. [https://www.ema.europa.eu/en/documents/scientific-guideline/guideline-investigation-bioequivalence-rev1_en.pdf](https://www.ema.europa.eu/en/documents/scientific-guideline/guideline-investigation-bioequivalence-rev1_en.pdf).

16. `ndarray` contributors. Rust `ndarray` crate documentation. [https://docs.rs/ndarray/latest/ndarray/](https://docs.rs/ndarray/latest/ndarray/).

17. Burn contributors. Burn 0.20.0: Unifying CPU and GPU kernels with CubeCL. [https://burn.dev/blog/release-0.20.0/](https://burn.dev/blog/release-0.20.0/).

18. Criterion contributors. Criterion statistical benchmarking documentation. [https://docs.rs/criterion/latest/criterion/](https://docs.rs/criterion/latest/criterion/).

19. Reimert MM, Parry JD, Denwood M, et al. extendr: Frictionless bindings for R and Rust. *Journal of Open Source Software*. 2024;9:6394. [https://doi.org/10.21105/joss.06394](https://doi.org/10.21105/joss.06394).

20. extendr contributors. `ndarray` integration source and documentation. [https://extendr.rs/extendr/src/extendr_api/optional/ndarray.rs.html](https://extendr.rs/extendr/src/extendr_api/optional/ndarray.rs.html).

21. Serde contributors. Serde serialization framework. [https://serde.rs/](https://serde.rs/).

22. clap contributors. Rust CLI argument-parser documentation. [https://docs.rs/clap/](https://docs.rs/clap/).

23. Rayon contributors. Rayon data-parallelism documentation. [https://docs.rs/rayon/](https://docs.rs/rayon/).

---

## Final recommendation

Build `opnca` as a real tensor-native NCA engine, not as a parallelized collection of subject-level calculations. Make actual time, concentration, validity, censoring, candidate eligibility, and optional imputation replicates first-class tensor data. Use reductions and masked segment kernels for ordinary metrics, reusable prefix exposure for interval queries, and reverse cumulative sufficient statistics for terminal-slope optimization.

Implement an independent, scientifically equivalent Rust sister engine from the beginning. Give it both conventional repeated suffix fitting and optimized rolling sufficient statistics. Benchmark all three conditions primarily on a single thread. Validate scientific results against analytical truth, the sister engine, and versioned PKNCA fixtures. This combination makes the novelty precise, the implementation testable, and any performance claim defensible.
