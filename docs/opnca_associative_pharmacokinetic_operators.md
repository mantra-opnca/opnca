---
layout: default
title: "Associative PK Summary Operators"
description: "Companion research: Ordered associative merge operators, 2-cocycle exposure bridging, and segment-tree scan theory."
---

# Associative Pharmacokinetic Summary Operators

## A practical and mathematical foundation for tensor-native noncompartmental analysis

**Intended audience:** Pharmacokineticists, pharmacometricians, numerical-methods researchers, and scientific-software developers.  
**Related software:** `opnca`.  
**Status:** A standalone research and design companion; not a replacement for the existing `opnca` specification.  
**Central idea:** Preserve conventional NCA estimands while expressing many calculations as mergeable, ordered, tensor-compatible summaries.

> For what's actually implemented from this design (the merge operator, streaming
> ingestion, segment-tree corrections, and multi-dose reset scans), see the user guide's
> **[Chapter 14: Associative Operators (APSO)]({{ '/guide/14_associative_operators.html' | relative_url }})**.

---

## Executive summary

Noncompartmental pharmacokinetic analysis is usually presented as a sequence of operations performed on one concentration-time profile: locate the maximum concentration, calculate trapezoidal exposure, identify the terminal phase, fit a log-linear regression, extrapolate the tail, and derive clearance or volume.

This document asks a different question:

> Can we divide a profile into pieces, summarize each piece, and combine those summaries in any valid grouping without changing the final pharmacokinetic answer?

For many NCA calculations, the answer is yes, provided the summary preserves enough boundary information. In mathematical language, the summaries admit an **associative merge operator**. This can enable tree reductions, prefix and suffix scans, streaming updates, stable mergeable regression statistics, cross-subject SIMD execution, and whole-batch tensor kernels.

The key result is not that every pharmacokinetic metric becomes a matrix multiplication or that GPUs automatically make NCA faster. Rather, an associative formulation exposes which parts of NCA can be reorganized without altering their scientific meaning, and which parts require additional stages, richer state, or genuinely iterative methods.

The strongest concrete opportunities are:

1. An ordered block-summary algebra for AUC, AUMC, first/last observations, Cmax/Tmax, observation counts, and selected quality flags.
2. A numerically stable, mergeable centered-moment state for terminal-phase regression.
3. Reverse scans that evaluate ordinary least-squares terminal suffixes in linear rather than naïvely quadratic work.
4. Exact handling of missing observations through identity or barrier states, depending on the declared policy.
5. I/O-aware fused execution that avoids materializing unnecessary intermediate tensors.
6. A principled explanation of why certain terminal-selection, censoring, and missing-data models cannot be reduced to one constant-size associative summary.

The proposed terminology is **Associative Pharmacokinetic Summary Operators**, abbreviated **APSO**, as an internal mathematical component of Tensor-Native Operator Noncompartmental Analysis. The software name remains `opnca`.

---

## 1. Start with an ordinary concentration-time profile

Consider the following single-dose profile:

| Actual time, h | Concentration, mg/L |
|---:|---:|
| 0 | 0 |
| 1 | 8 |
| 2 | 6 |
| 4 | 3 |
| 8 | 1 |

A pharmacokineticist would immediately recognize:

$$
C_{\max}=8\ \mathrm{mg/L},
$$

$$
T_{\max}=1\ \mathrm{h},
$$

$$
C_{\mathrm{last}}=1\ \mathrm{mg/L},
$$

$$
T_{\mathrm{last}}=8\ \mathrm{h}.
$$

Using the ordinary linear trapezoidal rule:

$$
\operatorname{AUC}_{0-1}
=\frac{0+8}{2}(1-0)=4,
$$

$$
\operatorname{AUC}_{1-2}
=\frac{8+6}{2}(2-1)=7,
$$

$$
\operatorname{AUC}_{2-4}
=\frac{6+3}{2}(4-2)=9,
$$

$$
\operatorname{AUC}_{4-8}
=\frac{3+1}{2}(8-4)=8.
$$

Therefore:

$$
\operatorname{AUC}_{0-8}=4+7+9+8=28\ \mathrm{mg\cdot h/L}.
$$

Nothing here requires new pharmacokinetic theory. The interesting part begins when the same profile is divided into pieces.

---

## 2. What goes wrong when we split a profile?

Divide the observations into two blocks:

$$
B_L=[(0,0),(1,8),(2,6)],
$$

$$
B_R=[(4,3),(8,1)].
$$

The left block has:

$$
\operatorname{AUC}(B_L)=4+7=11.
$$

The right block has:

$$
\operatorname{AUC}(B_R)=8.
$$

Simply adding block AUCs gives:

$$
11+8=19,
$$

which is incorrect because the interval between 2 and 4 hours was omitted.

The missing piece is the **bridge** between the final usable observation in the left block and the first usable observation in the right block:

$$
\operatorname{Bridge}(B_L,B_R)
=\frac{6+3}{2}(4-2)=9.
$$

Therefore:

$$
\operatorname{AUC}(B_L\cup B_R)
=11+8+9=28.
$$

The practical lesson is:

> AUC is not mergeable from block AUC alone, but it becomes mergeable if each block also remembers its first and last usable concentration-time observation.

This distinction between a quantity and a **sufficiently informative summary** is central to the entire document.

---

## 3. Define the simplest useful block summary

Represent an observation as:

$$
p=(t,c).
$$

For a nonempty ordered block $B$, define:

$$
S_{\mathrm{AUC}}(B)
=
\left(
p_{\mathrm{first}},
p_{\mathrm{last}},
E
\right),
$$

where:

$$
E=\operatorname{AUC}(B).
$$

For two temporally adjacent blocks:

$$
a=(p_a^-,p_a^+,E_a),
$$

$$
b=(p_b^-,p_b^+,E_b),
$$

define the ordered merge:

$$
a\otimes b
=
\left(
p_a^-,
p_b^+,
E_a+E_b+k(p_a^+,p_b^-)
\right),
$$

where the linear trapezoidal segment kernel is:

$$
k((t_0,c_0),(t_1,c_1))
=\frac{c_0+c_1}{2}(t_1-t_0).
$$

For the worked profile:

$$
a=((0,0),(2,6),11),
$$

$$
b=((4,3),(8,1),8),
$$

and consequently:

$$
a\otimes b=((0,0),(8,1),28).
$$

The operation has exactly the scientific meaning a practicing pharmacokineticist would expect: retain the complete observed interval and include every eligible segment exactly once.

---

## 4. What “associative” actually means

An operation $\otimes$ is associative when:

$$
(a\otimes b)\otimes c
=a\otimes(b\otimes c).
$$

Associativity changes the **grouping** of operations, not the temporal order of observations.

For three consecutive blocks, the first grouping gives:

$$
E_{(a\otimes b)\otimes c}
=E_a+E_b+k(a^+,b^-)+E_c+k(b^+,c^-).
$$

The second grouping gives:

$$
E_{a\otimes(b\otimes c)}
=E_a+E_b+E_c+k(b^+,c^-)+k(a^+,b^-).
$$

These expressions contain exactly the same internal block contributions and the same two bridges.

Therefore, in exact arithmetic:

$$
(a\otimes b)\otimes c
=a\otimes(b\otimes c).
$$

However, the merge is **not commutative**:

$$
a\otimes b\neq b\otimes a.
$$

Reversing blocks would reverse temporal order and usually create an invalid negative interval.

For a pharmacokineticist:

> You may regroup neighboring portions of a profile, but you cannot scramble the sampling times.

### 4.1 Empty blocks and the identity element

Introduce an empty summary $e$ with no usable first or last observation and zero exposure.

Define:

$$
e\otimes a=a,
$$

$$
a\otimes e=a.
$$

This is the **identity element**.

Associativity plus an identity yields a monoid, subject to the important restriction that only compatible ordered blocks may be merged.

### 4.2 Why the operation is only conditionally defined

Blocks must belong to the same:

- Subject or analysis profile.
- Analyte and biological matrix.
- Period or dose interval.
- Time origin and unit system.
- Integration and missing-value policy.

Their temporal order must also be valid.

Therefore, the most precise description is an **ordered, typed partial monoid**, or a family of monoids indexed by compatible pharmacokinetic context.

This is not just abstract fussiness. Accidentally merging an oral profile with an IV profile or joining observations from different dosing periods would be scientifically invalid even if the numerical arrays happen to fit together.

---

## 5. Build the full observed-profile summary

We can enlarge the summary without changing the basic idea:

$$
S(B)=
\left(
p^-,
p^+,
E,
J,
p_{\max},
p_{\min},
n,
f
\right),
$$

where:

- $p^-$ is the first usable concentration-time observation.
- $p^+$ is the last usable concentration-time observation.
- $E$ is internal AUC.
- $J$ is internal AUMC.
- $p_{\max}$ stores Cmax and its selected time.
- $p_{\min}$ stores Cmin and its selected time.
- $n$ is the number of usable observations.
- $f$ is a collection of associative quality flags or counters.

### 5.1 Cmax and Tmax

Define:

$$
p_{\max,a\cup b}
=\operatorname{argmax}^{\mathrm{earliest}}
\left(p_{\max,a},p_{\max,b}\right).
$$

The operation first selects the larger concentration. If concentrations tie, it selects the earlier actual time.

This is associative when the tie-breaking order is deterministic.

For the example:

$$
p_{\max,L}=(1,8),
$$

$$
p_{\max,R}=(4,3),
$$

therefore:

$$
p_{\max,L\cup R}=(1,8).
$$

The same principle applies to minima, first quantifiable sample, and last quantifiable sample when their eligibility rules are defined in advance.

### 5.2 Counts and quality flags

Observation counts merge by addition:

$$
n_{a\cup b}=n_a+n_b.
$$

Boolean flags can merge by logical OR:

$$
f_{a\cup b}=f_a\lor f_b.
$$

For example:

- Any missing sample.
- Any BLQ sample.
- Any duplicate time.
- Any excluded concentration.
- Any interval crossing a prespecified threshold.

However, not every quality flag is local. A rule such as “extrapolated AUC exceeds 20%” depends on terminal slope and total exposure and must be evaluated after those prerequisite stages.

### 5.3 AUMC

For piecewise-linear concentration, the exact moment contribution of one segment is:

$$
m((t_0,c_0),(t_1,c_1))
=\frac{t_1-t_0}{6}
\left[(2t_0+t_1)c_0+(t_0+2t_1)c_1\right].
$$

This formula integrates $tC(t)$ exactly under the assumption that **concentration** varies linearly between the two observations. It is not necessarily the same as applying the ordinary trapezoidal rule directly to the sampled **moment curve** $(t,tC)$, which instead gives:

$$
m_{\mathrm{moment\text{-}trapezoid}}
=\frac{t_1-t_0}{2}(t_0c_0+t_1c_1).
$$

Both kernels admit the same associative block-merging construction, but they represent different numerical integration policies. Therefore, validation against a particular PKNCA version or another comparator must determine and reproduce that comparator's actual AUMC policy; mathematical exactness under one interpolation assumption is not, by itself, cross-tool equivalence. The PKNCA documentation distinguishes integration policies, while standard NCA documentation defines AUMC as $\int tC(t)\,dt$. [PKNCA AUC calculation vignette](https://cran.r-project.org/web/packages/PKNCA/vignettes/v05-auc-calculation-with-PKNCA.html); [MathWorks SimBiology NCA documentation](https://es.mathworks.com/help/simbio/ug/non-compartmental-analysis.html).

The merged AUMC is:

$$
J_{a\cup b}=J_a+J_b+m(p_a^+,p_b^-).
$$

For the worked profile:

$$
\operatorname{AUMC}_{0-1}=\frac83,
$$

$$
\operatorname{AUMC}_{1-2}=\frac{31}{3},
$$

$$
\operatorname{AUMC}_{2-4}=26,
$$

$$
\operatorname{AUMC}_{4-8}=\frac{136}{3}.
$$

Consequently:

$$
\operatorname{AUMC}_{0-8}
=\frac{253}{3}
\approx84.3333\ \mathrm{mg\cdot h^2/L}.
$$

For the same observations, direct trapezoidal integration of the sampled moment curve would instead produce $78$. This deliberate discrepancy makes the policy distinction visible rather than hiding it behind identical operator notation.

The left block contributes:

$$
\operatorname{AUMC}(B_L)=13,
$$

the right block contributes:

$$
\operatorname{AUMC}(B_R)=\frac{136}{3},
$$

and the bridge contributes:

$$
m((2,6),(4,3))=26.
$$

Thus:

$$
13+\frac{136}{3}+26=\frac{253}{3}.
$$

The block operation remains associative because each eligible moment segment is included exactly once.

### 5.4 Time origins matter

AUC is invariant to a common shift of the time axis. AUMC is not.

If:

$$
t'=t+d,
$$

then:

$$
\operatorname{AUMC}'
=\operatorname{AUMC}+d\operatorname{AUC}.
$$

Therefore, all merged blocks must share a dose-relative time origin, or their local moments must be translated before merging.

More generally, for higher moments:

$$
M_k=\int t^k C(t)\,dt,
$$

a time shift produces:

$$
M_k'
=\sum_{r=0}^{k}\binom{k}{r}d^{k-r}M_r.
$$

This is a useful example of how a familiar PK requirement becomes a precise algebraic compatibility condition.

---

## 6. The profile is a fold of observation summaries

For one usable observation:

$$
p_j=(t_j,c_j),
$$

define its atomic summary:

$$
\phi(p_j)
=
\left(
p_j,
p_j,
0,
0,
p_j,
1
\right).
$$

For clarity, this display projects the richer summary onto six fields: first point, last point, AUC, AUMC, maximizing point, and usable-observation count. Additional minima, quality flags, missingness boundaries, and terminal-regression states can be appended when the chosen policy requires them.

The observation contributes no AUC by itself because an exposure segment requires two endpoints.

The complete profile summary is:

$$
S(P)
=\phi(p_1)\otimes\phi(p_2)\otimes\cdots\otimes\phi(p_T).
$$

In functional-programming language, this is a **fold** or reduction.

In algebraic language, if concatenation of ordered observation sequences is denoted by $\Vert$, then:

$$
S(P\Vert Q)=S(P)\otimes S(Q).
$$

Thus $S$ is a homomorphism from ordered observation-sequence concatenation into the pharmacokinetic summary algebra, whenever the sequences are context-compatible and correctly ordered.

The important practical consequence is that the final result does not depend on whether we reduce:

- One sample at a time.
- One schedule block at a time.
- Balanced tree partitions.
- Streamed chunks.
- Distributed ordered partitions.

Only the grouping changes; the scientific definition does not.

---

## 7. Linear-up/log-down integration still fits

For positive declining concentrations, define:

$$
k_{\log}(p_0,p_1)
=(t_1-t_0)
\frac{c_0-c_1}{\log c_0-\log c_1}.
$$

For other eligible segments, use the linear trapezoid:

$$
k_{\mathrm{lin}}(p_0,p_1)
=\frac{c_0+c_1}{2}(t_1-t_0).
$$

Then the policy-selected kernel is:

$$
k_{\theta}(p_0,p_1)
=
\begin{cases}
k_{\log}(p_0,p_1), & c_0>0,\ c_1>0,\ c_1<c_0,\\
k_{\mathrm{lin}}(p_0,p_1), & \text{otherwise}.
\end{cases}
$$

The ordered merge becomes:

$$
E_{a\cup b}
=E_a+E_b+k_{\theta}(p_a^+,p_b^-).
$$

Associativity still holds because the integration policy is applied independently and consistently to each actual segment, including block bridges.

The operation is not linear in concentration when logarithmic integration is selected. Associativity concerns valid regrouping; it does not require linearity.

### 7.1 Numerical evaluation

Let:

$$
q=\log(c_0/c_1).
$$

Then:

$$
k_{\log}
=(t_1-t_0)c_0\frac{1-e^{-q}}{q}.
$$

Use a stable `expm1` expression or series when $q$ is close to zero:

$$
\frac{1-e^{-q}}q
=1-\frac q2+\frac{q^2}{6}+O(q^3).
$$

The scientific policy determines which kernel is correct; the implementation determines how to evaluate that kernel without avoidable cancellation.

---

## 8. Actual sampling time is part of the atomic state

Each atomic observation is:

$$
p_j=(a_j,c_j),
$$

where $a_j$ is actual, dose-relative time.

Optional nominal time may be retained as metadata:

$$
a_j=\tau_j+\delta_j.
$$

For a fixed valid segment graph, linear AUC satisfies:

$$
\operatorname{AUC}(a,c)
-\operatorname{AUC}(\tau,c)
=\frac12
\sum_j(c_j+c_{j+1})(\delta_{j+1}-\delta_j).
$$

The bridge between two blocks contributes the corresponding exact boundary term:

$$
\frac12(c_a^++c_b^-)(\delta_b^--\delta_a^+).
$$

For fixed linear-up/log-down branch selection:

$$
\operatorname{AUC}(a,c)
-\operatorname{AUC}(\tau,c)
=\sum_j g_{\theta}(c_j,c_{j+1})
(\delta_{j+1}-\delta_j),
$$

where $g_{\theta}$ is the arithmetic or logarithmic concentration mean appropriate to that segment.

No concentration needs to be reconstructed at nominal time.

The associativity condition is simply that the same actual-time semantics and integration policy apply to every block and bridge.

---

## 9. Missing observations: identity versus barrier

Missingness reveals why state design matters.

Consider:

| Actual time, h | Concentration |
|---:|---:|
| 0 | 0 |
| 1 | 8 |
| 2 | Missing |
| 4 | 3 |
| 8 | 1 |

Two plausible policies produce different exposure estimands.

### 9.1 Delete and bridge

If a missing sample is deleted and neighboring usable observations are bridged, the effective sequence is:

$$
(0,0),\ (1,8),\ (4,3),\ (8,1).
$$

The exposure becomes:

$$
\operatorname{AUC}
=4+\frac{8+3}{2}(4-1)+8
=28.5.
$$

Under this policy, the missing observation can be mapped to the identity summary:

$$
\phi(\mathrm{missing})=e.
$$

Then:

$$
\phi(1,8)\otimes e\otimes\phi(4,3)
=\phi(1,8)\otimes\phi(4,3).
$$

The bridge occurs automatically.

### 9.2 Do not bridge

Under a no-bridge policy, the missing observation breaks exposure continuity. The 1-to-4-hour segment is not included.

The result is:

$$
\operatorname{AUC}_{\mathrm{no\ bridge}}
=4+8=12,
$$

possibly accompanied by a flag that exposure is incomplete rather than scientifically interpretable as full 0-to-8-hour AUC.

Here, a missing observation cannot be represented by the identity. It must behave as a **barrier**.

### 9.3 Why a barrier needs boundary metadata

Suppose three blocks contain:

$$
B_1=[(1,8)],
$$

$$
B_2=[\mathrm{missing}],
$$

$$
B_3=[(4,3)].
$$

If the middle block were reduced to an empty identity, the merge would wrongly create a 1-to-4-hour bridge.

One suitable summary must retain:

- First usable observation, if any.
- Last usable observation, if any.
- Whether the block contains a barrier.
- Whether its leading boundary is open to its first usable observation.
- Whether its trailing boundary is open from its last usable observation.

Then a boundary bridge is allowed only if:

$$
\mathrm{bridge\_allowed}(a,b)
=a.\mathrm{trailing\_open}
\land b.\mathrm{leading\_open}
\land \mathrm{has\_last}(a)
\land \mathrm{has\_first}(b).
$$

A missing-only barrier block is therefore not the same as a structurally empty padded block.

### 9.4 Clinical interpretation

This algebra forces the software to distinguish:

- Padding that never represented a scheduled sample.
- A missing sample that can be ignored for integration.
- A missing sample that invalidates interval continuity.
- A BLQ observation with a measurable censoring statement.
- A user-excluded observation.
- A dose boundary that must not be crossed.

Those distinctions are scientifically useful regardless of whether an eventual implementation becomes faster.

---

## 10. BLQ observations are not automatically identities

A BLQ result conveys:

$$
0\le C<L,
$$

where $L$ is the applicable lower limit of quantification.

Possible policies include:

$$
\phi(\mathrm{BLQ})=\phi((t,0)),
$$

$$
\phi(\mathrm{BLQ})=\phi((t,L/2)),
$$

$$
\phi(\mathrm{BLQ})=e,
$$

or:

$$
\phi(\mathrm{BLQ})=\mathrm{censored\ event}.
$$

The first two are deterministic substitution. The third is omission with bridging. The fourth preserves censoring information for a separate likelihood-based stage.

All can be represented in a tensor or event algebra, but they do not represent the same estimand.

An associative summary improves clarity by making the mapping from observation state to analysis state explicit.

---

## 11. From one reduction to all prefixes

The complete-profile fold produces one final summary:

$$
S_T
=\phi(p_1)\otimes\cdots\otimes\phi(p_T).
$$

A **prefix scan** instead returns every cumulative summary:

$$
S_1=\phi(p_1),
$$

$$
S_2=\phi(p_1)\otimes\phi(p_2),
$$

$$
S_3=\phi(p_1)\otimes\phi(p_2)\otimes\phi(p_3),
$$

and so on.

For the example profile, cumulative AUC is:

| Actual time, h | Cumulative AUC, mg·h/L |
|---:|---:|
| 0 | 0 |
| 1 | 4 |
| 2 | 11 |
| 4 | 20 |
| 8 | 28 |

Once the cumulative exposure is available:

$$
\operatorname{AUC}_{2-8}=28-11=17.
$$

For a boundary between samples, use the selected within-segment interpolation/integration policy to calculate the endpoint correction.

This is familiar pharmacokinetic arithmetic; the computational insight is that a prefix scan provides every cumulative result in one reusable operator.

Prefix and associative scan methods are foundational parallel-algorithm primitives. [Blelloch, *Prefix Sums and Their Applications*](https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html).

### 11.1 Complexity for many intervals

For $N$ profiles, $T$ samples, and $K$ requested intervals, independently reintegrating each interval can require:

$$
O(NKT).
$$

A prefix scan plus interval-boundary lookup requires approximately:

$$
O(NT+NK\log T),
$$

or:

$$
O(NT+NK)
$$

when interval indices are known or produced by an efficient batched merge.

This is a mathematical reuse advantage; any equally optimized conventional implementation can also exploit it.

---

## 12. Reverse scans and the terminal phase

Terminal-phase selection typically examines suffixes ending at the last eligible quantifiable concentration.

For eligible points:

$$
(t_j,c_j),\ldots,(t_T,c_T),
$$

define:

$$
y_j=\log c_j.
$$

An ordinary least-squares fit estimates:

$$
y=\alpha+\beta t,
$$

with:

$$
\lambda_z=-\beta,
$$

and:

$$
t_{1/2}=\frac{\log2}{\lambda_z}.
$$

PKNCA documents suffix-based terminal selection, a configurable minimum point count, usual exclusion of Tmax, BLQ exclusion, an adjusted-$R^2$ tolerance, and a preference for the greatest number of qualifying points. [PKNCA half-life calculation](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).

### 12.1 Naïve repeated regression

For a profile with $T$ eligible points, a straightforward algorithm fits:

- The final three points.
- The final four points.
- The final five points.
- Every longer eligible suffix.

The amount of work scales as:

$$
3+4+\cdots+T=O(T^2).
$$

Across $N$ profiles:

$$
W_{\mathrm{naive}}=O(NT^2).
$$

### 12.2 Raw sufficient-statistic state

For each valid terminal observation, define:

$$
r_j=
\left(
1,
t_j,
y_j,
t_j^2,
t_jy_j,
y_j^2
\right).
$$

Merge componentwise:

$$
r_a\oplus r_b
=
\left(
n_a+n_b,
S_{t,a}+S_{t,b},
S_{y,a}+S_{y,b},
S_{tt,a}+S_{tt,b},
S_{ty,a}+S_{ty,b},
S_{yy,a}+S_{yy,b}
\right).
$$

This operation is associative and commutative for regression statistics, even though the surrounding profile summary is ordered.

The reverse scan:

$$
R_j=r_j\oplus r_{j+1}\oplus\cdots\oplus r_T
$$

provides all suffix statistics.

Define:

$$
Q_{tt}=S_{tt}-\frac{S_t^2}{n},
$$

$$
Q_{ty}=S_{ty}-\frac{S_tS_y}{n},
$$

$$
Q_{yy}=S_{yy}-\frac{S_y^2}{n}.
$$

Then:

$$
\beta=\frac{Q_{ty}}{Q_{tt}},
$$

$$
R^2=\frac{Q_{ty}^2}{Q_{tt}Q_{yy}},
$$

and:

$$
R^2_{\mathrm{adj}}
=1-(1-R^2)\frac{n-1}{n-2}.
$$

All ordinary suffix fits now require:

$$
W_{\mathrm{scan}}=O(NT).
$$

The improvement is genuine, but it comes from reusing sufficient statistics. A conventional profile-wise Rust reference can and should implement the same recurrence for a fair benchmark.

---

## 13. Why raw sums can be numerically fragile

Suppose times are represented as large absolute timestamps:

$$
t_j=1{,}000{,}000{,}000+j.
$$

Then:

$$
S_{tt}
$$

and:

$$
\frac{S_t^2}{n}
$$

can both be enormous, while their difference represents a comparatively small within-profile time variance.

Subtracting these nearly equal quantities can erase significant digits:

$$
Q_{tt}=S_{tt}-\frac{S_t^2}{n}.
$$

This can distort:

- Terminal slope.
- Adjusted $R^2$.
- Candidate ranking.
- Point selection.
- Half-life.
- Extrapolated AUC.

The practical solution is either to center time before applying raw sums or, preferably, to use a mergeable centered-moment state.

Stable incremental and pairwise variance/covariance algorithms have a long history, including Welford's update, Chan–Golub–LeVeque pairwise analysis, and Pébay's general parallel moment formulas. [Welford, 1962](https://doi.org/10.1080/00401706.1962.10490022); [Chan, Golub, and LeVeque, 1983](https://doi.org/10.1080/00031305.1983.10483115); [Pébay, 2008](https://www.osti.gov/servlets/purl/1028931).

---

## 14. A numerically stable associative terminal-regression operator

For a block of eligible terminal observations, store:

$$
R(B)
=
\left(
n,
\bar t,
\bar y,
M_{tt},
M_{ty},
M_{yy}
\right),
$$

where:

$$
\bar t=\frac1n\sum_jt_j,
$$

$$
\bar y=\frac1n\sum_jy_j,
$$

$$
M_{tt}=\sum_j(t_j-\bar t)^2,
$$

$$
M_{yy}=\sum_j(y_j-\bar y)^2,
$$

$$
M_{ty}=\sum_j(t_j-\bar t)(y_j-\bar y).
$$

For blocks $a$ and $b$, let:

$$
n=n_a+n_b,
$$

$$
\Delta_t=\bar t_b-\bar t_a,
$$

$$
\Delta_y=\bar y_b-\bar y_a,
$$

$$
\omega=\frac{n_an_b}{n}.
$$

Then the merged means are:

$$
\bar t
=\bar t_a+\Delta_t\frac{n_b}{n},
$$

$$
\bar y
=\bar y_a+\Delta_y\frac{n_b}{n}.
$$

The merged centered moments are:

$$
M_{tt}
=M_{tt,a}+M_{tt,b}+\omega\Delta_t^2,
$$

$$
M_{yy}
=M_{yy,a}+M_{yy,b}+\omega\Delta_y^2,
$$

$$
M_{ty}
=M_{ty,a}+M_{ty,b}+\omega\Delta_t\Delta_y.
$$

For a single observation:

$$
n=1,
$$

$$
\bar t=t,
$$

$$
\bar y=y,
$$

$$
M_{tt}=M_{ty}=M_{yy}=0.
$$

For an empty block, use a count-zero identity with explicitly guarded mean and moment fields.

Once the merged state is available:

$$
\beta=\frac{M_{ty}}{M_{tt}},
$$

$$
\alpha=\bar y-\beta\bar t,
$$

$$
R^2=\frac{M_{ty}^2}{M_{tt}M_{yy}}.
$$

The regression state is associative in exact arithmetic and substantially better suited to merge trees and large time offsets than naïve raw-sum subtraction.

### 14.1 Concrete example

Use the final three observations:

| Actual time, h | Concentration, mg/L | Log concentration |
|---:|---:|---:|
| 2 | 6 | 1.791759 |
| 4 | 3 | 1.098612 |
| 8 | 1 | 0 |

The combined state is approximately:

$$
n=3,
$$

$$
\bar t=4.666667,
$$

$$
\bar y=0.963457,
$$

$$
M_{tt}=18.666667,
$$

$$
M_{ty}=-5.510433,
$$

$$
M_{yy}=1.632601.
$$

Therefore:

$$
\beta=-0.295202\ \mathrm{h}^{-1},
$$

$$
\lambda_z=0.295202\ \mathrm{h}^{-1},
$$

$$
t_{1/2}=2.348045\ \mathrm{h},
$$

$$
R^2=0.996379,
$$

$$
R^2_{\mathrm{adj}}=0.992758.
$$

Whether these three observations are actually selected depends on the configured terminal eligibility and candidate-selection rules.

### 14.2 Weighted extensions

If a prespecified weighted least-squares model is scientifically justified, replace counts by weights:

$$
w=w_a+w_b,
$$

$$
\omega_w=\frac{w_aw_b}{w}.
$$

The same pairwise mean and centered-product structure applies to weighted summaries.

However, weighted degrees of freedom, adjusted fit criteria, and assay-error assumptions must be specified separately. Weighted regression should not be silently substituted for the standard unweighted terminal method.

---

## 15. Parallel scan: work versus depth

A sequential recurrence processes observations one after another:

$$
R_{j}=r_j\oplus R_{j+1}.
$$

It requires:

$$
O(T)
$$

work and:

$$
O(T)
$$

sequential dependency depth.

Because $\oplus$ is associative, a suitable tree-based scan can merge multiple disjoint blocks concurrently.

With a work-efficient implementation:

$$
W=O(T),
$$

while the critical-path depth is approximately:

$$
D=O(\log T).
$$

Not every scan implementation simultaneously achieves these bounds; some simpler parallel constructions use $O(T\log T)$ work. The backend must therefore document its actual work and scheduling behavior.

JAX exposes associative forward and reverse scans as first-class operations, demonstrating that this abstraction is already compatible with modern tensor execution systems. [JAX associative scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.associative_scan.html).

### 15.1 When this matters

For a typical profile with 8–15 observations, tree-scan overhead might outweigh any benefit along the time axis.

The stronger practical cases are:

- Large batches of profiles.
- Dense simulated concentration grids.
- Long biomarker or continuous-monitoring series.
- Large numbers of candidate intervals.
- GPU execution with ample work already resident on device.
- Cross-subject SIMD, where time remains sequential but independent subjects share vector instructions.

Associativity creates execution options; it does not guarantee that every option is worthwhile for every workload.

---

## 16. The PKNCA terminal-selection subtlety

Generating all terminal candidates and selecting the final candidate are different problems.

PKNCA documents the following behavior:

1. Determine the maximum adjusted $R^2$ among fitted candidates.
2. Require an elimination slope greater than zero and adjusted $R^2$ within the configured tolerance of that maximum.
3. If multiple candidates qualify, select the candidate containing the most points.

Crucially, the maximum adjusted $R^2$ can belong to a nondecaying candidate. In that circumstance, a positive-elimination candidate may fail to qualify even if it is the best among the positive-elimination candidates. [PKNCA half-life calculation](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).

### 16.1 Why “keep only the current winner” can fail

Suppose the tolerance is:

$$
\varepsilon=0.010.
$$

Consider three candidates:

| Candidate | Number of points | Adjusted $R^2$ | Positive elimination slope? |
|---|---:|---:|---|
| A | 3 | 0.950 | Yes |
| B | 5 | 0.941 | Yes |
| C | 6 | 0.959 | No |

After observing A and B, the best adjusted $R^2$ is 0.950. Both A and B fall within 0.010 of that maximum, so B wins because it has more points.

After observing C, the global maximum becomes 0.959.

Now:

$$
0.959-0.950=0.009,
$$

so A remains eligible.

But:

$$
0.959-0.941=0.018,
$$

so B no longer qualifies.

Candidate C has a nondecaying slope and therefore cannot be selected.

The correct result is A.

If a streaming algorithm retained only the previous winner B and the current maximum, it would have discarded A and would now incorrectly report no eligible fit.

This proves that a naïve fixed summary containing only “best score plus current chosen candidate” is insufficient for exact PKNCA-compatible selection.

### 16.2 Two correct strategies

**Two-stage reduction:**

First calculate:

$$
r^*=\max_h R^2_{\mathrm{adj},h}
$$

over valid fitted candidates, regardless of elimination-slope sign.

Then select:

$$
h^*
=\operatorname*{argmax}_{h}
\left\{
n_h:
\lambda_{z,h}>0,\quad
R^2_{\mathrm{adj},h}\ge r^*-\varepsilon
\right\},
$$

with explicit deterministic tie rules.

**Retain a candidate frontier:**

Keep enough candidates that a future increase in the global score cannot invalidate the only retained positive candidate while leaving a previously discarded candidate eligible.

The frontier can grow with the number of candidates, so this is not necessarily a constant-size summary.

The two-stage method is likely simpler and more memory-efficient: recompute inexpensive candidate statistics in a second reverse pass rather than materializing every field for every candidate.

### 16.3 The conceptual lesson

Associativity should be proved for the actual scientific selection rule, not assumed because the upstream sufficient statistics are associative.

---

## 17. Segment kernels, summary operators, and metric extraction

It is useful to separate three layers.

### 17.1 Atomic lifting

Convert observations into states:

$$
\phi_{\theta}:\mathcal O\longrightarrow\mathcal S_{\theta}.
$$

Here $\mathcal O$ contains observations and semantic states, while $\mathcal S_{\theta}$ is the summary state under policy $\theta$.

### 17.2 Associative composition

Combine compatible summaries:

$$
\otimes_{\theta}:
\mathcal S_{\theta}\times\mathcal S_{\theta}
\rightharpoonup
\mathcal S_{\theta}.
$$

The partial arrow indicates that incompatible profiles or out-of-order blocks cannot be merged.

### 17.3 Final metric extraction

Apply a readout:

$$
\rho:\mathcal S_{\theta}\longrightarrow\mathcal Y.
$$

For example:

$$
\rho_{\mathrm{AUC}}(S)=S.E,
$$

$$
\rho_{C_{\max}}(S)=S.p_{\max}.c,
$$

$$
\rho_{T_{\max}}(S)=S.p_{\max}.t.
$$

The whole calculation is:

$$
\mathcal F_{\theta}(P)
=\rho\left(
\operatorname{fold}_{\otimes_{\theta}}
\left[
\phi_{\theta}(p_1),\ldots,\phi_{\theta}(p_T)
\right]
\right).
$$

Derived metrics such as:

$$
CL=\frac{\mathrm{Dose}}{\operatorname{AUC}_{\infty}}
$$

need not themselves be associative. They can be applied after associative upstream quantities have been extracted.

---

## 18. Tensor lifting: from one profile to a study

Let:

$$
C,A\in\mathbb R^{N\times T},
$$

with a validity mask:

$$
M\in\{0,1\}^{N\times T}.
$$

For additional axes, use:

$$
C\in\mathbb R^{S\times N\times P\times J\times T\times R},
$$

where:

| Symbol | Axis |
|---|---|
| $S$ | Study, simulation replicate, or schedule bucket |
| $N$ | Subject or analysis profile |
| $P$ | Period or dosing occasion |
| $J$ | Analyte or biological matrix |
| $T$ | Ordered actual-time observation index |
| $R$ | Imputation or model replicate |

Apply the atomic lift elementwise:

$$
Z=\phi_{\theta}(A,C,M).
$$

Then reduce or scan along the time axis:

$$
U=\operatorname{reduce}_{t,\otimes_{\theta}}(Z),
$$

or:

$$
V=\operatorname{scan}_{t,\otimes_{\theta}}(Z).
$$

Every non-time axis is retained.

The subject is therefore an axis of the computation, not the outer scientific execution unit. This belongs to the broader array-programming tradition, but the NCA-specific contribution is the design of ordered pharmacokinetic summary operators rather than simply placing existing scalar code inside an array container. [Harris et al., *Array programming with NumPy*](https://doi.org/10.1038/s41586-020-2649-2).

### 18.1 Structured tensors rather than object arrays

A summary containing fields such as:

$$
(n,\bar t,\bar y,M_{tt},M_{ty},M_{yy})
$$

should generally be represented as coordinated numeric tensors:

$$
N_{\mathrm{obs}},\ \overline T,\ \overline Y,\ M_{tt},\ M_{ty},\ M_{yy}.
$$

This structure-of-arrays representation is more amenable to tensor kernels, SIMD, masks, and backend fusion than a large array of heap-allocated per-profile objects.

An implementation may still use small register-resident structs inside a fused kernel; the key distinction is that the scientific operator consumes an entire batch.

---

## 19. Relationship to matrix operators

For complete profiles and linear integration, define a first-difference matrix:

$$
D\in\mathbb R^{(T-1)\times T},
$$

with:

$$
D_{j,j}=-1,
$$

$$
D_{j,j+1}=1.
$$

Define a midpoint matrix:

$$
B_{j,j}=B_{j,j+1}=\frac12.
$$

Then:

$$
H=AD^\top,
$$

$$
G=CB^\top,
$$

and:

$$
\operatorname{AUC}(A,C)
=\left[(AD^\top)\odot(CB^\top)\right]\mathbf 1.
$$

This expression is:

- Linear in concentration when actual time is fixed.
- Linear in actual time when concentration is fixed.
- Bilinear in actual time and concentration jointly.

It is not jointly linear.

The difference operator across additional batch axes can be represented formally as:

$$
\mathcal D_t=I_{\mathrm{batch}}\otimes D.
$$

Here $\otimes$ denotes the Kronecker/tensor product, not the ordered pharmacokinetic merge operator. Context must distinguish these two meanings.

The dense matrix should not actually be built. A slice or difference kernel applies the same sparse structured operation in linear work.

### 19.1 Scan operators as triangular matrices

For ordinary additive reverse scans, define:

$$
U_{jk}=\mathbf 1\{k\ge j\}.
$$

Then:

$$
\operatorname{reverse\_cumsum}(x)=xU^\top.
$$

But explicitly materializing $U$ costs:

$$
O(T^2),
$$

whereas a scan applies the same structured operator using:

$$
O(T)
$$

work.

For a nonlinear associative state merge, there may be no ordinary matrix representation at all. That is why **operator algebra** is broader and more appropriate than “matrix NCA.”

---

## 20. Product monoids and mixed operators

If:

$$
(\mathcal S_1,\otimes_1,e_1)
$$

and:

$$
(\mathcal S_2,\otimes_2,e_2)
$$

are associative summary systems, then their Cartesian product carries the componentwise merge:

$$
(a_1,a_2)\odot(b_1,b_2)
=
(a_1\otimes_1 b_1,\ a_2\otimes_2 b_2).
$$

Its identity is:

$$
(e_1,e_2).
$$

This supports a combined summary containing:

- Ordered exposure and moment summaries.
- Commutative observation counts.
- Deterministic max/time states.
- Boolean quality flags.
- Centered regression moments.

However, the exposure merge itself is not merely a componentwise product because the bridge depends on endpoint fields. Its state is a coupled algebra: endpoints determine the correction applied to the additive exposure component.

The broader lesson is:

> A useful NCA summary can mix ordered, commutative, nonlinear, and mask-dependent components without requiring the entire metric library to belong to one simplistic algebraic class.

### 20.1 Bridge corrections as an algebraic cocycle

The coupling between endpoint state and exposure has a more precise mathematical description.

Let the nonempty boundary state of a block be:

$$
x=(p_x^-,p_x^+),
$$

where the superscripts denote its first and last usable observations. For compatible ordered blocks, define boundary composition:

$$
x\circ y=(p_x^-,p_y^+).
$$

Define the bridge contribution:

$$
b(x,y)=k(p_x^+,p_y^-),
$$

where $k$ is the chosen endpoint-local AUC kernel.

Then the full endpoint-and-exposure state combines as:

$$
(x,u)\otimes(y,v)
=\left(x\circ y,\ u+v+b(x,y)\right).
$$

For three compatible states, associativity holds precisely because:

$$
b(x,y)+b(x\circ y,z)
=b(y,z)+b(x,y\circ z).
$$

Both sides equal:

$$
k(p_x^+,p_y^-)+k(p_y^+,p_z^-).
$$

In algebraic terminology, this is a **2-cocycle identity** for the bridge correction over the ordered boundary-composition system. The terminology is not required to implement `opnca`, but it exposes an important structural fact: AUC is not merely an additive statistic of isolated blocks; it is an additive extension of their boundary algebra by an exact endpoint-dependent correction.

The same construction works with a vector-valued bridge:

$$
\boldsymbol b(x,y)
=\left(
k_{\mathrm{AUC}}(p_x^+,p_y^-),
k_{\mathrm{AUMC}}(p_x^+,p_y^-),
k_{M_2}(p_x^+,p_y^-),\ldots
\right),
$$

provided every component uses a compatible time origin and endpoint policy. A bridge-disallowing missingness barrier changes the boundary-state category and therefore changes when $b$ is defined or whether it is forced to zero.

### 20.2 Maximum, lexicographic, and semiring-style components

Other NCA components use different algebraic primitives.

With earliest-time tie-breaking, the maximizing point can be encoded as:

$$
q(p)=(c,-t),
$$

and merged by lexicographic maximum:

$$
q_A\oplus_{\max}q_B
=\max_{\mathrm{lex}}(q_A,q_B).
$$

This is associative, and its first coordinate recovers $C_{\max}$ while its second recovers the earliest $T_{\max}$.

Similarly, previous-valid observation indices can be propagated with ordinary integer maximum, and quality flags can be propagated with bitwise OR. These are examples of associative, often idempotent, reductions rather than ordinary sums.

The more general **max-plus semiring** uses:

$$
a\oplus b=\max(a,b),
$$

$$
a\odot b=a+b.
$$

Semiring formulations become useful when an algorithm must combine path scores and select the best candidate, as in dynamic-programming-like extensions. However, standard observed AUC, endpoint bridging, and PKNCA-style globally thresholded terminal selection do not all collapse into one universal max-plus semiring. The mathematically honest design uses product or coupled operators where they apply and staged global selection where they do not.

---

## 21. Segmented scans for dosing intervals and barriers

Suppose $f_j$ indicates the beginning of a new segment:

$$
f_j=1
$$

at a new subject, new period, new dose interval, or hard missingness barrier.

A standard segmented-scan construction augments each state with its reset flag:

$$
(a,f_a)\star(b,f_b)
=
\left(
\begin{cases}
b,&f_b=1,\\
a\otimes b,&f_b=0,
\end{cases}
f_a\lor f_b
\right).
$$

For associative base operator $\otimes$, this construction provides the algebra needed to reset an inclusive scan at segment starts.

The result is a current-segment summary, not automatically a collection of all completed segment summaries; emitting complete interval results requires appropriate boundary gathers or additional output operators.

### 21.1 Pharmacokinetic interpretation

Resets can correspond to:

- A new subject.
- A new analyte.
- A new crossover period.
- A new dosing interval.
- An infusion boundary.
- A prohibited missing-value bridge.
- A protocol-defined discontinuity.

Whether a dose boundary should reset AUC depends on the requested estimand. For example, $\operatorname{AUC}_{\tau}$ is interval-specific, while cumulative multidose exposure may intentionally cross dose boundaries.

Thus the reset flag is scientific policy, not merely a storage detail.

---

## 22. Missing-value scans as associative index operators

For deletion-and-bridging, define a previous-valid index:

$$
J_j^-=
\max\{k<j:M_k=1\}.
$$

The operator is a prefix maximum over observation indices with sentinel identity:

$$
j_a\vee j_b=\max(j_a,j_b).
$$

Because `max` is associative:

$$
\max(\max(a,b),c)=\max(a,\max(b,c)).
$$

Gather the previous valid observation:

$$
p_j^-=\operatorname{gather}(P,J_j^-).
$$

Then calculate the segment contribution only when both endpoints exist:

$$
E_j
=\mathbf 1\{M_j=1,\ J_j^-\neq\varnothing\}
k_{\theta}(p_j^-,p_j).
$$

This expresses conventional missing-value deletion using prefix scan, gather, mask, and reduction rather than a separate per-profile compaction routine.

For no-bridge policies, apply segmented resets or barrier-aware summaries instead.

---

## 23. Streaming and incremental updates

Suppose observations arrive over time:

$$
p_1,p_2,\ldots,p_T.
$$

Maintain a running summary:

$$
S_j=S_{j-1}\otimes\phi(p_j).
$$

Adding one new valid observation requires only:

- One boundary bridge.
- Updated first/last metadata.
- Updated max/time state.
- Updated exposure and moment.
- Updated counts and flags.

This is:

$$
O(1)
$$

work per appended sample for fixed-size observed summaries.

### 23.1 Clinical and operational use cases

Potential applications include:

- Real-time exposure dashboards.
- Progressive review during sample ingestion.
- Streaming preclinical experiments.
- Simulation pipelines that emit concentration blocks.
- Continuous monitoring where retaining every point is expensive.
- Distributed processing of very large simulated datasets.

However, exact terminal candidate optimization can change whenever a new terminal point arrives. Updating all suffix decisions is not automatically $O(1)$ simply because observed exposure is.

---

## 24. Segment trees and local corrections

An associative operation also supports a segment tree.

Each leaf stores one atomic observation summary:

$$
L_j=\phi(p_j).
$$

Each internal node stores the ordered merge of its children:

$$
S_{[l,r]}
=S_{[l,m]}\otimes S_{[m+1,r]}.
$$

If one concentration, actual time, missingness state, or BLQ policy changes locally, update its leaf and recompute only the nodes on the path to the root.

The update cost is:

$$
O(\log T).
$$

An ordered interval query also costs approximately:

$$
O(\log T)
$$

before any requested endpoint interpolation.

### 24.1 What this does and does not accelerate

This is useful for:

- Correcting a single late-arriving concentration.
- Exploring dropout scenarios.
- Testing observation inclusion/exclusion.
- Recalculating an observed exposure after a local change.
- Interactive what-if interfaces.

It does not automatically update PKNCA-style global terminal candidate selection in logarithmic time, because the candidate set and score ordering can change throughout the suffix domain.

The correct claim is therefore limited to metrics whose complete relevant state is preserved by the tree node.

---

## 25. I/O-aware execution and the FlashAttention analogy

An associative tensor formulation can still be implemented inefficiently.

For example:

$$
H=\operatorname{diff}(A),
$$

$$
G=\operatorname{midpoint}(C),
$$

$$
E=H\odot G,
$$

$$
\operatorname{AUC}=\operatorname{reduce}(E).
$$

If each equation materializes a complete intermediate array, memory traffic may exceed the work of a simple scalar reference implementation.

The I/O-aware alternative is:

$$
\operatorname{AUC}
=\operatorname{fused\_reduce}
\left[
(A_{j+1}-A_j)
\frac{C_j+C_{j+1}}2
\right].
$$

A richer fused operator can simultaneously update:

$$
(\operatorname{AUC},\operatorname{AUMC},C_{\max},T_{\max},n,f).
$$

The useful analogy to FlashAttention is not that NCA resembles transformer attention algebraically. It is that exact computation can often be made faster by avoiding unnecessary reads, writes, and intermediate materialization. [Dao et al., *FlashAttention*](https://arxiv.org/abs/2205.14135); [OpenXLA architecture](https://openxla.org/xla/architecture); [Triton fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html).

### 25.1 Terminal-scan memory costs

If six `f64` terminal-statistic tensors are materialized for $N$ profiles and $T$ samples, their storage alone is approximately:

$$
6\times8NT=48NT\ \mathrm{bytes}.
$$

Additional masks, candidate scores, intercepts, and diagnostics increase the footprint.

An execution plan might instead:

1. Compute observed summaries and Tmax.
2. Reverse-scan eligible terminal observations to determine the maximum adjusted $R^2$.
3. Reverse-scan again to select the correct candidate under the finalized score tolerance.
4. Retain only $O(N)$ final profile states unless full diagnostics are requested.

Recomputing a cheap scan can be faster than writing and rereading large intermediate arrays.

This is a classical time-versus-memory tradeoff, not an approximation of the clinical result.

For accelerator experiments, host-device transfers and memory-access patterns must also be measured explicitly; a kernel that is fast after its input is already on the device may still lose end-to-end when the concentration tensor begins in host memory. [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).

---

## 26. SIMD across the subject axis

Reverse terminal accumulation has a dependency within one profile:

$$
R_{i,j}=r_{i,j}\oplus R_{i,j+1}.
$$

Therefore it is not always easy to vectorize across consecutive time points using ordinary CPU SIMD.

But subjects are independent:

$$
R_{1,j}=r_{1,j}\oplus R_{1,j+1},
$$

$$
R_{2,j}=r_{2,j}\oplus R_{2,j+1},
$$

$$
R_{3,j}=r_{3,j}\oplus R_{3,j+1}.
$$

A vector register can hold multiple subject values:

$$
\mathbf R_j
=\mathbf r_j\oplus\mathbf R_{j+1}.
$$

This is **single-instruction vectorization within one CPU core**, not ordinary multicore subject-level parallelism.

### 26.1 Layout alternatives

Possible layouts include:

$$
[N,T],
$$

$$
[T,N],
$$

and:

$$
[B,T,V],
$$

where $V$ is the SIMD-lane dimension and $B$ indexes subject blocks.

The last option is an array-of-structures-of-arrays style layout: a small subject block shares each time step, which may suit cross-subject vectorized recurrences.

Performance depends on:

- Actual SIMD width for `f64`.
- Cache behavior.
- Tail-lane masks.
- Schedule padding.
- Missingness density.
- Layout conversion cost.
- Candidate-selection branching.

The Rust `ndarray` documentation notes that layout, strides, and lockstep array traversal materially affect performance. [Rust ndarray documentation](https://docs.rs/ndarray/latest/ndarray/); [ndarray memory-layout guidance](https://docs.rs/ndarray/latest/ndarray/doc/ndarray_for_numpy_users/index.html).

No one layout should be declared optimal without matched benchmarks.

---

## 27. Censored likelihood: what remains associative

Consider a lognormal terminal model:

$$
Y_j=\log C_j\sim N(\mu_j,\sigma^2),
$$

$$
\mu_j=\alpha+\beta t_j.
$$

For an observed quantifiable value:

$$
\ell_j^{\mathrm{obs}}(\theta)
=-\log\sigma
-\frac12\left(\frac{y_j-\mu_j}{\sigma}\right)^2
-\frac12\log(2\pi).
$$

For a BLQ observation:

$$
\ell_j^{\mathrm{BLQ}}(\theta)
=\log\Phi\left(
\frac{\log L_j-\mu_j}{\sigma}
\right).
$$

For **fixed** parameters $\theta$:

$$
\ell_{a\cup b}(\theta)
=\ell_a(\theta)+\ell_b(\theta).
$$

Likewise, under regular differentiability conditions:

$$
g_{a\cup b}(\theta)
=g_a(\theta)+g_b(\theta),
$$

$$
H_{a\cup b}(\theta)
=H_a(\theta)+H_b(\theta),
$$

where $g$ and $H$ are the score and Hessian.

Thus log-likelihood, score, and Hessian contributions are additive associative reductions for a fixed parameter vector.

### 27.1 What is not available

For censored regression, there is generally no fixed finite-dimensional, parameter-independent summary analogous to the six ordinary least-squares moments that recovers the exact likelihood for arbitrary $\theta$.

The term:

$$
\log\Phi\left(
\frac{\log L_j-\alpha-\beta t_j}{\sigma}
\right)
$$

depends nonlinearly on both observation-specific times and the unknown parameters.

Therefore:

- Each optimization iteration can be tensorized and reduced associatively.
- Multiple candidates can be batched or tiled.
- Automatic differentiation can supply gradients.
- The optimization itself remains iterative.
- Exhaustively fitting many censored suffix candidates can still approach quadratic candidate-by-time work.

This distinction protects the method from claiming a mathematically unsupported universal speedup.

---

## 28. Multiple imputation as a retained tensor axis

Let:

$$
C^{(r)}\in\mathbb R^{N\times T},
$$

for:

$$
r=1,\ldots,R.
$$

Collect the replicate profiles into:

$$
\mathcal C\in\mathbb R^{N\times T\times R}.
$$

Apply the same observation lift and ordered summary reduction across the time axis:

$$
S^{(r)}
=\operatorname{reduce}_{t,\otimes}
\left[
\phi(A,\mathcal C_{:,:,r},M^{(r)})
\right].
$$

The replicate axis is retained rather than processed by repeatedly constructing independent per-profile objects.

For linear AUC with fixed segment topology:

$$
\mathbb E[\operatorname{AUC}\mid\text{data}]
=\sum_j w_j\mathbb E[C_j\mid\text{data}].
$$

This equality does not generally hold for:

- Cmax.
- Tmax.
- Logarithmic integration.
- Selected terminal slope.
- Ratios such as clearance.

For those metrics, replicate-level evaluation is scientifically preferable to treating an imputed mean profile as though all nonlinear expectations commute with NCA.

---

## 29. Differentiation and dual-number extensions

For smooth metrics, each scalar can be lifted to a dual number:

$$
z^\dagger=(z,\dot z),
$$

where $\dot z$ is a directional derivative.

Define:

$$
(x,\dot x)+(y,\dot y)
=(x+y,\dot x+\dot y),
$$

$$
(x,\dot x)(y,\dot y)
=(xy,x\dot y+y\dot x).
$$

Then the same segment kernel yields both its ordinary value and its derivative.

For a linear trapezoid:

$$
E_j
=\frac{c_j+c_{j+1}}2(t_{j+1}-t_j).
$$

The directional derivative is:

$$
\dot E_j
=\frac{\dot c_j+\dot c_{j+1}}2(t_{j+1}-t_j)
+\frac{c_j+c_{j+1}}2(\dot t_{j+1}-\dot t_j).
$$

Summing the lifted segment states produces both AUC and sensitivity.

Applications include:

- Sampling-time sensitivity.
- Clearance or bioavailability sensitivity through simulated concentrations.
- Delta-method uncertainty calculations.
- Dose targeting.
- Gradient-based design optimization.

JAX and related ML frameworks demonstrate how differentiation, vectorization, and compilation can be composed, but production pharmacokinetic calculations must explicitly preserve appropriate double precision. [JAX automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html); [JAX 64-bit configuration](https://docs.jax.dev/en/latest/default_dtypes.html).

### 29.1 Nonsmooth events

Derivatives are not globally well-defined at:

- Tied maxima.
- Changes in selected terminal candidate.
- BLQ threshold crossings.
- Changes in missing-value handling.
- Integration branch switches.

Possible conventions include:

- Derivatives conditional on fixed selection.
- Explicit stop-gradient boundaries.
- Subgradient conventions where meaningful.
- Smooth surrogate objectives for design optimization.

Smooth surrogates must not be mislabeled as conventional reported NCA metrics.

---

## 30. A Rust-oriented mathematical interface

A useful conceptual API is:

```rust
pub trait OrderedSummary: Sized {
    type Observation;
    type Policy;
    type Error;

    fn identity(policy: &Self::Policy) -> Self;

    fn lift(
        observation: &Self::Observation,
        policy: &Self::Policy,
    ) -> Result<Self, Self::Error>;

    fn merge_ordered(
        left: &Self,
        right: &Self,
        policy: &Self::Policy,
    ) -> Result<Self, Self::Error>;
}
```

The trait describes algebraic semantics. The production implementation should not execute:

```rust
for profile in profiles {
    fold_one_profile(profile);
}
```

as its main scientific execution path.

Instead, a backend should offer a whole-tensor contract:

```rust
pub trait BatchedAssociativeBackend {
    type SummaryTensor;
    type ObservationTensor;
    type MaskTensor;
    type Error;

    fn lift_batch(
        &self,
        observations: &Self::ObservationTensor,
        mask: &Self::MaskTensor,
    ) -> Result<Self::SummaryTensor, Self::Error>;

    fn reduce_time(
        &self,
        states: &Self::SummaryTensor,
    ) -> Result<Self::SummaryTensor, Self::Error>;

    fn scan_time(
        &self,
        states: &Self::SummaryTensor,
    ) -> Result<Self::SummaryTensor, Self::Error>;

    fn reverse_scan_time(
        &self,
        states: &Self::SummaryTensor,
    ) -> Result<Self::SummaryTensor, Self::Error>;
}
```

### 30.1 Mergeable terminal state

```rust
pub struct CenteredTerminalState {
    pub n: u32,
    pub mean_time: f64,
    pub mean_log_concentration: f64,
    pub centered_time_ss: f64,
    pub centered_cross_ss: f64,
    pub centered_log_conc_ss: f64,
}
```

The scalar struct clarifies the mathematics, while production backend storage may use six coordinated tensors or a register-resident SIMD representation.

### 30.2 Observation summary

```rust
pub struct ObservationSummary {
    pub first: Option<ObservationPoint>,
    pub last: Option<ObservationPoint>,
    pub auc: f64,
    pub aumc: f64,
    pub maximum: Option<ObservationPoint>,
    pub usable_count: u32,
    pub contains_barrier: bool,
    pub leading_open: bool,
    pub trailing_open: bool,
    pub flags: QualityBits,
}
```

This is a semantic specification, not a requirement that every execution kernel materialize one full struct per cell.

---

## 31. Which quantities are mergeable?

| Quantity or operation | Associative form available? | Important qualification |
|---|---|---|
| Observed linear AUC | Yes | Retain first/last endpoints and bridge |
| Linear-up/log-down AUC | Yes | Apply the same endpoint-local policy to bridges |
| AUMC | Yes | Use a consistent dose-relative time origin |
| Cmax and Tmax | Yes | Deterministic tie-breaking required |
| Clast and Tlast | Yes | Preserve ordered last-usable observation |
| Observation and BLQ counts | Yes | Define states and count eligibility |
| Boolean local quality flags | Yes | Logical OR or another declared merge |
| Prefix and partial exposure | Yes | Boundary interpolation remains a separate policy |
| Unweighted OLS sufficient statistics | Yes | Raw or centered mergeable moments |
| Weighted OLS statistics | Yes | Fixed prespecified weights only |
| Ordinary terminal suffix fits | Yes | Reverse scan plus rule-based selection |
| Exact PKNCA final candidate selection | Partially | Global best score requires staged selection or richer frontier |
| Fixed-parameter censored log-likelihood | Yes | Additive only for a fixed parameter vector |
| Censored maximum-likelihood estimate | Not as one fixed-size profile summary | Requires iterative parameter updates |
| Multiple imputation NCA | Yes, conditional on imputed replicates | Replicate axis and modeling assumptions remain |
| Clearance and volume | Derived after reduction | Dose, route, and terminal assumptions required |
| Arbitrary analyst-selected point subset | Depends | Must retain or supply the selection mask |
| General nonlinear model fit | Generally no | Optimization and model structure are separate problems |

This table defines the practical limits of the proposed algebra.

---

## 32. Numerical associativity is not bitwise associativity

Floating-point arithmetic obeys:

$$
\operatorname{fl}(\operatorname{fl}(a+b)+c)
\neq
\operatorname{fl}(a+\operatorname{fl}(b+c))
$$

in general.

Therefore:

- Mathematical associativity justifies alternative grouping in exact arithmetic.
- Finite-precision implementations may differ by small rounding errors.
- Different CPU instructions, SIMD reductions, or GPU reduction trees can produce slightly different results.
- Candidate scores close to an adjusted-$R^2$ tolerance boundary can produce different selected terminal points if numerical safeguards are weak.

The appropriate validation strategy includes:

1. Fixed `f64` defaults.
2. Stable centered regression states.
3. Optional deterministic merge-tree selection.
4. High-precision comparison fixtures.
5. Adversarial large-timestamp tests.
6. Explicit candidate-score tolerances.
7. Reproducibility tests across chunk shapes and thread counts.

An optimized execution should preserve the clinical answer within declared numerical policy, not promise impossible universal bitwise identity.

---

## 33. Benchmarking the actual scientific claim

At least the following implementations should be distinguished:

| Implementation | What it measures |
|---|---|
| Scalar profile loop, repeated terminal regressions | Conventional naïve baseline |
| Scalar profile loop, rolling raw statistics | Mathematical sufficient-statistic reuse |
| Scalar profile loop, rolling centered statistics | Stable scalar comparison |
| Scalar profile loop, fused observed metrics | Control for ordinary hand-written fusion |
| Tensor eager operator graph | Cost of tensor notation without fusion |
| Tensor fused summary reduction | Effect of shared traversal and reduced intermediates |
| Tensor centered associative scan | Effect of batch scan and stable merge states |
| Tensor blocked cross-subject SIMD | Effect of vectorization within one CPU core |
| Optional accelerator, transfers included | Realistic standalone accelerator performance |
| Optional accelerator, concentration tensor already resident | Simulation-pipeline composability |

Primary comparisons should use:

- The same Rust compiler and optimization settings.
- The same actual-time values and observation-state masks.
- The same `f64` precision.
- The same NCA policies.
- The same output and diagnostic requirements.
- One thread unless scaling is the explicit secondary question.

Measure:

- Runtime.
- Memory reads and writes when observable.
- Allocation count.
- Peak memory.
- Candidate counts.
- Scan passes.
- SIMD utilization.
- Tensorization overhead.
- Numerical and candidate-selection agreement.

The correct question is not merely whether tensor code beats R. It is whether the chosen algebra and execution plan improve over a competent, independently implemented Rust comparison using the same scientific mathematics.

---

## 34. Recommended development sequence

### Stage 1: Establish the observed-summary algebra

Implement and test:

- One-observation lift.
- Empty identity.
- Ordered merge.
- Exact bridge AUC.
- AUMC bridge.
- Max/time tie handling.
- Randomized binary-tree equivalence.

### Stage 2: Add explicit missing-state policies

Implement:

- Structural padding as identity.
- Missing-as-delete-and-bridge.
- Missing-as-barrier.
- BLQ substitution as an explicitly selected lift.
- Dose/period segment resets.

### Stage 3: Add centered terminal-regression states

Implement:

- Count-zero identity.
- Atomic centered-moment state.
- Pairwise centered merges.
- Reverse batched scans.
- Stable slope, intercept, $R^2$, and adjusted $R^2$.
- Large-offset numerical fixtures.

### Stage 4: Implement exact terminal selection

Implement:

- Predose, infusion, BLQ, and Tmax eligibility masks.
- PKNCA-compatible global score ordering.
- Two-stage positive-elimination selection.
- Deterministic tie and diagnostic behavior.

### Stage 5: Explore execution strategies

Compare:

- Scalar rolling reference.
- Eager tensors.
- Fused summaries.
- Recomputed versus materialized candidate statistics.
- Subject-axis SIMD layouts.
- Schedule bucketing.

**Fused summaries vs. the production fused batch kernel — measured, 2026-08-28.**
`opnca-tensor-engine::exposure::compute_exposure_metrics_apso` wires the merge-operator
algebra from sections 1-20 into `opnca calculate`'s production gather path as a
selectable, non-default exposure-computation strategy (`--exposure-engine apso`,
`opnca_policy::ExposureStrategy`), computing the identical Cmax/Tmax/Cmin/Tmin/
AUC-last/AUMC-last panel as the existing fused kernel via one `segmented_scan_batch`
call per profile. A dedicated Criterion benchmark (`benches/exposure_apso.rs`) found it
consistently ~2.0-2.3x slower than the fused kernel across N=8..2,048 (T=24) and
T=12..96 (N=64) — see `benches/README.md`'s `exposure_apso.rs` table. The production
default remains the fused kernel; the APSO path stays available and independently
correctness-tested. This closes the "fused summaries" comparison item above for the
one-shot whole-profile-reduction workload specifically; the remaining Stage 5
comparisons (scalar rolling reference vs. eager tensors, recomputed vs. materialized
candidate statistics, SIMD layouts, schedule bucketing) are unrelated axes and remain
open.

### Stage 6: Extend to research workflows

Evaluate:

- Streaming updates.
- Segment-tree point corrections.
- Imputation replicate axes.
- Differentiable smooth metrics.
- Accelerator-resident SSE/design simulations.

The first three stages are useful even if later GPU or differentiation experiments never produce a practical speed advantage.

---

## 35. Research and publication positioning

A defensible methodological statement is:

> Conventional noncompartmental pharmacokinetic estimands can be reorganized into ordered associative block summaries and numerically stable mergeable regression states. These structures support batch-wide tensor reductions and scans, exact actual-time integration, explicit missing-value barriers, and linear-work enumeration of ordinary terminal-phase suffix candidates. Practical speed depends on mathematically justified reuse, memory-efficient execution, data layout, and workload scale rather than tensor notation alone.

Potential research contributions include:

1. Formal definition of policy-dependent pharmacokinetic summary states.
2. Proof of ordered merge associativity for relevant segment-local NCA estimands.
3. Characterization of identity, barriers, and dose-interval segmentation.
4. Stable centered-moment reverse scans for terminal regression.
5. Proof or counterexamples identifying which candidate-selection rules admit constant-size summaries.
6. Exact I/O-aware fused execution strategies.
7. Fair Rust-versus-Rust benchmarking that isolates algorithm, memory traffic, and SIMD effects.
8. Optional extensions to streaming, simulation, and differentiable design optimization.

Claims that should be avoided include:

- Every NCA metric is linear.
- Every NCA metric forms one monoid.
- Every terminal-selection rule admits a constant-size streaming winner.
- Censored maximum likelihood has the same closed-form sufficient statistics as ordinary regression.
- Tensor notation alone guarantees better performance.
- Standard multicore subject processing is the novel contribution.
- Nominal-time concentration reconstruction is required.
- All accelerators provide suitable double-precision performance.

---

## 36. References

1. Blelloch GE. *Prefix Sums and Their Applications*. Carnegie Mellon University technical report CMU-CS-90-190. 1990. [https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html](https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html).

2. Welford BP. Note on a method for calculating corrected sums of squares and products. *Technometrics*. 1962;4:419-420. [https://doi.org/10.1080/00401706.1962.10490022](https://doi.org/10.1080/00401706.1962.10490022).

3. Chan TF, Golub GH, LeVeque RJ. Algorithms for computing the sample variance: Analysis and recommendations. *The American Statistician*. 1983;37:242-247. [https://doi.org/10.1080/00031305.1983.10483115](https://doi.org/10.1080/00031305.1983.10483115).

4. Pébay PP. *Formulas for Robust, One-Pass Parallel Computation of Covariances and Arbitrary-Order Statistical Moments*. Sandia National Laboratories report SAND2008-6212. 2008. [https://www.osti.gov/servlets/purl/1028931](https://www.osti.gov/servlets/purl/1028931).

5. Denney WS and PKNCA contributors. Half-life calculation. [https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html](https://cran.r-project.org/web/packages/PKNCA/vignettes/v06-half-life-calculation.html).

6. JAX contributors. `jax.lax.associative_scan`. [https://docs.jax.dev/en/latest/_autosummary/jax.lax.associative_scan.html](https://docs.jax.dev/en/latest/_autosummary/jax.lax.associative_scan.html).

7. JAX contributors. Automatic differentiation. [https://docs.jax.dev/en/latest/automatic-differentiation.html](https://docs.jax.dev/en/latest/automatic-differentiation.html).

8. JAX contributors. Default dtypes and the X64 flag. [https://docs.jax.dev/en/latest/default_dtypes.html](https://docs.jax.dev/en/latest/default_dtypes.html).

9. Dao T, Fu DY, Ermon S, Rudra A, Ré C. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. 2022. [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135).

10. OpenXLA contributors. XLA architecture. [https://openxla.org/xla/architecture](https://openxla.org/xla/architecture).

11. Triton contributors. Fused softmax tutorial. [https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html).

12. `ndarray` contributors. Rust ndarray crate documentation. [https://docs.rs/ndarray/latest/ndarray/](https://docs.rs/ndarray/latest/ndarray/).

13. `ndarray` contributors. `ndarray` for NumPy users: Layout and iteration. [https://docs.rs/ndarray/latest/ndarray/doc/ndarray_for_numpy_users/index.html](https://docs.rs/ndarray/latest/ndarray/doc/ndarray_for_numpy_users/index.html).

14. NVIDIA. CUDA C++ Best Practices Guide. [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).

15. Harris CR, Millman KJ, van der Walt SJ, et al. Array programming with NumPy. *Nature*. 2020;585:357-362. [https://doi.org/10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

16. Denney WS and PKNCA contributors. AUC calculation with PKNCA. [https://cran.r-project.org/web/packages/PKNCA/vignettes/v05-auc-calculation-with-PKNCA.html](https://cran.r-project.org/web/packages/PKNCA/vignettes/v05-auc-calculation-with-PKNCA.html).

17. MathWorks. Noncompartmental analysis in SimBiology. [https://es.mathworks.com/help/simbio/ug/non-compartmental-analysis.html](https://es.mathworks.com/help/simbio/ug/non-compartmental-analysis.html).

---

## Bottom line

For a practicing pharmacokineticist, the central idea is simple: keep enough information about each piece of a concentration-time curve that pieces can be recombined without losing the segment between them.

For a numerical-methods developer, the same idea becomes an ordered, policy-dependent associative summary algebra with stable regression-state merges, scan operators, explicit barriers, and carefully staged selection rules.

For `opnca`, that algebra is valuable because it clarifies which NCA calculations can be expressed as whole-batch tensor operations, where real computational improvements might arise, and where scientific or numerical complexity prevents unjustified simplification.
