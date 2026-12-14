---
layout: default
title: "14. Associative Operators (APSO)"
description: "Ordered associative PK summary merges, O(1) streaming ingestion, O(log T) segment-tree corrections, and multi-dose reset scans."
parent: "User Guide"
nav_order: 14
---

## Overview

Every exposure and terminal-slope computation in earlier chapters is, underneath, an
instance of the same algebraic pattern, an ordered associative merge over
concentration-time observations. This chapter describes the implemented Associative
Pharmacokinetic Summary Operators (APSO), which make that pattern explicit.

The summaries give the same metrics through different execution patterns. Points can be
ingested one at a time, an edit to a single point is corrected without rebuilding the
profile, and multi-dose profiles are segmented per occasion, in each case without
re-deriving the exposure mathematics or falling back to a per-profile loop.

---

## 1. The Merge Operator

An `ApsoExposureSummary` describes a block of a profile with its first and last time and
concentration, Cmax/Tmax, Cmin/Tmin, linear, linear-up/log-down and pure log-down AUC and
AUMC, usable and total counts, and a barrier flag. Two adjacent blocks combine into a
single summary for the whole span without re-scanning the underlying points:

```mermaid
flowchart LR
    O1["obs @ t1"] -->|lift| S1["ApsoExposureSummary<br/>(t1)"]
    O2["obs @ t2"] -->|lift| S2["ApsoExposureSummary<br/>(t2)"]
    O3["obs @ t3"] -->|lift| S3["ApsoExposureSummary<br/>(t3)"]
    O4["obs @ t4"] -->|lift| S4["ApsoExposureSummary<br/>(t4)"]

    S1 & S2 -->|merge_ordered| M12["[t1,t2]"]
    S3 & S4 -->|merge_ordered| M34["[t3,t4]"]
    M12 & M34 -->|merge_ordered| M14["[t1,t4] = whole-block summary"]
```

`OrderedSummary::merge_ordered` is associative, `(a ⋆ b) ⋆ c == a ⋆ (b ⋆ c)`, so the tree
can be built bottom-up (`reduce_tree`, used by `NcaSegmentTree`), left to right
(`StreamingNcaAccumulator`), or in any other order or parallelization scheme, and the same
answer is expected in each case. The test suite checks this directly.

The subtle part is the bridge. When two blocks merge, the AUC and AUMC contribution of the
gap between the last point of the left block and the first point of the right block (the
bridge term) is computed once, in
`calculate_bridge`. It uses the same stable `phi1`/`phi2` log-integration helpers as the
ordinary exposure kernel, and the same `IntegrationPolicy.aumc_linear_rule` for the
linear-segment first moment (trapezoid on the sampled `(t, t·C)` points by default, exact
piecewise-linear moment as an option). Because this is the only policy field
`merge_ordered` reads, the APSO and fused paths always select the same AUMC formula, which
the tests confirm under both rules.

`ApsoExposureSummary` also tracks barrier state at the edge of each block
(`leading_barrier`/`trailing_barrier`), that is, whether a barrier-flagged cell occurs in
the still-unresolved run of unusable cells immediately before the first usable point or
after the last one. A merge suppresses its bridge only when the specific edge between the
two merging blocks is barrier-blocked (`!(self.trailing_barrier || other.leading_barrier)`).
This matches the fused-kernel semantics of Chapter 7, in which structural padding and
explicit exclusions always break an edge and ordinary missing cells are barriers only under
the no-bridge policy (resolved once, into `ApsoObservation.barrier`, before any merge runs),
but it expresses them algebraically instead of as batch masking.

Edge-scoped barrier state is needed because a sticky whole-block barrier would either
bridge across a hard exclusion or suppress an unrelated later gap. Differential tests cover
hard and soft barriers under both missing-gap policies.

---

## 2. O(1) Streaming Ingestion

`StreamingNcaAccumulator` holds a running `ApsoExposureSummary` and merges in one new point
at a time through `append`/`append_point`, exposing `current_auc_linear`, `current_cmax`,
`current_tlast` and similar accessors after every point. This is useful for a live infusion
monitor or an incremental QC dashboard that needs the exposure so far without re-integrating
the whole history at each new sample. Each append is a single `merge_ordered` call against
a one-point summary, so the cost per point is O(1) amortized and does not depend on how many
points came before.

---

## 3. O(log T) Point Correction and Range Queries

`NcaSegmentTree::from_observations` builds a binary-tree reduction over all `T`
observations once. After that:

- `update`/`update_point(index, ...)` corrects one point (a late lab-value correction,
  a re-flagged BLQ cell) by re-merging only the `O(log T)` ancestor nodes on the path
  from that leaf to the root, with no full `O(T)` re-scan of the profile.
- `query_range(start, end)` returns the merged `ApsoExposureSummary` for an arbitrary
  sub-interval in `O(log T)` by merging `O(log T)` precomputed subtree summaries.
- `root_summary()` returns the whole-profile summary in O(1).

```mermaid
flowchart TB
    ROOT["root: [t1..t8]"]
    ROOT --> L["[t1..t4]"]
    ROOT --> R["[t5..t8]"]
    L --> LL["[t1..t2]"]
    L --> LR["[t3..t4]"]
    R --> RL["[t5..t6]"]
    R --> RR["[t7..t8]"]
    LR --> LR1["t3"]
    LR --> LR2["t4"]

    style LR1 fill:#fef3c7,stroke:#d97706
    style LR fill:#fef3c7,stroke:#d97706
    style L fill:#fef3c7,stroke:#d97706
    style ROOT fill:#fef3c7,stroke:#d97706
```

Correcting `t3` (highlighted) re-merges only `[t3..t4]`, `[t1..t4]` and the root, which is
three merges instead of a rebuild of all eight leaves. The saving relative to a full
rebuild grows with profile length; the measured comparison is reported in the
[benchmark evidence](https://github.com/mantra-opnca/opnca/blob/main/validation/reports/benchmarks.md).

---

## 4. Multi-Dose Occasion Segmentation

`segmented_scan_profile`/`segmented_scan_batch` apply a reset scan. Each element
pairs a summary with a start flag, and the operator
`(a, f_a) ⋆ (b, f_b) = (f_b ? b : a ⊕ b, f_a ∨ f_b)` keeps merging summaries until it meets a
flagged element, where it starts again from that element. The operator stays associative, so the
scan can be split and recombined like the other APSO merges. An `occasion_starts` boolean
array marks where a new dosing interval begins, and the scan emits one completed
`ApsoExposureSummary` per occasion, resetting the running merge at each marked start
instead of accumulating across the whole multi-dose profile:

```mermaid
flowchart LR
    subgraph OCC1["Occasion 1"]
        a1["t1"] --> a2["t2"] --> a3["t3"]
    end
    subgraph OCC2["Occasion 2 (reset)"]
        b1["t4 ← occasion_starts=true"] --> b2["t5"] --> b3["t6"]
    end
    OCC1 -->|"completed, pushed"| OUT1["ApsoExposureSummary #1"]
    OCC2 -->|"completed, pushed"| OUT2["ApsoExposureSummary #2"]
```

The steady-state metrics of Chapter 6 assume that each input row already contains one
dosing interval. The reset scan could segment a longer multi-dose profile into
per-interval occasions upstream of that step, using associative merges and not a
per-profile scalar loop, since `segmented_scan_batch` runs the same scan across every row
of a `[profile, time]` batch.

---

## Scope

`StreamingNcaAccumulator`, `NcaSegmentTree` and `segmented_scan_*` are available directly
from Rust for incremental ingestion, point correction and multi-dose segmentation, and are
covered by the test and benchmark suites. They are not exposed through the CLI or R
interface.

The exposure-computation algebra is also available in `opnca calculate` as an explicit,
non-default alternative. With `--exposure-engine apso` (default `fused`), the
Cmax/Tmax/Cmin/Tmin/AUC-last/AUMC-last of each profile are reduced through
`TensorEngine::compute_exposure_metrics_apso` (`segmented_scan_batch` with one segment per
profile) instead of the fused batch kernel described in Chapters 2-6. Both paths produce the
same `ExposureMetricsBatch`, which a differential property test covering multi-profile
batches and both `bridge_missing` settings checks.

A third value, `--exposure-engine blocked`, runs the fused kernel on a blocked layout
(`[N/8, T, 8]`, the values of eight profiles at one sample index adjacent in memory): the
batch is packed before the kernel and the results are returned in profile order. It gives the
results of `fused` to rounding for every policy (a property test covers batch sizes that are
not multiples of the block width, missing samples, and both AUMC rules), changes only the
exposure node (the terminal-slope selection is unchanged), and applies to `--engine tensor`
without censored or imputation modes. In the `layout_simd` benchmark, with the same work in
every condition, the blocked kernel ran at the speed of the profile-major kernel and the
time-major kernel was slower, so the option is not a speed-up; the packing is included when it
is used through `calculate`. In the R interface it is `exposure_engine = "blocked"`.

APSO is not the default because a head-to-head benchmark found it slower than the fused
kernel across all the batch sizes and profile lengths tested; the
[benchmark evidence](https://github.com/mantra-opnca/opnca/blob/main/validation/reports/benchmarks.md)
gives the measured values. This is consistent with the design expectation that the
per-node construction cost of the associative-merge tree is amortized by incremental reuse
(repeated appends and repeated point corrections, as in sections 2-3), whereas in a one-shot
whole-profile batch reduction the flat scan of the fused kernel has no equivalent cost to
amortize. The option remains available and independently tested, which is useful if a
workload needs the incremental or interactive shape, but the default of `opnca calculate`
is the fused kernel. The option does not combine with `--blq-policy censored-lognormal` or
`--missing-policy multiple-imputation`, since those paths compute exposure through the
fused kernel; the combination is rejected at the CLI instead of being silently ignored.
