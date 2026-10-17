---
layout: default
title: "14. Associative Operators (APSO)"
description: "Ordered associative PK summary merges, O(1) streaming ingestion, O(log T) segment-tree corrections, and multi-dose reset scans."
parent: "User Guide"
nav_order: 14
---

## Overview

Every exposure and terminal-slope computation in earlier chapters is, underneath, an
instance of the same algebraic pattern: an **ordered associative merge** over
concentration-time observations. The
[Associative Pharmacokinetic Summary Operators (APSO)]({{ '/opnca_associative_pharmacokinetic_operators.html' | relative_url }})
companion doc formalizes that pattern; this chapter covers what's actually implemented
from it — `crates/opnca-backend-api/src/apso.rs` and
`crates/opnca-tensor-engine/src/apso.rs`, verified in
`tests/associative_operators.rs` and measured in `benches/associative.rs`.

The payoff isn't a new metric — it's new *execution shapes* for the same metrics:
incremental point-at-a-time ingestion, sub-linear correction after editing one point,
and clean per-occasion segmentation for multi-dose profiles, all without re-deriving the
exposure math from scratch or falling back to a per-profile loop.

---

## 1. The Merge Operator

An `ApsoExposureSummary` packs everything needed to describe a *block* of a profile —
first/last time and concentration, Cmax/Tmax, Cmin/Tmin, linear, linear-up/log-down and pure log-down
AUC and AUMC, usable/total counts, and a barrier flag — into one value that two adjacent
blocks can be combined into a single summary for the *whole* span, with no
re-scanning of the underlying points:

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

`OrderedSummary::merge_ordered` is associative — `(a ⋆ b) ⋆ c == a ⋆ (b ⋆ c)` — so this
tree can be built bottom-up (`reduce_tree`, used by `NcaSegmentTree`), left-to-right
(`StreamingNcaAccumulator`), or in any other order/parallelization scheme and always
gets the same answer; `tests/associative_operators.rs` checks this directly.

**The bridge is the subtle part.** When two blocks merge, the AUC/AUMC contribution of
the *gap* between the left block's last point and the right block's first point (the
"2-cocycle bridge" in the doc's terminology) is computed once, in `calculate_bridge`,
using the same stable `phi1`/`phi2` log-integration helpers the ordinary exposure kernel
uses, and the same `IntegrationPolicy.aumc_linear_rule` for the linear-segment first
moment (trapezoid on the sampled `(t, t·C)` points by default; exact piecewise-linear
moment as opt-in) — the one policy field `merge_ordered` reads, so the APSO and fused
paths always select the same AUMC formula (`tests/associative_operators.rs` checks
this under both rules). `ApsoExposureSummary` tracks barrier state at the *edge* of each block —
`leading_barrier`/`trailing_barrier`, whether a barrier-flagged cell occurs in the still-
unresolved run of unusable cells immediately before/after the block's first/last usable
point — and a merge's bridge is suppressed only when the specific edge between the two
merging blocks is barrier-blocked (`!(self.trailing_barrier || other.leading_barrier)`).
This matches Chapter 7's fused-kernel semantics (structural padding and explicit
exclusions always break an edge; ordinary missing cells are barriers only under the
no-bridge policy — resolved once, into `ApsoObservation.barrier`, before any merge runs),
expressed algebraically instead of as batch masking.

Edge-scoped barrier state is important: a sticky whole-block barrier would either
bridge across a hard exclusion or suppress an unrelated later gap. Differential tests
cover hard and soft barriers under both missing-gap policies.

---

## 2. O(1) Streaming Ingestion

`StreamingNcaAccumulator` holds a running `ApsoExposureSummary` and merges in one new
point at a time via `append`/`append_point`, exposing `current_auc_linear`,
`current_cmax`, `current_tlast`, etc. after every point — useful for a live infusion
monitor or an incremental-QC dashboard that needs "exposure so far" without re-running
exposure integration on the whole history on every new sample. Each append is a single
`merge_ordered` call against a one-point summary — O(1) amortized per point, independent
of how many points came before (measured at ~4.2 ns/point in `benches/associative.rs`).

---

## 3. O(log T) Point Correction and Range Queries

`NcaSegmentTree::from_observations` builds a binary-tree reduction over all `T`
observations once. After that:

- `update`/`update_point(index, ...)` corrects one point (a late lab-value correction,
  a re-flagged BLQ cell) by re-merging only the `O(log T)` ancestor nodes on the path
  from that leaf to the root — not a full `O(T)` re-scan of the profile.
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

Correcting `t3` (highlighted) only re-merges `[t3..t4]`, `[t1..t4]`, and the root —
three merges instead of rebuilding all eight leaves. `benches/associative.rs` measured
this at ~85.5x faster than a full rebuild at `T=1024`.

---

## 4. Multi-Dose Occasion Segmentation

`segmented_scan_profile`/`segmented_scan_batch` apply the semiring reset scan
`(a, f_a) ⋆ (b, f_b)` from the doc's §21: an `occasion_starts` boolean array marks where
a new dosing interval begins, and the scan emits one completed `ApsoExposureSummary` per
occasion, resetting the running merge at each marked start rather than accumulating
across the whole multi-dose profile:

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

Chapter 6's steady-state metrics assume each input row already contains one dosing
interval. This reset scan can instead segment a longer multi-dose profile upstream; it
is what would segment a longer multi-dose profile into per-interval occasions upstream
of that — still profile-wise associative merges, not a per-profile scalar loop, since
`segmented_scan_batch` runs the same scan across every row of a `[profile, time]` batch.

---

## Scope

`StreamingNcaAccumulator`/`NcaSegmentTree`/`segmented_scan_*` remain implemented,
tested (`tests/associative_operators.rs`), and benchmarked (`benches/associative.rs`)
machinery for incremental ingestion, point correction, and multi-dose segmentation —
reachable directly from Rust for incremental use cases. They are not currently exposed
through the CLI or R interface.

The exposure-computation algebra is also available in `opnca calculate` as an explicit,
non-default alternative: `--exposure-engine
apso` (default `fused`) reduces each profile's Cmax/Tmax/Cmin/Tmin/AUC-last/AUMC-last
through `TensorEngine::compute_exposure_metrics_apso`
(`segmented_scan_batch` with one segment per profile), instead of the default
fused batch kernel Chapters 2-6 describe. Both produce the identical
`ExposureMetricsBatch` — verified by an extended differential proptest
(`tests/associative_operators.rs`) covering multi-profile batches and both
`bridge_missing` settings, and confirmed directly by a `TensorEngine`-vs-APSO CLI
run on real data.

It remains non-default because a
dedicated head-to-head benchmark (`benches/exposure_apso.rs`) found APSO consistently
~2.0-2.3x *slower* than the fused kernel across N=8..2,048 (T=24) and T=12..96 (N=64)
— see the [benchmark evidence](https://github.com/mantra-opnca/opnca/blob/main/validation/reports/benchmarks.md) for the measured values.
This matches the expectation stated in `compute_exposure_metrics_apso`'s own doc
comment going in: the associative-merge tree/recursion's per-node construction cost is
built to amortize against *incremental* reuse (repeated appends, repeated point
corrections — exactly what sections 2-3 above measure), not against a single one-shot
whole-profile batch reduction, where the fused kernel's flat scan has no equivalent
cost to amortize away. `--exposure-engine apso` stays available, tested, and
independently correct — useful if a future caller's workload genuinely needs the
incremental/interactive shape rather than one-shot batch computation — but
`opnca calculate`'s default remains the fused kernel. `--exposure-engine apso` does
not (yet) combine with `--blq-policy censored-lognormal` or
`--missing-policy multiple-imputation` — those paths still compute exposure via the
fused kernel unconditionally, and combining them with `apso` is rejected at the CLI
rather than silently ignored.
