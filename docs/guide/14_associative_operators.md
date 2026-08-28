---
layout: default
title: "14. Associative Operators (APSO)"
description: "Ordered associative PK summary merges, O(1) streaming ingestion, O(log T) segment-tree corrections, and multi-dose reset scans."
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
first/last time and concentration, Cmax/Tmax, Cmin/Tmin, linear and linear-up/log-down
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
uses. Barrier state (`ApsoObservation.barrier`) is carried through every merge and
suppresses that bridge exactly where `opnca calculate`'s missingness policy says a gap
shouldn't be bridged — this is the same barrier semantics Chapter 7 describes, expressed
algebraically instead of as batch masking.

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

This is the mechanism that fills the gap Chapter 6 flags: Phase 5's steady-state metrics
assume each input row is *already* one dosing interval's worth of data; this reset scan
is what would segment a longer multi-dose profile into per-interval occasions upstream
of that — still profile-wise associative merges, not a per-profile scalar loop, since
`segmented_scan_batch` runs the same scan across every row of a `[profile, time]` batch.

---

## Scope

This is implemented, tested (`tests/associative_operators.rs`), and benchmarked
(`benches/associative.rs`) machinery — not yet wired into `opnca calculate`'s production
gather path, which still uses the batch scan/reduce operators Chapters 2-6 describe. Use
`StreamingNcaAccumulator`/`NcaSegmentTree`/`segmented_scan_*` directly from Rust (or via
future CLI/R surfacing, not yet built) when incremental ingestion, point correction, or
multi-dose segmentation is the actual need.
