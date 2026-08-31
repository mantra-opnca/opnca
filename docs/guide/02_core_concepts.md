---
layout: default
title: "2. Core Concepts & Architecture"
description: "The Tensor-Native Operator Noncompartmental Analysis (TNO-NCA) paradigm, execution engines, and declarative plans."
---

## The TNO-NCA Paradigm

Conventional pharmacokinetic software evaluates Noncompartmental Analysis (NCA) through an outer procedural loop over individual subject concentration-time profiles:

```rust
// The Conventional Paradigm (Profile-Wise Loop):
for profile in dataset.profiles() {
    let usable_points = clean_observations(profile);
    let cmax = compute_cmax(usable_points);
    let auc = compute_auc_trapezoidal(usable_points);
    let lambda_z = select_terminal_candidate(usable_points);
    emit_row(profile.id, cmax, auc, lambda_z);
}
```

This is a useful and common architecture. The comparison relevant to `opnca` is more
specific: naïvely refitting every terminal suffix performs $O(T^2)$ work per profile,
and profile-at-a-time execution does not expose a whole batch to the backend. A
profile-wise implementation can still use rolling statistics, parallelism, and other
optimizations; the reference engine includes a rolling $O(T)$ terminal mode for that
reason.

### The Tensor Operator Graph

**Tensor-Native Operator Noncompartmental Analysis (TNO-NCA)** reformulates NCA estimands as a directed acyclic graph (DAG) of whole-batch tensor operators acting over dense multidimensional arrays:

$$\mathcal{F}_\theta: (C, A, M, D, Q) \longrightarrow (Y, G)$$

Where:
- $C \in \mathbb{R}^{N \times T}$: Concentration tensor.
- $A \in \mathbb{R}^{N \times T}$: Actual sampling time tensor.
- $M \in \{0, 1\}^{N \times T \times K}$: Orthogonal observation-state mask tensors (`observed`, `blq`, `missing`, `excluded`, `structural`).
- $D$: Dose, route, and interval metadata.
- $Q$: Lower limit of quantification ($LLOQ$) metadata.
- $Y$: Calculated PK parameter values.
- $G$: Structured status codes, quality flags, and provenance hashes.

```
                  ┌───────────────────────────────┐
                  │ Concentration & Time Tensors  │
                  └───────────────┬───────────────┘
                                  │
          ┌───────────────────────┼───────────────────────┐
          ▼                       ▼                       ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Masked Argmax   │    │  Fused Exposure  │    │  Reverse Suffix  │
│    Reductions    │    │  Segment Scans   │    │  Moment Scans    │
└─────────┬────────┘    └─────────┬────────┘    └─────────┬────────┘
          │ (Cmax, Tmax)          │ (AUClast)             │ (λz, R²adj)
          ▼                       ▼                       ▼
┌──────────────────────────────────────────────────────────────────┐
│            Metric Dependency Graph & Quality Gathering           │
│        CL, Vz, Vss, MRT, Steady-State, Urinary Recoveries        │
└──────────────────────────────────────────────────────────────────┘
```

### The Pipeline, End to End

```mermaid
flowchart LR
    subgraph IN["Batch input tensors"]
        C["C: concentration<br/>[N × T]"]
        A["A: actual time<br/>[N × T]"]
        M["M: observed / blq / missing /<br/>excluded / structural masks<br/>[N × T × K]"]
        D["D: dose, route, interval"]
        Q["Q: LLOQ metadata"]
    end

    C & A & M --> ARGMAX["Masked argmax reduction<br/>(Cmax, Tmax)"]
    C & A & M --> SCAN["Fused segment scan<br/>(AUC, AUMC)"]
    C & A & M --> REVSCAN["Reverse centered-moment scan<br/>(λz candidate frontier)"]

    ARGMAX --> GATHER["Metric dependency graph<br/>+ quality-flag gather"]
    SCAN --> GATHER
    REVSCAN --> GATHER
    D --> GATHER
    Q --> GATHER

    GATHER --> Y["Y: estimates<br/>(Cmax, AUClast, CL, Vz, …)"]
    GATHER --> G["G: status, quality flags,<br/>plan_hash provenance"]

    style IN fill:#eef2ff,stroke:#6366f1
    style GATHER fill:#fef3c7,stroke:#d97706
```

Every arrow above represents a whole-batch operator over the `[N, T]` array; the
production engine does not use a profile as its outer execution unit. That is the
"tensor-native" claim: not that any individual metric is a matrix multiplication (most
aren't — AUMC is quadratic in time, log-AUC is nonlinear in concentration), but that the
*execution unit* is always the whole batch, never one profile.

---

## Two Independently Implemented Engines

To support differential validation and matched performance comparisons, `opnca`
includes two independently implemented scientific engines. They share public types
and permitted low-level numerical helpers, but not the NCA algorithm implementations:

### 1. `TensorEngine` (Production Engine)
- **Trait**: Operates against the [`FusedNcaKernels`]({{ '/opnca_tensor_native_specification.html#114-fused-kernel-trait' | relative_url }}) backend contract.
- **Contract**: Never executes an outer loop over individual profiles. All reductions, scans, and gathers operate across the entire batch simultaneously.
- **Default Backend**: `NdarrayBackend` (`opnca-backend-ndarray`), using 64-bit floating-point arrays (`f64`) on CPU.

### 2. `ReferenceEngine` (Verification & Baseline Engine)
- **Design**: Implemented independently as an explicit per-profile scalar iteration loop (mirroring conventional software architectures like PKNCA or Phoenix WinNonlin).
- **Two Terminal Modes**:
  - `RefitEachSuffix`: Naive $O(T^2)$ workload where every suffix candidate is refit from scratch.
  - `RollingSufficientStatistics`: Optimized $O(T)$ workload updating running centered moments profile-by-profile.
- **Role**: Provides the scientific comparator and ensures that performance benchmarks compare mathematical formulations fairly under identical hardware and compiler flags.

---

## Named Tensor Axes

Batch inputs are organized across named orthogonal axes:

| Axis Symbol | Axis Name | Description | Typical Size |
| :---: | :--- | :--- | :---: |
| **$S$** | Study | Independent clinical trial or nonclinical study protocol | $1 - 10$ |
| **$N$** | Subject / Profile | Individual subject, animal, or PK occasion profile | $10 - 100,000$ |
| **$P$** | Period / Occasion | Treatment period or cross-over study arm | $1 - 4$ |
| **$J$** | Analyte | Parent drug, active metabolites, or biomarker | $1 - 5$ |
| **$T$** | Time Position | Nominal / actual blood sampling positions | $8 - 48$ |
| **$R$** | Replicate | Multiple imputation or Monte Carlo simulation replicate | $1 - 1,000$ |

In the standard 2D batch engine, axes are flattened into an $N \times T$ rectangular matrix with padded structural cells masked out.

---

## Declarative Execution Plans

Every computation in `opnca` is driven by a serialized, self-describing [`ExecutionPlan`]({{ '/opnca_tensor_native_specification.html#116-policy-and-execution-plan-types' | relative_url }}). An execution plan defines:
- The requested metric list (`Cmax`, `AucLast`, `LambdaZ`, `Cl`, etc.).
- Exposure integration policy (linear vs linear-up/log-down).
- Terminal slope selection rules (PKNCA vs sign-first, minimum points, $R^2_{\text{adj}}$ tolerance).
- Missingness bridging and BLQ substitution rules.
- Route identifiability constraints.

Every output row embeds a SHA-256 `plan_hash` of the serialized plan. The hash identifies
the scientific configuration; input hashes and software/toolchain metadata are handled
separately by reproducibility bundles.
