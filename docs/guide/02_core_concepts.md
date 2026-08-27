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

While simple, this architecture suffers from two fundamental limitations:
1. **Algorithmic Redundancy**: Terminal slope selection naively refits every suffix candidate from scratch, performing $O(T^2)$ work per profile for $T$ sampling points.
2. **Execution Fragmentation**: Computing metrics across thousands of clinical or simulation profiles is fragmented into millions of tiny scalar operations, missing hardware vectorization and whole-batch memory bandwidth.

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

---

## Two Independently Implemented Engines

To preserve scientific rigor and separate algorithmic improvements from language runtime effects, `opnca` includes two completely independent execution engines:

### 1. `TensorEngine` (Production Engine)
- **Trait**: Operates against the [`FusedNcaKernels`](/opnca_tensor_native_specification.html#114-fused-kernel-trait) backend contract.
- **Contract**: Never executes an outer loop over individual profiles. All reductions, scans, and gathers operate across the entire batch simultaneously.
- **Default Backend**: `NdarrayBackend` (`opnca-backend-ndarray`), providing multi-threaded SIMD execution over 64-bit floating-point arrays (`f64`).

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

Every computation in `opnca` is driven by a serialized, self-describing [`ExecutionPlan`](/opnca_tensor_native_specification.html#116-policy-and-execution-plan-types). An execution plan defines:
- The requested metric list (`Cmax`, `AucLast`, `LambdaZ`, `Cl`, etc.).
- Exposure integration policy (linear vs linear-up/log-down).
- Terminal slope selection rules (PKNCA vs sign-first, minimum points, $R^2_{\text{adj}}$ tolerance).
- Missingness bridging and BLQ substitution rules.
- Route identifiability constraints.

Every output row embeds a SHA-256 `plan_hash` of this configuration, guaranteeing end-to-end provenance and auditability.
