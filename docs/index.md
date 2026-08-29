---
layout: default
title: "Tensor-Native Operator Noncompartmental Analysis"
description: "High-performance, algebraically exact Noncompartmental Analysis (NCA) implemented as whole-batch tensor operations."
---

## Welcome to opnca

**`opnca`** implements pharmacokinetic Noncompartmental Analysis (NCA) as a composition of whole-batch tensor operators — scans, masked selections, reductions, gathers, and batched likelihood optimizations — over named multidimensional axes (study, subject, period, analyte, sampling time, imputation replicate), rather than as an outer loop over individual concentration-time profiles.

We call this methodology **Tensor-Native Operator Noncompartmental Analysis (TNO-NCA)**.

```
       CONVENTIONAL NCA (Loop-Based)                     OPNCA (Tensor-Native)
 ┌──────────────────────────────────────┐     ┌──────────────────────────────────────┐
 │ for profile in dataset.profiles() {  │     │ Batch Input Tensors (N × T)          │
 │    clean_points(profile);            │     │    [Concentration, Time, Masks]      │
 │    cmax = find_max(profile);         │     │                  │                   │
 │    auc  = integrate_trapz(profile);  │     │                  ▼                   │
 │    for suffix in candidates {        │     │  Whole-Batch Tensor Operators:       │
 │       fit_ols(suffix);               │     │   • Masked Argmax (Cmax, Tmax)       │
 │    }                                 │     │   • Fused Trapezoidal Integration    │
 │ }                                    │     │   • Reverse Centered-Moment Scans    │
 │ (O(N · T²) profile iterations)       │     │   • Lexicographic Tensor Reductions  │
 └──────────────────────────────────────┘     │ (O(N · T) linear work, batch-wide)   │
                                              └──────────────────────────────────────┘
```

---

## Key Features

- **Whole-Batch Operator Algebra**: Computes $C_{\max}$, $T_{\max}$, $\text{AUC}_{\text{last}}$, $\text{AUMC}_{\text{last}}$, partial AUCs, and clearance/volume metrics across thousands of profiles simultaneously with zero profile iteration.
- **Linear-Time Terminal Elimination**: Batch-wide reverse centered-moment scans evaluate all eligible terminal regression suffixes in $O(NT)$ work rather than naive $O(NT^2)$ repeated fits, with exact time-origin centering to prevent numerical cancellation.
- **Strict PKNCA Rules Compatibility**: Fully reproduces PKNCA's documented two-stage adjusted-$R^2$ candidate selection rule, tolerance thresholds, and deterministic lexicographic tie-breaking.
- **Dual Independently Implemented Engines**:
  - **`TensorEngine`**: Production engine composing whole-batch tensor primitives.
  - **`ReferenceEngine`**: Independent profile-wise reference engine providing both naive $O(T^2)$ refit and rolling $O(T)$ baseline modes for scientific verification.
- **Rigorous Handling of BLQ and Missing Data**: Deterministic substitutions (`zero`, `half-lloq`, `lloq-over-sqrt2`), model-assisted censored-lognormal terminal likelihood (Tobit/AIC/BIC), and occasion-lognormal multiple imputation with retained replicate axes.
- **Self-Describing Provenance & Quality Flags**: Explicit quality flags and deterministic execution plan hashes embedded in every result record, guaranteeing that model-assisted or imputed estimates are never silently confounded with observed-only data.
- **Multi-Language Interfaces**: Native CLI (`opnca calculate`, `opnca bioequivalence`, `opnca outliers`, `opnca explain`, `opnca validate`, `opnca bundle`) and direct R package bindings (`opnca`, `opnca_bioequivalence`, `screen_outliers`).

---

## User Guide Navigation

| Chapter | Description |
| :--- | :--- |
| **[1. Getting Started]({{ '/guide/01_getting_started.html' | relative_url }})** | Quick installation guide for Rust CLI & R package; 5-minute Theophylline quickstart. |
| **[2. Core Concepts & Architecture]({{ '/guide/02_core_concepts.html' | relative_url }})** | The TNO-NCA paradigm, tensor vs reference engines, execution plans, and axis layouts. |
| **[3. Input Data Formats & Masks]({{ '/guide/03_data_formats.html' | relative_url }})** | Column naming standards (`USUBJID`, `ACTUAL_TIME`, `CONC`, etc.) and orthogonal observation masks. |
| **[4. Terminal Slope ($\lambda_z$) Selection]({{ '/guide/04_terminal_slope.html' | relative_url }})** | Reverse scans, PKNCA 2-stage rules, sign-first rules, tolerance windows, and `opnca explain`. |
| **[5. Exposure & Route Identifiability]({{ '/guide/05_exposure_and_pk.html' | relative_url }})** | Trapezoidal methods (linear vs linear-up/log-down), partial AUC reuse, and IV vs EV clearance. |
| **[6. Steady State & Urinalysis]({{ '/guide/06_steady_state_urine.html' | relative_url }})** | Dosing intervals ($\tau$), accumulation ratios, steady-state fluctuation, and urinary excretion. |
| **[7. BLQ & Missingness Handling]({{ '/guide/07_blq_and_missing.html' | relative_url }})** | Deterministic imputation, censored terminal lognormal models, and multiple imputation workflows. |
| **[8. CLI Reference & Recipes]({{ '/guide/08_cli_reference.html' | relative_url }})** | Complete reference for all CLI subcommands, TOML configs, and pipeline recipes. |
| **[9. R Package Guide]({{ '/guide/09_r_package.html' | relative_url }})** | Using `opnca` in R, tibble/data.frame workflows, and side-by-side PKNCA equivalence checks. |
| **[10. Quality Flags & Diagnostics]({{ '/guide/10_quality_flags.html' | relative_url }})** | Taxonomy of `QualityFlag` and `ResultStatus` codes, explainability, and reproducibility bundles. |
| **[11. Outlier Detection & Sensitivity]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }})** | Multi-tiered outlier screening (point-level, curvature, trajectory Mahalanobis, dAUC/dCmax, and LOTO leverage). |
| **[12. Bioequivalence & Statistical Engine]({{ '/guide/12_bioequivalence_and_statistical_engine.html' | relative_url }})** | Tensor-native TOST, proof of Mixed-Effects ANOVA equivalence, Joint Bivariate TOST, RSABE, and Studentized Bootstrap-t. |
| **[13. Cohort Morphometry & Manifolds]({{ '/guide/13_cohort_morphometry_and_manifolds.html' | relative_url }})** | Continuous Riemannian geodesic flows on $\mathcal{M}$, Matérn-5/2 spatial covariance, functional MCMC, and feature attribution. |
| **[14. Associative Operators (APSO)]({{ '/guide/14_associative_operators.html' | relative_url }})** | Ordered associative merge, O(1) streaming ingestion, O(log T) segment-tree corrections, and multi-dose reset scans. |
| **[15. Regulatory Research Modules]({{ '/guide/15_regulatory_research_modules.html' | relative_url }})** | Concentration-QTc (C-QT) modeling, dose proportionality, and metabolite/unbound ($f_u$) exposure — CLI and R. |

---

## Technical Specifications

For full scientific definitions, operator algebras, complexity proofs, and validation protocols:
- **[Tensor-Native Specification (spec §1–§18)]({{ '/opnca_tensor_native_specification.html' | relative_url }})**: Authoritative 2,300+ line technical specification.
- **[Associative PK Summary Operators (APSO)]({{ '/opnca_associative_pharmacokinetic_operators.html' | relative_url }})**: Monoidal PK summaries, 2-cocycle exposure bridging, and segment-tree scan theory.
- **[Information Geometry & PK Manifolds Research]({{ '/opnca_information_geometry_research.html' | relative_url }})**: Riemannian manifolds, $\alpha$-connections, and natural gradient optimization.
