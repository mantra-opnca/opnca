---
layout: default
title: "opnca user guide"
description: "Using opnca for tensor-native pharmacokinetic noncompartmental analysis."
nav_order: 1
---

## opnca

`opnca` implements pharmacokinetic noncompartmental analysis as a batch computation
over concentration, actual sampling time, observation-state masks, dose, route, and
quantification metadata. The method is called **Tensor-Native Operator
Noncompartmental Analysis (TNO-NCA)**.

The production engine composes masked reductions, scans, gathers, and small batched
optimizations over whole arrays. An independently implemented profile-wise reference
engine provides refit and rolling baselines for scientific and performance comparisons.
This architecture does not imply that every NCA metric is linear or that a tensor
backend is automatically faster.

## Intended use

**opnca is a research tool, provided for research use only.** It has not been validated for clinical, diagnostic, or regulatory decision-making, and its output is not a substitute for a validated system or for professional judgement.

The project's own validation (analytical fixtures, tensor-versus-reference differential tests, and comparisons with other NCA software) covers a selection of synthetic cases. It does not establish that the software is accurate for any particular dataset, study design or intended use. **It is the responsibility of the end user to verify the accuracy and suitability of the results for their own application**, for example by independent calculation or comparison with a validated tool, before relying on them.

The software is provided "as is", without warranty of any kind, express or implied, and the authors and contributors accept no liability for its use, as set out in the [licence](https://github.com/mantra-opnca/opnca/blob/main/LICENSE). This applies equally to the command-line interface, the Rust libraries and the R package.

## Production capabilities

- Extrema, exposure, partial intervals, terminal slope, extrapolation, clearance,
  volume, steady-state, and urine metrics.
- Explicit actual-time, BLQ, missingness, exclusion, and structural-padding policies.
- Observed-only, censored-likelihood, and multiple-imputation estimands with distinct
  flags and provenance.
- Built-in and custom-design bioequivalence, rBA summaries, and outlier/sensitivity
  diagnostics.
- CLI and R interfaces over the same batch-level Rust boundary.

The default backend is CPU `f64` with `ndarray`. Optional morphometry,
information-geometry, reconstruction, C-QTc, dose-proportionality, and
metabolite/unbound features are research modules and have narrower validation evidence.

## Guide

| Chapter | Description |
|---|---|
| [1. Getting started]({{ '/guide/01_getting_started.html' | relative_url }}) | Build the CLI or R package and run a checked-in example. |
| [2. Core concepts]({{ '/guide/02_core_concepts.html' | relative_url }}) | Batch operators, the two engines, named axes, and execution plans. |
| [3. Input data and masks]({{ '/guide/03_data_formats.html' | relative_url }}) | CSV columns, profile identifiers, actual time, and observation state. |
| [4. Terminal slope]({{ '/guide/04_terminal_slope.html' | relative_url }}) | Reverse sufficient-statistic scans and candidate-selection policies. |
| [5. Exposure and PK]({{ '/guide/05_exposure_and_pk.html' | relative_url }}) | Integration policies, partial AUC, and route identifiability. |
| [6. Steady state and urine]({{ '/guide/06_steady_state_urine.html' | relative_url }}) | Dosing-interval and urinary-excretion metrics. |
| [7. BLQ and missingness]({{ '/guide/07_blq_and_missing.html' | relative_url }}) | Conventional policies, censored fitting, and multiple imputation. |
| [8. CLI reference]({{ '/guide/08_cli_reference.html' | relative_url }}) | Commands, flags, configuration, and recipes. |
| [9. R package]({{ '/guide/09_r_package.html' | relative_url }}) | Data-frame workflows and package interfaces. |
| [10. Status and quality]({{ '/guide/10_quality_flags.html' | relative_url }}) | Result status, estimands, flags, and provenance. |
| [11. Outliers and sensitivity]({{ '/guide/11_outlier_detection_and_sensitivity.html' | relative_url }}) | Exploratory point, trajectory, metric, and leverage diagnostics. |
| [12. Bioequivalence]({{ '/guide/12_bioequivalence_and_statistical_engine.html' | relative_url }}) | Supported designs, TOST, RSABE, bootstrap, custom designs, and rBA. |
| [13. Cohort morphometry]({{ '/guide/13_cohort_morphometry_and_manifolds.html' | relative_url }}) | Experimental profile reconstruction and uncertainty assessment. |
| [14. Associative operators]({{ '/guide/14_associative_operators.html' | relative_url }}) | Streaming summaries, point correction, segmented scans, and measured tradeoffs. |
| [15. Research modules]({{ '/guide/15_regulatory_research_modules.html' | relative_url }}) | Experimental C-QTc, dose-proportionality, and metabolite/unbound workflows. |
| [16. FIM compartmental analysis]({{ '/guide/16_fim_compartmental_analysis.html' | relative_url }}) | Information-geometric FIM diagnostics and base model identification. |
| [17. Optimal sampling design]({{ '/guide/17_optimal_sampling_design.html' | relative_url }}) | Propose sampling times from prior PK expectations, N, and exposure-metric weights. |

## Technical background

The [tensor-native specification]({{ '/opnca_tensor_native_specification.html' | relative_url }})
defines the scientific and execution contracts. The
[APSO companion]({{ '/opnca_associative_pharmacokinetic_operators.html' | relative_url }})
develops ordered associative summaries, and the
[information-geometry report]({{ '/opnca_information_geometry_research.html' | relative_url }})
documents the optional geometric research modules. These documents are technical
references rather than setup prerequisites.
