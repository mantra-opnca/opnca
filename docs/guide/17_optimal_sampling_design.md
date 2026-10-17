---
layout: default
title: "17. Optimal Sampling Design"
description: "Propose sampling times from prior PK expectations, an explicit sample-count constraint, and exposure-metric weights, with CLI and R interfaces."
parent: "User Guide"
nav_order: 17
---

## Overview

`opnca sampling-design` and `opnca_sampling_design()` propose a sampling schedule from
three inputs: prior expectations for the PK parameters of a drug (clearance, volume and
absorption rate, e.g., scaled from preclinical or IVIVE data), a hard constraint on how
many samples a study can afford, and an indication of which exposure metrics matter for
the purpose of the study (only AUClast, or also Cmax or the terminal elimination phase).

[`propose_sampling_design`](https://github.com/mantra-opnca/opnca/blob/main/crates/opnca-ml/src/optimization/design.rs)
takes one or more prior PK scenarios, an explicit `n_samples`, and a
[`SamplingObjectiveWeights`](https://github.com/mantra-opnca/opnca/blob/main/crates/opnca-ml/src/optimization/design.rs)
struct that sets the relative priority of the metrics, and it returns an optimized set of
sample times from a projected optimizer with exact analytical gradients.

Two checks support the feature. A self-simulation NCA-recovery study compares the optimized
design with an evenly spaced design of the same size on realistically noisy simulated
profiles scored with the production NCA kernels, and a convergence check compares the
solution with an independent `scipy.optimize` solve of the same closed-form objective.
Both are documented under `validation/ml/sampling_design/` and
`validation/comparators/sampling_design/`.

---

## 1. The composite objective

For each prior scenario, the sampled AUC(0-inf) error, a Cmax/Tmax-capture proxy and a
terminal-phase sample-spread proxy combine into one loss, which the optimizer minimizes by
projected Adam gradient descent (endpoints pinned at the bounds, minimum spacing enforced at
every step):

$$L = \frac{1}{|S|}\sum_{s \in S} \Big[ w_{\text{auc}} \big(\widehat{\text{AUC}}_s(t) - \text{AUC}_s\big)^2 + w_{\text{cmax}} \, L_{\text{cmax}, s}(t) \Big] + w_{\text{terminal}} \, L_{\text{terminal}}(t) + \lambda_{\text{spacing}}(t)$$

- AUC term: squared error between the trapezoidal AUC at the candidate times and
  the closed-form true AUC of the scenario (`dose * F / CL`, independent of route).
- Cmax term: a smooth Gaussian-kernel soft selection of the concentration nearest the
  analytic Tmax of the scenario, with squared error against the true Cmax. It rewards a
  sample close to the peak without a hard, non-differentiable closest-point selection.
- Terminal-spread term: a sigmoid-gated weighted variance of sample times past a
  terminal-phase gate, inverted so that more spread among terminal-phase points reduces the
  loss. It is a D-optimality-flavored proxy for the precision of the terminal slope, since
  the slope variance of a simple linear regression is inversely proportional to the spread
  of the regressor.
- Spacing penalty: a collision-avoidance term that discourages adjacent sample times
  from converging.

Multiple prior scenarios are averaged and not minimaxed. The returned design minimizes the
mean loss across all supplied priors, so it is tuned to the set of priors as a whole and not
to a single guess or to the worst case. The default weights
(`auc = 1.0, cmax = 0.0, terminal_spread = 0.0`) optimize purely for AUC-estimation
accuracy. The terms are smooth proxies and other formulations exist (see §4 for related
literature).

## 2. CLI

Single prior scenario, AUC-only (the default):

```bash
opnca sampling-design \
  --dose 100 --clearance 5 --volume 20 --ka 1.5 \
  --n-samples 6 --min-time 0 --max-time 24 \
  --format table
```

```
================================================================================
OPTIMAL SAMPLING DESIGN PROPOSAL
================================================================================
Method                : composite_analytical_gradient_adam
Iterations            : 100   initial_loss: 6.276691   final_loss: 0.017908
--------------------------------------------------------------------------------
Proposed sample times (time units consistent with the input parameters):
  0.000, 1.850, 2.730, 5.222, 10.965, 24.000
--------------------------------------------------------------------------------
Per-scenario diagnostics at the proposed design:
 scn     true_auc     achv_auc   auc_rel%  true_tmax  true_cmax     cmax_proxy    term_spread
   0      20.0000      20.0071      0.04%      1.433     3.4941         3.3330        49.1051
================================================================================
```

<div align="center">
<img src="{{ '/assets/img/sampling_design.gif' | relative_url }}" alt="Terminal recording of opnca sampling-design proposing sample times from multiple prior PK scenarios with AUC, Cmax, and terminal-spread weights." width="700" loading="lazy">
</div>

Multiple prior scenarios (e.g., a small spread of plausible allometrically scaled
CL/V/ka combinations) are supplied through `--priors-csv`, here with Cmax and
terminal-spread weighting turned on:

```bash
opnca sampling-design \
  --priors-csv docs/assets/data/sampling_design_priors.csv \
  --n-samples 8 --min-time 0 --max-time 24 \
  --weight-auc 1.0 --weight-cmax 1.0 --weight-terminal 0.5 \
  --format table
```

The priors CSV has one row per scenario (`dose,clearance,volume,ka,bioavailability`), and a
blank or omitted `ka` cell means IV bolus for that row.

`--weight-cmax` and `--weight-terminal` are relative influence factors on natural scales
that differ from that of `--weight-auc`, and they are not normalized to comparable
magnitudes. A weight of `1.0` on each term therefore does not give the terms equal
influence. The self-simulation study shows the gradient of the AUC term dominating at equal
weights for well-behaved profiles, so a stronger Cmax or terminal emphasis than 1:1 is
often needed to move the design noticeably.

Chapter 8 (CLI reference) lists the full flag table, including `--min-spacing`,
`--max-iterations`, `--learning-rate` and `--output`.

## 3. R

```r
library(opnca)

priors <- read.csv("docs/assets/data/sampling_design_priors.csv")
res <- opnca_sampling_design(
  priors,
  n_samples = 8,
  min_time = 0, max_time = 24,
  weight_auc = 1.0, weight_cmax = 1.0, weight_terminal = 0.5
)
print(res)
res$optimal_times
res$diagnostics
```

`opnca_sampling_design()` calls the same `propose_sampling_design` as the CLI, so R and CLI
output are expected to agree on the same input.

## 4. Comparison to other approaches

Sampling-time optimization targeted at NCA is not new. D'Argenio & Katz (1983,
doi:10.1007/BF01058960) optimized sampling for noncompartmental mean residence time, and
Hughes et al. (2019, doi:10.1111/jphp.13154) optimized sampling times to reduce
trapezoidal AUC estimation error, which is the same core objective as the AUC term of
`propose_sampling_design`. General-purpose optimal-design software such as PFIM and PopED
implements substantially more, including multi-compartment models, ED-optimality criteria
over the entire Fisher information matrix of a design, and cost constraints. This
repository does not reproduce them, benchmark against an installed instance of either, or
claim to outperform them (neither package was installed in the validation environment, and
`validation/comparators/sampling_design/README.md` states what was cross-checked instead).

The contribution of `propose_sampling_design` is narrow. It provides an exact
analytical-gradient implementation integrated with the differentiable-NCA and sensitivity
machinery of `opnca-ml`, operating over multiple averaged prior scenarios (and not a single
point estimate), with an explicit sample-count constraint and a configurable multi-metric
objective. It does not introduce a new optimal-design concept.

Study-conduct constraints (clinic visit windows, subject burden, blood volume limits,
staffing) are not modeled directly by this utility or by the literature it draws on.
`--min-time`, `--max-time` and `--min-spacing` are the only feasibility controls, so a
proposed design should be reviewed against the actual sampling windows of a site before
use, as any statistically optimal design needs a practical feasibility check in study
planning.

The optimizer operates on an idealized closed-form 1-compartment model. Its gradients do
not flow through the censoring, BLQ and terminal-candidate-selection logic of the
production NCA path, several steps of which (argmax, branch selection) are not smooth. The
Cmax-proximity and terminal-spread terms are smooth relaxations chosen for tractability
(§1), and they are not the only way to make capturing the peak or estimating the slope well
differentiable.

## 5. Known scope limits

- Only one- or two-parameter 1-compartment models are supported (`OneCompParameters`: IV
  bolus or first-order oral absorption); 2-compartment and nonlinear-elimination models
  are not.
- The terminal-phase gate (`DesignOptimizationConfig::terminal_phase_gate_time`) is
  one scalar shared across all prior scenarios in a call and is not derived per scenario
  from the predicted half-life of each prior.
- Multiple priors are averaged (uncertainty-averaged) and not minimaxed (worst-case); this
  is a documented choice.
- The self-simulation validation study includes no population parameter uncertainty
  (IIV/IOV); see the scope note in `validation/ml/sampling_design/README.md`.
