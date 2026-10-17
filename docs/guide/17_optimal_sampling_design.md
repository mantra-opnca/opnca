---
layout: default
title: "17. Optimal Sampling Design"
description: "Propose sampling times from prior PK expectations, an explicit sample-count constraint, and exposure-metric weights -- CLI and R."
parent: "User Guide"
nav_order: 17
---

## Overview

`opnca sampling-design` / `opnca_sampling_design()` propose a sampling schedule
from prior expectations for a drug's PK parameters (clearance, volume, absorption
rate — e.g. scaled from preclinical or IVIVE data), a hard constraint on how many
samples a study can afford, and an indication of which exposure metrics actually
matter for the study's purpose (only AUClast? also Cmax? also the terminal
elimination phase?).

[`propose_sampling_design`](https://github.com/mantra-opnca/opnca/blob/main/crates/opnca-ml/src/optimization/design.rs)
takes one or more prior PK scenarios, an explicit `n_samples`, and a
[`SamplingObjectiveWeights`](https://github.com/mantra-opnca/opnca/blob/main/crates/opnca-ml/src/optimization/design.rs)
struct selecting which metrics to prioritize, and returns an optimized set of sample
times via an exact analytical-gradient projected optimizer.

**A note on validation, read once and not repeated below:** this feature has two
distinct checks, matching this project's established distinction (see chapter 15's
own note) — a self-simulation NCA-recovery study
(`validation/ml/sampling_design/`, comparing the optimized design against a naive
evenly-spaced design of the same size, scored by running real production NCA
kernels on realistically noisy simulated profiles), and a convergence-quality
cross-check against an independent `scipy.optimize` solve of the identical
closed-form objective (`validation/comparators/sampling_design/`). Neither is
repeated in full here.

---

## 1. The composite objective

For each prior scenario, sampled AUC(0-inf) error, a Cmax/Tmax-capture proxy, and a
terminal-phase sample-spread proxy combine into one loss the optimizer minimizes via
projected Adam gradient descent (endpoints pinned at the bounds, minimum spacing
enforced every step):

$$L = \frac{1}{|S|}\sum_{s \in S} \Big[ w_{\text{auc}} \big(\widehat{\text{AUC}}_s(t) - \text{AUC}_s\big)^2 + w_{\text{cmax}} \, L_{\text{cmax}, s}(t) \Big] + w_{\text{terminal}} \, L_{\text{terminal}}(t) + \lambda_{\text{spacing}}(t)$$

- **AUC term** — squared error between trapezoidal AUC at the candidate times and
  the scenario's closed-form true AUC (`dose * F / CL`, route-independent).
- **Cmax term** — a smooth Gaussian-kernel soft-selection of the concentration
  nearest the scenario's analytic Tmax, squared-error against the true Cmax. This
  rewards having *a* sample close to the peak without a hard, non-differentiable
  "closest point" selection.
- **Terminal-spread term** — a sigmoid-gated weighted variance of sample times past
  a terminal-phase gate, inverted so *more* spread among terminal-phase points
  *reduces* the loss — a D-optimality-flavored proxy for terminal-slope estimation
  precision (simple-linear-regression slope variance is inversely proportional to
  the spread of the regressor).
- **Spacing penalty** — a collision-avoidance term that discourages adjacent sample
  times from converging.

Multiple prior scenarios are averaged, not minimaxed: the returned design minimizes
*mean* loss across all supplied priors, i.e. it is robust to which scenario turns
out closest to the truth, not tuned to a single guess or hedged against a worst
case. The default weights (`auc = 1.0, cmax = 0.0, terminal_spread = 0.0`) optimize
purely for AUC-estimation accuracy.

**These are documented smooth proxies, not the only possible formulation** — see
§4 for the literature this draws on.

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

Multiple prior scenarios (e.g. a small spread of plausible allometrically-scaled
CL/V/ka combinations) via `--priors-csv`, with Cmax and terminal-spread weighting
turned on:

```bash
opnca sampling-design \
  --priors-csv docs/assets/data/sampling_design_priors.csv \
  --n-samples 8 --min-time 0 --max-time 24 \
  --weight-auc 1.0 --weight-cmax 1.0 --weight-terminal 0.5 \
  --format table
```

The priors CSV has one row per scenario: `dose,clearance,volume,ka,bioavailability`
— a blank/omitted `ka` cell means IV bolus for that row.

`--weight-cmax`/`--weight-terminal` are relative influence factors on different
natural scales than `--weight-auc`, not pre-normalized to comparable magnitudes — a
weight of `1.0` on each term does not mean "equal say"; the self-simulation study in
`validation/ml/sampling_design/` shows the AUC term's gradient dominating at equal
weights for well-behaved profiles, so a stronger Cmax/terminal emphasis than 1:1 is
often needed to move the design noticeably.

See `docs/guide/08_cli_reference.md` for the full flag table, including
`--min-spacing`, `--max-iterations`, `--learning-rate`, and `--output`.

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

`opnca_sampling_design()` calls the same `propose_sampling_design` the CLI calls, so
R and CLI output are bit-identical on the same input.

## 4. Comparison to other approaches

NCA-targeted sampling-time optimization is not a new idea. D'Argenio & Katz (1983,
doi:10.1007/BF01058960) optimized sampling for noncompartmental mean residence time;
Hughes et al. (2019, doi:10.1111/jphp.13154) optimized sampling times to reduce
trapezoidal AUC estimation error — the same core objective `propose_sampling_design`'s
AUC term implements. General-purpose optimal-design software — **PFIM** and
**PopED** — implement substantially more, including multi-compartment models, full
ED-optimality criteria over a design's entire Fisher information matrix, and cost
constraints; this repository does not reproduce them, benchmark against a real
installed instance of either, or claim to outperform them (no such package is
installed in this environment — see `validation/comparators/sampling_design/README.md`
for exactly what was and wasn't cross-checked instead).

`propose_sampling_design`'s contribution, narrowly stated: an exact
analytical-gradient implementation integrated into `opnca-ml`'s differentiable-NCA/
sensitivity machinery, operating over multiple averaged prior scenarios (not a
single point estimate), an explicit sample-count constraint, and a configurable
multi-metric objective — not a new optimal-design *concept*.

**Feasibility.** Neither this utility nor the literature it draws on models real
study-conduct constraints directly — clinic visit windows, subject burden, blood
volume limits, staffing. `--min-time`/`--max-time`/`--min-spacing` are the only
feasibility levers exposed; a proposed design should be reviewed against a site's
actual sampling windows before use, the same way any statistically optimal design
needs a practical feasibility pass in real study planning.

**Nondifferentiable points.** The optimizer operates on an idealized closed-form
1-compartment analytic model — it does not touch, and its gradients do not flow
through, the real production NCA path's censoring/BLQ/terminal-candidate-selection
logic, several of whose steps (argmax, branch selection) are not smooth. The
Cmax-proximity and terminal-spread terms are themselves smooth relaxations chosen
for tractability (§1), not the only way to make "capture the peak" or "estimate the
slope well" differentiable.

## 5. Known scope limits

- One- or two-parameter 1-compartment models only (`OneCompParameters`: IV bolus or
  first-order oral absorption) — no 2-compartment or nonlinear-elimination support.
- The terminal-phase gate (`DesignOptimizationConfig::terminal_phase_gate_time`) is
  one scalar shared across every prior scenario in a call, not derived per-scenario
  from each prior's own predicted half-life.
- Multiple priors are averaged (robust-to-uncertainty), not minimaxed
  (worst-case-robust) — a documented choice, not an oversight.
- No population parameter uncertainty (IIV/IOV) in the self-simulation validation
  study — see `validation/ml/sampling_design/README.md`'s scope note.
