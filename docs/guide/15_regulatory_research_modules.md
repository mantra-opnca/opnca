---
layout: default
title: "15. Regulatory Research Modules"
description: "Concentration-QTc (C-QT) modeling, dose proportionality, and metabolite/unbound (fu) exposure -- CLI and R."
parent: "User Guide"
nav_order: 15
---

## Overview

Three experimental `opnca-ml` modules cover common clinical-pharmacology
analyses that sit outside ordinary NCA: **Concentration-QTc (C-QT) modeling**,
**dose proportionality**, and **metabolite / unbound (free-fraction) exposure**. Unlike
`opnca calculate`, none of these three touch `BatchInput` or the tensor/reference
engines — each is a flat statistical estimator operating on a small table of
per-subject or per-observation values (already-computed NCA exposure metrics, or raw
concentration/QT/RR observations), so they are wired into the CLI and R package as
their own standalone subcommands/functions rather than `calculate` metric flags.

This chapter covers `opnca cqt`, `opnca dose-proportionality`, `opnca metabolite`, and
their R equivalents `opnca_cqt()`, `opnca_dose_proportionality()`, `opnca_metabolite()`.
All three follow the same shape: read a CSV or data frame, fit/evaluate, print a
table, or emit CSV/JSON.

**A note on validation, read once and not repeated per section below:** every
regulatory-critical field these modules produce (ICH E14 decisions, Hummel PASS/FAIL,
MIST disproportionate-metabolite flags, confidence intervals) has been checked two
ways — a fixed-seed self-simulation calibration/coverage study
(`validation/ml/{cqt,dose_proportionality,metabolite}/`), and, separately, an
implementation-equivalence check against a standard external tool (R's `nlme`/`lm()`,
or independent arithmetic/`numDeriv`) at
[`validation/comparators/`](https://github.com/mantra-opnca/opnca/tree/main/validation/comparators/).
Both are real, both are documented with their actual achieved numbers, and neither is
repeated in full here — see those directories for the details.

---

## 1. Concentration-QTc (C-QT) Modeling

Implements a concentration-QTc linear mixed-effects model based on the Garnett et al.
(2018) IQ-CSRC white paper:

$$\Delta\text{QTc}_{ij} = (\beta_0 + b_{0,i}) + \beta_1 C_{ij} + \varepsilon_{ij}$$

with a subject random intercept, optional random slope (subject-specific
concentration sensitivity, fit via EM), and optional categorical nominal-time
covariate (the white paper's recommended way to absorb diurnal QTc rhythm without
biasing the slope). The concentration coefficient $\beta_1$ and its confidence
interval drive the ICH E14 decision: is the model-predicted upper CI bound at
therapeutic (and optional supratherapeutic) Cmax below the 10ms threshold of
regulatory concern?

Four input shapes ("modes") cover how differently a real QT/QTc dataset can arrive:

| Mode | Input shape | What it fits |
|---|---|---|
| `observations` (default) | pre-computed `delta_qtc` per row | the base model directly |
| `placebo_pair` | separate `active_delta_qtc`/`placebo_delta_qtc` columns | subtracts them (time-matched) before fitting |
| `joint` | pooled active+placebo rows with a `treatment_active` flag | a single model with an explicit `treatment_active` fixed effect — tests the non-concentration-mediated ("placebo-shift") effect directly, **not** numerically equivalent to `placebo_pair` |
| `raw-qt` (CLI only) | raw `qt_ms`/`rr_ms` plus per-subject baselines | rate-correction-**method** sensitivity (Fridericia/Bazett/Framingham/Hodges) — does the ICH E14 decision depend on which QTc formula was used? |

The CLI additionally exposes `--mode assay-sensitivity` (positive-control, e.g.
moxifloxacin, assay sensitivity screening) and full diagnostics (linearity vs.
quadratic curvature, absorption/elimination-phase hysteresis, baseline QTc-vs-RR
independence). The R wrapper covers `observations`/`placebo_pair`/`joint` and
diagnostics — `raw-qt` and `assay-sensitivity` are CLI-only for now (see §4).

### CLI

```bash
opnca cqt \
  --input docs/assets/data/cqt_sample.csv \
  --therapeutic-cmax 100 --supratherapeutic-cmax 150 \
  --format table
```

<div align="center">
<img src="{{ '/assets/img/cqt.gif' | relative_url }}" alt="Terminal recording of opnca cqt fitting the concentration-QTc model and evaluating the ICH E14 decision at therapeutic and supratherapeutic Cmax." width="700" loading="lazy">
</div>

Rate-correction-method sensitivity, from raw QT/RR data plus a baseline file:

```bash
opnca cqt --mode raw-qt \
  --input raw_qt_observations.csv --baseline-input baseline_qt_rr.csv \
  --cmax 100 --rate-correction-methods fridericia,bazett,framingham,hodges
```

### R

```r
fit <- opnca_cqt(
  data,
  concentration = "CONCENTRATION", delta_qtc = "DELTA_QTC", time = "TIME",
  therapeutic_cmax = 100, supratherapeutic_cmax = 150
)
print(fit)
# fit$slope, fit$therapeutic_ich_e14_negative, fit$fixed_effects (data frame)

# Joint pooled active+placebo model, surfacing the treatment_active coefficient:
joint_fit <- opnca_cqt(data, mode = "joint", treatment_active = "TREATMENT_ACTIVE",
                        therapeutic_cmax = 100)
joint_fit$fixed_effects[joint_fit$fixed_effects$name == "treatment_active", ]
```

---

## 2. Dose Proportionality

Fits the Gough/Smith/Hummel power model $\ln(Y) = \alpha + \beta \ln(D)$ across a
cohort's dose levels (repeated-subject designs automatically switch to a
cluster-robust sandwich standard error; the CLI/R output records which SE method was
actually used via `se_method`), and evaluates two acceptance regions:

- **Strict** (`HummelCriteria::default()`): the standard dose-ratio-dependent
  bioequivalence-style bounds $[0.80, 1.25]$ on the geometric mean ratio at the
  observed dose ratio.
- **Liberal** (`liberal_exploratory()`): Hummel et al. (2009)'s fixed $[0.5, 2.0]$
  bounds for exploratory use; the accompanying calibration report shows why both are retained:
  at high between/residual variance the strict band can reject even a truly
  proportional compound, while the liberal preset retains power (see
  `validation/ml/dose_proportionality/`).

Both decisions are always returned side by side — the CLI/R output never silently
picks one. Local elasticity (does proportionality hold *segment by segment* across
adjacent dose pairs?), a dose-normalized-exposure ANOVA with non-proportionality-onset
detection, and a pure-error lack-of-fit F-test on the power model's own log-log
linearity assumption round out the output.

### CLI

```bash
opnca dose-proportionality \
  --input docs/assets/data/dose_proportionality_sample.csv \
  --format table
```

<div align="center">
<img src="{{ '/assets/img/dose_proportionality.gif' | relative_url }}" alt="Terminal recording of opnca dose-proportionality fitting the power model and evaluating strict and liberal Hummel decisions." width="700" loading="lazy">
</div>

The example fixture's true $\beta = 0.85$ across a 20-fold dose range genuinely fails
the strict criterion (Hummel's critical lower bound at that dose ratio is ~0.9255)
while passing the liberal one — a real sub-proportional cohort, not a trivial pass.

### R

```r
fit <- opnca_dose_proportionality(data, dose = "DOSE", metric_value = "METRIC_VALUE")
print(fit)
# fit$beta_slope, fit$strict_is_dose_proportional, fit$liberal_is_dose_proportional
# fit$cohorts, fit$elasticity_segments -- data frames
```

---

## 3. Metabolite & Unbound (Free-Fraction) Exposure

Four sub-analyses, selected via `mode`:

### 3.1 `ratio` — metabolite-to-parent exposure ratio (MPR) and MIST screening

Molecular-weight adjusted exposure ratios:

$$\text{MPR}_{\text{AUC}} = \left(\frac{\text{AUC}_M}{\text{AUC}_P}\right) \cdot \left(\frac{\text{MW}_P}{\text{MW}_M}\right)$$

plus, when a parent dose is supplied, apparent metabolic formation clearance
$\text{CL}\_{\text{form}, M} = \text{Dose}_P \cdot \text{MPR}\_{\text{AUC}} /
\text{AUC}_P$ — the closest quantity this module computes to a fraction-metabolized
($f_m$)-style metric; a true $f_m$ (fraction of an administered dose converted to a
given metabolite) needs an IV metabolite reference arm this module doesn't assume is
available, so it is not fabricated here.

By default (`--mist`/`mist = TRUE`) this mode also runs the **ICH M3(R2)/FDA-MIST**
disproportionate-metabolite screen: is the metabolite's fraction of total
drug-related exposure ($\text{AUC}_M / (\text{AUC}_P + \text{AUC}_M)$) above 10%,
both per subject and on cohort mean exposure? The `auc_basis` you pass
(`steady_state_tau`, the regulatory-defined basis, by default) is recorded, and a
warning is attached if it isn't genuinely steady-state.

```bash
opnca metabolite --mode ratio \
  --input docs/assets/data/metabolite_pairs_sample.csv --format table
```

<div align="center">
<img src="{{ '/assets/img/metabolite.gif' | relative_url }}" alt="Terminal recording of opnca metabolite --mode ratio computing MW-adjusted MPR and the ICH M3(R2)/FDA-MIST disproportionate-metabolite screen." width="700" loading="lazy">
</div>

```r
fit <- opnca_metabolite(data, mode = "ratio",
                         parent_auc = "PARENT_AUC", metabolite_auc = "METABOLITE_AUC",
                         parent_cmax = "PARENT_CMAX", metabolite_cmax = "METABOLITE_CMAX",
                         parent_mw = "PARENT_MW", metabolite_mw = "METABOLITE_MW",
                         parent_dose = "PARENT_DOSE")
fit$geometric_mean_mpr_auc; fit$apparent_formation_clearance
fit$cohort_mist_is_disproportionate
as.data.frame(fit)  # per-subject MIST screen
```

### 3.2 `kinetics` — flip-flop / rate-limiting kinetics diagnosis

Given each subject's parent and metabolite terminal rate constants (from
`opnca calculate --metrics lambda_z`, run separately per analyte), classifies whether
the metabolite's *apparent* (regression-derived) terminal slope reflects its own true
elimination (`EliminationRateLimited`, $\lambda_{z,M} < \lambda_{z,P}$) or is actually
governed by the parent's disposition rate ("flip-flop" kinetics,
`FormationRateLimited`, $\lambda_{z,M} \approx \lambda_{z,P}$ despite the
metabolite's own true elimination being much faster) — exactly the artifact a naive
semi-log terminal-slope half-life calculation on the metabolite curve alone would
miss.

```bash
opnca metabolite --mode kinetics \
  --input docs/assets/data/metabolite_kinetics_sample.csv --format table
```

```r
opnca_metabolite(data, mode = "kinetics",
                  lambda_z_parent = "LAMBDA_Z_PARENT", lambda_z_metabolite = "LAMBDA_Z_METABOLITE")
```

### 3.3 `unbound_linear` / `unbound_saturable` — free-fraction ($f_u$) exposure

Linear (constant-$f_u$) unbound exposure $\text{AUC}\_u = f_u \cdot
\text{AUC}\_{\text{total}}$, $\text{CL}\_u = \text{Dose}/\text{AUC}\_u$, $V\_{ss,u} =
V\_{ss}/f_u$. When replicate assay precision is supplied (`fu_cv_percent` +
`fu_n_replicates` — per ICH M12's preference for demonstrated measurement precision
over a conservative default), an exact (not delta-method-approximated — linear in
$f_u$) confidence interval on unbound AUC/Cmax is also returned; without it, only the
point estimate is (never a fabricated zero-width interval).

```bash
opnca metabolite --mode unbound-linear \
  --input docs/assets/data/metabolite_unbound_linear_sample.csv --format table
```

For concentration-dependent (saturable) plasma protein binding, `unbound_saturable`
solves the exact Langmuir 1-site binding equation
$C_{\text{total}} = C_u + B_{\max} C_u / (K_d + C_u)$ at each observed time point and
integrates $C_u(t)$ directly, rather than assuming a constant $f_u$:

```bash
opnca metabolite --mode unbound-saturable \
  --input docs/assets/data/metabolite_unbound_saturable_sample.csv \
  --kd 5 --bmax 50 --format table
# Add --kd-cv-percent/--bmax-cv-percent for a delta-method AUC_u confidence interval.
```

On the example fixture (peak concentration well above $B_{\max}$), the saturable
integration reports **~68% higher** unbound AUC than a constant-$f_u$ linear
approximation would — real, measured evidence for when the simpler correction
silently understates unbound exposure.

```r
opnca_metabolite(data, mode = "unbound_linear",
                  total_auc = "TOTAL_AUC", total_cmax = "TOTAL_CMAX", fu = "FU",
                  fu_cv_percent = "FU_CV_PERCENT", fu_n_replicates = "FU_N_REPLICATES")

opnca_metabolite(data, mode = "unbound_saturable",
                  time = "TIME", total_concentration = "TOTAL_CONCENTRATION",
                  kd = 5, bmax = 50, kd_cv_percent = 10, bmax_cv_percent = 10)
```

---

## 4. Scope and Known Gaps

- All three modules are pure statistical estimators with no `BatchInput`/tensor
  engine involvement — they consume already-computed exposure metrics (or raw
  QT/RR/concentration observations) rather than raw concentration-time profiles
  directly (the one exception is `unbound_saturable`'s concentration-time profile
  input, integrated with plain linear trapezoidal rule).
- The CLI's `raw-qt` rate-correction-sensitivity mode and `assay-sensitivity` mode are
  **CLI-only for now** — not yet exposed as R wrapper arguments. Both are reachable
  from R via the lower-level `rust_cqt()`/manual calls if needed; a full
  `opnca_cqt(mode = "raw_qt")` R wrapper is a documented gap, not a silent omission.
- Multi-metabolite MIST-panel summation (summing several metabolites' AUCs into one
  shared "total drug-related exposure" denominator before calling the MIST screen) is
  left as caller responsibility — the function itself only screens one metabolite at
  a time against a supplied total.
- Full per-subject/per-occasion $f_u$ population variability (a mixed-effects $f_u$
  model) is not implemented — only marginal-CV delta-method/exact uncertainty.
- Rate correction beyond the four fixed-exponent formulas
  (Fridericia/Bazett/Framingham/Hodges) — an individualized-exponent correction
  exists in `opnca-ml` but is not exposed through the CLI or R surface.
- Cross-cutting: these are research modules (see `crates/opnca-ml/README.md`), kept
  deliberately outside the validated production NCA engine dependency graph.
