---
layout: default
title: "15. Regulatory Research Modules"
description: "Concentration-QTc (C-QT) modeling, dose proportionality, and metabolite/unbound (fu) exposure, with CLI and R interfaces."
parent: "User Guide"
nav_order: 15
---

## Overview

Three experimental `opnca-ml` modules cover clinical-pharmacology analyses that sit
outside ordinary NCA: concentration-QTc (C-QT) modeling, dose proportionality, and
metabolite and unbound (free-fraction) exposure. Unlike `opnca calculate`, none of them
uses `BatchInput` or the tensor and reference engines. Each is a flat statistical estimator
operating on a small table of per-subject or per-observation values (already-computed NCA
exposure metrics, or raw concentration, QT and RR observations), and each is therefore
exposed as a standalone subcommand and R function instead of a `calculate` metric flag.

This chapter covers `opnca cqt`, `opnca dose-proportionality` and `opnca metabolite`, and
their R equivalents `opnca_cqt()`, `opnca_dose_proportionality()` and `opnca_metabolite()`.
Each reads a CSV file or data frame, fits or evaluates, and prints a table or emits
CSV/JSON.

The regulatory-critical outputs of these modules (ICH E14 decisions, Hummel PASS/FAIL,
MIST disproportionate-metabolite flags and confidence intervals) are checked by a
fixed-seed self-simulation study and by a comparison against a standard external tool (R's
`nlme` and `lm()`, or independent arithmetic and `numDeriv`); the results are in
[`validation/comparators/`](https://github.com/mantra-opnca/opnca/tree/main/validation/comparators/).

---

## 1. Concentration-QTc (C-QT) Modeling

The module fits a concentration-QTc linear mixed-effects model based on the Garnett et al.
(2018) IQ-CSRC white paper:

$$\Delta\text{QTc}_{ij} = (\beta_0 + b_{0,i}) + \beta_1 C_{ij} + \varepsilon_{ij}$$

The model has a subject random intercept, an optional random slope (subject-specific
concentration sensitivity, fit via EM), and an optional categorical nominal-time
covariate (the white paper's recommended way to absorb diurnal QTc rhythm without
biasing the slope). The concentration coefficient $\beta_1$ and its confidence
interval drive the ICH E14 decision, which depends on whether the model-predicted upper
confidence bound at the therapeutic (and optional supratherapeutic) Cmax lies below the
10 ms threshold of regulatory concern.

Four input modes cover the ways a QT/QTc dataset can arrive:

| Mode | Input shape | What it fits |
|---|---|---|
| `observations` (default) | pre-computed `delta_qtc` per row | the base model directly |
| `placebo_pair` | separate `active_delta_qtc`/`placebo_delta_qtc` columns | subtracts them (time-matched) before fitting |
| `joint` | pooled active+placebo rows with a `treatment_active` flag | a single model with an explicit `treatment_active` fixed effect; tests the non-concentration-mediated ("placebo-shift") effect directly and is not numerically equivalent to `placebo_pair` |
| `raw-qt` (CLI only) | raw `qt_ms`/`rr_ms` plus per-subject baselines | rate-correction method sensitivity (Fridericia/Bazett/Framingham/Hodges), i.e., whether the ICH E14 decision depends on the QTc formula used |

The CLI additionally exposes `--mode assay-sensitivity` (positive-control, e.g.
moxifloxacin, assay sensitivity screening) and full diagnostics (linearity vs.
quadratic curvature, absorption/elimination-phase hysteresis, baseline QTc-vs-RR
independence). The R wrapper covers `observations`/`placebo_pair`/`joint` and
diagnostics, whereas `raw-qt` and `assay-sensitivity` are available only from the CLI
(see §4).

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

Rate-correction method sensitivity from raw QT/RR data and a baseline file uses
`--mode raw-qt`:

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

The module fits the Gough/Smith/Hummel power model $\ln(Y) = \alpha + \beta \ln(D)$ across
the dose levels of a cohort (repeated-subject designs automatically switch to a
cluster-robust sandwich standard error, and the CLI and R output record the method used in
`se_method`) and evaluates two acceptance regions:

- Strict (`HummelCriteria::default()`): the standard dose-ratio-dependent
  bioequivalence-style bounds $[0.80, 1.25]$ on the geometric mean ratio at the
  observed dose ratio.
- Liberal (`liberal_exploratory()`): the fixed $[0.5, 2.0]$ bounds of Hummel et al. (2009)
  for exploratory use. The calibration report shows why both are retained: at high
  between-subject and residual variance the strict band can reject even a truly
  proportional compound, whereas the liberal preset retains power (see
  `validation/ml/dose_proportionality/`).

Both decisions are always returned side by side, so the output never silently picks one.
The output also includes local elasticity (whether proportionality holds segment by
segment across adjacent dose pairs), a dose-normalized-exposure ANOVA with
non-proportionality-onset detection, and a pure-error lack-of-fit F-test of the log-log
linearity assumption of the power model.

### CLI

```bash
opnca dose-proportionality \
  --input docs/assets/data/dose_proportionality_sample.csv \
  --format table
```

<div align="center">
<img src="{{ '/assets/img/dose_proportionality.gif' | relative_url }}" alt="Terminal recording of opnca dose-proportionality fitting the power model and evaluating strict and liberal Hummel decisions." width="700" loading="lazy">
</div>

The example fixture has a true $\beta = 0.85$ across a 20-fold dose range. It fails the
strict criterion (the critical lower bound at that dose ratio is approximately 0.9255)
and passes the liberal one, so it illustrates a sub-proportional cohort for which the two
criteria disagree.

### R

```r
fit <- opnca_dose_proportionality(data, dose = "DOSE", metric_value = "METRIC_VALUE")
print(fit)
# fit$beta_slope, fit$strict_is_dose_proportional, fit$liberal_is_dose_proportional
# fit$cohorts, fit$elasticity_segments -- data frames
```

---

## 3. Metabolite & Unbound (Free-Fraction) Exposure

Four sub-analyses are selected through `mode`.

### 3.1 `ratio`: metabolite-to-parent exposure ratio (MPR) and MIST screening

Molecular-weight adjusted exposure ratios:

$$\text{MPR}_{\text{AUC}} = \left(\frac{\text{AUC}_M}{\text{AUC}_P}\right) \cdot \left(\frac{\text{MW}_P}{\text{MW}_M}\right)$$

When a parent dose is supplied, the apparent metabolic formation clearance
$\text{CL}\_{\text{form}, M} = \text{Dose}_P \cdot \text{MPR}\_{\text{AUC}} /
\text{AUC}_P$ is also computed. It is the closest quantity the module provides to a
fraction-metabolized ($f_m$) metric; a true $f_m$ (the fraction of an administered dose
converted to a given metabolite) requires an IV metabolite reference arm that the module
does not assume to be available, so it is not estimated.

By default (`--mist`/`mist = TRUE`) this mode also runs the ICH M3(R2)/FDA-MIST
disproportionate-metabolite screen, which checks whether the fraction of total
drug-related exposure contributed by the metabolite
($\text{AUC}_M / (\text{AUC}_P + \text{AUC}_M)$) exceeds 10%, both per subject and on
cohort mean exposure. The supplied `auc_basis` (`steady_state_tau`, the
regulatory-defined basis, by default) is recorded, and a warning is attached if the data
are not genuinely at steady state.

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

### 3.2 `kinetics`: flip-flop / rate-limiting kinetics diagnosis

Given the parent and metabolite terminal rate constants of each subject (from
`opnca calculate --metrics lambda_z`, run separately per analyte), the mode classifies
whether the apparent (regression-derived) terminal slope of the metabolite reflects its
own elimination (`EliminationRateLimited`, $\lambda_{z,M} < \lambda_{z,P}$) or is governed
by the disposition rate of the parent ("flip-flop" kinetics, `FormationRateLimited`,
$\lambda_{z,M} \approx \lambda_{z,P}$ although the true elimination of the metabolite is
much faster). A semi-log terminal-slope half-life calculated on the metabolite curve alone
would miss this artifact.

```bash
opnca metabolite --mode kinetics \
  --input docs/assets/data/metabolite_kinetics_sample.csv --format table
```

```r
opnca_metabolite(data, mode = "kinetics",
                  lambda_z_parent = "LAMBDA_Z_PARENT", lambda_z_metabolite = "LAMBDA_Z_METABOLITE")
```

### 3.3 `unbound_linear` / `unbound_saturable`: free-fraction ($f_u$) exposure

Linear (constant-$f_u$) unbound exposure is $\text{AUC}\_u = f_u \cdot
\text{AUC}\_{\text{total}}$, with $\text{CL}\_u = \text{Dose}/\text{AUC}\_u$ and $V\_{ss,u} =
V\_{ss}/f_u$. When replicate assay precision is supplied (`fu_cv_percent` and
`fu_n_replicates`, in line with the preference of ICH M12 for demonstrated measurement
precision over a conservative default), a confidence interval on unbound AUC and Cmax is
also returned. The interval is exact because the quantities are linear in $f_u$, so no
delta-method approximation is needed. Without replicate precision, only the point estimate
is returned, and a zero-width interval is never fabricated.

```bash
opnca metabolite --mode unbound-linear \
  --input docs/assets/data/metabolite_unbound_linear_sample.csv --format table
```

For concentration-dependent (saturable) plasma protein binding, `unbound_saturable`
solves the exact Langmuir 1-site binding equation
$C_{\text{total}} = C_u + B_{\max} C_u / (K_d + C_u)$ at each observed time point and
integrates $C_u(t)$ directly instead of assuming a constant $f_u$:

```bash
opnca metabolite --mode unbound-saturable \
  --input docs/assets/data/metabolite_unbound_saturable_sample.csv \
  --kd 5 --bmax 50 --format table
# Add --kd-cv-percent/--bmax-cv-percent for a delta-method AUC_u confidence interval.
```

On the example fixture (peak concentration well above $B_{\max}$), the saturable
integration gives an unbound AUC approximately 68% higher than a constant-$f_u$ linear
approximation, which illustrates when the simpler correction understates unbound exposure.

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

- All three modules are pure statistical estimators with no `BatchInput` or tensor
  engine involvement. They consume already-computed exposure metrics (or raw
  QT, RR and concentration observations) and not raw concentration-time profiles,
  with the exception of the concentration-time input of `unbound_saturable`, which is
  integrated with the plain linear trapezoidal rule.
- The `raw-qt` rate-correction sensitivity mode and the `assay-sensitivity` mode are
  available only from the CLI. The R wrapper does not expose them as arguments (a full
  `opnca_cqt(mode = "raw_qt")` wrapper is a documented gap); they can be reached from R
  through the lower-level `rust_cqt()` or manual calls.
- Multi-metabolite MIST-panel summation (summing the AUCs of several metabolites into one
  shared total drug-related exposure denominator before the MIST screen) is the
  responsibility of the caller, since the function screens one metabolite at a time
  against a supplied total.
- A mixed-effects model for per-subject and per-occasion $f_u$ population variability is
  not implemented; only marginal-CV delta-method or exact uncertainty is available.
- Rate correction is limited to the four fixed-exponent formulas
  (Fridericia/Bazett/Framingham/Hodges). An individualized-exponent correction exists in
  `opnca-ml` but is not exposed through the CLI or R.
- These are research modules (see the `opnca-ml` README) and are deliberately outside the
  dependency graph of the validated production NCA engine.
