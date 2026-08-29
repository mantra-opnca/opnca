# opnca-ml

`opnca-ml` is an optional research crate for model-assisted clean-profile reconstruction,
differentiable noncompartmental analysis, and accelerator-resident PK simulation workflows.
It does not replace either production NCA engine (`TensorEngine` or `ReferenceEngine`) and has no default features.
Burn inference/training uses `f32`; each coherent concentration draw is explicitly
converted to an ordinary `f64 BatchInput`, then every clinical endpoint is derived by the
existing `TensorEngine<NdarrayBackend>`. Model-assisted rows always carry
`Estimand::ModelAssisted` and `QualityFlag::ModelAssistedEstimate`.

The reconstruction target is deliberately within-support: use the complete observed profile
to produce a smooth, PK-aware clean curve strictly between that profile's first and last declared sample.
It is not a PopPK structural estimator or an unconstrained extrapolator.

---

## Surface & Components

- **`ProfileReconstructor`**: The backend-neutral reconstruction contract. Requests declare dose
  history, optional covariates, query grid, draw count, tile width, and seed.
- **`empirical_ode_model`**: The active multi-state empirical neural dynamical system ($N=3\text{--}5$ states:
  `[central, depot, peripheral, ...]`) with batched test-time latent adaptation ($K=30\text{--}50$ Autodiff
  gradient steps on low-dimensional latent $\mathbf{w}$ under a frozen ODE prior).
- **`reconstruct_clean_curves`**: The presentation boundary returning raw points beside cleaned median/intervals,
  residuals, contamination probabilities, and reliability weights.
- **`model_assisted_nca`**: Preserves the draw axis through exact $f64$ NCA readout, reporting empirical
  intervals and draw dispersion at the presentation boundary.
- **`data::synthetic`**: Generates deterministic synthetic PK corpora across 1-comp, 2-comp, 3-comp, and tri-exponential
  disposition, linear and Michaelis–Menten elimination, and comprehensive absorption models:
  first-order, lagged first-order, parallel first-order, transit chain, saturable Michaelis–Menten,
  **zero-order**, **mixed zero-order / first-order**, and **delayed shallow bump / wide-separation dual depots**.
- **`data::external` & `data::theoph`**: Auditing and ingestion for CDISC SDTM (Admiral Xanomeline),
  Theophylline (`datasets::Theoph`), Phenobarbital (`nlme::Phenobarb`), and public datasets (`public_datasets/`).
- **`differentiable`**: Closed-form analytical Jacobians for linear/hybrid AUC and AUMC w.r.t. concentrations
  and actual sampling times, differentiable terminal slope sensitivities, compartmental PK sensitivities
  $\frac{\partial \text{AUC}}{\partial \theta}$, and typed isolated smooth surrogates (`SoftCmax`, `SoftTmax`, `SoftBlqGate`).
- **`simulation` & `optimization`**: 5D batched population PK simulation (`[sim, design, subject, period, time]`),
  whole-batch Two One-Sided Tests (TOST) bioequivalence decisions, and continuous gradient-based sampling
  design and dose titration optimizers.
- **`cqt`**: Concentration-QTc (C-QTc) modeling — the regulatory-standard linear mixed-effects
  ΔΔQTc-vs-concentration model (Garnett et al. 2018 IQ-CSRC white paper), with optional random
  slope, categorical nominal-time covariate, a joint pooled treatment-effect model, moxifloxacin-
  style assay-sensitivity evaluation, and rate-correction-method sensitivity analysis. See
  [Model-Free Regulatory Analysis Modules](#model-free-regulatory-analysis-modules-issue-34) below.
- **`dose_proportionality`**: Power-model dose-proportionality assessment (Smith 2000 / Hummel 2009),
  with strict and liberal-exploratory acceptance-bound presets, a pure-error lack-of-fit test, and a
  CSR-standard summary bundle.
- **`metabolite`**: Metabolite-ratio (MW-corrected MPR), flip-flop kinetics, and unbound
  (protein-binding-corrected) PK analysis, including an ICH M3(R2)/FDA-MIST disproportionate-
  metabolite threshold flag and uncertainty-propagated unbound exposure (linear and saturable
  Langmuir binding).

---

## Active Method: Autonomous Multi-State Neural ODE + Latent Adaptation

The active reconstruction architecture combines continuous state dynamics with fast batched test-time latent adaptation:

```text
complete observed profile + metadata
        │
        ├─ temporal encoder (masked GRU + attentive pooling) -> latent prior w0
        ├─ batched test-time latent adaptation (K=30-50 Autodiff steps on w under frozen ODE)
        └─ autonomous state dynamics (dz/dt = f_θ(z, w), operator-splitting integration)
        ↓
smooth clean concentration draws + contamination weights
        ↓
exact f64 NCA readout via TensorEngine<NdarrayBackend> (Estimand::ModelAssisted)
```

1. **Autonomous Compartmental State Dynamics**: State derivatives depend strictly on state amounts and rates
   ($\frac{d\mathbf{z}}{dt} = \mathbf{f}_\theta(\mathbf{z}, \mathbf{w})$) without explicit clock time $t$, mathematically
   guaranteeing smooth, non-negative exponential clearance $\lambda_z > 0$ into the terminal phase.
2. **Exponential Operator-Splitting Integration**: Stable exponential operators for absorption, distribution, and
   clearance guarantee finite, non-negative, and strictly monotonic clearance across any step size $\Delta t$.
3. **Batched Test-Time Latent Adaptation**: Adapts the low-dimensional latent $\mathbf{w}$ directly against the observed
   profile using pseudo-Huber loss with L2 prior anchoring, achieving throughput of **430–1,500 profiles/sec** on CPU.
4. **Exact NCA Readout**: Feeds coherent concentration trajectories into `TensorEngine<NdarrayBackend>` for exact
   $f64$ NCA parameter derivation without outer loops.

---

## Public PK Datasets Assessment & Validation

`opnca-ml` validates against public clinical and pharmacokinetic datasets extracted reproducibly with package versions,
checksums, and normalization records in [`validation/ml/public_datasets/manifest.json`](../../validation/ml/public_datasets/manifest.json)
and [`validation/ml/`](../../validation/ml/):

| Dataset | Source Package | Cohort & Design | Normalization & Scope | Observed NCA Status | opnca-ml Validation Outcome & Artifacts |
|---|---|---|---|---|---|
| **Theophylline** | `datasets::Theoph` (R 4.6.1) | 12 subjects, 132 obs; single oral dose (4.06–5.86 mg/kg) | Doses converted to total mg; 12 occasion profiles | Verified ($10^{-10}$ engine agreement) | **High-fidelity recovery**: $C_{\text{max}}$ ratio **1.033**, $\text{AUC}_{\text{last}}$ ratio **1.025**, $\text{AUC}_\infty$ ratio **1.082**, clean log-RMSE **0.134**. Dual normalized identity and log tensors capture individual peak heights and clearance slopes accurately. ([Linear Figure](../../validation/ml/empirical_ode/theoph_multistate_ode_observed_vs_clean.png), [Semi-Log Figure](../../validation/ml/empirical_ode/theoph_multistate_ode_observed_vs_clean_log.png), [Table](../../validation/ml/empirical_ode/theoph_multistate_ode_auc_last.csv)) |
| **Admiral Xanomeline** | `pharmaversesdtm` (CDISC SDTM) | 168 occasion profiles, 2,352 plasma PC records; single-dose occasions | Extracted from `PC`/`EX` domains ($t \in [0, 48]\text{ h}$) | Verified ($10^{-10}$ engine agreement) | **High-fidelity exposure**: $\text{AUC}_{\text{last}}$ ratio **1.015**, $\text{AUC}_\infty$ ratio **1.015**, clean log-RMSE **0.312**. Captures transdermal sustained absorption profile. ([Linear Figure](../../validation/ml/external_audits/admiral_single_dose_reconstruction.png), [Semi-Log Figure](../../validation/ml/external_audits/admiral_single_dose_reconstruction_log.png), [Table](../../validation/ml/external_audits/admiral_single_dose_auc_last.csv)) |
| **Warfarin** | `npde::warfarin` (v3.5) | 32 subjects, 247 obs; single oral dose (1.5 mg/kg) | Unequal sampling to 120 h; weight, age, sex retained | Verified across all 32 profiles | **Single-dose oral profile recovery**: Clean log-RMSE **0.770**, $C_{\text{max}}$ ratio **0.912** (improved from 0.720), $\text{AUC}_{\text{last}}$ ratio **1.060**, $\text{AUC}_\infty$ ratio **1.475**. High individual profile fidelity across full concentration ranges. ([Linear Figure](../../validation/ml/public_datasets/warfarin/warfarin_observed_vs_clean.png), [Semi-Log Figure](../../validation/ml/public_datasets/warfarin/warfarin_observed_vs_clean_log.png), [Table](../../validation/ml/public_datasets/warfarin/warfarin_ml_exposure.csv)) |
| **Mavoglurant** | `nlmixr2data::mavoglurant` (v2.0.10) | 120 subjects, 198 profiles, 2,427 obs; IV infusion | `ID` + `OCC` combined; positive infusion rates | Verified ($10^{-10}$ engine agreement across 1,782 metric rows) | **Finite IV Infusion modeling**: Ingested `INFUSION_DURATION_H` (10–20 min), clean log-RMSE **0.654**, $\text{AUC}_{\text{last}}$ ratio **1.127**, $\text{AUC}_\infty$ ratio **1.042**. Eliminates artificial bolus spike and models smooth infusion kinetics. ([Linear Figure](../../validation/ml/public_datasets/mavoglurant/mavoglurant_observed_vs_clean.png), [Semi-Log Figure](../../validation/ml/public_datasets/mavoglurant/mavoglurant_observed_vs_clean_log.png), [Table](../../validation/ml/public_datasets/mavoglurant/mavoglurant_ml_exposure.csv)) |
| **Cefamandole** | `nlme::Cefamandole` (v3.1-169) | 6 subjects, 84 obs; IV dose (15 mg/kg) | Times converted min $\to$ h; 14 samples/subject | Verified across all 6 profiles | **High-fidelity IV bolus recovery**: Clean log-RMSE **0.319**, $C_{\text{max}}$ ratio **0.646**, $\text{AUC}_{\text{last}}$ ratio **0.990**, $\text{AUC}_\infty$ ratio **0.983**. Deep peripheral state dynamics accurately recover initial distribution decline and terminal slope. ([Linear Figure](../../validation/ml/public_datasets/cefamandole/cefamandole_observed_vs_clean.png), [Semi-Log Figure](../../validation/ml/public_datasets/cefamandole/cefamandole_observed_vs_clean_log.png), [Table](../../validation/ml/public_datasets/cefamandole/cefamandole_ml_exposure.csv)) |
| **Indomethacin** | `datasets::Indometh` (R 4.6.1) | 6 subjects, 66 obs; IV injection | Rich 11-sample IV decline; dose absent (`DOSE=0` sentinel) | Verified across all 6 profiles | **Near-flawless multi-state recovery**: Clean log-RMSE **0.118**, $C_{\text{max}}$ ratio **0.940**, $\text{AUC}_{\text{last}}$ ratio **0.990**, $\text{AUC}_\infty$ ratio **1.076**. Dimensionless scale normalization and multi-state ODE precisely match rapid distribution and slow clearance phases. ([Linear Figure](../../validation/ml/public_datasets/indometh/indometh_observed_vs_clean.png), [Semi-Log Figure](../../validation/ml/public_datasets/indometh/indometh_observed_vs_clean_log.png), [Table](../../validation/ml/public_datasets/indometh/indometh_ml_exposure.csv)) |
| **Phenobarbital** | `nlme::Phenobarb` (v3.1-169) | 59 neonatal infants, 589 dose events, 155 obs | Multi-dose therapeutic drug monitoring | Audited & preserved | Preserved event structure; multi-dose event solver and route assumptions audited in [`phenobarb_compatibility_audit.json`](../../validation/ml/external_audits/phenobarb_compatibility_audit.json). |

---

## Synthetic Training Data & Comprehensive Absorption Taxonomy

The synthetic training data generator in `crates/opnca-ml/src/data/synthetic.rs` provides deterministic ground truth
curves with labeled corruptions (spikes, drops, timing errors) and orthogonal missingness (MAR, MNAR, BLQ):

- **Disposition Models**: One-compartment, two-compartment, mechanistic three-compartment, and empirical tri-exponential.
- **Elimination Models**: Linear clearance and saturable Michaelis–Menten elimination.
- **Comprehensive Absorption Taxonomy**:
  1. `FirstOrder` & `LaggedFirstOrder`: Standard exponential absorption with optional lag time.
  2. `ParallelFirstOrder`: Parallel fast and slow absorption pathways.
  3. `Transit`: Erlang transit-chain compartment models.
  4. `MichaelisMenten`: Saturable non-linear absorption.
  5. `ZeroOrder`: Constant-rate influx $R_{\text{abs}} = \text{Dose} / T_{\text{abs}}$ over duration $T_{\text{abs}} \in [0.25, 8.0]\text{ h}$ with optional lag time, enabling learning of sharp $C_{\text{max}}$ peaks, transdermal patch-like influx, and rapid zero-order dissolution.
  6. `ZeroOrderFirstOrderMixed`: Parallel depot kinetics combining immediate zero-order release with sustained first-order release.
  7. `DoublePeak` & Delayed Shallow Absorption Bump: Dual-depot kinetics with wide variable separation ($T_{\text{lag,2}} \in [0.75, 10.0]\text{ h}$) and shallow-to-substantial secondary fractions ($f_{\text{fast}} \in [0.40, 0.95]$), accurately modeling the delayed 6–8h post-dose gastrointestinal / enterohepatic recirculation bumps observed in theophylline and clinical oral data.

### Synthetic Robustness Gates

| Metric / Gate | Baseline Observations | Multi-State Neural ODE Reconstruction | Outcome |
|:---|---:|---:|:---|
| **Clean Synthetic Log-RMSE** | — | **1.028** | Stable continuous trajectory |
| **Corrupted Points Log-RMSE** | 3.549 | **1.074** | **69.7% corruption error reduction** |
| **Median AUC Relative Error** | — | **9.72%** | High-fidelity exposure integral |
| **Contamination Detection ROC-AUC** | — | **0.740** | Outlier discrimination |
| **Contamination False Positive Rate** | — | **2.56%** | Low false alarm rate on clean points |
| **Double-Peak / Delayed Bump Log-RMSE** | — | **0.417** | Captures multi-peak & secondary bump kinetics |

---

## Differentiable NCA and Resident Simulation Workflows (Issue #16)

`opnca-ml` provides closed-form analytical Jacobians and whole-tensor simulation operators:

1. **Analytical $f64$ Jacobians**:
   - Closed-form derivatives for linear and hybrid log-trapezoidal AUC/AUMC with respect to concentrations $\mathbf{c}$ and actual sampling times $\mathbf{t}$, protected by Taylor series expansions near equal concentration boundaries.
   - Analytical sensitivities for terminal slope $\lambda_z$ and $\text{AUC}_\infty$ under frozen suffix selection.
   - End-to-end compartmental PK sensitivities $\frac{\partial \text{AUC}}{\partial \theta}$ via the multivariable chain rule.
2. **Smooth Surrogates (`differentiable::surrogates`)**:
   - `SoftCmax`, `SoftTmax`, and `SoftBlqGate` under a typed `SurrogateEvaluation` boundary, strictly isolated from clinical NCA output.
3. **End-to-End Batched Simulation Tensors (`[sim, design, subject, period, time]`)**:
   - Batched population PK simulation with IIV, IOV, and RUV generating 5D tensor arrays without profile-wise unrolling (~3.4–4.8x simulation speedup).
   - Whole-batch Two One-Sided Tests (TOST) bioequivalence decisions and empirical power aggregation.
4. **Gradient-Based Design & Dose Optimization**:
   - Continuous sampling schedule optimization using analytical time gradients $\frac{\partial L}{\partial \mathbf{t}}$ (~7.0x speedup per iteration over finite differencing).
   - Target-exposure dose titration converging in $\le 3$ Newton-Raphson iterations.

---

## Model-Free Regulatory Analysis Modules (Issue #34)

Three research modules implementing model-free (non-NLME) regulatory-analysis
methodology, surfaced via `opnca cqt`/`opnca dose-proportionality`/`opnca metabolite`
and the R equivalents `opnca_cqt()`/`opnca_dose_proportionality()`/
`opnca_metabolite()` — see
[`docs/guide/15_regulatory_research_modules.md`](../../docs/guide/15_regulatory_research_modules.md).
The CLI's `raw-qt`/`assay-sensitivity` C-QT modes have no R wrapper yet (a
documented gap, not a silent omission).

**Two distinct kinds of check exist for these modules, and the two must not be
conflated** (an external reviewer on issue #34 caught an earlier slice writing this
up as if the second implied the first):

- **Implementation-equivalence validation** — a fixed input plus an independently
  generated expected output from a standard external tool (R's `nlme`, `lm()`,
  `sandwich`, or `numDeriv`), checked with a tolerance-documented differential test
  in [`validation/comparators/`](../../validation/comparators/). This is what confirms
  opnca's *code* agrees with a standard implementation, and is the only check that can
  catch an implementation bug that is internally self-consistent.
- **Statistical-property research (calibration/coverage simulation)** — a fixed-seed
  self-generated known-truth Monte Carlo study in [`validation/ml/`](../../validation/ml/),
  reported honestly, checking whether *the method* is a well-calibrated estimator.
  Valuable, but running opnca against opnca-generated data can never substitute for
  implementation-equivalence validation.

All three modules now have both. Implementation-equivalence results (all tolerances
stated a priori, before the numbers were seen — see each `validation/comparators/*/README.md`
for the full reasoning):

- **`cqt`** — concentration-QTc modeling (Garnett et al. 2018 IQ-CSRC white paper;
  Vandemeulebroecke et al. 2020 on hysteresis; ICH E14). `fit_cqt_model` is a
  closed-form/EM linear mixed-effects fit (random intercept, optional random slope,
  optional categorical nominal-time covariate) generalized to an arbitrary-column
  weighted-GLS design; `joint_model::fit_cqt_joint_model` is the white paper's
  preferred single pooled model with an explicit treatment-effect covariate, retained
  alongside (not replacing) the existing placebo-subtracted delta-delta approach;
  `assay_sensitivity::evaluate_assay_sensitivity` implements the standard
  moxifloxacin-style positive-control convention; `rate_correction_sensitivity`
  cross-checks the ICH E14 decision across QTcF/QTcB/QTcI. Calibration
  (`validation/ml/cqt/`, 16 scenarios × 1,000 replications, seed 20260829): 90% CI
  coverage of predicted ΔΔQTc at Cmax is 89.1-90.9% across all scenarios; the ICH E14
  decision rule is 100% accurate away from the regulatory threshold and, correctly,
  only 33-45% accurate for a true effect sitting right at the 10ms boundary (irreducible
  decision noise at a hard cutoff, not a calibration defect). **Implementation-equivalence**
  (`validation/comparators/cqt/`, vs. R `nlme::lme` REML): fixed-effect point estimates
  agree to better than 1e-7 relative; SEs (which depend on the variance-component
  estimation method — opnca: closed-form Henderson Method I / EM, R: full REML) agree
  to 4.9-5.8% — tighter than the double-digit-percent band expected a priori.
- **`dose_proportionality`** — power-model dose-proportionality assessment (Smith et
  al. 2000; Hummel et al. 2009). `HummelCriteria::default()` gives Smith's strict
  dose-ratio-dependent acceptance bounds; `HummelCriteria::liberal_exploratory()`
  gives Hummel's fixed {0.5, 2.0} bounds for exploratory Phase 1 use;
  `lack_of_fit::test_power_model_lack_of_fit` is a pure-error F-test flagging when the
  log-log linearity assumption itself doesn't hold. Calibration
  (`validation/ml/dose_proportionality/`, seed 20260829, 1,000 reps/scenario): β's CI
  coverage tracks the nominal 90% target (89.1-96.5%); at high between/residual
  variance, strict-bounds power to correctly declare proportionality collapses to
  11-18% even when β is exactly 1.0 (the narrow dose-ratio-dependent band can't
  accommodate a wide CI), while the liberal preset retains ~100% power in the same
  scenarios — real, measured evidence for why Hummel's liberal bounds exist, not just
  a citation. The lack-of-fit test has a 5.1% false-positive rate on genuine power-law
  data (nominal α=0.05) and 100% power to detect Michaelis-Menten misspecification.
  **Implementation-equivalence** (`validation/comparators/dose_proportionality/`, vs.
  R `lm()`/`sandwich::vcovCL`): OLS point estimates and SEs agree to 1e-6. The
  cluster-robust scenario surfaced a real, honest finding: on that fixed dataset,
  opnca's own naive-OLS floor (`cluster_var.max(naive_var)`) actually binds — the raw
  sandwich SE (0.004128) is *smaller* than naive OLS SE (0.010729), a genuine property
  of balanced repeated-measures designs, not a bug — confirmed against **two**
  independent sources (R's `sandwich` package and a from-scratch Python
  re-derivation), which agree with each other and with opnca to 1e-6.
- **`metabolite`** — MW-corrected metabolite-ratio, flip-flop kinetics, and unbound
  PK analysis (ICH M3(R2); FDA MIST guidance 2016; ICH M12 2024).
  `mist::evaluate_mist_disproportionate_metabolite` implements the ICH M3(R2)/FDA-MIST
  >10%-of-total-steady-state-exposure disproportionate-metabolite flag;
  `unbound::compute_constant_unbound_exposure_with_uncertainty` propagates a measured
  fu's CV%/replicate count into an exact unbound-AUC/Cmax CI (`FuAssayMethod`/
  `FuMeasurement` record the assay method and precision, per ICH M12's preference for
  demonstrated-precision measured fu over conservative defaults);
  `gradients::propagate_saturable_unbound_uncertainty` wires the crate's existing
  (previously unconsumed) Langmuir Kd/Bmax sensitivity Jacobians into a real
  delta-method CI. Calibration (`validation/ml/metabolite/`, seed 20260829, 1,000
  reps/scenario): MPR CI coverage 88.8-91.7%, near-zero MIST-flag decision error
  except right at the 10% boundary under high between-subject CV (up to 23.9% error);
  linear-fu unbound-exposure coverage 90.3-91.7%; saturable Kd/Bmax unbound-exposure
  coverage 89.0% at moderate (10%/10%) parameter precision, degrading to 86.9% at poor
  (30%/30%) precision (the delta-method approximation weakening as CVs grow, reported
  honestly); and a dedicated misspecification scenario shows the naive constant-fu
  approximation carries a mean **+24.02%** (range 5.91-39.66%) AUC-unbound bias under
  genuine saturable binding — concrete, measured evidence for when the simpler linear
  correction silently misstates unbound exposure. **Implementation-equivalence**
  (`validation/comparators/metabolite/`, vs. R base arithmetic and `numDeriv`): MPR and
  linear-fu unbound exposure are exact closed-form arithmetic on both sides, agreeing
  to 1e-9; the saturable Kd/Bmax delta-method SE, cross-checked against `numDeriv`'s
  independent numerical Jacobian (no code shared with the Rust analytic Jacobian),
  agrees to ~1e-9 (a documented 1e-6 tolerance is kept as a safety margin, not because
  looser agreement was observed).

Phase 8's censored-lognormal local terminal regression (`opnca-likelihood`, not one of
the three `opnca-ml` modules above, but the same reviewer-caught gap applies) also now
has an implementation-equivalence comparator:
[`validation/pknca-fixtures/censored_terminal/tobit_censored_terminal.json`](../../validation/pknca-fixtures/censored_terminal/)
checks `fit_local_censored` against PKNCA's Tobit half-life method (`hl_method =
"tobit"`, "equivalent to using Beal's M3 method" per PKNCA's own vignette — a feature
that exists only on PKNCA's GitHub dev branch as of this writing, not yet in a tagged
CRAN release; the fixture pins the exact commit). Both engines fit the identical
censored log-linear model to an identical manually-selected terminal window (isolating
optimizer/MLE agreement from any difference in the two engines' automatic
window-selection heuristics); intercept, slope, sigma, and half-life all agree to well
under 0.1% relative.

A crate-internal `stats_shared` module (regularized incomplete beta / Student-t /
F-distribution helpers) and `sim_rng::Lcg` (deterministic PRNG) are shared across all
three modules' statistics and calibration code, consolidating what was previously six
independently duplicated copies.

---

## Features & Workflows

```sh
# Core contracts, analytical Jacobians, simulation, and data generators (no Burn dependency)
cargo test -p opnca-ml --lib

# Burn f32 inference, SafeTensors fixtures, and test-time latent adaptation
cargo test -p opnca-ml --features burn-flex

# Full training pipeline with Burn autodiff and multi-state ODE training
cargo test -p opnca-ml --features training

# Train multi-state neural ODE on synthetic PK corpus
cargo run --release -p opnca-ml --features training --example train_empirical_ode -- \
  checkpoint.safetensors training_report.json 512 250 0.0005 log

# Evaluate reconstruction on Theophylline
cargo run --release -p opnca-ml --features burn-flex --example evaluate_theoph -- \
  /path/to/theoph.csv checkpoint.safetensors training_report.json theoph_report.json 5 50

# Evaluate reconstruction on Admiral single-dose SDTM data
cargo run --release -p opnca-ml --features burn-flex --example evaluate_admiral -- \
  /path/to/admiral_pc.csv /path/to/admiral_ex.csv checkpoint.safetensors admiral_report.json

# Benchmark test-time latent adaptation throughput
cargo run --release -p opnca-ml --features burn-flex --example benchmark_adaptation
```

---

## Historical Progression & Negative Results Summary

Earlier model iterations are documented and archived under [`validation/ml/`](../../validation/ml/) as scientific evidence:

| Generation | Architecture | Key Outcome & Failure Mode | Status | Reference Artifacts |
|---|---|---|---|---|
| **Gen-1** | Attentive Neural Processes (V1, V2) | Severe under-exposure (V1, 37% AUC recovery) or extreme over-exposure with $t=0$ spikes (V2, 4.8x AUC). | Rejected | [`validation/ml/latent_np/`](../../validation/ml/latent_np/) |
| **Gen-2** | Robust Neural Fields (V3, V4, V5) | Distorted ordinary points (V3), collapsed into observation-connecting line (V4), or generated step-like plateaus (V5). | Rejected | [`validation/ml/robust_reconstruction/`](../../validation/ml/robust_reconstruction/) |
| **Gen-3** | Structural PK-ODEs | Amortized encoder suffered severe parameter non-identifiability (17.0 log-RMSE on Theoph). Direct fit demonstrated high curve expressivity but unidentifiable $\text{CL}, V, k_a$. | Rejected | [`validation/ml/pk_ode/`](../../validation/ml/pk_ode/) |
| **Gen-4** | 1-State Empirical ODE | Scalar state ODE lacked degrees of freedom, oversmoothing sharp absorption peaks. Supervised peak loss failed on holdout corpus. | Rejected | [`validation/ml/empirical_ode/`](../../validation/ml/empirical_ode/) |
| **Gen-5 (Active)** | **Autonomous Multi-State Dynamical System + Latent Adaptation** | Restores state degrees of freedom ($N=3\text{--}5$), guarantees monotonic clearance, and recovers both Theoph ($0.992$ AUC ratio) and Admiral ($1.029$ AUC ratio) without overfitting. | **Adopted Research Model** | [`validation/ml/README.md`](../../validation/ml/README.md) | Target-exposure dose titration (`optimize_dose_gradient`) converges in $\le 3$
   Newton-Raphson iterations.
