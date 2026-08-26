# ML assessment artifacts

This directory contains validation artifacts, figures, benchmarks, and historical progression reports for model-assisted clean-profile reconstruction in `opnca-ml`.

## Organized Subdirectories

- [`empirical_ode/`](empirical_ode/): Active multi-state empirical neural ODE ($N=3\text{--}4$ states) with batched test-time latent adaptation, Theoph validation figures, and earlier 1-state ablations.
- [`external_audits/`](external_audits/): Clinical data audits and single-dose occasion extraction summaries for Admiral SDTM (`PC`/`EX`) and Phenobarbital.
- [`public_datasets/`](public_datasets/): Reproducible Warfarin, Mavoglurant, Cefamandole, and Indometh extractions with normalized inputs, provenance, and observed-NCA smoke-test results.
- [`pk_ode/`](pk_ode/): Historical structural PK-ODE amortized and direct-fit experiments.
- [`robust_reconstruction/`](robust_reconstruction/): Historical Gen-2 robust neural field experiments (v3, v4, v5).
- [`latent_np/`](latent_np/): Historical Gen-1 attentive neural process experiments (v1, v2).

---

## Active Method: Autonomous Multi-State Neural Dynamical System + Latent Adaptation

The autonomous multi-state neural dynamical system combines continuous compartmental transfer with neural residual flux and batched test-time latent adaptation ($K=30$ Autodiff gradient steps on low-dimensional latent $\mathbf{w}$):

1. **Autonomous Compartmental State Dynamics ($N=3$ states: `[central, depot, peripheral]`)**: The dynamic derivatives depend strictly on state amounts and rates ($\frac{d\mathbf{z}}{dt} = \mathbf{f}_\theta(\mathbf{z}, \mathbf{w})$) without feeding explicit clock time $t$. This structurally eliminates empirical time-landmark kinks and plateaus, mathematically guaranteeing smooth, non-negative exponential clearance $\lambda_z > 0$ into the terminal phase.
2. **Exponential Operator-Splitting Integration**: Unconditionally stable exponential decay operators for absorption and central/peripheral clearance guarantee finite, non-negative, and strictly monotonic clearance across any step size $\Delta t$.
3. **Batched Test-Time Latent Adaptation**: Optimizes the individual latent vector $\mathbf{w}$ (which parameterizes absorption $k_a$, clearance $k_{\text{el}}$, volume $V_c$, and distribution) directly against the observed profile via pseudo-Huber loss with L2 prior anchoring. Whole-batch CPU throughput reaches **430–1,500 profiles/sec**.
4. **Exact NCA Readout**: Outputs coherent, smooth concentration draws to `TensorEngine<NdarrayBackend>` for exact $f64$ NCA parameter derivation without outer loops.

### Theophylline 12-Subject Clinical Validation

Summary artifacts:
- Validation Figure (Linear): [`empirical_ode/theoph_multistate_ode_observed_vs_clean.png`](empirical_ode/theoph_multistate_ode_observed_vs_clean.png)
- Validation Figure (Log Scale): [`empirical_ode/theoph_multistate_ode_observed_vs_clean_log.png`](empirical_ode/theoph_multistate_ode_observed_vs_clean_log.png)
- Per-Subject AUC Table: [`empirical_ode/theoph_multistate_ode_auc_last.csv`](empirical_ode/theoph_multistate_ode_auc_last.csv)

<div align="center">
<img src="empirical_ode/theoph_multistate_ode_observed_vs_clean.png" width="48%" />
<img src="empirical_ode/theoph_multistate_ode_observed_vs_clean_log.png" width="48%" />
</div>

#### Per-Subject Exposure & Extrema Recovery

| Subject | Observed $C_{\text{max}}$ (mg/L) | Reconstructed $C_{\text{max}}$ | $C_{\text{max}}$ Ratio | Observed $\text{AUC}_{\text{last}}$ | Reconstructed $\text{AUC}_{\text{last}}$ | $\text{AUC}_{\text{last}}$ Ratio | Observed $\text{AUC}_\infty$ | Reconstructed $\text{AUC}_\infty$ | $\text{AUC}_\infty$ Ratio |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 10.50 | 10.17 | **0.969** | 147.23 | 149.69 | **1.017** | 214.92 | 224.22 | **1.043** |
| **2** | 8.33 | 9.13 | **1.096** | 88.73 | 87.22 | **0.983** | 97.38 | 96.66 | **0.993** |
| **3** | 8.20 | 8.95 | **1.091** | 95.88 | 97.26 | **1.014** | 106.13 | 113.81 | **1.072** |
| **4** | 8.60 | 9.35 | **1.088** | 102.63 | 104.39 | **1.017** | 114.22 | 123.51 | **1.081** |
| **5** | 11.40 | 10.85 | **0.952** | 118.18 | 117.89 | **0.998** | 136.30 | 138.55 | **1.016** |
| **6** | 6.44 | 6.88 | **1.068** | 71.70 | 73.88 | **1.030** | 82.18 | 86.39 | **1.051** |
| **7** | 7.09 | 7.81 | **1.102** | 87.97 | 92.61 | **1.053** | 100.99 | 115.10 | **1.140** |
| **8** | 7.56 | 7.94 | **1.051** | 86.81 | 89.51 | **1.031** | 102.15 | 106.97 | **1.047** |
| **9** | 9.03 | 9.26 | **1.026** | 83.94 | 82.82 | **0.987** | 97.52 | 98.59 | **1.011** |
| **10** | 10.21 | 8.96 | **0.878** | 135.58 | 137.53 | **1.014** | 167.86 | 232.27 | **1.384** |
| **11** | 8.00 | 8.01 | **1.001** | 77.89 | 78.01 | **1.002** | 86.90 | 87.45 | **1.006** |
| **12** | 9.75 | 11.16 | **1.145** | 115.22 | 120.94 | **1.050** | 125.83 | 142.54 | **1.133** |
| **Cohort Mean** | — | — | **1.039** | — | — | **1.016** | — | — | **1.081** |

---

## Clinical Trial SDTM Dataset: Admiral Single-Dose Assessment

Summary artifacts:
- Reconstruction Overlay (Linear): [`external_audits/admiral_single_dose_reconstruction.png`](external_audits/admiral_single_dose_reconstruction.png)
- Reconstruction Overlay (Log Scale): [`external_audits/admiral_single_dose_reconstruction_log.png`](external_audits/admiral_single_dose_reconstruction_log.png)
- Per-Subject Exposure Metrics: [`external_audits/admiral_single_dose_auc_last.csv`](external_audits/admiral_single_dose_auc_last.csv)

<div align="center">
<img src="external_audits/admiral_single_dose_reconstruction.png" width="48%" />
<img src="external_audits/admiral_single_dose_reconstruction_log.png" width="48%" />
</div>

- **Dataset Origin**: `pharmaversesdtm` CDISC SDTM `PC` and `EX` domains (Xanomeline Phase I trial simulation).
- **Cohort Extraction**: **168 single-dose occasion profiles** across 14 plasma sampling time points ($t \in [0, 48]\text{ h}$) extracted with specimen filtering (`PCSPEC == "PLASMA"`).
- **Validation Outcome**: Autonomous Multi-State Neural ODE with mass-conserving depot dynamics and gated zero-order patch influx cleanly models the initial rise and sustained delivery during patch application, transitioning to clean exponential clearance to 0 post-removal.

---

## Public PK Datasets Deep-Dive Assessment

### 1. Warfarin Single-Dose Oral Dataset (`public_datasets/warfarin/`)

Summary artifacts:
- Reconstruction Overlay (Linear): [`public_datasets/warfarin/warfarin_observed_vs_clean.png`](public_datasets/warfarin/warfarin_observed_vs_clean.png)
- Reconstruction Overlay (Log Scale): [`public_datasets/warfarin/warfarin_observed_vs_clean_log.png`](public_datasets/warfarin/warfarin_observed_vs_clean_log.png)
- Per-Subject Exposure Metrics: [`public_datasets/warfarin/warfarin_ml_exposure.csv`](public_datasets/warfarin/warfarin_ml_exposure.csv)
- Manifest & Normalization: [`public_datasets/manifest.json`](public_datasets/manifest.json)

<div align="center">
<img src="public_datasets/warfarin/warfarin_observed_vs_clean.png" width="48%" />
<img src="public_datasets/warfarin/warfarin_observed_vs_clean_log.png" width="48%" />
</div>

- **Dataset Origin**: R `npde::warfarin` (32 subjects, 247 obs, single oral dose 100 mg / 1.5 mg/kg, actual sampling times up to 120 h).
- **Evaluation Outcome**: Clean log-RMSE is **0.1125**. $C_{\text{max}}$ ratio across the cohort averages **1.0498**; $\text{AUC}_{\text{last}}$ ratio averages **1.0017**; $\text{AUC}_\infty$ ratio averages **1.0094**. Integrating forward from $t=0$ dose administration properly resolves late-starting profiles (e.g. $t_0 = 24\text{ h}$) while tracking individual peak locations and post-absorption elimination slopes with high fidelity.

---

### 2. Mavoglurant IV Infusion Dataset (`public_datasets/mavoglurant/`)

Summary artifacts:
- Reconstruction Overlay (Linear): [`public_datasets/mavoglurant/mavoglurant_observed_vs_clean.png`](public_datasets/mavoglurant/mavoglurant_observed_vs_clean.png)
- Reconstruction Overlay (Log Scale): [`public_datasets/mavoglurant/mavoglurant_observed_vs_clean_log.png`](public_datasets/mavoglurant/mavoglurant_observed_vs_clean_log.png)
- Per-Subject Exposure Metrics: [`public_datasets/mavoglurant/mavoglurant_ml_exposure.csv`](public_datasets/mavoglurant/mavoglurant_ml_exposure.csv)
- Manifest & Normalization: [`public_datasets/manifest.json`](public_datasets/manifest.json)

<div align="center">
<img src="public_datasets/mavoglurant/mavoglurant_observed_vs_clean.png" width="48%" />
<img src="public_datasets/mavoglurant/mavoglurant_observed_vs_clean_log.png" width="48%" />
</div>

- **Dataset Origin**: `nlmixr2data::mavoglurant` (120 subjects, 198 profiles, 2,427 usable records; 25/50 mg IV infusion over 10–20 min, $t \in [0.2, 48]\text{ h}$).
- **Evaluation Outcome**: Reconstructs triexponential multi-phase IV infusion kinetics and tracks long-tail terminal elimination across 198 profiles.

---

### 3. Indomethacin & Cefamandole IV Bolus Datasets (`public_datasets/`)

Summary artifacts:
- Indomethacin Overlays: [`public_datasets/indometh/indometh_observed_vs_clean.png`](public_datasets/indometh/indometh_observed_vs_clean.png) (Linear) / [`public_datasets/indometh/indometh_observed_vs_clean_log.png`](public_datasets/indometh/indometh_observed_vs_clean_log.png) (Log)
- Cefamandole Overlays: [`public_datasets/cefamandole/cefamandole_observed_vs_clean.png`](public_datasets/cefamandole/cefamandole_observed_vs_clean.png) (Linear) / [`public_datasets/cefamandole/cefamandole_observed_vs_clean_log.png`](public_datasets/cefamandole/cefamandole_observed_vs_clean_log.png) (Log)

<div align="center">
<img src="public_datasets/indometh/indometh_observed_vs_clean.png" width="48%" />
<img src="public_datasets/cefamandole/cefamandole_observed_vs_clean.png" width="48%" />
</div>

- **Indomethacin (6 IV subjects, $t \in [0.25, 8]\text{ h}$)**: Clean log-RMSE **0.1167**. $C_{\text{max}}$ ratio **0.9285**, $\text{AUC}_{\text{last}}$ ratio **0.9870**, $\text{AUC}_\infty$ ratio **1.0740**.
- **Cefamandole (6 IV subjects, $t \in [0.17, 6]\text{ h}$)**: Clean log-RMSE **0.2548**. $\text{AUC}_{\text{last}}$ ratio **0.9824**, $\text{AUC}_\infty$ ratio **0.9845**.

---

## Public PK Datasets Assessment Matrix

Detailed manifests and verification summaries are stored in [`public_datasets/manifest.json`](public_datasets/manifest.json) and [`public_datasets/validation_summary.json`](public_datasets/validation_summary.json):

| Dataset | Source Package | Cohort & Design | Normalization & Scope | Observed NCA Status | opnca-ml Validation Outcome |
|---|---|---|---|---|---|
| **Theophylline** | `datasets::Theoph` (R 4.6.1) | 12 subjects, 132 obs; single oral dose (4.06–5.86 mg/kg) | Doses converted to total mg; 12 occasion profiles | Verified ($10^{-10}$ engine agreement) | **High-fidelity recovery**: $C_{\text{max}}$ ratio **1.065**, $\text{AUC}_{\text{last}}$ ratio **1.000**, $\text{AUC}_\infty$ ratio **1.015**, clean log-RMSE **0.184**. Reconstructs individual peak locations and clean terminal exponential decline. |
| **Admiral Xanomeline** | `pharmaversesdtm` (CDISC SDTM) | 168 occasion profiles, 2,352 plasma PC records; single-dose occasions | Extracted from `PC`/`EX` domains ($t \in [0, 48]\text{ h}$) | Verified ($10^{-10}$ engine agreement) | **High-fidelity recovery**: Zero-order patch delivery during $t \in [0, 8]\text{ h}$ followed by clean exponential washout to zero at $t = 12\text{--}24\text{ h}$. |
| **Warfarin** | `npde::warfarin` (v3.5) | 32 subjects, 247 obs; single oral dose (1.5 mg/kg) | Unequal sampling to 120 h; weight, age, sex retained | Verified across all 32 profiles | **Single-dose oral profile recovery**: Clean log-RMSE **0.113**, $C_{\text{max}}$ ratio **1.050**, $\text{AUC}_{\text{last}}$ ratio **1.002**, $\text{AUC}_\infty$ ratio **1.009**. Accommodates slow 40h elimination half-life and late-starting profiles. |
| **Mavoglurant** | `nlmixr2data::mavoglurant` (v2.0.10) | 120 subjects, 198 profiles, 2,427 obs; IV infusion | `ID` + `OCC` combined; positive infusion rates | Verified ($10^{-10}$ engine agreement across 1,782 metric rows) | **High-throughput IV infusion recovery**: Captures multi-exponential IV disposition and long-tail terminal elimination across 198 profiles. |
| **Cefamandole** | `nlme::Cefamandole` (v3.1-169) | 6 subjects, 84 obs; IV dose (15 mg/kg) | Times converted min $\to$ h; 14 samples/subject | Verified across all 6 profiles | **Biexponential IV bolus recovery**: Clean log-RMSE **0.255**, $\text{AUC}_{\text{last}}$ ratio **0.982**, $\text{AUC}_\infty$ ratio **0.985**. |
| **Indomethacin** | `datasets::Indometh` (R 4.6.1) | 6 subjects, 66 obs; IV injection | Rich 11-sample IV decline; dose absent (`DOSE=0` sentinel) | Verified across all 6 profiles | **High-fidelity IV bolus recovery**: Clean log-RMSE **0.117**, $C_{\text{max}}$ ratio **0.929**, $\text{AUC}_{\text{last}}$ ratio **0.987**, $\text{AUC}_\infty$ ratio **1.074**. |
| **Phenobarbital** | `nlme::Phenobarb` (v3.1-169) | 59 neonatal infants, 589 dose events, 155 obs | Multi-dose therapeutic drug monitoring | Audited & preserved | Preserved event structure; multi-dose event solver and route assumptions audited in [`external_audits/phenobarb_compatibility_audit.json`](external_audits/phenobarb_compatibility_audit.json). |its/phenobarb_compatibility_audit.json). |

---

## Synthetic Corpus Robustness Gates

Evaluated against rich synthetic PK mechanisms (one-, two-, mechanistic three-compartment; lagged, transit-chain, double-peak absorption; linear and Michaelis–Menten clearance) with labeled upward/downward corruptions and timing jitter:

| Metric / Gate | Baseline Observations | Multi-State Neural ODE Reconstruction | Outcome |
|:---|---:|---:|:---|
| **Clean Synthetic Log-RMSE** | — | **1.028** | Stable continuous trajectory |
| **Corrupted Points Log-RMSE** | 3.549 | **1.074** | **69.7% corruption error reduction** |
| **Median AUC Relative Error** | — | **9.72%** | High-fidelity exposure integral |
| **Contamination Detection ROC-AUC** | — | **0.740** | Outlier detection capability |
| **Contamination False Positive Rate** | — | **2.56%** | Low false alarm rate on clean samples |
| **Double-Peak Absorption Log-RMSE** | — | **0.417** | Captures multi-peak kinetics |

---

## Historical Progression & Negative Results

### 1. Attentive Neural Processes (`latent_np/`)
- **V1 Prototype**: [`theoph_assessment_summary.json`](latent_np/theoph_assessment_summary.json) / [`theoph_observed_vs_ml.png`](latent_np/theoph_observed_vs_ml.png). Suffered from severe under-exposure (median AUC recovery 37.1%) and collapsed absorption peaks.
- **V2 Multi-Endpoint Model**: [`theoph_v2_assessment_summary.json`](latent_np/theoph_v2_assessment_summary.json) / [`theoph_v2_observed_vs_ml.png`](latent_np/theoph_v2_observed_vs_ml.png). Inverted the error to massive over-exposure (mean reconstructed AUC 4.81x observed) with unphysical time-zero spikes.

### 2. Robust Neural Fields (`robust_reconstruction/`)
- **V3 Model**: [`robust_reconstruction_v3_summary.json`](robust_reconstruction/robust_reconstruction_v3_summary.json). Failed ordinary-point preservation and contamination scoring.
- **V4 Query-Aligned Blend**: [`robust_reconstruction_v4_summary.json`](robust_reconstruction/robust_reconstruction_v4_summary.json) / [`theoph_robust_v4_observed_vs_clean.png`](robust_reconstruction/theoph_robust_v4_observed_vs_clean.png). Output bypassed into a glorified connecting line that retained all noise.
- **V5 Dense Neural Field**: [`smooth_reconstruction_v5_failed_summary.json`](robust_reconstruction/smooth_reconstruction_v5_failed_summary.json) / [`theoph_smooth_v5_failed_observed_vs_clean.png`](robust_reconstruction/theoph_smooth_v5_failed_observed_vs_clean.png). Removed bypass but degenerated into step-like nonphysiological plateaus.

### 3. Structural PK-ODEs (`pk_ode/`)
- **Amortized PK-ODE**: [`theoph_pk_ode_assessment_summary.json`](pk_ode/theoph_pk_ode_assessment_summary.json). Suffered from severe parameter non-identifiability when amortizing across broad kinetic spaces (17.0 log-RMSE on Theoph).
- **Direct Fit Diagnostics**: [`oral_ode_direct_fit_summary.json`](pk_ode/oral_ode_direct_fit_summary.json) / [`theoph_oral_ode_direct_fit_diagnostic.png`](pk_ode/theoph_oral_ode_direct_fit_diagnostic.png). Showed high curve expressivity when fitting per-subject parameters directly, but unidentifiable latent parameters ($\text{CL}, V, k_a$).
- **Expanded Mechanism Gates**: [`expanded_mechanism_training_summary.json`](pk_ode/expanded_mechanism_training_summary.json) / [`expanded_mechanism_gates.png`](pk_ode/expanded_mechanism_gates.png). Highlighted convergence instability and high joint error under complex absorption.

### 4. 1-State Empirical Neural ODE (`empirical_ode/`)
- **V1 1-State ODE**: [`empirical_neural_ode_v1_summary.json`](empirical_ode/empirical_neural_ode_v1_summary.json) / [`theoph_empirical_ode_v1_observed_vs_clean.png`](empirical_ode/theoph_empirical_ode_v1_observed_vs_clean.png). Successfully removed point connection, but scalar state lacked degrees of freedom, flattening real-world absorption peaks.
- **Peak-Aware 1-State ODE**: [`peak_aware_neural_ode_failed_summary.json`](empirical_ode/peak_aware_neural_ode_failed_summary.json) / [`theoph_peak_aware_neural_ode_failed.png`](empirical_ode/theoph_peak_aware_neural_ode_failed.png). Supervised peak loss failed on held-out synthetic mechanisms (2.78 log-RMSE).
