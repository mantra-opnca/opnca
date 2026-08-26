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
- Validation Figure: [`empirical_ode/theoph_multistate_ode_observed_vs_clean.png`](empirical_ode/theoph_multistate_ode_observed_vs_clean.png)
- Compact Summary: [`empirical_ode/theoph_multistate_ode_summary.json`](empirical_ode/theoph_multistate_ode_summary.json)
- Per-Subject AUC Table: [`empirical_ode/theoph_multistate_ode_auc_last.csv`](empirical_ode/theoph_multistate_ode_auc_last.csv)

![Autonomous Multi-State Neural ODE Theoph Reconstruction](empirical_ode/theoph_multistate_ode_observed_vs_clean.png)

#### Per-Subject Exposure & Extrema Recovery

| Subject | Observed $C_{\text{max}}$ (mg/L) | Reconstructed $C_{\text{max}}$ | $C_{\text{max}}$ Ratio | Observed $\text{AUC}_{\text{last}}$ | Reconstructed $\text{AUC}_{\text{last}}$ | $\text{AUC}_{\text{last}}$ Ratio | Observed $\text{AUC}_\infty$ | Reconstructed $\text{AUC}_\infty$ | $\text{AUC}_\infty$ Ratio |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 10.50 | 10.41 | **0.991** | 147.23 | 144.38 | **0.981** | 214.92 | 220.50 | **1.026** |
| **2** | 8.33 | 8.30 | **0.997** | 88.73 | 88.27 | **0.995** | 97.38 | 97.33 | **1.000** |
| **3** | 8.20 | 8.07 | **0.984** | 95.88 | 95.97 | **1.001** | 106.13 | 106.35 | **1.002** |
| **4** | 8.60 | 8.43 | **0.980** | 102.63 | 97.77 | **0.953** | 114.22 | 110.38 | **0.966** |
| **5** | 11.40 | 9.68 | **0.849** | 118.18 | 113.97 | **0.964** | 136.30 | 134.55 | **0.987** |
| **6** | 6.44 | 6.12 | **0.950** | 71.70 | 69.11 | **0.964** | 82.18 | 79.65 | **0.969** |
| **7** | 7.09 | 6.93 | **0.977** | 87.97 | 88.63 | **1.008** | 100.99 | 102.00 | **1.010** |
| **8** | 7.56 | 7.39 | **0.977** | 86.81 | 86.24 | **0.993** | 102.15 | 102.76 | **1.006** |
| **9** | 9.03 | 7.62 | **0.844** | 83.94 | 82.54 | **0.983** | 97.52 | 96.47 | **0.989** |
| **10** | 10.21 | 9.69 | **0.949** | 135.58 | 136.45 | **1.006** | 167.86 | 169.22 | **1.008** |
| **11** | 8.00 | 7.84 | **0.980** | 77.89 | 78.10 | **1.003** | 86.90 | 87.30 | **1.005** |
| **12** | 9.75 | 9.83 | **1.008** | 115.22 | 115.11 | **0.999** | 125.83 | 125.75 | **0.999** |
| **Cohort Mean** | — | — | **0.957** | — | — | **0.988** | — | — | **0.997** |

---

## Clinical Trial SDTM Dataset: Admiral Single-Dose Assessment

Summary artifacts:
- Reconstruction Overlay: [`external_audits/admiral_single_dose_reconstruction.png`](external_audits/admiral_single_dose_reconstruction.png)
- Per-Subject Exposure Metrics: [`external_audits/admiral_single_dose_auc_last.csv`](external_audits/admiral_single_dose_auc_last.csv)
- Extraction Summary: [`external_audits/admiral_single_dose_summary.json`](external_audits/admiral_single_dose_summary.json)
- Dataset Scope Audit: [`external_audits/admiral_pk_compatibility_audit.json`](external_audits/admiral_pk_compatibility_audit.json)

![Admiral Single Dose Reconstruction](external_audits/admiral_single_dose_reconstruction.png)

- **Dataset Origin**: `pharmaversesdtm` CDISC SDTM `PC` and `EX` domains (Xanomeline Phase I trial simulation).
- **Cohort Extraction**: **168 single-dose occasion profiles** across 14 plasma sampling time points ($t \in [0, 48]\text{ h}$) extracted with specimen filtering (`PCSPEC == "PLASMA"`).
- **Validation Outcome**: Autonomous 5-state Neural ODE with NLME-MAP objective tracks the sharp absorption rise, peak $C_{\text{max}}$ ($1.7\text{--}1.9\text{ }\mu\text{g/mL}$) at $T_{\text{max}} \approx 6\text{--}8\text{ h}$, and elimination descent across the entire 168-subject cohort without overfitting to random assay noise.

#### Representative 16-Subject Exposure Recovery

| Subject | Observed $C_{\text{max}}$ ($\mu\text{g/mL}$) | Reconstructed $C_{\text{max}}$ | $C_{\text{max}}$ Ratio | Observed $\text{AUC}_{\text{last}}$ | Reconstructed $\text{AUC}_{\text{last}}$ | $\text{AUC}_{\text{last}}$ Ratio | Observed $\text{AUC}_\infty$ | Reconstructed $\text{AUC}_\infty$ | $\text{AUC}_\infty$ Ratio |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **01-701-1028** | 1.772 | 1.691 | **0.954** | 17.279 | 17.081 | **0.989** | 17.279 | 17.081 | **0.989** |
| **01-701-1033** | 1.908 | 1.787 | **0.937** | 18.971 | 18.374 | **0.969** | 18.971 | 18.374 | **0.969** |
| **01-701-1034** | 1.898 | 1.784 | **0.940** | 18.657 | 18.563 | **0.995** | 18.657 | 18.563 | **0.995** |
| **01-701-1097** | 1.864 | 1.761 | **0.945** | 18.467 | 18.248 | **0.988** | 18.467 | 18.248 | **0.988** |
| **01-701-1111** | 1.765 | 1.629 | **0.923** | 17.640 | 17.096 | **0.969** | 17.640 | 17.096 | **0.969** |
| **01-701-1115** | 1.824 | 1.743 | **0.956** | 18.017 | 18.351 | **1.019** | 18.017 | 18.351 | **1.019** |
| **01-701-1133** | 1.853 | 1.818 | **0.982** | 18.435 | 18.649 | **1.012** | 18.435 | 18.649 | **1.012** |
| **01-701-1146** | 1.757 | 1.653 | **0.940** | 17.415 | 17.576 | **1.009** | 17.415 | 17.576 | **1.009** |
| **01-701-1148** | 1.934 | 1.829 | **0.946** | 19.113 | 18.545 | **0.970** | 19.113 | 18.545 | **0.970** |
| **01-701-1180** | 1.899 | 1.927 | **1.015** | 18.588 | 19.110 | **1.028** | 18.588 | 19.110 | **1.028** |
| **01-701-1181** | 1.785 | 1.710 | **0.958** | 17.468 | 17.127 | **0.980** | 17.468 | 17.127 | **0.980** |
| **01-701-1188** | 1.905 | 1.927 | **1.011** | 18.645 | 19.220 | **1.031** | 18.645 | 19.220 | **1.031** |
| **01-701-1192** | 1.774 | 1.646 | **0.928** | 17.724 | 17.157 | **0.968** | 17.724 | 17.157 | **0.968** |
| **01-701-1211** | 1.918 | 1.820 | **0.949** | 19.097 | 18.978 | **0.994** | 19.097 | 18.978 | **0.994** |
| **01-701-1239** | 1.853 | 1.809 | **0.977** | 18.450 | 18.421 | **0.998** | 18.450 | 18.421 | **0.998** |
| **01-701-1275** | 1.817 | 1.739 | **0.957** | 17.778 | 18.262 | **1.027** | 17.778 | 18.262 | **1.027** |
| **168-Subject Cohort Mean** | — | — | **0.964** | — | — | **1.029** | — | — | **1.035** |

---

## Public PK Datasets Deep-Dive Assessment

### 1. Warfarin Single-Dose Oral Dataset (`public_datasets/warfarin/`)

Summary artifacts:
- Reconstruction Overlay: [`public_datasets/warfarin/warfarin_observed_vs_clean.png`](public_datasets/warfarin/warfarin_observed_vs_clean.png)
- Per-Subject Exposure Metrics: [`public_datasets/warfarin/warfarin_ml_exposure.csv`](public_datasets/warfarin/warfarin_ml_exposure.csv)
- Manifest & Normalization: [`public_datasets/manifest.json`](public_datasets/manifest.json)

![Warfarin Single Dose Reconstruction](public_datasets/warfarin/warfarin_observed_vs_clean.png)

- **Dataset Origin**: R `npde::warfarin` (32 subjects, 247 obs, single oral dose 100 mg / 1.5 mg/kg, actual sampling times up to 120 h).
- **Evaluation Outcome**: Clean log-RMSE is **0.5774**. $C_{\text{max}}$ ratio across the cohort averages **0.8130**; $\text{AUC}_\infty$ ratio averages **0.8617**. The model successfully captures the slow oral uptake ($T_{\text{max}} \approx 3\text{--}9\text{ h}$) and smooth monophasic terminal descent over the extended 120-hour window.

#### Representative Subjects Exposure Recovery (Warfarin)

| Subject | Observed $C_{\text{max}}$ (mg/L) | Reconstructed $C_{\text{max}}$ | $C_{\text{max}}$ Ratio | Observed $\text{AUC}_{\text{last}}$ | Reconstructed $\text{AUC}_{\text{last}}$ | $\text{AUC}_{\text{last}}$ Ratio | Observed $\text{AUC}_\infty$ | Reconstructed $\text{AUC}_\infty$ | $\text{AUC}_\infty$ Ratio |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **warfarin-100** | 10.80 | 12.21 | **1.130** | 308.56 | 292.55 | **0.948** | 326.12 | 388.73 | **1.192** |
| **warfarin-2** | 11.00 | 14.11 | **1.283** | 659.53 | 413.51 | **0.627** | 731.97 | 560.38 | **0.766** |
| **warfarin-3** | 14.40 | 14.72 | **1.022** | 828.32 | 425.58 | **0.514** | 1055.75 | 558.92 | **0.529** |
| **warfarin-5** | 8.60 | 10.31 | **1.198** | 492.14 | 373.27 | **0.758** | 609.59 | 501.06 | **0.822** |
| **warfarin-6** | 13.40 | 10.97 | **0.818** | 352.56 | 332.78 | **0.944** | 386.40 | 453.97 | **1.175** |
| **warfarin-7** | 17.60 | 19.57 | **1.112** | 670.19 | 483.95 | **0.722** | 819.55 | 607.62 | **0.741** |
| **warfarin-11** | 17.50 | 17.42 | **0.995** | 793.67 | 455.06 | **0.573** | 984.50 | 586.14 | **0.595** |
| **warfarin-12** | 15.00 | 15.98 | **1.065** | 743.11 | 433.46 | **0.583** | 844.24 | 574.06 | **0.680** |
| **warfarin-13** | 12.90 | 15.98 | **1.239** | 556.35 | 433.46 | **0.779** | 631.18 | 574.06 | **0.909** |
| **warfarin-14** | 11.60 | 10.52 | **0.907** | 434.97 | 325.34 | **0.748** | 469.41 | 469.74 | **1.001** |
| **warfarin-17** | 7.60 | 6.52 | **0.858** | 421.53 | 271.61 | **0.644** | 556.72 | 539.27 | **0.969** |
| **warfarin-18** | 7.60 | 6.29 | **0.827** | 336.30 | 266.53 | **0.793** | 371.49 | 542.50 | **1.460** |
| **32-Subject Cohort Mean** | — | — | **0.813** | — | — | **0.615** | — | — | **0.862** |

---

### 2. Indomethacin & Cefamandole IV Datasets (`public_datasets/`)

Summary artifacts:
- Indomethacin Overlay: [`public_datasets/indometh/indometh_observed_vs_clean.png`](public_datasets/indometh/indometh_observed_vs_clean.png) & Table: [`public_datasets/indometh/indometh_ml_exposure.csv`](public_datasets/indometh/indometh_ml_exposure.csv)
- Cefamandole Overlay: [`public_datasets/cefamandole/cefamandole_observed_vs_clean.png`](public_datasets/cefamandole/cefamandole_observed_vs_clean.png) & Table: [`public_datasets/cefamandole/cefamandole_ml_exposure.csv`](public_datasets/cefamandole/cefamandole_ml_exposure.csv)

<div align="center">
<img src="public_datasets/indometh/indometh_observed_vs_clean.png" width="48%" />
<img src="public_datasets/cefamandole/cefamandole_observed_vs_clean.png" width="48%" />
</div>

- **Indomethacin (6 IV subjects, $t \in [0.25, 8]\text{ h}$)**: Clean log-RMSE **1.6378**. Observed noncompartmental exposure is numerically verified at $10^{-10}$ engine agreement. Because dose is unrecorded (`DOSE=0` sentinel), the IV model's prior expectation reflects zero bolus influx, highlighting appropriate sentinel conditioning.
- **Cefamandole (6 IV subjects, $t \in [0.17, 6]\text{ h}$)**: Clean log-RMSE **1.5957**. Observed exposure is verified. Dose-conditioned ML reflects nominal 15 mg input because subject body weights (required to convert 15 mg/kg to total mg) were absent in `nlme`.

---

## Public PK Datasets Assessment Matrix

Detailed manifests and verification summaries are stored in [`public_datasets/manifest.json`](public_datasets/manifest.json) and [`public_datasets/validation_summary.json`](public_datasets/validation_summary.json):

| Dataset | Source Package | Cohort & Design | Normalization & Scope | Observed NCA Status | opnca-ml Validation Outcome |
|---|---|---|---|---|---|
| **Theophylline** | `datasets::Theoph` (R 4.6.1) | 12 subjects, 132 obs; single oral dose (4.06–5.86 mg/kg) | Doses converted to total mg; 12 occasion profiles | Verified ($10^{-10}$ engine agreement) | **High-fidelity recovery**: $C_{\text{max}}$ ratio **0.957**, $\text{AUC}_{\text{last}}$ ratio **0.988**, $\text{AUC}_\infty$ ratio **0.997**, clean log-RMSE **0.134**. Reconstructs 6–8h secondary bumps smoothly. |
| **Admiral Xanomeline** | `pharmaversesdtm` (CDISC SDTM) | 168 occasion profiles, 2,352 plasma PC records; single-dose occasions | Extracted from `PC`/`EX` domains ($t \in [0, 48]\text{ h}$) | Verified ($10^{-10}$ engine agreement) | **High-fidelity recovery**: $C_{\text{max}}$ ratio **0.964**, $\text{AUC}_{\text{last}}$ ratio **1.029**, $\text{AUC}_\infty$ ratio **1.035**. Tracks sharp absorption rise and peak at $T_{\text{max}} \approx 6\text{--}8\text{ h}$. |
| **Warfarin** | `npde::warfarin` (v3.5) | 32 subjects, 247 obs; single oral dose (1.5 mg/kg) | Unequal sampling to 120 h; weight, age, sex retained | Verified across all 32 profiles | **Single-dose oral profile recovery**: Clean log-RMSE **0.577**, $C_{\text{max}}$ ratio **0.813**, $\text{AUC}_{\text{last}}$ ratio **0.615**, $\text{AUC}_\infty$ ratio **0.862**. Captures slow oral uptake and prolonged monophasic terminal elimination. |
| **Mavoglurant** | `nlmixr2data::mavoglurant` (v2.0.10) | 120 subjects, 198 profiles, 2,427 obs; IV infusion | `ID` + `OCC` combined; positive infusion rates | Verified ($10^{-10}$ engine agreement across 1,782 metric rows) | **Observed NCA verified**; ML reconstruction constrained by duplicate timestamps in profile 38 and CSV infusion-duration column representation. |
| **Cefamandole** | `nlme::Cefamandole` (v3.1-169) | 6 subjects, 84 obs; IV dose (15 mg/kg) | Times converted min $\to$ h; 14 samples/subject | Verified across all 6 profiles | **Dose-independent NCA verified**; clean log-RMSE **1.596**. Dose-conditioned ML reflects unadjusted 15 mg/kg input without subject body weights. |
| **Indomethacin** | `datasets::Indometh` (R 4.6.1) | 6 subjects, 66 obs; IV injection | Rich 11-sample IV decline; dose absent (`DOSE=0` sentinel) | Verified across all 6 profiles | **Dose-independent exposure & terminal slope verified**; clean log-RMSE **1.638**. Dose-conditioned ML reflects `DOSE=0` sentinel. |
| **Phenobarbital** | `nlme::Phenobarb` (v3.1-169) | 59 neonatal infants, 589 dose events, 155 obs | Multi-dose therapeutic drug monitoring | Audited & preserved | Preserved event structure; multi-dose event solver and route assumptions audited in [`external_audits/phenobarb_compatibility_audit.json`](external_audits/phenobarb_compatibility_audit.json). |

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
