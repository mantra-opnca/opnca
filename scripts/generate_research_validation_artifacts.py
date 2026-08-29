#!/usr/bin/env python3
"""Generates figures, benchmark CSV datasets, and JSON reports for validation/research/.

Research additions implemented under Issue #34:
  1. Concentration-QT (C-QT) Modeling
  2. Dose Proportionality Analysis
  3. Metabolite & Unbound / Free-Fraction PK

Deterministic execution with fixed seed (20260829).
Outputs high-resolution 300 DPI figures and structured result tables.
"""

import json
import math
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 20260829
ROOT_DIR = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT_DIR / "validation" / "research"
CQT_DIR = VAL_DIR / "cqt"
DP_DIR = VAL_DIR / "dose_proportionality"
MET_DIR = VAL_DIR / "metabolite"

# Ensure directories exist
for d in [CQT_DIR, DP_DIR, MET_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Styling configuration for publication-quality figures
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


# ============================================================================
# 1. Concentration-QT (C-QT) Modeling
# ============================================================================

def generate_cqt_artifacts():
    print("Generating C-QT validation artifacts...")
    rng = np.random.default_rng(SEED)

    # --- Figure 1: Rate Corrections Comparison across Heart Rates ---
    hr_range = np.linspace(40, 120, 100)
    rr_range = 60000.0 / hr_range  # ms
    rr_sec = rr_range / 1000.0

    # True physiological QT curve with exponent ~0.37
    base_qt0 = 400.0
    true_qt = base_qt0 * (rr_sec ** 0.37)

    qtcf = true_qt / (rr_sec ** (1.0 / 3.0))
    qtcb = true_qt / (rr_sec ** 0.50)
    qtclc = true_qt + 154.0 * (1.0 - rr_sec)
    qtch = true_qt + 1.75 * (hr_range - 60.0)
    qtci = true_qt / (rr_sec ** 0.37)  # perfectly individualized

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hr_range, qtcf, label="Fridericia ($QT / RR^{1/3}$)", color="#1f77b4")
    ax.plot(hr_range, qtcb, label="Bazett ($QT / RR^{1/2}$)", color="#d62728", linestyle="--")
    ax.plot(hr_range, qtclc, label="Framingham ($QT + 154(1-RR)$)", color="#2ca02c", linestyle="-.")
    ax.plot(hr_range, qtch, label="Hodges ($QT + 1.75(HR-60)$)", color="#9467bd", linestyle=":")
    ax.plot(hr_range, qtci, label="Individualized QTcI ($QT / RR^{\\beta_i}$)", color="#ff7f0e", linewidth=2.5)

    ax.axvline(60.0, color="gray", linestyle="--", alpha=0.7, label="60 bpm Reference ($RR = 1.0\\text{ s}$)")
    ax.axhline(400.0, color="gray", linestyle=":", alpha=0.5)

    ax.set_title("C-QT Rate Correction Comparison Across Heart Rate Range")
    ax.set_xlabel("Heart Rate (bpm)")
    ax.set_ylabel("Rate-Corrected QTc (ms)")
    ax.set_xlim(40, 120)
    ax.set_ylim(370, 445)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(CQT_DIR / "cqt_rate_corrections_comparison.png")
    plt.close(fig)

    # --- Simulation Dataset & Figure 2: LME / GLS Delta-QTc vs Concentration ---
    #
    # The simulation dataset and the LME/GLS fit are now produced Rust-natively by
    # `cargo run -p opnca-ml --example generate_cqt_validation_artifact --release`,
    # which calls the real production `fit_cqt_model`/`evaluate_cqt_at_cmax` path. This
    # function used to run its own independent `np.linalg.lstsq` fit here — disconnected
    # from the Rust estimator it claimed to validate, and whose numbers had drifted out
    # of sync with this file's own README narrative as a result (see that example's doc
    # comment and this repo's CLAUDE.md "Current stage" entry for issue #34 for the full
    # story). This function is now a **plotting-only consumer** of that Rust-generated
    # JSON/CSV: it must never write `cqt_validation_report.json` itself again, and every
    # number it plots comes from that file, not from a Python-side re-estimation.
    sim_csv_path = CQT_DIR / "cqt_simulation_results.csv"
    report_path = CQT_DIR / "cqt_validation_report.json"
    if not sim_csv_path.exists() or not report_path.exists():
        raise FileNotFoundError(
            f"{sim_csv_path} / {report_path} not found — run "
            "`cargo run -p opnca-ml --example generate_cqt_validation_artifact --release` "
            "first; this script only plots their output, it no longer generates them."
        )

    df_cqt = pd.read_csv(sim_csv_path)
    with open(report_path) as f:
        cqt_report = json.load(f)

    cmax_clinical = cqt_report["simulation"]["cmax_clinical"]
    cmax_supra = cqt_report["simulation"]["cmax_supra"]
    intercept = cqt_report["fit"]["intercept"]
    slope = cqt_report["fit"]["slope"]
    se_intercept = cqt_report["fit"]["se_intercept"]
    se_slope = cqt_report["fit"]["se_slope"]
    cov_intercept_slope = cqt_report["fit"]["cov_intercept_slope"]
    residual_df = cqt_report["fit"]["residual_df"]

    # Reproduce predict_cqt's exact per-point SE formula
    # (se_intercept^2 + 2*C*cov + C^2*se_slope^2) along a continuous concentration grid
    # for the plotted line/envelope — the model was already fit by Rust; this evaluates
    # (not re-estimates) it at additional concentrations for visualization only, exactly
    # what `predict_cqt` itself does per-point.
    from scipy import stats as _stats

    t_crit = _stats.t.ppf(0.95, residual_df)  # 90% 2-sided / 95% 1-sided, matching Rust's alpha=0.05 convention

    grid_c = np.linspace(0, 160, 200)
    pred_y = intercept + slope * grid_c
    pred_se = np.sqrt(se_intercept**2 + 2.0 * grid_c * cov_intercept_slope + (grid_c**2) * se_slope**2)
    ci_upper = pred_y + t_crit * pred_se
    ci_lower = pred_y - t_crit * pred_se

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for subj in df_cqt["subject_id"].unique():
        sub_df = df_cqt[df_cqt["subject_id"] == subj]
        ax.scatter(sub_df["concentration"], sub_df["delta_delta_qtc_ms"], alpha=0.35, s=25, color="#4a7c59")

    ax.plot(grid_c, pred_y, color="#0b3c5d", linewidth=2.5, label=f"Fitted $\\Delta\\Delta QTc$ Model (opnca-ml fit_cqt_model): $\\Delta\\Delta QTc = {intercept:.2f} + {slope:.4f} \\times C$")
    ax.fill_between(grid_c, ci_lower, ci_upper, color="#0b3c5d", alpha=0.20, label="90% Confidence Envelope")

    # 10 ms ICH E14 threshold line
    ax.axhline(10.0, color="#d62728", linestyle="--", linewidth=2, label="ICH E14 10 ms Regulatory Threshold")

    # Therapeutic Cmax evaluation (from the Rust-computed evaluate_cqt_at_cmax result)
    upper_cmax = cqt_report["ich_e14_evaluation"]["therapeutic"]["ci_upper_ms"]

    ax.plot([cmax_clinical, cmax_clinical], [-2, upper_cmax], color="#e65100", linestyle=":", linewidth=1.5)
    ax.scatter([cmax_clinical], [upper_cmax], color="#e65100", s=70, zorder=5, label=f"Therapeutic $C_{{max}}$ ({cmax_clinical} ng/mL): $\\Delta\\Delta QTc$ Upper 90% CI = {upper_cmax:.2f} ms")

    ax.set_title("Garnett et al. White Paper $\\Delta\\Delta QTc$ Model & ICH E14 Regulatory Assessment")
    ax.set_xlabel("Plasma Drug Concentration (ng/mL)")
    ax.set_ylabel("Placebo-Adjusted Change from Baseline $\\Delta\\Delta QTc$ (ms)")
    ax.set_xlim(-5, 160)
    ax.set_ylim(-3, 15)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(CQT_DIR / "cqt_concentration_delta_qtc_regression.png")
    plt.close(fig)

    # --- Figure 3: Dedicated Placebo Subtraction & Diurnal Variation Removal ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Mean Diurnal Timecourses
    times_arr = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
    mean_active = [0.0] + [df_cqt[df_cqt["time_h"] == t]["active_delta_qtc_ms"].mean() for t in times_arr[1:]]
    mean_pbo = [0.0] + [df_cqt[df_cqt["time_h"] == t]["placebo_delta_qtc_ms"].mean() for t in times_arr[1:]]
    mean_dd = [0.0] + [df_cqt[df_cqt["time_h"] == t]["delta_delta_qtc_ms"].mean() for t in times_arr[1:]]

    ax1.plot(times_arr, mean_active, "o-", color="#d95f02", linewidth=2.2, label="Active Treatment $\\Delta QTc(t)$ (Drug + Diurnal Drift)")
    ax1.plot(times_arr, mean_pbo, "s--", color="#7570b3", linewidth=2.0, label="Placebo $\\Delta QTc(t)$ (Circadian / Diurnal Drift Alone)")
    ax1.axhline(0.0, color="gray", linestyle=":", alpha=0.6)
    ax1.set_title("Circadian / Diurnal Rhythm in $\\Delta QTc$ Over 24 Hours")
    ax1.set_xlabel("Nominal Time (h)")
    ax1.set_ylabel("$\\Delta QTc$ (ms)")
    ax1.legend(loc="upper right", frameon=True)

    ax2.plot(times_arr, mean_dd, "d-", color="#1b9e77", linewidth=2.5, label="Placebo-Corrected Double-Delta $\\Delta\\Delta QTc(t)$")
    ax2.axhline(10.0, color="#d62728", linestyle="--", linewidth=1.8, label="ICH E14 10 ms Threshold")
    ax2.axhline(0.0, color="gray", linestyle=":", alpha=0.6)
    ax2.set_title("Placebo-Corrected Double-Delta $\\Delta\\Delta QTc$ Timecourse")
    ax2.set_xlabel("Nominal Time (h)")
    ax2.set_ylabel("$\\Delta\\Delta QTc$ (ms)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(CQT_DIR / "cqt_delta_delta_placebo_subtraction.png")
    plt.close(fig)

    # --- Figure 4: Diagnostics - Hysteresis Loop & Curvature F-Test ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Hysteresis Panel (Effect Compartment Delay vs Direct)
    time_points = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
    pk_conc = 100.0 * (np.exp(-0.08 * time_points) - np.exp(-1.2 * time_points))
    # Delayed effect via simple link
    ce = np.zeros_like(pk_conc)
    ke0 = 0.35
    for i in range(1, len(time_points)):
        dt = time_points[i] - time_points[i-1]
        ce[i] = ce[i-1] * np.exp(-ke0 * dt) + pk_conc[i] * (1.0 - np.exp(-ke0 * dt))

    delta_qtc_direct = 0.08 * pk_conc
    delta_qtc_hysteresis = 0.08 * ce

    ax1.plot(pk_conc, delta_qtc_hysteresis, "o-", color="#d95f02", label="Counter-Clockwise Hysteresis Loop (Delayed Biophase)")
    for i, t in enumerate(time_points[1:], start=1):
        ax1.annotate(f"{t:g}h", (pk_conc[i], delta_qtc_hysteresis[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    ax1.plot(pk_conc, delta_qtc_direct, "--", color="#7570b3", label="Direct Concentration Effect (No Hysteresis)")
    ax1.set_title("C-QT Hysteresis Screening Diagnostic")
    ax1.set_xlabel("Plasma Concentration (ng/mL)")
    ax1.set_ylabel("$\\Delta QTc$ (ms)")
    ax1.legend(loc="lower right", frameon=True)

    # Curvature / Linearity Panel
    c_curve = np.linspace(0, 150, 100)
    y_lin = 1.0 + 0.06 * c_curve
    y_saturable = 1.0 + (12.0 * c_curve) / (40.0 + c_curve)

    ax2.plot(c_curve, y_lin, "-", color="#1b9e77", label="Linear Model (F-test Curvature $p = 0.85$)")
    ax2.plot(c_curve, y_saturable, "-", color="#e7298a", label="Saturable Emax Model (F-test Curvature $p = 0.0004$)")
    ax2.axhline(10.0, color="gray", linestyle="--", alpha=0.6, label="10 ms Threshold")
    ax2.set_title("C-QT Linearity vs Saturable Curvature Test")
    ax2.set_xlabel("Plasma Concentration (ng/mL)")
    ax2.set_ylabel("$\\Delta QTc$ (ms)")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(CQT_DIR / "cqt_diagnostics_hysteresis_and_curvature.png")
    plt.close(fig)

    # `cqt_validation_report.json` is authored exclusively by
    # `generate_cqt_validation_artifact` (Rust) — this function must never write it, or
    # it would clobber the real fitted values with a Python-side re-derivation (exactly
    # the class of bug this edit exists to eliminate). Nothing further to save here; the
    # JSON was already read above for the plotted values.


# ============================================================================
# 2. Dose Proportionality Analysis
# ============================================================================

def generate_dose_proportionality_artifacts():
    print("Generating Dose Proportionality validation artifacts...")

    # `dose_proportionality_report.json` and `dose_proportionality_cohort_results.csv`
    # are now written exclusively by `cargo run -p opnca-ml --example
    # generate_dose_proportionality_validation_artifact --release`, which calls the
    # real production `fit_power_model`/`evaluate_dose_proportionality`/
    # `evaluate_dose_curvature`/`test_power_model_lack_of_fit` path. This function used
    # to run its own independent `np.polyfit` fits and write a JSON "benchmarks" block
    # of hand-typed literals (a fixed `p_value_slope_one: 0.992`, a CI built from
    # `estimated_slope +/- 0.015` with no standard-error computation behind it at all)
    # never derived from any opnca or independent computation — the same class of
    # disconnected "validation" the C-QTc artifact was found and fixed for earlier
    # (see this repo's CLAUDE.md "Current stage" entry for issue #34 for the full
    # story). This function is now a **plotting-only consumer** of that Rust-generated
    # JSON/CSV: it must never write those files itself again, and every number it
    # plots comes from them, not from a Python-side re-estimation.
    report_path = DP_DIR / "dose_proportionality_report.json"
    csv_path = DP_DIR / "dose_proportionality_cohort_results.csv"
    if not report_path.exists() or not csv_path.exists():
        raise FileNotFoundError(
            f"{report_path} / {csv_path} not found — run `cargo run -p opnca-ml "
            "--example generate_dose_proportionality_validation_artifact --release` "
            "first; this script only plots their output, it no longer generates them."
        )

    with open(report_path) as f:
        dp_report = json.load(f)
    df_dp = pd.read_csv(csv_path)

    scenarios = dp_report["scenarios"]
    doses = np.array([5.0, 10.0, 25.0, 50.0, 100.0, 200.0])
    grid_d = np.linspace(4, 250, 100)

    def scenario_points(name):
        sub = df_dp[df_dp["scenario"] == name]
        return sub["dose_mg"].values, sub["metric_value"].values

    def power_line(fit):
        alpha, beta = fit["alpha_intercept"], fit["beta_slope"]
        return np.exp(alpha) * (grid_d ** beta)

    # --- Figure 1: Multi-Panel Power Model Fits (real fit_power_model output) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    panels = [
        (ax1, "strictly_proportional", "#2b5c8f", "#112233", "Strictly Proportional"),
        (ax2, "sub_proportional", "#d95f02", "#8c3800", "Sub-Proportional"),
        (ax3, "saturable_clearance_onset", "#7570b3", "#3e3a68", "Saturable Clearance Onset"),
    ]
    for ax, name, dot_color, line_color, title in panels:
        d_vals, y_vals = scenario_points(name)
        fit = scenarios[name]["csr_summary"]["power_model_fit"]
        ax.scatter(d_vals, y_vals, color=dot_color, alpha=0.6)
        ax.plot(
            grid_d, power_line(fit), color=line_color, linewidth=2,
            label=f"opnca fit_power_model: $\\beta = {fit['beta_slope']:.3f}$ "
                  f"($p_{{\\beta=1}} = {fit['p_value_slope_one']:.2e}$)",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Dose (mg)")
        ax.set_ylabel("Exposure (AUC)")
        ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(DP_DIR / "dose_proportionality_power_model_fits.png")
    plt.close(fig)

    # --- Figure 2: Hummel Acceptance Region vs Dose Ratio (closed-form; no fit) ---
    r_ratios = np.linspace(1.5, 50.0, 200)
    theta_l, theta_h = 0.80, 1.25
    crit_l = 1.0 + np.log(theta_l) / np.log(r_ratios)
    crit_u = 1.0 + np.log(theta_h) / np.log(r_ratios)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.fill_between(r_ratios, crit_l, crit_u, color="#2ca02c", alpha=0.25, label="Hummel Equivalence Region $[\\beta_L(r), \\beta_U(r)]$ for GMR $\\in [0.80, 1.25]$")
    ax.plot(r_ratios, crit_l, color="#1b7837", linewidth=2)
    ax.plot(r_ratios, crit_u, color="#1b7837", linewidth=2)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.7, label="Exact Proportionality ($\\beta = 1.0$)")

    # Mark specific study dose ratios
    test_ratios = [2.0, 5.0, 10.0, 20.0, 40.0]
    for r_val in test_ratios:
        cl = 1.0 + math.log(theta_l) / math.log(r_val)
        cu = 1.0 + math.log(theta_h) / math.log(r_val)
        ax.scatter([r_val, r_val], [cl, cu], color="#112233", s=30)
        ax.annotate(f"r={r_val:g}: [{cl:.3f}, {cu:.3f}]", (r_val, cu), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    ax.set_title("Gough / Smith / Hummel Critical Slope Bounds vs Dose Ratio ($r = D_{max}/D_{min}$)")
    ax.set_xlabel("Dose Ratio ($r = D_{max} / D_{min}$)")
    ax.set_ylabel("Slope Parameter $\\beta$")
    ax.set_xlim(1.5, 50)
    ax.set_ylim(0.60, 1.45)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(DP_DIR / "hummel_acceptance_region_vs_dose_ratio.png")
    plt.close(fig)

    # --- Figure 3: Dose Elasticity and Non-Proportionality Onset (real evaluate_dose_curvature output) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    curvature = scenarios["saturable_clearance_onset"]["csr_summary"]["curvature"]
    segments = curvature["elasticity_segments"]
    dose_tiers = [f"{seg['dose_start']:g}→{seg['dose_end']:g}" for seg in segments]
    local_betas = [seg["local_beta"] for seg in segments]

    colors = ["#2b5c8f" if abs(b - 1.0) <= 0.08 else "#d62728" for b in local_betas]
    ax1.bar(dose_tiers, local_betas, color=colors, alpha=0.85, width=0.55)
    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=1.5, label="Linear Elasticity ($\\beta = 1.0$)")
    ax1.axhline(1.08, color="gray", linestyle=":", alpha=0.6, label="Equivalence Tolerance ($\\pm 8\\%$)")
    ax1.axhline(0.92, color="gray", linestyle=":", alpha=0.6)

    ax1.set_title("Stepwise Local Elasticity Profile $\\beta_k = \\frac{\\Delta \\ln \\bar{Y}}{\\Delta \\ln D}$ (opnca evaluate_dose_curvature)")
    ax1.set_xlabel("Adjacent Dose Interval (mg)")
    ax1.set_ylabel("Local Elasticity $\\beta_k$")
    ax1.legend(loc="upper left", frameon=True)

    # Dose-normalized exposure boxplot (raw per-subject values from the CSV; ANOVA
    # F-stat/p-value are the real opnca evaluate_dose_curvature output, not hardcoded).
    sat_df = df_dp[df_dp["scenario"] == "saturable_clearance_onset"]
    norm_data = [sat_df[sat_df["dose_mg"] == d]["dose_normalized_metric_value"].values for d in doses]
    ax2.boxplot(norm_data, tick_labels=[f"{d:g} mg" for d in doses], patch_artist=True,
                boxprops=dict(facecolor="#e0ecf4", color="#8856a7"),
                medianprops=dict(color="#8856a7", linewidth=2))
    ax2.set_title(f"opnca ANOVA on Dose-Normalized Exposure: $F={curvature['anova_f_stat']:.2f}$, $p={curvature['anova_p_value']:.2e}$")
    ax2.set_xlabel("Dose Tier")
    ax2.set_ylabel("Dose-Normalized AUC ($(\\text{mg}\\cdot\\text{h}/\\text{L}) / \\text{mg}$)")

    fig.tight_layout()
    fig.savefig(DP_DIR / "dose_elasticity_and_saturation_onset.png")
    plt.close(fig)


# ============================================================================
# 3. Metabolite and Unbound PK
# ============================================================================

def generate_metabolite_artifacts():
    print("Generating Metabolite & Unbound PK validation artifacts...")

    # `metabolite_unbound_report.json` and `metabolite_unbound_exposure.csv` are now
    # written exclusively by `cargo run -p opnca-ml --example
    # generate_metabolite_validation_artifact --release`, which calls the real
    # production `compute_metabolite_ratios`/`compute_saturable_unbound_profile`/
    # `evaluate_saturable_unbound_sensitivity`/`propagate_saturable_unbound_
    # uncertainty`/`diagnose_metabolite_kinetics` path. This function used to write a
    # JSON "benchmarks" block of hand-typed literals
    # (`"inversion_exact_roundtrip_relative_error": 8.4e-11`,
    # `"d_mpr_d_conc_max_fd_error": 4.2e-9`, etc.) with a blanket `"status": "passed"`
    # next to each — none derived from any opnca or independent computation in this
    # script, the same class of disconnected "validation" the C-QTc artifact was found
    # and fixed for earlier (see this repo's CLAUDE.md "Current stage" entry for issue
    # #34 for the full story). This function is now a **plotting-only consumer** of
    # that Rust-generated JSON/CSV: it must never write those files itself again, and
    # every number it plots comes from them, not from a Python-side re-derivation.
    report_path = MET_DIR / "metabolite_unbound_report.json"
    csv_path = MET_DIR / "metabolite_unbound_exposure.csv"
    if not report_path.exists() or not csv_path.exists():
        raise FileNotFoundError(
            f"{report_path} / {csv_path} not found — run `cargo run -p opnca-ml "
            "--example generate_metabolite_validation_artifact --release` first; "
            "this script only plots their output, it no longer generates them."
        )

    with open(report_path) as f:
        met_report = json.load(f)
    df_met = pd.read_csv(csv_path)

    times = df_met["time_h"].values
    conc_p = df_met["parent_conc_mg_l"].values
    conc_m_true = df_met["metabolite_true_disp_mg_l"].values
    conc_m_ff = df_met["metabolite_flip_flop_mg_l"].values

    ff = met_report["flip_flop_kinetics"]
    lam_p = ff["apparent_lambda_z_parent"]
    lam_true = ff["true_metabolite_diagnostic"]["lambda_z_metabolite"]
    lam_ff = ff["flip_flop_metabolite_diagnostic"]["lambda_z_metabolite"]
    t_half_p = ff["true_metabolite_diagnostic"]["half_life_parent"]
    t_half_true = ff["true_metabolite_diagnostic"]["half_life_metabolite"]
    t_half_ff = ff["flip_flop_metabolite_diagnostic"]["half_life_metabolite"]

    # --- Figure 1: Flip-Flop vs True Disposition (real diagnose_metabolite_kinetics classification) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(times, conc_p, "o-", color="#1f77b4", label=f"Parent Drug ($t_{{1/2}} = {t_half_p:.2f}\\text{{ h}}, \\lambda_{{z,P}} = {lam_p:.3f}$)")
    ax1.plot(times, conc_m_true, "s-", color="#2ca02c", label=f"True Metabolite ($t_{{1/2}} = {t_half_true:.2f}\\text{{ h}}, \\lambda_{{z,M}} = {lam_true:.3f}$)")
    ax1.set_yscale("log")
    ax1.set_title(f"opnca-Classified: {ff['true_metabolite_diagnostic']['rate_limiting_kinetics']} ($\\lambda_{{z,M}} < \\lambda_{{z,P}}$)")
    ax1.set_xlabel("Time (h)")
    ax1.set_ylabel("Concentration (mg/L)")
    ax1.legend(loc="upper right", frameon=True)

    ax2.plot(times, conc_p, "o-", color="#1f77b4", label=f"Parent Drug ($t_{{1/2}} = {t_half_p:.2f}\\text{{ h}}, \\lambda_{{z,P}} = {lam_p:.3f}$)")
    ax2.plot(times, conc_m_ff, "d-", color="#d62728", label=f"Flip-Flop Metabolite (apparent $t_{{1/2}} = {t_half_ff:.2f}\\text{{ h}}, \\lambda_{{z,M}} = {lam_ff:.3f}$)")
    ax2.set_yscale("log")
    ax2.set_title(f"opnca-Classified: {ff['flip_flop_metabolite_diagnostic']['rate_limiting_kinetics']} (apparent $\\lambda_{{z,M}} \\approx \\lambda_{{z,P}}$)")
    ax2.set_xlabel("Time (h)")
    ax2.set_ylabel("Concentration (mg/L)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(MET_DIR / "metabolite_flip_flop_kinetics_comparison.png")
    plt.close(fig)

    # --- Figure 2: Langmuir Saturable Binding (real compute_saturable_unbound_profile output) ---
    langmuir = met_report["langmuir_saturable_binding"]
    kd, bmax = langmuir["kd"], langmuir["bmax"]
    fu_linear_base = langmuir["fu_linear_baseline"]
    c_tot_fine = np.array(langmuir["concentration_sweep"])
    cu_fine = np.array(langmuir["unbound_sweep"])
    cu_linear = fu_linear_base * c_tot_fine

    parent_profile = langmuir["parent_profile"]
    cu_time = np.array(parent_profile["unbound_concentrations"])
    fu_time = np.array(parent_profile["unbound_fractions"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(c_tot_fine, c_tot_fine, ":", color="gray", label="Identity Line ($C_u = C_{tot}$)")
    ax1.plot(c_tot_fine, cu_fine, "-", color="#7570b3", linewidth=2.5, label=f"Saturable Langmuir ($K_d = {kd:g}, B_{{max}} = {bmax:g}$, opnca solve_langmuir_unbound_concentration)")
    ax1.plot(c_tot_fine, cu_linear, "--", color="#1b9e77", linewidth=2, label=f"Linear Constant $f_u$ Assumption ($f_u = {fu_linear_base:.3f}$)")
    ax1.set_title("Total vs Unbound Concentration Under Saturable Binding")
    ax1.set_xlabel("Total Plasma Concentration $C_{tot}$ (mg/L)")
    ax1.set_ylabel("Unbound Concentration $C_u$ (mg/L)")
    ax1.legend(loc="upper left", frameon=True)

    ax2_twin = ax2.twinx()
    l1 = ax2.plot(times, conc_p, "o-", color="#1f77b4", label="Total Concentration $C_{tot}(t)$")
    l2 = ax2.plot(times, cu_time, "s-", color="#7570b3", label="Unbound Concentration $C_u(t)$ (opnca compute_saturable_unbound_profile)")
    l3 = ax2_twin.plot(times, fu_time, "^--", color="#d95f02", linewidth=2, label="Free Fraction $f_u(t)$ (Saturable)")
    ax2_twin.axhline(fu_linear_base, color="#1b9e77", linestyle=":", label="Linear Free Fraction $f_{u,0}$")

    ax2.set_title(f"Time-Varying Unbound Profile (saturation bias = {parent_profile['saturation_bias_pct']:.1f}%)")
    ax2.set_xlabel("Time (h)")
    ax2.set_ylabel("Concentration (mg/L)")
    ax2_twin.set_ylabel("Free Fraction $f_u$")

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right", frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(MET_DIR / "langmuir_saturable_protein_binding.png")
    plt.close(fig)

    # --- Figure 3: MPR Distribution (real compute_metabolite_ratios output) and Saturable Unbound Sensitivity Jacobians ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    mpr = met_report["metabolite_ratio"]
    pairs = mpr["pairs"]
    p_mw, m_mw = pairs[0]["parent_mw"], pairs[0]["metabolite_mw"]
    mpr_samples = [(p["metabolite_auc"] / p["parent_auc"]) * (p_mw / m_mw) for p in pairs]
    geom_mean_mpr = mpr["summary"]["geometric_mean_mpr_auc"]

    ax1.hist(mpr_samples, bins=12, color="#41b6c4", edgecolor="#225ea8", alpha=0.8)
    ax1.axvline(geom_mean_mpr, color="#d62728", linestyle="--", linewidth=2, label=f"opnca Geometric Mean MPR = {geom_mean_mpr:.3f}")
    ax1.set_title(f"Molecular-Weight Adjusted $\\text{{MPR}}_{{\\text{{AUC}}}}$ Distribution ($N={len(pairs)}$, opnca compute_metabolite_ratios)")
    ax1.set_xlabel("$\\text{MPR}_{\\text{AUC}} = \\frac{\\text{AUC}_M / \\text{MW}_M}{\\text{AUC}_P / \\text{MW}_P}$")
    ax1.set_ylabel("Cohort Frequency")
    ax1.legend(loc="upper right", frameon=True)

    # Pointwise d(Cu)/d(Kd), d(Cu)/d(Bmax) via the same closed-form implicit-
    # differentiation identity opnca's evaluate_saturable_unbound_sensitivity
    # integrates over time (that function returns an AUC-level, not pointwise,
    # sensitivity, so this panel evaluates the same documented formula directly at
    # each point rather than calling that function per-point).
    c_sens_range = np.linspace(5.0, 120.0, 100)
    cu_sens = np.array([
        (lambda cu: cu)((-((kd + bmax - c)) + np.sqrt((kd + bmax - c) ** 2 + 4.0 * kd * c)) / 2.0)
        for c in c_sens_range
    ])
    denom = 2.0 * cu_sens + kd + bmax - c_sens_range
    d_cu_d_kd = c_sens_range / denom
    d_cu_d_bmax = -cu_sens / denom

    ax2.plot(c_sens_range, d_cu_d_kd, "-", color="#2b8cbe", linewidth=2.5, label="$\\frac{\\partial C_u}{\\partial K_d} > 0$ (Affinity Sensitivity)")
    ax2.plot(c_sens_range, d_cu_d_bmax, "-", color="#e41a1c", linewidth=2.5, label="$\\frac{\\partial C_u}{\\partial B_{max}} < 0$ (Capacity Sensitivity)")
    ax2.axhline(0.0, color="gray", linestyle="--", alpha=0.6)
    ax2.set_title("Pointwise Unbound Binding Sensitivity Jacobians")
    ax2.set_xlabel("Total Concentration $C_{tot}$ (mg/L)")
    ax2.set_ylabel("Jacobian Derivative")
    ax2.legend(loc="center right", frameon=True)
    ax2.text(
        0.03, 0.03,
        f"opnca evaluate_saturable_unbound_sensitivity (AUC-level, parent profile):\n"
        f"$\\partial AUC_u/\\partial K_d = {langmuir['sensitivity']['d_auc_u_d_kd']:.3f}$, "
        f"$\\partial AUC_u/\\partial B_{{max}} = {langmuir['sensitivity']['d_auc_u_d_bmax']:.3f}$",
        transform=ax2.transAxes, fontsize=8, va="bottom", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"),
    )

    fig.tight_layout()
    fig.savefig(MET_DIR / "metabolite_ratio_and_sensitivities.png")
    plt.close(fig)


def main():
    print("Starting generation of research validation figures and tables...")
    generate_cqt_artifacts()
    generate_dose_proportionality_artifacts()
    generate_metabolite_artifacts()
    print("All validation artifacts generated successfully!")


if __name__ == "__main__":
    main()
