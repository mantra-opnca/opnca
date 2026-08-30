#!/usr/bin/env python3
"""Render FIM validation figures from the checked-in Rust artifacts.

Every plotted statistic is read from JSON/CSV produced by the opnca-ml
examples; the plotting layer does not synthesize benchmark results.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "validation" / "ml" / "fim_analysis"
DATASETS = ("theoph", "indometh", "cefamandole", "warfarin")
DISPLAY = {
    "theoph": "Theophylline",
    "indometh": "Indomethacin",
    "cefamandole": "Cefamandole",
    "warfarin": "Warfarin",
}


def load_json(name):
    with (VAL / name).open() as handle:
        return json.load(handle)


def clinical_artifacts():
    return {
        stem: load_json(f"{stem}_multiprofile_benchmark.json")
        for stem in DATASETS
    }


def model_label(value, limit=38):
    replacements = {
        "Michaelis-Menten": "MM",
        "mass-balanced reservoir": "EHR",
        "saturable absorption": "saturable abs.",
        "first-order": "1st-order",
        "zero-order": "0-order",
        "compartment": "comp",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def structure_label(structure):
    if isinstance(structure, str):
        return model_label(structure)
    route = structure["route"].replace("_", " ")
    disposition = structure["disposition"].split("_")[0]
    pieces = [f"{disposition} comp {route}"]
    absorption = structure.get("absorption")
    if isinstance(absorption, dict):
        absorption = f"{absorption['transit']['stages']}-stage transit"
    if absorption:
        pieces.append(str(absorption).replace("_", " "))
    if structure["elimination"] == "michaelis_menten":
        pieces.append("MM elim.")
    if structure["ehr"] != "none":
        pieces.append("EHR")
    return model_label(" / ".join(pieces))


def palette(labels):
    labels = sorted(set(labels))
    cmap = plt.get_cmap("tab20")
    return {label: cmap(index % 20) for index, label in enumerate(labels)}


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
        fig.savefig(VAL / name, dpi=300, bbox_inches="tight")
    else:
        fig.savefig(VAL / name, dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


def read_comparison_rows():
    with (VAL / "fim_model_comparison_table.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric = (
        "ObjectiveDeviance",
        "AIC",
        "GIC",
        "ConditionNumber",
        "MaxRsePct",
        "IntrinsicCurvature",
    )
    for row in rows:
        for key in numeric:
            try:
                row[key] = float(row[key])
            except ValueError:
                row[key] = math.nan
        row["ParameterCount"] = len(row["Parameters"].split(";"))
        row["Recommended"] = row["Recommended"].lower() == "true"
    return rows


def figure_conditioning(rows):
    groups = {}
    for row in rows:
        value = row["ConditionNumber"]
        if math.isfinite(value) and value > 0:
            groups.setdefault(row["ParameterCount"], []).append(math.log10(value))
    dimensions = sorted(groups)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].boxplot([groups[d] for d in dimensions], tick_labels=dimensions, showfliers=False)
    axes[0].axhline(4, color="#d95f02", linestyle="--", label=r"$\kappa=10^4$")
    axes[0].axhline(7, color="#b2182b", linestyle=":", label=r"$\kappa=10^7$")
    axes[0].set(
        xlabel="Structural parameter count",
        ylabel=r"$\log_{10}\kappa$(FIM)",
        title="Conditioning across exhaustive clinical candidates",
    )
    axes[0].legend(frameon=False)
    recommended = [row for row in rows if row["Recommended"]]
    colors = palette(row["Dataset"] for row in recommended)
    for dataset in sorted(colors):
        subset = [row for row in recommended if row["Dataset"] == dataset]
        axes[1].scatter(
            [row["ConditionNumber"] for row in subset],
            [row["MaxRsePct"] for row in subset],
            label=dataset,
            color=colors[dataset],
            alpha=0.75,
            s=28,
        )
    axes[1].set_xscale("log")
    axes[1].set_yscale("symlog", linthresh=50)
    axes[1].axhline(50, color="#d95f02", linestyle="--")
    axes[1].set(
        xlabel=r"$\kappa$(FIM)",
        ylabel="Maximum parameter %RSE",
        title="Selected-profile identifiability diagnostics",
    )
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "fim_eigenvalue_spectra_and_conditioning.png")


def figure_aic_gic(rows):
    finite = [row for row in rows if math.isfinite(row["AIC"]) and math.isfinite(row["GIC"])]
    penalties = np.array([max(0.0, row["GIC"] - row["AIC"]) for row in finite])
    selected = np.array([row["Recommended"] for row in finite])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(
        [row["AIC"] for row in finite],
        [row["GIC"] for row in finite],
        c=np.where(selected, "#1b9e77", "#777777"),
        alpha=0.35,
        s=np.where(selected, 25, 8),
    )
    axes[0].set_xscale("symlog", linthresh=100)
    axes[0].set_yscale("symlog", linthresh=100)
    axes[0].set(xlabel="AIC", ylabel="GIC", title="Observed AIC-GIC relationship")
    clipped = np.log10(1.0 + penalties)
    axes[1].hist(clipped[~selected], bins=35, alpha=0.65, label="not selected", color="#7570b3")
    axes[1].hist(clipped[selected], bins=20, alpha=0.8, label="selected", color="#1b9e77")
    axes[1].set(
        xlabel=r"$\log_{10}(1 + \mathrm{GIC}-\mathrm{AIC})$",
        ylabel="Candidate fits",
        title="Measured geometric penalty",
    )
    axes[1].legend(frameon=False)
    save(fig, "base_model_selection_aic_vs_identifiability.png")


def figure_optimizer(clinical):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    labels, rates, means = [], [], []
    for stem, artifact in clinical.items():
        profiles = artifact["profiles"]
        labels.append(DISPLAY[stem])
        rates.append(100 * sum(profile["converged"] for profile in profiles) / len(profiles))
        means.append(artifact["timing"]["mean_ms_per_profile"])
    axes[0].bar(labels, rates, color="#1b9e77")
    axes[0].set_ylim(0, 105)
    axes[0].set(ylabel="Selected fits converged (%)", title="Natural-gradient fit completion")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(labels, means, color="#7570b3")
    axes[1].set_yscale("log")
    axes[1].set(
        ylabel="Mean exhaustive-search time/profile (ms)",
        title="Measured release-mode search cost",
    )
    axes[1].tick_params(axis="x", rotation=20)
    save(fig, "natural_gradient_vs_euclidean_ie_convergence.png")


def plot_profiles_grid(artifact, title, columns, name):
    profiles = artifact["profiles"]
    rows = math.ceil(len(profiles) / columns)
    colors = palette(profile["recommended_model"] for profile in profiles)
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 2.45 * rows), squeeze=False)
    for axis, profile in zip(axes.flat, profiles):
        color = colors[profile["recommended_model"]]
        axis.scatter(profile["obs_times"], profile["obs_concs"], s=15, color="black", zorder=3)
        axis.plot(profile["fitted_times"], profile["fitted_concs"], color=color, linewidth=1.5)
        axis.set_title(
            f"{profile['profile_id']}\n{model_label(profile['recommended_model'], 28)}",
            fontsize=8,
        )
        axis.tick_params(labelsize=7)
    for axis in axes.flat[len(profiles) :]:
        axis.axis("off")
    fig.suptitle(title, y=1.01, fontsize=13)
    fig.supxlabel("Time")
    fig.supylabel("Concentration")
    save(fig, name)


def figure_clinical_overlay(clinical):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for axis, stem in zip(axes, ("theoph", "indometh")):
        profile = clinical[stem]["profiles"][0]
        axis.scatter(profile["obs_times"], profile["obs_concs"], color="black", label="observed")
        times = np.asarray(profile["fitted_times"])
        selected = np.asarray(profile["fitted_concs"])
        lower = np.asarray(profile.get("fitted_mean_ci_lower", []))
        upper = np.asarray(profile.get("fitted_mean_ci_upper", []))
        runner_up = np.asarray(profile.get("runner_up_concs", []))
        if stem == "indometh":
            positive_curves = selected[selected > 0]
            if runner_up.size == times.size:
                positive_curves = np.concatenate((positive_curves, runner_up[runner_up > 0]))
            floor = positive_curves.min() * 0.5
            if lower.size == times.size:
                lower = np.maximum(lower, floor)
            axis.set_yscale("log")
        axis.plot(
            times,
            selected,
            color="#1b9e77",
            linewidth=2.2,
            label=f"selected fit (GIC {profile['gic']:.1f})",
        )
        if lower.size == times.size and upper.size == times.size:
            axis.fill_between(
                times,
                lower,
                upper,
                color="#1b9e77",
                alpha=0.2,
                label="95% FIM mean CI",
            )
        if runner_up.size == times.size:
            runner_label = "runner-up: " + model_label(
                profile.get("runner_up_model") or "unknown", 27
            )
            runner_gic = profile.get("runner_up_gic")
            if runner_gic is not None:
                runner_label += f" (GIC {runner_gic:.1f})"
            axis.plot(
                times,
                runner_up,
                color="#7570b3",
                linestyle="--",
                linewidth=1.7,
                label=runner_label,
            )
        axis.set(
            title=f"{DISPLAY[stem]} {profile['profile_id']}\n{model_label(profile['recommended_model'])}",
            xlabel="Time",
            ylabel="Concentration" + (" (log scale)" if stem == "indometh" else ""),
        )
        axis.legend(frameon=False, fontsize=8)
    save(fig, "theoph_and_indometh_fitted_base_models.png")


def figure_corpus():
    corpus = load_json("corpus_fim_evaluation_report.json")
    rows = corpus["mechanism_selection_matrix"]
    labels = [f"{row['absorption_mechanism']} / {row['disposition_geometry']}" for row in rows]
    dominant, proportions = [], []
    for row in rows:
        winner, count = max(row["selected_base_model_counts"], key=lambda pair: pair[1])
        dominant.append(model_label(winner, 26))
        proportions.append(100 * count / row["profile_count"])
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, 0.48 * len(rows))))
    axes[0].barh(y, proportions, color="#1b9e77")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    for index, text in enumerate(dominant):
        axes[0].text(1, index, text, va="center", fontsize=7)
    axes[0].set(xlabel="Dominant selection share (%)", title="Synthetic mechanism selections")
    axes[1].barh(y, [row["well_identified_pct"] for row in rows], color="#7570b3")
    axes[1].set_yticks(y, ["" for _ in y])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Well-identified selected fits (%)", title="FIM screening")
    save(fig, "corpus_mechanism_identification_matrix.png")


def figure_calibration():
    report = load_json("calibration_assessment.json")
    scenarios = report["scenarios"]
    labels = [row["scenario_name"].replace("_", " ") for row in scenarios]
    y = np.arange(len(scenarios))
    height = 0.24
    fig, axis = plt.subplots(figsize=(12, max(6, 0.48 * len(scenarios))))
    axis.barh(
        y - height,
        [row["base_model_identification_accuracy_pct"] for row in scenarios],
        height=height,
        label="exact structure",
        color="#1b9e77",
    )
    axis.barh(
        y,
        [row["ie_convergence_rate_pct"] for row in scenarios],
        height=height,
        label="IE convergence",
        color="#7570b3",
    )
    axis.barh(
        y + height,
        [row["crlb_coverage_95_pct"] for row in scenarios],
        height=height,
        label="95% CRLB coverage",
        color="#d95f02",
    )
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set(
        xlabel="Replications (%)",
        title=(
            f"Full-pool FIM calibration: {report['seed']} seed, "
            f"{scenarios[0]['replications']} replications/scenario"
        ),
    )
    axis.legend(frameon=False, ncol=3, loc="lower right")
    save(fig, "fim_calibration_scenario_performance.png")


def figure_feature_profiles(clinical):
    candidates = [profile for artifact in clinical.values() for profile in artifact["profiles"]]
    picked = []
    for selector in ("zero-order", "transit", "EHR"):
        profile = next((item for item in candidates if selector in item["recommended_model"]), None)
        if profile is not None:
            picked.append((selector, profile))
    fig, axes = plt.subplots(1, len(picked), figsize=(4.2 * len(picked), 3.8), squeeze=False)
    for axis, (selector, profile) in zip(axes.flat, picked):
        axis.scatter(profile["obs_times"], profile["obs_concs"], color="black", s=18)
        axis.plot(profile["fitted_times"], profile["fitted_concs"], color="#d95f02")
        axis.set(
            title=f"{selector}: {profile['profile_id']}\n{model_label(profile['recommended_model'])}",
            xlabel="Time",
            ylabel="Concentration",
        )
    save(fig, "mechanistic_feature_profiles_zero_order_double_peak_ehr.png")


def figure_warfarin(clinical):
    artifact = clinical["warfarin"]
    profiles = artifact["profiles"]
    colors = palette(profile["recommended_model"] for profile in profiles)
    ordered = sorted(profiles, key=lambda profile: profile["gic"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].scatter(
        range(len(ordered)),
        [profile["gic"] for profile in ordered],
        c=[colors[profile["recommended_model"]] for profile in ordered],
        s=28,
    )
    axes[0].set_yscale("symlog", linthresh=100)
    axes[0].set(
        xlabel="Profiles sorted by selected GIC",
        ylabel="Selected GIC",
        title="Warfarin individual selections",
    )
    labels = [DISPLAY[stem] for stem in DATASETS]
    times = [clinical[stem]["timing"]["mean_ms_per_profile"] for stem in DATASETS]
    axes[1].bar(labels, times, color="#7570b3")
    axes[1].set_yscale("log")
    axes[1].set(
        ylabel="Mean ms/profile",
        title=(
            f"{clinical['warfarin']['candidate_count']} oral / "
            f"{clinical['indometh']['candidate_count']} IV candidates"
        ),
    )
    axes[1].tick_params(axis="x", rotation=25)
    top = Counter(profile["recommended_model"] for profile in profiles).most_common(8)
    axes[2].barh(range(len(top)), [count for _, count in top], color="#1b9e77")
    axes[2].set_yticks(range(len(top)), [model_label(model, 30) for model, _ in top], fontsize=7)
    axes[2].invert_yaxis()
    axes[2].set(xlabel="Individual winner count", title="Warfarin model heterogeneity")
    save(fig, "warfarin_multiprofile_benchmark.png")


def figure_cohort_iiv(clinical):
    fig, axes = plt.subplots(len(DATASETS), 2, figsize=(14, 15))
    for row_index, stem in enumerate(DATASETS):
        report = clinical[stem]["cohort_recommendation"]
        support = report["candidate_support"][:5]
        axes[row_index, 0].barh(
            range(len(support)),
            [item["mean_delta_gic"] for item in support],
            color="#7570b3",
        )
        axes[row_index, 0].set_yticks(
            range(len(support)),
            [structure_label(item["structure"]) for item in support],
            fontsize=7,
        )
        axes[row_index, 0].invert_yaxis()
        axes[row_index, 0].set_xscale("symlog", linthresh=10)
        axes[row_index, 0].set_title(f"{DISPLAY[stem]}: coverage-qualified mean delta GIC")
        params = [
            item
            for item in report["cohort_parameters"]
            if item["subject_count"] > 0
            and item["iiv_cv_or_relative_spread_pct"] is not None
        ]
        if params:
            colors = ["#1b9e77" if item["iiv_recommended"] else "#bdbdbd" for item in params]
            axes[row_index, 1].barh(
                range(len(params)),
                [item["iiv_cv_or_relative_spread_pct"] for item in params],
                color=colors,
            )
            axes[row_index, 1].set_yticks(range(len(params)), [item["name"] for item in params])
            axes[row_index, 1].invert_yaxis()
        else:
            axes[row_index, 1].text(
                0.5, 0.5, "No parameter met reliable-fit screening", ha="center"
            )
        axes[row_index, 1].axvline(10, color="#d95f02", linestyle="--", linewidth=1)
        axes[row_index, 1].set_title("REML screening variability (green = gate passed)")
        if row_index == len(DATASETS) - 1:
            axes[row_index, 1].set_xlabel("CV / relative spread (%)")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.97, bottom=0.06, hspace=0.58, wspace=0.20)
    save(fig, "cohort_structure_and_iiv_screening.png", tight=False)


def figure_warfarin_lag():
    path = VAL / "warfarin_lag_two_compartment_analysis.csv"
    if not path.exists():
        return
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    fitted = [row for row in rows if row["LagTwoCompStatus"] == "fit"]
    versus_lag_one = [float(row["LagTwoMinusLagOneGic"]) for row in fitted]
    versus_winner = [float(row["LagTwoMinusWinnerGic"]) for row in fitted]
    fig, axis = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(fitted))
    axis.scatter(
        x,
        versus_lag_one,
        label="lag+2C minus lag+1C",
        color="#7570b3",
    )
    axis.scatter(
        x,
        versus_winner,
        label="lag+2C minus profile winner",
        color="#d95f02",
    )
    axis.set_yscale("symlog", linthresh=100)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(
        x,
        [row["Profile"].replace("warfarin-", "") for row in fitted],
        rotation=90,
        fontsize=7,
    )
    axis.set(
        xlabel="Warfarin profile",
        ylabel="Delta GIC (positive disfavors lag+2C)",
        title=(
            "Explicit lagged two-compartment check: "
            f"{sum(value < 0 for value in versus_lag_one)} beat lag+1C; "
            f"{sum(value < 0 for value in versus_winner)} win overall"
        ),
    )
    axis.legend(frameon=False)
    save(fig, "warfarin_lag_two_compartment_analysis.png")


def main():
    plt.style.use("seaborn-v0_8-whitegrid")
    clinical = clinical_artifacts()
    rows = read_comparison_rows()
    figure_conditioning(rows)
    figure_aic_gic(rows)
    figure_optimizer(clinical)
    figure_clinical_overlay(clinical)
    figure_corpus()
    figure_calibration()
    figure_feature_profiles(clinical)
    figure_warfarin(clinical)
    plot_profiles_grid(
        clinical["warfarin"],
        "Warfarin individual exhaustive-search fits",
        8,
        "warfarin_individual_profiles.png",
    )
    plot_profiles_grid(
        clinical["theoph"],
        "Theophylline individual exhaustive-search fits",
        4,
        "theoph_individual_profiles.png",
    )
    plot_profiles_grid(
        clinical["indometh"],
        "Indomethacin individual exhaustive-search fits",
        3,
        "indometh_individual_profiles.png",
    )
    plot_profiles_grid(
        clinical["cefamandole"],
        "Cefamandole individual exhaustive-search fits",
        3,
        "cefamandole_individual_profiles.png",
    )
    figure_cohort_iiv(clinical)
    figure_warfarin_lag()


if __name__ == "__main__":
    main()
