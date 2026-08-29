---
layout: default
title: "13. Cohort Morphometry & Geodesic Shape Manifolds"
description: "Model-free Bayesian profile reconstruction, continuous Riemannian geodesic flows, information-geometric MCMC, and feature attribution."
---

# 13. Cohort Morphometry & Geodesic Shape Manifolds (TNO-Morph)

`opnca` provides **Cohort Morphometry (`TNO-Morph`)**: a model-free, information-geometric framework that treats individual concentration-time profiles as **geodesic flows on the infinite-dimensional Riemannian manifold of positive exposure functions $\mathcal{M}$**.

Unlike naive local smoothers that flatten sharp absorption peaks or empirical splines that merely interpolate raw noise, TNO-Morph:
1. **Borrows Geometric Strength Across Cohorts**: Aggregates continuous peak curvatures $\kappa_{\max}$, secondary rebound humps, and TMDD log-inflection breaks into a continuous Fisher evidence map $E_{\text{cohort}}(t) \in [0, 1]$.
2. **Eliminates Asynchronous Timestamp Mismatch**: Employs a continuous Matérn-5/2 spatial covariance operator $\mathbf{K}_{\text{cohort}}(u, v)$ with tuneable correlation length scale $\rho$, allowing profiles with differing sample times ($t_{ik} \neq t_{jk}$) to borrow geometric support across continuous progress $u \in [0, 1]$.
3. **Smooth Functional MCMC**: Proposes smooth perturbations $\delta \mathbf{y} = \epsilon \mathbf{L}_{\text{cohort}} \mathbf{z}$ along manifold tangent spaces, yielding strictly smooth $C^1/C^2$ continuous curves, posterior uncertainty envelopes, and robust noise filtration. See `validation/ml/morphometry/README.md` for a synthetic-ground-truth coverage assessment of these envelopes — calibration is uneven, not uniformly good, though a round-2 structural fix measurably improved it (issue #31).

---

## 1. Information-Geometric Mathematical Formulation

```mermaid
flowchart TD
    subgraph RawBatch["Whole Study Batch [N Profiles, Asynchronous Times]"]
        Obs["(t_ik, c_ik), Doses, LLOQ, Missing/BLQ Masks"]
    end

    subgraph ManifoldGeometry["1. Cohort Geodesic Exposure Manifold M"]
        FisherMap["Continuous Feature Evidence Map E_cohort(t) in [0, 1]"]
        MaternKernel["Continuous Geodesic Covariance K_cohort(u, v) with Length Scale ρ"]
    end

    subgraph GeodesicMCMC["2. Smooth Riemannian Functional MCMC"]
        BiharmonicEnergy["Curvature Prior: -0.5 * ∫ λ_eff(t) * (d² ln C / dt²)² dt"]
        CholeskyStep["Smooth Proposals: δy = ε * Chol(K_cohort) * z, z ~ N(0, I)"]
        Likelihood["Data Likelihood with Tobit BLQ Barrier"]
    end

    subgraph ContinuousOutput["3. Dense Trajectories & Model-Assisted NCA"]
        DenseCurves["Dense 100-Point Continuous Trajectories f̄_i(t) in C²"]
        PosteriorRibbons["95% Posterior Credible Envelopes"]
        ExactNCA["TensorEngine Exact Model-Assisted NCA Parameters"]
    end

    Obs --> ManifoldGeometry
    ManifoldGeometry --> GeodesicMCMC
    Obs --> GeodesicMCMC
    GeodesicMCMC --> ContinuousOutput
```

### Energy Balance: Likelihood vs. Curvature Prior
For each profile, the Bayesian log-posterior energy is:
$$
\ln p(\mathbf{c}_i \mid \mathbf{c}_{i, \text{obs}}, \text{Cohort}) = \underbrace{\sum_{k \in \text{Observed}} -\frac{(\ln c_{ik} - \ln \hat{c}_{ik})^2}{2\sigma_{\text{assay}}^2} + \sum_{k \in \text{BLQ}} \ln \Phi\left(\frac{\ln \text{LLOQ} - \ln \hat{c}_{ik}}{\sigma_{\text{assay}}}\right)}_{\text{Data Likelihood}} \underbrace{-\frac{1}{2} \int_{t_0}^{t_{\text{last}}} \lambda_{\text{eff}}(t) \left(\frac{d^2 \ln \hat{c}_i}{dt^2}\right)^2 dt}_{\text{Cohort-Conditioned Smoothness Prior}}
$$
where, as of issue #31's round-2 calibration fix:
$$
E_{\text{final}}(t) = \max\left(E_{\text{cohort}}(t), E_{\text{self}}(t)\right), \qquad
g(t) = \frac{1}{1 + \exp\left(-\left(E_{\text{final}}(t) - \theta\right) / w\right)}, \qquad
\lambda_{\text{eff}}(t) = \lambda_0 \cdot s(\sigma_{\text{assay}}) \cdot \left(1.0 - \alpha_{\text{relax}} \cdot g(t)\right)
$$
- $E_{\text{self}}(t)$ is a *per-subject* evidence signal (a Gaussian-kernel density over this subject's own detected feature times, independent of the cohort), blended with the pooled cohort map via `max` so a real, idiosyncratic peak that the rest of a heterogeneous cohort doesn't share is still recognized and relaxed against.
- $g(t)$ is a smooth logistic "confirmation" gate centered at the confirmation threshold $\theta$ (`--cohort-evidence-threshold`, default 0.20) with a small fixed width $w$ — not a hard cutoff (a literal discontinuity in the target density at $\theta$ would hurt Metropolis mixing); $g(t) = 0.5$ exactly at $E_{\text{final}}(t) = \theta$, approaching 0/1 away from it.
- $s(\sigma_{\text{assay}})$ scales the prior's overall strength inversely with assay-noise precision (relative to a reference $\sigma_{\text{assay}} = 0.10$, where $s = 1$), bounded to $[0.25, 4.0]$ — so the curvature prior doesn't fight real curvature (e.g. at $T_{\max}$) just as hard when the data are genuinely less informative.
- At isolated single-point assay spikes ($E_{\text{final}}(t) \approx 0$), the prior curvature penalty heavily penalizes the kink, smoothing through the noise — moderated by $s(\sigma_{\text{assay}})$ under high assay noise.

---

## 2. CLI Usage (`opnca morph` / `opnca morphometry`)

Run cohort morphometry over any study dataset from the command line:

```bash
opnca morph \
  --input data/theoph.csv \
  --output-dir results/theoph_morph \
  --base-smoothing-penalty 16.0 \
  --correlation-length-scale 0.20 \
  --prior-smoothing-scale 0.10 \
  --mcmc-step-size 0.12 \
  --mcmc-draws 20 \
  --assay-cv 0.10 \
  --dense-points 100
```

### Generated Output Files
1. **`morphometry_exposures.csv`**: Contains observed vs. reconstructed NCA parameters ($C_{\max}, T_{\max}, \text{AUC}_{\text{last}}, \lambda_z, t_{1/2}, \text{AUC}_{\infty}, \text{CL}/F, V_z/F$) with 95% credible intervals and reconstruction ratios. See `validation/ml/morphometry/README.md` for a coverage assessment of these intervals — calibration is uneven, not uniformly good.
2. **`morphometry_curves.csv`**: Contains dense 100-point continuous trajectories per profile (`reconstructed_mean`, `reconstructed_interval_lower`, `reconstructed_interval_upper`, `log_residual`, `contamination_probability`).
3. **`morphometry_attributions.json`**: Detailed geometric feature detection report (interpolated true $T_{\max}^*$, peak dimensionless curvature $\kappa_{\max}$, transit lag, plateau detection, and rejected spikes).

### Tuning Parameters Reference

| CLI Flag | Default | Description |
|---|:---:|---|
| `--base-smoothing-penalty` | `16.0` | Base curvature smoothness penalty $\lambda_0$. Higher values increase denoising strength. |
| `--cohort-feature-relaxation`| `0.85` | Relaxation factor $\alpha_{\text{relax}}$ reducing smoothing near cohort-supported features. |
| `--correlation-length-scale` | `0.20` | Matérn-5/2 spatial correlation length $\rho$ spanning continuous domain progress $[0, 1]$. |
| `--prior-smoothing-scale` | `0.10` | Functional proposal variance scale along manifold tangent spaces. |
| `--mcmc-step-size` | `0.12` | MCMC random-walk step scale $\epsilon$. |
| `--mcmc-draws` | `20` | Number of MCMC posterior shape draws retained. |
| `--assay-cv` | `0.10` | Expected analytical assay coefficient of variation (e.g. 10%). Also scales the curvature prior's strength $s(\sigma_{\text{assay}})$ (relative to this same default as the reference level). |
| `--spike-z-threshold` | `3.5` | Outlier z-score threshold for isolated spike rejection. |
| `--cohort-evidence-threshold` | `0.20` | Midpoint $\theta$ of the smooth confirmation gate $g(t)$ — not a hard cutoff (see the energy-balance formula above). |
| `--blq-penalty-weight` | `1.0` | One-sided Tobit barrier weight for BLQ observations. |
| `--dense-points` | `100` | Number of query points per profile for dense continuous trajectories. |

**What "smoother" actually looks like**: `--base-smoothing-penalty` ($\lambda_0$) is the
primary knob — the default (16.0) already fits fairly tight to the data; raising it
trades that tightness for a visibly rounder, less jagged curve, most noticeably right
where the data has real curvature (a sharp peak or an early rapid decline). Rather than
describe this in the abstract, `validation/ml/morphometry/*_morphometry_observed_vs_clean.png`
(and the semi-log `*_observed_vs_clean_log.png` variants) overlay the default
reconstruction against a 10x-higher-penalty ("smoother") reconstruction on the same real
public datasets, so you can see the actual effect before choosing a value for your own
data — regenerate them with `cargo run -p opnca-ml --example evaluate_morphometry_datasets
--release` followed by `Rscript scripts/generate_morphometry_artifacts.R`.

That 10x multiplier was chosen empirically, not derived, by trying several values on
Theophylline: 3x was barely visible (the likelihood at the default 10% assay CV still
dominates the fit), 30x started producing overshoot artifacts (an exaggerated, shifted
peak in a few profiles, rather than a rounder one), and 10x gave a clearly visible,
undistorted rounding. Raising `--assay-cv` instead was also tried, since it weakens the
likelihood's pull on the fit more sharply than `--base-smoothing-penalty` raises the
prior — but past roughly 3x the default it produced wide, noisy credible-interval
ribbons with spurious secondary bumps (an artifact of summarizing much more
loosely-constrained individual draws pointwise), not a cleanly smoother curve, so it
isn't used for this comparison. The visible effect size also genuinely varies by
dataset: it's clear on the smaller cohorts (Theophylline, Cefamandole, Indomethacin,
Warfarin) but stays subtle on Mavoglurant (N=198) even at 10x, because that cohort's
dense evidence coverage keeps the confirmation gate ($g(t)$ above) saturated near 1
almost everywhere, capping how far the smoothing-penalty change can move the curve
regardless of its magnitude.

---

## 3. R Package Usage (`opnca_morphometry()`)

The R package exposes `opnca_morphometry()` with tidy data frame outputs and complete parameter tuning:

```r
library(opnca)
library(ggplot2)

# Load PK dataset
data(Theoph)
names(Theoph) <- c("USUBJID", "W", "DOSE", "ACTUAL_TIME", "CONC")
Theoph$ROUTE <- "extravascular"

# Execute Cohort Morphometry
fit <- opnca_morphometry(
  Theoph,
  base_smoothing_penalty = 12.0,
  correlation_length_scale = 0.20,
  mcmc_draws = 20L,
  dense_points = 100L
)

# Inspect results
print(fit)
exposures_df <- fit$exposures
curves_df <- fit$curves
attributions_df <- fit$attributions

# Plot continuous trajectories with 95% credible ribbons and observed points
ggplot(curves_df, aes(x = actual_time)) +
  geom_ribbon(
    aes(ymin = reconstructed_interval_lower, ymax = reconstructed_interval_upper),
    fill = "#B2182B", alpha = 0.20
  ) +
  geom_line(aes(y = reconstructed_mean), colour = "#B2182B", linewidth = 0.85) +
  geom_point(
    data = subset(curves_df, !is.na(observed_concentration)),
    aes(y = observed_concentration), colour = "#2166AC", size = 1.8
  ) +
  facet_wrap(~subject, scales = "free_y") +
  theme_bw() +
  labs(
    title = "Theophylline: Cohort Morphometry & Geodesic Manifold Reconstruction",
    x = "Time (h)", y = "Concentration (mg/L)"
  )
```

---

## 4. Interpreting Complex Curvature in Multi-Phasic PK Drugs

In clinical PK datasets with complex disposition (such as enterohepatic recirculation, delayed or multi-depot absorption, and high inter-individual clearance variability), certain profiles display multi-modal or undulating curvature.

While these trajectories visually resemble flexible splines, they are **not empirical smoothers**:
1. **Geodesic Flow on the Pharmacokinetic Manifold $\mathcal{M}$**: Trajectories represent geodesic flows conditioned on the whole study cohort.
2. **Evidence-Conditioned Relaxation**: Where the cohort feature map $E_{\text{cohort}}(t)$ detects shared disposition shoulders or absorption delays, the curvature penalty $\lambda_{\text{eff}}(t)$ relaxes, allowing the curve to capture authentic biological kinetics rather than forcing the data into an over-simplified 1-compartment model.
3. **Assay Noise Rejection**: Isolated single-point spikes unsupported across the cohort are penalized and smoothed out.
4. **Physiological Asymptotes**: All trajectories are anchored to each individual's true terminal elimination rate $\lambda_{z,i}$, ensuring scientifically valid clearance and half-life estimates.
