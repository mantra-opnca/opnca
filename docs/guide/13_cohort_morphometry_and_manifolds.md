---
layout: default
title: "13. Cohort Morphometry & Geodesic Shape Manifolds"
description: "Model-free Bayesian profile reconstruction, continuous Riemannian geodesic flows, information-geometric MCMC, and feature attribution."
parent: "User Guide"
nav_order: 13
---

# 13. Cohort Morphometry & Geodesic Shape Manifolds (TNO-Morph)

`opnca` includes an experimental cohort morphometry module (`TNO-Morph`), which
models concentration-time profiles with cohort-informed smooth functions and geometric
diagnostics. It is separate from the production NCA engine.

The implementation combines three components:
1. Geometric support is shared across the cohort by aggregating continuous peak curvatures $\kappa_{\max}$, secondary rebound humps, and TMDD log-inflection breaks into a continuous Fisher evidence map $E_{\text{cohort}}(t) \in [0, 1]$.
2. A continuous Matérn-5/2 spatial covariance operator $\mathbf{K}\_{\text{cohort}}(u, v)$ with a tuneable correlation length scale $\rho$ lets profiles with differing sample times ($t\_{ik} \neq t_{jk}$) borrow geometric support across continuous progress $u \in [0, 1]$, so that sampling schedules do not need to match.
3. A smooth functional MCMC proposes correlated perturbations $\delta \mathbf{y} = \epsilon \mathbf{L}_{\text{cohort}} \mathbf{z}$ and reports posterior trajectory intervals. The synthetic-ground-truth assessment in `validation/ml/morphometry/README.md` shows uneven coverage, especially for peak time, so these intervals should not be described as uniformly calibrated.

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
where the implementation uses:
$$
E_{\text{final}}(t) = \max\left(E_{\text{cohort}}(t), E_{\text{self}}(t)\right), \qquad
g(t) = \frac{1}{1 + \exp\left(-\left(E_{\text{final}}(t) - \theta\right) / w\right)}, \qquad
\lambda_{\text{eff}}(t) = \lambda_0 \cdot s(\sigma_{\text{assay}}) \cdot \left(1.0 - \alpha_{\text{relax}} \cdot g(t)\right)
$$
- $E_{\text{self}}(t)$ is a per-subject evidence signal (a Gaussian-kernel density over the subject's own detected feature times, independent of the cohort), blended with the pooled cohort map via `max` so that a real, idiosyncratic peak that the rest of a heterogeneous cohort does not share is still recognized and relaxed against.
- $g(t)$ is a smooth logistic confirmation gate centered at the threshold $\theta$ (`--cohort-evidence-threshold`, default 0.20) with a small fixed width $w$; a hard cutoff is avoided because a discontinuity in the target density at $\theta$ would hurt Metropolis mixing. The gate equals 0.5 at $E_{\text{final}}(t) = \theta$ and approaches 0 or 1 away from it.
- $s(\sigma_{\text{assay}})$ scales the overall strength of the prior inversely with assay-noise precision (relative to a reference $\sigma_{\text{assay}} = 0.10$, where $s = 1$) and is bounded to $[0.25, 4.0]$, so that the curvature prior resists real curvature (e.g. at $T_{\max}$) less strongly when the data are less informative.
- At isolated single-point assay spikes ($E_{\text{final}}(t) \approx 0$), the curvature penalty strongly penalizes the kink and smooths through the noise, moderated by $s(\sigma_{\text{assay}})$ under high assay noise.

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
1. `morphometry_exposures.csv`: Contains observed vs. reconstructed NCA parameters ($C_{\max}, T_{\max}, \text{AUC}\_{\text{last}}, \lambda_z, t\_{1/2}, \text{AUC}_{\infty}, \text{CL}/F, V_z/F$) with 95% credible intervals and reconstruction ratios. See `validation/ml/morphometry/README.md` for a coverage assessment of these intervals, which is uneven across parameters.
2. `morphometry_curves.csv`: Contains dense 100-point continuous trajectories per profile (`reconstructed_mean`, `reconstructed_interval_lower`, `reconstructed_interval_upper`, `log_residual`, `contamination_probability`).
3. `morphometry_attributions.json`: Contains the geometric feature detection report (interpolated true $T_{\max}^*$, peak dimensionless curvature $\kappa_{\max}$, transit lag, plateau detection, and rejected spikes).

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
| `--cohort-evidence-threshold` | `0.20` | Midpoint $\theta$ of the smooth confirmation gate $g(t)$ (a gradual transition; see the energy-balance formula above). |
| `--blq-penalty-weight` | `1.0` | One-sided Tobit barrier weight for BLQ observations. |
| `--dense-points` | `100` | Number of query points per profile for dense continuous trajectories. |

The parameter `--base-smoothing-penalty` ($\lambda_0$) is the main control on smoothness.
The default (16.0) fits fairly closely to the data, and raising it generally trades that
closeness for a rounder, less jagged curve, most noticeably where the data have real
curvature (a sharp peak or an early rapid decline). The plots
`validation/ml/morphometry/*_morphometry_observed_vs_clean.png` (and the semi-log
`*_observed_vs_clean_log.png` variants) overlay the default reconstruction on a
reconstruction with a 10-fold higher penalty for the same public datasets, so that the
effect can be inspected before a value is chosen for other data. They can be regenerated
with `cargo run -p opnca-ml --example evaluate_morphometry_datasets --release` followed
by `Rscript scripts/generate_morphometry_artifacts.R`.

The 10-fold multiplier was chosen empirically on Theophylline. A 3-fold increase was
barely visible because the likelihood at the default 10% assay CV still dominates the
fit, a 30-fold increase produced overshoot artifacts (an exaggerated, shifted peak in a
few profiles), and a 10-fold increase gave a visible rounding without distortion.
Raising `--assay-cv` instead weakens the pull of the likelihood on the fit, but beyond
roughly 3 times the default it produced wide, noisy credible-interval ribbons with
spurious secondary bumps, since pointwise summaries of loosely constrained draws are
noisy, and it is therefore not used for this comparison. The visible effect also varies
by dataset: it is clear for the smaller cohorts (Theophylline, Cefamandole,
Indomethacin, Warfarin) but remains subtle for Mavoglurant (N = 198) even at 10-fold,
because the dense evidence coverage of that cohort keeps the confirmation gate $g(t)$
near 1 almost everywhere, which limits how far a change in the smoothing penalty can
move the curve.

---

## 3. R Package Usage (`opnca_morphometry()`)

The R package exposes `opnca_morphometry()`, which returns tidy data frames and accepts the tuning parameters as arguments:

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

Although these trajectories visually resemble flexible splines, they are conditioned on the whole study cohort and are not fitted as purely empirical smoothers:
1. Trajectories represent geodesic flows on the pharmacokinetic manifold $\mathcal{M}$.
2. Where the cohort feature map $E_{\text{cohort}}(t)$ detects shared disposition shoulders or absorption delays, the curvature penalty $\lambda_{\text{eff}}(t)$ relaxes, which lets the curve follow the observed kinetics instead of forcing the data into an over-simplified 1-compartment model.
3. Isolated single-point spikes that the cohort does not support are penalized and smoothed out.
4. All trajectories are anchored to each individual's terminal elimination rate $\lambda_{z,i}$, which is expected to keep the derived clearance and half-life estimates consistent with the observed terminal phase.
