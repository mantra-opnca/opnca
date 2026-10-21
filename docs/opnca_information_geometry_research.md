---
layout: default
title: "Information Geometry & Manifolds"
description: "Differential geometry and Riemannian optimization research for smooth NCA estimand submanifolds."
parent: "Specifications & Theory"
nav_order: 3
---

# Differential geometry and Riemannian optimization research

This companion report documents experimental modules in `opnca-ml`. They are outside
the production NCA engine and should be evaluated through their specific tests,
benchmarks, and calibration reports.

---

## Executive Summary

Selected smooth NCA estimands have analytical derivatives with respect to
concentrations, sampling schedules, or structural parameters. Selection boundaries,
ties, clipping, and other nonsmooth events still require explicit treatment.

However, optimizing across these spaces in continuous domain workflows faces fundamental geometric bottlenecks when treated with naive Euclidean gradient descent:
1. **The Sampling Simplex Geometry**: The space of valid sampling schedules $\Omega = \{ \mathbf{t} \in \mathbb{R}^K \mid 0 = t_0 < t_1 < \dots < t_K < t_{K+1} = \tau \}$ is a bounded, open convex simplex. Euclidean steps frequently cause point collisions ($t_k \approx t_{k+1}$) or boundary violations requiring ad-hoc clipping heuristics.
2. **Ill-Conditioned Parameter Scales**: Pharmacokinetic parameters span disparate physical scales ($V \sim 10^3\text{--}10^5\text{ mL}$ vs $k_a \sim 0.1\text{--}1.0\text{ h}^{-1}$), causing Euclidean steepest descent to oscillate with extreme condition numbers.
3. **Statistical Manifold Curvature**: Asymptotic normality and delta-method approximations in NCA and bioequivalence (TOST) break down when the expectation manifold possesses severe intrinsic non-linear curvature.

This report covers four implemented research areas:
- **Riemannian Simplex Optimization**: A log-barrier Hessian metric with an $O(K)$ Thomas-algorithm solve. A development-machine benchmark found the solve faster than a full dense inversion of the same tridiagonal matrix (an algorithm effect any implementation can use; 218x against a dense elimination solve and 865x against a full inversion at $K=128$ on a cloud virtual machine, see the table below) for this solve alone.
- **Information Geometry & Natural Gradients**: Fisher Information Matrix (FIM) metric tensors on compartmental PK manifolds providing scale-invariant parameter optimization.
- **Bates-Watts Intrinsic Curvature Diagnostics**: Tangent/normal acceleration decomposition on the expectation surface.
- **Amari $\alpha$-Connection Dualism**: Unification of linear trapezoidal ($\alpha = 1$), log-trapezoidal ($\alpha = -1$), and self-dual Fisher-Rao ($\alpha = 0$) exposure operators.

---

## 1. Riemannian Optimization on the Sampling Simplex

### 1.1 The Barrier Hessian Metric

Let the interior of the ordered sampling schedule space be:
$$ \Omega = \{ \mathbf{t} = (t_1, \dots, t_d) \in \mathbb{R}^d \mid t_0 < t_1 < \dots < t_d < t_{d+1} \} $$
where $t_0 = t_{\min}$ (e.g., $0.0$) and $t_{d+1} = t_{\max}$ (e.g., dosing interval $\tau$).

Define the log-barrier potential $\psi: \Omega \to \mathbb{R}$:
$$ \psi(\mathbf{t}) = -\sum_{i=0}^d \ln(t_{i+1} - t_i) $$

The Riemannian metric tensor $g(\mathbf{t}) = \nabla^2 \psi(\mathbf{t})$ induced by the Hessian of the barrier potential is:
$$ g_{ii}(\mathbf{t}) = \frac{1}{(t_i - t_{i-1})^2} + \frac{1}{(t_{i+1} - t_i)^2} \quad (i = 1, \dots, d) $$
$$ g_{i, i+1}(\mathbf{t}) = g_{i+1, i}(\mathbf{t}) = -\frac{1}{(t_{i+1} - t_i)^2} \quad (i = 1, \dots, d-1) $$
$$ g_{ij}(\mathbf{t}) = 0 \quad \text{for } |i - j| > 1 $$

### 1.2 Infinite Geodesic Boundary Distance

As any two consecutive sampling points approach each other ($t_{i+1} - t_i = \epsilon \to 0$), the metric element diverges as $g_{ii} \sim \epsilon^{-2}$.
The geodesic distance $d_g(\mathbf{t}, \partial \Omega)$ to the simplex boundary satisfies:
$$ d_g(\mathbf{t}, \partial \Omega) \ge \int_0^\epsilon \sqrt{g_{ii}} dt \sim \int_0^\epsilon \frac{1}{t} dt = \infty $$
Therefore, the idealized metric places the simplex boundary at infinite Riemannian
distance. The implemented discrete optimizer still checks ordering and numerical
validity; finite-precision steps should not be assumed safe solely from the continuous
argument.

### 1.3 Exact $O(K)$ Tridiagonal Thomas Metric Inversion

Because $g(\mathbf{t})$ is strictly tridiagonal and diagonally dominant, solving for the Riemannian natural gradient direction $\mathbf{v} = g^{-1}(\mathbf{t}) \nabla \mathcal{L}(\mathbf{t})$ reduces to a tridiagonal linear system:
$$ g(\mathbf{t}) \mathbf{v} = \nabla \mathcal{L}(\mathbf{t}) $$
Using the Thomas algorithm, this tridiagonal system requires $O(d)$ arithmetic rather
than the $O(d^3)$ work of a generic dense inversion. Allocation behavior depends on
the calling path and is measured separately.

#### Benchmark Scaling ($O(K)$ Thomas vs $O(K^3)$ dense solve and dense inversion):

The speedups are an algorithm effect (exploiting the tridiagonal structure), not a tensor-execution effect, and are largest against the weakest baseline, a full inverse where only a solve is needed. Re-run on a quiet cloud virtual machine (c3-standard-4, one thread) after the audit of issue #65:

| Schedule Size ($K$) | Dense inversion | Dense elimination solve ($O(K^3)$) | Thomas Algorithm Solve ($O(K)$) | Thomas vs solve | Thomas vs inversion |
|:---|---:|---:|---:|---:|---:|
| $K = 8$ | 653 ns | 273 ns | 236 ns | 1.2x | 2.8x |
| $K = 16$ | 4.60 µs | 1.42 µs | 396 ns | 3.6x | 11.6x |
| $K = 32$ | 33.8 µs | 9.00 µs | 687 ns | 13x | 49x |
| $K = 64$ | 258 µs | 66.6 µs | 1.22 µs | 54x | 210x |
| $K = 128$ | 1.99 ms | 503 µs | 2.30 µs | 218x | 865x |

---

## 2. Information Geometry & Natural Gradients for PK Fitting

### 2.1 The Statistical PK Manifold

Let $\boldsymbol{\theta}$ be the parameter vector of a compositional structural PK model (route, oral input when applicable, one to three disposition compartments, linear or Michaelis-Menten elimination, and optional mass-balanced EHR). Positive parameters use log coordinates and fractions use logit coordinates. The default observation likelihood is lognormal; zero/BLQ rows contribute a left-censored lognormal log-CDF term at a supplied LLOQ or a recorded half-minimum-positive fallback. Additive, proportional, and combined normal likelihoods remain explicit alternatives.

The local FIM is
$$ g_{ij}(\boldsymbol{\theta}) = \sum_{k=1}^K w_k \frac{\partial \mu(t_k;\boldsymbol{\theta})}{\partial \theta_i} \frac{\partial \mu(t_k;\boldsymbol{\theta})}{\partial \theta_j}, $$
with $w_k=1/(\sigma_{\log}^2\mu_k^2)$ for an uncensored lognormal row. Censored rows use the local stable log-CDF score; heteroscedastic normal alternatives include the variance-derivative information term. Residual scales are configured rather than jointly estimated in this screening API.

### 2.2 Natural Gradient Flow and Scale Invariance

The natural gradient on $(\Theta, g_{\text{FIM}})$ is:
$$ \tilde{\nabla} \mathcal{L}(\boldsymbol{\theta}) = g_{\text{FIM}}^{-1}(\boldsymbol{\theta}) \nabla \mathcal{L}(\boldsymbol{\theta}) $$

**Theorem (Scale & Diffeomorphism Invariance)**:  
Under any invertible linear reparameterization $\tilde{\boldsymbol{\theta}} = D \boldsymbol{\theta}$ where $D = \text{diag}(s_1, \dots, s_P)$ (such as changing volume units from liters to milliliters, $V \to 1000 \cdot V$), the Euclidean gradient and FIM transform contravariantly and covariantly:
$$ \nabla_{\tilde{\boldsymbol{\theta}}} \mathcal{L} = D^{-1} \nabla_{\boldsymbol{\theta}} \mathcal{L}, \qquad \tilde{g}_{\text{FIM}} = D^{-1} g_{\text{FIM}} D^{-1} $$
Consequently, the natural gradient step in the transformed coordinates is:
$$ \tilde{g}_{\text{FIM}}^{-1} \nabla_{\tilde{\boldsymbol{\theta}}} \mathcal{L} = (D g_{\text{FIM}}^{-1} D) (D^{-1} \nabla_{\boldsymbol{\theta}} \mathcal{L}) = D \left( g_{\text{FIM}}^{-1} \nabla_{\boldsymbol{\theta}} \mathcal{L} \right) $$
The exact natural-gradient vector transforms consistently under this reparameterization,
so the update has the expected scale/diffeomorphism behavior. This improves numerical
scaling but does not guarantee a well-conditioned FIM or faster convergence for every
model and sampling schedule; those properties remain empirical diagnostics.

---

## 3. Bates-Watts Intrinsic Curvature Diagnostics

### 3.1 Tangent and Normal Decomposition of Acceleration

Consider the expectation surface $S = \{ \boldsymbol{\mu}(\boldsymbol{\theta}) \in \mathbb{R}^K \mid \boldsymbol{\theta} \in \Theta \}$.
- The tangent space $T_{\boldsymbol{\mu}} S$ is spanned by the $P$ columns of the Jacobian $J = \left[ \frac{\partial \mu(t_k)}{\partial \theta_i} \right] \in \mathbb{R}^{K \times P}$.
- The orthogonal projection matrix onto the tangent space is $P_T = J (J^T J)^{-1} J^T \in \mathbb{R}^{K \times K}$.
- The normal projection matrix is $P_N = I_K - P_T$.

The second derivative acceleration tensor $H_{kij} = \frac{\partial^2 \mu(t_k)}{\partial \theta_i \partial \theta_j}$ in any direction $\mathbf{u} \in \mathbb{R}^P$ produces total acceleration:
$$ \mathbf{a}(\mathbf{u}) = \sum_{i, j} u_i u_j H_{\cdot ij} \in \mathbb{R}^K $$
This decomposes uniquely into:
1. **Parameter-effects acceleration** (tangential): $\mathbf{a}^\parallel(\mathbf{u}) = P_T \mathbf{a}(\mathbf{u})$
2. **Intrinsic acceleration** (normal): $\mathbf{a}^\perp(\mathbf{u}) = P_N \mathbf{a}(\mathbf{u})$

### 3.2 Relative Curvature Measures & Validity Thresholds

Following Bates & Watts (1980), for residual variance $s^2$, the relative intrinsic and parameter-effects curvatures are:
$$ \gamma_u^{\text{int}} = \frac{\| \mathbf{a}^\perp(\mathbf{u}) \|_2}{\mathbf{u}^T (J^T J) \mathbf{u}} \sqrt{P s^2}, \qquad \gamma_u^{\text{param}} = \frac{\| \mathbf{a}^\parallel(\mathbf{u}) \|_2}{\mathbf{u}^T (J^T J) \mathbf{u}} \sqrt{P s^2} $$
Maximizing over the unit sphere $S^{P-1}$ yields the global diagnostics $\Gamma^{\text{int}}$ and $\Gamma^{\text{param}}$.

The implementation reports a configurable curvature threshold (0.3 by default) as a
screening diagnostic. Values below the threshold do not prove the validity of every
Wald, delta-method, or TOST interval; values above it indicate that nonlinear behavior
deserves further assessment with methods appropriate to the fitted model.

---

## 4. Dualistic Geometric Framing of Linear/Log Trapezoidal Integration

### 4.1 Amari's $\alpha$-Geodesic Exposure Integration

In information geometry (Amari, 2016), the 1-dimensional manifold of positive concentration values $\mathbb{R}_{>0}$ possesses a family of dual affine connections $\nabla^{(\alpha)}$ parameterized by $\alpha \in \mathbb{R}$.

The $\alpha$-geodesic curve $\gamma_\alpha(s)$ connecting $C_1$ ($s=0$) and $C_2$ ($s=1$) over time interval $[t_1, t_2]$ is given by:
$$ \gamma_\alpha(s) = \left( (1-s) C_1^{\frac{1-\alpha}{2}} + s C_2^{\frac{1-\alpha}{2}} \right)^{\frac{2}{1-\alpha}} $$

Integrating $\gamma_\alpha(s)$ over $s \in [0, 1]$ yields the exact $\alpha$-geodesic mean concentration $\bar{C}_\alpha$:
- **$\alpha = 1$ (Flat Euclidean connection $\nabla^{(e)}$)**:
  $$ \bar{C}_1 = \frac{C_1 + C_2}{2} \implies \text{Linear Trapezoidal AUC} $$
- **$\alpha = -1$ (Flat Log-affine connection $\nabla^{(m)}$)**:
  $$ \bar{C}_{-1} = \frac{C_2 - C_1}{\ln(C_2 / C_1)} \implies \text{Log-Linear Trapezoidal AUC} $$
- **$\alpha = 0$ (Fisher-Rao self-dual Levi-Civita connection $\nabla^{(0)}$)**:
  $$ \bar{C}_0 = \frac{C_1 + \sqrt{C_1 C_2} + C_2}{3} \implies \text{Fisher-Rao Geodesic AUC} $$

### 4.2 Stable Taylor Series and Analytical Jacobians

Near equal concentrations ($|C_2 - C_1| / C_1 = \delta < 10^{-5}$), catastrophic subtractive cancellation is prevented via the Taylor expansion:
$$ \bar{C}_\alpha = C_1 \left( 1 + \frac{1}{2}\delta + \frac{1-\alpha}{12}\delta^2 - \frac{1-\alpha}{24}\delta^3 + O(\delta^4) \right) $$

Analytical partial derivatives $\frac{\partial \bar{C}\_\alpha}{\partial C_1}, \frac{\partial \bar{C}\_\alpha}{\partial C_2}$ provide closed-form sensitivities away from nonsmooth policy events; stable limiting branches handle near-equal positive concentrations.

---

## 5. Summary of Implemented Components

1. **`opnca-ml::geometry::simplex_manifold`**:
   - `SamplingSimplexManifold`: Hessian barrier metric and $O(K)$ Thomas solver.
   - `optimize_sampling_design_riemannian`: Boundary-confined Riemannian gradient descent.
   - `optimize_sampling_design_diffeomorphic`: Unconstrained log-gap optimization chart.
2. **`opnca-ml::geometry::natural_gradient`**:
   - `ModelStructure` / `PkManifoldModel`: compositional IV-bolus, fixed-infusion, and oral models; 1–3 disposition compartments; the full oral-input taxonomy including fixed 1–4-stage and Savic continuous-`NN`/`MTT` gamma transit; linear/MM elimination; optional mass-balanced EHR.
   - `evaluate_fisher_information_matrix`: Additive, proportional, and combined FIM.
   - `compute_natural_gradient`: natural-gradient solver used in log/logit coordinates.
   - `identify_base_model` / `identify_cohort_base_model`: exhaustive individual search plus coverage-aware shared-structure and REML IIV screening.
3. **`opnca-ml::geometry::curvature`**:
   - `evaluate_bates_watts_curvature`: Expectation surface intrinsic and parameter-effects curvature.
   - `BatesWattsDiagnostics`: $\Gamma^{\text{int}} \le 0.3$ linear validity threshold.
4. **`opnca-ml::geometry::alpha_connections`**:
   - `alpha_geodesic_mean`: Unified $\alpha$-geodesic integration ($\alpha \in [-1, 1]$).
   - `evaluate_alpha_auc_and_sensitivity`: Analytical Jacobians w.r.t concentrations and sampling times.
5. **Testing & Benchmarks**:
   - Validation suites: `crates/opnca-ml/tests/information_geometry.rs` and `crates/opnca-ml/tests/fim_analysis.rs`.
   - Criterion benchmarks: `benches/information_geometry.rs` (3 benchmark groups).

---

## References

1. Amari, S. (2016). *Information Geometry and Its Applications*. Applied Mathematical Sciences, Springer.
2. Absil, P.-A., Mahony, R., & Sepulchre, R. (2008). *Optimization Algorithms on Matrix Manifolds*. Princeton University Press.
3. Bates, D. M., & Watts, D. G. (1980). Relative curvature measures of nonlinearity. *Journal of the Royal Statistical Society: Series B (Methodological)*, 42(1), 1–16.
4. Mentré, F., Mallet, A., & Baccar, D. (1997). Optimal design in nonlinear mixed effects models using an extension of the Fisher information matrix. *Biometrika*, 84(2), 429–442.
