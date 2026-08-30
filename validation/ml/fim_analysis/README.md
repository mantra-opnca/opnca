# Compositional FIM structural and IIV screening

This directory contains the research implementation and regenerated evidence for
issue #35. The code treats a pharmacokinetic candidate as a composition of route,
input, disposition, elimination, and enterohepatic-recirculation mechanisms. It
then fits every estimable route-compatible structure, diagnoses its Fisher
information geometry, and synthesizes independent subject fits into a cohort
screening recommendation.

The result is deliberately a screening analysis. It does not replace a nonlinear
mixed-effects (NLME) population model, estimate a population likelihood, or prove
that the selected mechanism is physiologically true.

## Implemented model space

`ModelStructure` crosses these dimensions orthogonally:

| Dimension | Structures |
|---|---|
| Administration | IV bolus, fixed-duration IV infusion, oral |
| Oral input | first-order; lagged first-order; parallel first-order; saturable; double peak; zero-order; mixed zero/first-order; transit with 1, 2, 3, or 4 fixed stages; Savic analytical gamma transit with continuous `NN`/`MTT` |
| Disposition | one, two, or three compartments |
| Elimination | linear or Michaelis-Menten |
| EHR | none or a mass-balanced biliary reservoir |

This produces 12 IV-bolus candidates, 12 infusion candidates, and 144 oral
candidates. Infusion duration is required administration metadata and is never an
estimated parameter. A candidate is rejected explicitly when its route is wrong,
its structure is invalid, the ODE fit fails, or the sample count does not satisfy
`K > P`.

The former closed enum of hand-written models has been removed. The public API now
uses:

```rust
let profile = FimProfile {
    profile_id: "subject-1".into(),
    times,
    concentrations,
    dose: 100.0,
    administration: Administration::oral(),
};

let individual = identify_base_model(&profile, &ModelSearchConfig::default())?;
let cohort = identify_cohort_base_model(&profiles, &ModelSearchConfig::default())?;
```

This is an intentional breaking redesign; compatibility wrappers for the old model
enum were not retained.

## Generic event-aligned evaluator

All structures use one amount-based ODE state layout: two oral depots, four transit
stages, central/peripheral/deep disposition compartments, a biliary reservoir, and
irreversibly eliminated mass. Unused states remain zero. Event-aligned RK4 steps
land exactly on infusion stops, lag times, zero-order input stops, second-peak
starts, and EHR release times.

The EHR mechanism is mass balanced. A fraction `F_EHR` of elimination enters the
biliary reservoir, is held until `T_EHR`, and then returns to the central
compartment at rate `K_EHR`. It is not represented as a second dose created from
nothing. Unit tests verify mass conservation for IV bolus, infusion, and oral
routes.

The fixed 1–4-stage transit structures remain available as discrete candidates. In
addition, the Savic single-dose model estimates a continuous effective number of
transit compartments, $NN$, and mean transit time, $MTT$:

$$
k_{tr}=\frac{NN+1}{MTT},
\qquad
R_{\mathrm{transit}}(t)
= D\,k_{tr}\frac{(k_{tr}t)^{NN}e^{-k_{tr}t}}{\Gamma(NN+1)}.
$$

The analytical gamma-function rate feeds a conventional absorption compartment,

$$
\frac{dA_a}{dt}=R_{\mathrm{transit}}(t)-k_aA_a,
\qquad
R_{\mathrm{central}}(t)=k_aA_a.
$$

`NN`, `MTT`, and `KA` are fitted positive parameters. The implementation evaluates
the rate on the log scale with a Lanczos $\log\Gamma$ approximation and tracks the
not-yet-arrived dose as an amount state, preserving the generic evaluator's mass
balance. This is a single-dose formulation; multi-dose superposition is outside
this FIM profile-screening API.

Positive parameters are optimized in log coordinates. Fractions are optimized in
logit coordinates. Structural-space finite-difference sensitivities provide the
concentration Jacobian used by the FIM and natural-gradient optimizer; event
alignment prevents a perturbation from stepping across a declared discontinuity
unnoticed.

## Observation likelihood and BLQ handling

The default observation model is lognormal, not concentration-scale least squares:

$$
\log Y_k\mid Y_k>\mathrm{LLOQ}
\sim \mathcal{N}\!\left(\log\mu_k,\sigma_{\log}^2\right).
$$

For a zero or explicitly below-quantification observation, the likelihood
contribution is left censored rather than created by logging zero or substituting a
concentration:

$$
\log p(Y_k\le L_k\mid\boldsymbol{\theta})
=\log\Phi\!\left(
\frac{\log L_k-\log\mu_k(\boldsymbol{\theta})}{\sigma_{\log}}
\right).
$$

`ResidualErrorStructure::LogNormal { sigma_log, lloq }` is the
`ModelSearchConfig` default (`sigma_log = 0.10`). A supplied positive `lloq` is
used directly and treats observations at or below it as censored. If `lloq` is
absent but a profile contains a nonpositive observation, the screening API uses
half that profile's smallest positive concentration as an explicit fallback and
records it as `resolved_lloq` in every fit. A measured assay LLOQ is strongly
preferred; the fallback is an identifying convention for legacy datasets whose
zero rows lack quantification-limit metadata.

Normal residuals remain an explicit option, including additive, proportional, and
combined forms:

```rust
let normal_search = ModelSearchConfig {
    error_structure: ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.10,
    },
    ..ModelSearchConfig::default()
};
```

Optimization, AIC/GIC, and the local information metric now use the same selected
likelihood. For heteroscedastic normal errors the gradient includes the derivative
of the variance, which the former weighted-squared-error optimizer omitted.

## Individual fitting and FIM diagnostics

For expected concentrations $\mu(t;\boldsymbol{\theta})$ and local likelihood
information weight $w_k$, the implemented FIM is

$$
\operatorname{FIM}_{ij}(\boldsymbol{\theta})
= \sum_{k=1}^{K} w_k
\frac{\partial \mu(t_k;\boldsymbol{\theta})}{\partial \theta_i}
\frac{\partial \mu(t_k;\boldsymbol{\theta})}{\partial \theta_j}.
$$

For an uncensored lognormal observation,

$$
w_k=\frac{1}{\sigma_{\log}^2\mu_k^2}.
$$

For a censored row, fitting and diagnostics use the stable log-CDF score from the
left-censored likelihood. The implementation shares the likelihood crate's
extreme-tail-safe $\log\Phi$ and inverse-Mills-ratio numerics.

The local asymptotic covariance, standard errors, relative standard errors, and
condition number follow directly:

$$
\boldsymbol{\Sigma}(\boldsymbol{\theta})
= \operatorname{FIM}(\boldsymbol{\theta})^{-1},
\qquad
\operatorname{SE}(\theta_i) = \sqrt{\Sigma_{ii}},
$$

$$
\operatorname{RSE}_i(\%)
= 100\frac{\operatorname{SE}(\theta_i)}{|\theta_i|},
\qquad
\kappa\!\left(\operatorname{FIM}\right)
= \frac{\lambda_{\max}}{\lambda_{\min}},
$$

$$
\log\det\!\left(\operatorname{FIM}\right)
= \sum_{i=1}^{P}\log\lambda_i,
\qquad
\operatorname{tr}\!\left(\operatorname{FIM}^{-1}\right)
= \sum_{i=1}^{P}\frac{1}{\lambda_i}.
$$

The diagnostic report records these quantities plus the inverse-FIM correlation
matrix and the maximum parameter RSE. Bates-Watts curvature is evaluated where the
local geometry permits it.

The Geometric Information Criterion is the existing issue-35 screening criterion:

$$
\operatorname{GIC}
= \operatorname{AIC}
+ 2\max\!\left(0,\log\frac{\kappa(\operatorname{FIM})}{10^4}\right)
+ 4\max\!\left(0,\frac{\operatorname{RSE}_{\max}(\%)-50}{25}\right)
+ 10\max\!\left(0,\Gamma^{\mathrm{int}}-0.3\right).
$$

Candidates are ranked by GIC with deterministic parsimony and structure tie-breaks.
Likelihood-ratio p-values are emitted only when the selected model and a fitted
parent are genuinely nested in the implemented hierarchy (EHR to no-EHR,
three-to-two-to-one compartments, lagged to ordinary first-order, and double peak
to parallel input). Non-nested mechanism comparisons do not receive an LRT.

NCA anchors (`Cmax`, `Tmax`, `AUCinf`, terminal slope, clearance/volume anchors,
and residual feathering) initialize each eligible structure. Natural-gradient
refinement then runs in unconstrained log/logit coordinates $\boldsymbol{\eta}$:

$$
\widetilde{\nabla}_{\boldsymbol{\eta}}\mathcal{L}
= \operatorname{FIM}_{\boldsymbol{\eta}}^{-1}
\nabla_{\boldsymbol{\eta}}\mathcal{L},
\qquad
\boldsymbol{\eta}_{m+1}
= \boldsymbol{\eta}_{m}
- \alpha_m\widetilde{\nabla}_{\boldsymbol{\eta}}\mathcal{L}.
$$

NONMEM, Monolix, and Pumas blocks are labeled as screening initial values that must
be confirmed in an NLME fit.

## Cohort synthesis and IIV screening

The cohort procedure keeps the complete individual fit distribution instead of
turning a majority vote into a population model.

1. Fit every eligible candidate independently to every subject.
2. Compute each successful candidate's within-subject delta GIC from that subject's
   winner.
3. Require successful fits in at least 80% of the complete cohort. The denominator
   is all subjects, not only those with enough observations for a high-dimensional
   model. A regression test pins this distinction.
4. Select the coverage-qualified candidate with the smallest mean delta GIC.
5. Record alternative structures and the subject IDs for which an alternative
   beats the primary structure by at least 2 GIC units.
6. Reuse the shared-structure subject fits to screen each parameter for between-
   subject variability.
7. If at least 80% of individual winners share the same route, disposition,
   elimination, and EHR structure and differ only in fixed transit stage count,
   evaluate the matching Savic continuous-`NN`/`MTT` structure as a pooled
   alternative. It is marked viable when its own successful-fit coverage also
   reaches 80%, and its pooled `KA`, `NN`, and `MTT` summaries are reported.

The Savic pooled-alternative rule does not silently replace the primary GIC
recommendation. It makes the commutable fixed-stage pattern explicit and supplies a
continuous transit solution for the subsequent population-modeling decision.

For IIV screening, positive parameters use the log scale and fractions use the
logit scale. Inverse-FIM standard errors are delta-transformed into within-subject
variances. A univariate random-effects REML synthesis estimates the typical value
and between-subject variance. IIV is recommended only when all default gates pass:

- at least 6 reliable subject fits;
- heterogeneity p-value below 0.05;
- I-squared at least 25%; and
- practical variability at least 10%.

This is a FIM-aware meta-analysis of independent fits, not a joint population
likelihood. Shrinkage, covariance among random effects, covariates, residual-error
re-estimation, and population-level uncertainty remain work for NLME software.

## Regenerated clinical results

The following results come from a release build, one process/thread, `f64`, seed
`20260830`, and the complete route-specific candidate pools.

| Dataset | Subjects | Candidates/profile | Shared screening structure | Mean time/profile |
|---|---:|---:|---|---:|
| Theophylline | 12 | 144 | 1-comp oral, 2-stage transit, linear, no EHR | 2,325.8 ms |
| Indomethacin | 6 | 12 | 2-comp IV bolus, linear, no EHR | 223.3 ms |
| Cefamandole | 6 | 12 | 2-comp IV bolus, linear, no EHR | 225.1 ms |
| Warfarin | 32 | 144 | 1-comp oral, saturable absorption, linear, no EHR | 1,180.1 ms |

These timings include initialization, iterative fitting, structural-space
sensitivity evaluation, FIM diagnostics, curvature, and GIC for every estimable
candidate. They are workload measurements, not a general performance claim.

### Individual structure heterogeneity

Theophylline winners were distributed across ordinary first-order (3), 2-stage
transit (3), 4-stage transit (3), zero-order (2), and 3-stage transit (1). The
shared 2-stage transit model therefore reflects mean coverage-aware support, not
majority voting. Positive oral time-zero baseline observations are excluded from
these single-dose absorption fits because the candidate structures contain no
baseline compartment.

The Savic continuous-`NN`/`MTT` candidate was fitted in the same exhaustive search
but was not an individual winner or the shared recommendation in either oral
clinical cohort. It remains in the pool because the discrete-stage restriction is
a modeling assumption worth testing; a dedicated synthetic scenario evaluates
recovery when the Savic structure is the data-generating model.

All six Indomethacin individual fits selected two-compartment IV bolus under the
default lognormal likelihood. The source dataset records the dose as unknown
(`DOSE=0`), so the artifact generator uses its documented 25 mg IV dose as an
explicit fallback. All six Cefamandole profiles also selected two-compartment IV
bolus.

Warfarin was substantially heterogeneous. The largest individual groups were
4-stage transit (7), zero-order (5), first-order with Michaelis-Menten elimination
(3), and 2-stage transit (3); ten other structures occurred in one or two subjects.
The shared saturable-absorption structure was an individual winner in two subjects.
It won the cohort criterion because it fit every subject and had the smallest mean
within-subject delta GIC among candidates meeting 80% coverage. That distinction is
why both the individual spread and cohort support table are retained.

### Explicit Warfarin lag + two-compartment check

The issue comment specifically called out profiles that visually resembled lagged
absorption plus two-compartment disposition. The expanded pool tests that structure
directly. It was estimable in 13 of 32 profiles (`K > P`). It beat the lagged
one-compartment model in two profiles but never beat the overall profile winner.
The smallest deltas were -7,398.0 GIC versus lag+1C and +29.4 versus the profile
winner; the medians were +45,614.7 and +74,268.1. This remains a negative pooled
screening result, but the signed delta figure retains the two subject-level cases
where adding the second compartment improved the lagged-input comparison.

The row-level evidence is in `warfarin_lag_two_compartment_analysis.csv` and its
companion figure.

### IIV screening results

The Theophylline shared structure had 12 reliable fits for each parameter and
passed all IIV gates for `CL_F` (27.3% screening CV), `V1_F` (15.6%), and `KTR`
(50.4%). Warfarin passed the gates for `CL_F` (33.6%, 10 reliable fits) and `V1_F`
(23.2%, 10); both saturable-absorption parameters had only two reliable fits and
were not recommended.

Cefamandole had six reliable fits and passed the gates for `CL` (34.9%), `V1`
(31.4%), `Q2` (63.4%), and `V2` (45.2%). Indomethacin passed for `CL` (22.9%), `V1`
(16.6%), and `Q2` (34.1%); `V2` had only five reliable fits. These outcomes
illustrate why the report includes counts and reasons rather than filling an NLME
model block automatically.

## Synthetic calibration and corpus

The checked-in artifact runner uses 100 Monte Carlo replications for each of 13
scenarios, covering one/two-compartment IV bolus, three-compartment fixed infusion,
every oral input family, mass-balanced EHR, and Michaelis-Menten elimination. Every
replication searches the full route-specific pool. Independent scenarios run in
parallel, but each scenario's seeded replication stream and result ordering are
deterministic. The checked-in `calibration_assessment.json` is the source of truth.

| Data-generating scenario | Exact structure | IE convergence | Conditional 95% CRLB coverage |
|---|---:|---:|---:|
| 1-comp IV bolus | 100% | 100% | 98.5% |
| 2-comp IV bolus | 100% | 100% | 98.0% |
| 3-comp fixed infusion | 0% | 14% | 82.8% |
| first-order oral | 97% | 100% | 99.7% |
| lagged 2-comp oral | 84% | 47% | 99.0% |
| parallel first-order oral | 18% | 79% | 92.6% |
| fixed-transit 3-comp oral | 0% | 48% | 71.6% |
| Savic gamma-transit oral | 58% | 90% | 68.2% |
| saturable-absorption oral | 0% | 93% | 94.5% |
| double-peak + EHR oral | 0% | 47% | 79.8% |
| zero-order oral | 65% | 100% | 56.3% |
| mixed zero/first-order oral | 0% | 77% | 91.0% |
| Michaelis-Menten elimination oral | 71% | 74% | 85.8% |

CRLB coverage is reported only over fitted/estimable parameter cases, so it must not
be read independently of the convergence column. Exact recovery is strong for the
one- and two-compartment IV, first-order oral, and lagged two-compartment oral cases;
it remains weak for several richer input/EHR structures. The Savic scenario now
recovers the exact continuous-`NN`/`MTT` structure in 58% of replications with 90%
optimization convergence. That is a substantial improvement over concentration-
scale fitting, but still supports treating fixed-stage and continuous transit
descriptions as competing screening candidates rather than guaranteed truths.

This matches the library default.

The independently regenerated 96-profile synthetic-corpus smoke evaluation reports
35.4% exact disposition identification, 79.2% overparameterization rejection,
36.5% IE convergence, a median selected-model condition number of 3.95e4, and a
mean of 6.53 iterations. These results are materially weaker than the superseded
report's claims and are retained as measured. The corpus evaluator intentionally
uses a smaller linear/no-EHR smoke pool; exhaustive mechanism recovery is evaluated
by the Monte Carlo calibration above.

## Artifact manifest

- `calibration_assessment.json`: full Monte Carlo calibration report.
- `identification_benchmark.json`: clinical cohort timing and shared structures.
- `*_multiprofile_benchmark.json`: compact cohort support/IIV report plus observed
  and fitted profile curves.
- `*_base_model_identification.json`: exhaustive first-profile candidate detail for
  the three non-Warfarin cohorts.
- `fim_model_comparison_table.csv`: every successful clinical candidate fit.
- `robust_initial_estimates_comparison.csv`: refined screening IE diagnostics.
- `warfarin_lag_two_compartment_analysis.csv`: explicit lag+1C/lag+2C/profile-winner
  comparison.
- `corpus_fim_evaluation_report.json`: 96-profile synthetic smoke evaluation.
- `fim_calibration_scenario_performance.png`: exact-structure recovery, IE
  convergence, and CRLB coverage for every full-pool calibration scenario.
- `cohort_structure_and_iiv_screening.png`: cohort support and IIV gates.
- `warfarin_lag_two_compartment_analysis.png`: direct Warfarin delta-GIC check.
- Remaining PNG files: regenerated clinical fits, exhaustive-search diagnostics,
  optimizer completion/cost, and synthetic mechanism summaries.

Regeneration commands:

```bash
cargo run --release -p opnca-ml --example generate_fim_validation_artifacts
cargo run --release -p opnca-ml --example run_fim_calibration
python3 scripts/generate_fim_validation_artifacts.py
```

## Limitations

- FIM/CRLB quantities are local asymptotic diagnostics conditional on the fitted
  structural point and fixed residual-error specification.
- Sparse profiles make large structures ineligible or weakly identified; the
  cohort coverage gate prevents a dense minority from defining the shared model.
- Independent-subject REML screening does not reproduce an NLME likelihood and can
  be biased when individual estimates are weak, bounded, or strongly correlated.
- Mechanism labels describe the mathematical structure selected by this criterion,
  not a causal physiological diagnosis.
- GIC thresholds and IIV gates are explicit screening policy, not regulatory
  standards.

## References

1. Amari S. *Information Geometry and Its Applications*. Springer; 2016.
2. Bates DM, Watts DG. Relative curvature measures of nonlinearity. *JRSS B*.
   1980;42(1):1-16.
3. Mentre F, Mallet A, Baccar D. Optimal design in nonlinear mixed effects models
   using an extension of the Fisher information matrix. *Biometrika*.
   1997;84(2):429-442.
4. Gibaldi M, Perrier D. *Pharmacokinetics*. 2nd ed. Marcel Dekker; 1982.
5. Savic RM, Jonker DM, Kerbusch T, Karlsson MO. Implementation of a transit
   compartment model for describing drug absorption in pharmacokinetic studies.
   *J Pharmacokinet Pharmacodyn*. 2007;34(5):711-726.
   doi:10.1007/s10928-007-9066-0.
