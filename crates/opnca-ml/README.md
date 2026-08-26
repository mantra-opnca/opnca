# opnca-ml

`opnca-ml` is an optional research crate for model-assisted clean-profile
reconstruction. It does not replace either NCA engine and has no default features.
Burn inference/training uses `f32`; each coherent concentration draw is explicitly
converted to an ordinary `f64 BatchInput`, then every endpoint is computed by the
existing `TensorEngine<NdarrayBackend>`. Model-assisted rows always carry
`Estimand::ModelAssisted` and `QualityFlag::ModelAssistedEstimate`.

The current target is deliberately narrower than prediction: use the complete
observed profile to produce a PK-aware clean curve only between that profile's first
and last declared sample. It is not a PopPK fit, a structural-parameter estimator, or
an extrapolator. The older masked-prediction and PK-ODE work below is retained as
historical negative evidence, not as the feature definition.

## Surface

- `ProfileReconstructor` is the backend-neutral contract. Requests declare dose
  history, optional covariates, the query grid, draw count/tile width, and seed.
- `empirical_ode_model` is the current research candidate. It encodes usable observations,
  then integrates a multi-state learned neural derivative field (default $N=3$ states:
  `[central, depot, peripheral]`) with batched test-time latent adaptation ($K=10\text{--}50$
  gradient steps on low-dimensional latent $\mathbf{w}$ under a frozen ODE prior).
  Route and infusion events are conditioning inputs, not structural PK branches.
  `burn_model` retains the rejected V3-V5 neural-field experiments.
- `reconstruct_clean_curves` is the presentation boundary. It returns every raw point
  beside the cleaned median/interval, residual, contamination probability, and
  reliability weight. Input, explicit, and regular query grids are accepted only
  within observed support; exact source points retain their input indices.
- `model_assisted_nca` preserves the draw axis through exact NCA readout, then reports
  empirical intervals and draw dispersion at the presentation boundary. Draw tiling
  is counter-addressed and invariant to tile width.
- `data::synthetic` generates deterministic one-, two-, mechanistic three-compartment,
  and empirical tri-exponential disposition profiles. Oral input includes ordinary
  and lagged first-order, parallel fast/slow, Erlang transit-chain,
  Michaelis–Menten, and independently delayed double-peak absorption. Linear and
  Michaelis–Menten elimination are separate truth factors. IV bolus and constant-rate
  IV infusion remain first-class routes. Compound, parameter, schedule, and structural
  holdouts remain separate from orthogonal BLQ/MAR/MNAR states. Training observations
  additionally include labeled upward spikes, downward drops, and timing errors.
  `data::theoph` loads a checksum-recorded local extraction of R's public
  `datasets::Theoph` data.
- `EndpointConditioningBatch` is a typed `[profile, endpoint]` input for AUC-last,
  Cmax, Tmax, AUMC-last, and Clast. It retains median/lower/upper/availability,
  confidence level, evidence source, and a provenance hash. Directly computed NCA
  values are explicitly labelled `DerivedObservedNca`; externally supplied summary
  intervals are labelled separately.
- `evaluate_synthetic_robustness` gates corruption recovery, ordinary-point
  preservation, AUC preservation, contamination sensitivity, and false-positive
  rate. `evaluate_masked_folds` remains available for the historical forecasting
  assessment and is no longer the primary acceptance test.
- `evaluate_masked_folds` reports masked-point log RMSE/MAE/interval coverage and
  downstream endpoint error against linear interpolation, conventional observed-only
  NCA, and the existing occasion-lognormal multiple-imputation implementation.
- `rank_sampling_times` is explicitly a posterior-variance ranking heuristic, not an
  optimal-design claim.
- `differentiable::exposure` provides exact closed-form analytical Jacobians for
  linear and hybrid AUC/AUMC with respect to concentrations and actual sampling times,
  with Taylor series protection near equal concentration boundaries.
- `differentiable::terminal` provides analytical sensitivities for $\lambda_z$ and
  $\text{AUC}_\infty$ under a frozen-suffix selection rule.
- `differentiable::pk_sensitivity` implements analytical compartmental sensitivity
  tensors and exposure chain rules $\frac{\partial \text{AUC}}{\partial \theta}$.
- `differentiable::surrogates` provides smooth surrogate objectives (`SoftCmax`,
  `SoftTmax`, `SoftBlqGate`) under a typed `SurrogateEvaluation` boundary, strictly
  isolated from clinical NCA metrics.
- `simulation::batched_pk` generates 5D population PK tensors
  `[sim, design, subject, period, time]` with IIV, IOV, and RUV.
- `simulation::bioequivalence` evaluates whole-batch Two One-Sided Tests (TOST) and
  empirical power aggregation for candidate sampling designs without profile unrolling.
- `optimization::design` and `optimization::dose` provide continuous sampling schedule
  and target-exposure dose titration optimizers comparing analytical gradient, finite
  difference, and grid search.

## Robust within-support reconstruction (v3)

The v3 data flow is:

```text
complete observed profile + masks + route/dose metadata
        │
        ├─ temporal self-attention over the complete ordered profile
        ├─ query-to-profile attention at declared input times
        └─ ordinary-noise / broad-contamination mixture
        ↓
raw point + clean curve interval + residual + reliability
        ↓
optional exact f64 NCA readout, always labeled model-assisted
```

No point is silently deleted. A high contamination probability lowers the learned
influence of an observation; the output still preserves the observation and its
diagnostics for review. Positivity and route/dose features are retained, but v3 does
not infer interpretable CL, V, F, lag, or compartment parameters. Observed-derived
NCA endpoints are optional features and are not hard targets in the robust objective;
otherwise a corrupted point could force the clean curve back toward the corrupted
summary.

```rust,no_run
use opnca_ml::{
    reconstruct_clean_curves, CleanCurveConfig, QueryGridPolicy,
    ReconstructionRequest,
};

let grid = QueryGridPolicy::InputGrid;
let config = CleanCurveConfig::default();
let request = ReconstructionRequest::from_batch(
    &batch,
    &grid,
    config.draws,
    config.draw_tile_size,
    config.seed,
);
let output = reconstruct_clean_curves(&reconstructor, &request, &config)?;
# Ok::<(), opnca_ml::MlError>(())
```

### Pinned v3 development gate: not yet adequate

The first full-scope development run used 512 synthetic profiles, 24 samples/profile,
200 epochs, four draws, full-profile context, and a 12% mixture of spikes, drops, and
timing errors. The gate includes training and held-out partitions.

| Gate | Result |
|---|---:|
| Raw corrupted-point log RMSE | 1.261 |
| Reconstructed corrupted-point log RMSE | 1.199 |
| Ordinary-point clean-truth log RMSE | 1.111 |
| Median absolute AUC relative error | 27.1% |
| Contamination sensitivity at 0.5 | 0.09% |
| Contamination false-positive rate at 0.5 | 0.04% |

The curve improves corrupted points slightly, but distorts ordinary points and
exposure too much; its contamination score is also not discriminative at the declared
threshold. `all_gates_passed` is therefore false. The implementation establishes the
correct feature contract and assessment, not a production-ready checkpoint. The
compact result is
[`robust_reconstruction_v3_summary.json`](../../validation/ml/robust_reconstruction/robust_reconstruction_v3_summary.json).

### V4 reliability-blend optimization and Theoph rerun (rejected)

V4 adds query-aligned raw concentration and a leave-one-out local expectation. A
learned contamination probability blends between them, with only a bounded neural
correction. Interpolation is on the concentration scale when a neighborhood crosses
zero; positive one-sided boundaries use log-linear extrapolation. Exact predose zeros
are quantifiable boundary evidence in the training corpus. This makes preservation
the default behavior and turns large changes into explicit reliability decisions.

The final 512-profile/200-epoch synthetic gate passed the validation-calibrated review
threshold 0.45 under the criteria used at the time:

| Gate | V4 result |
|---|---:|
| Raw corrupted-point log RMSE | 1.261 |
| Reconstructed corrupted-point log RMSE | 0.735 |
| Corruption RMSE reduction | 41.7% |
| Ordinary-point clean-truth log RMSE | 0.198 |
| Median absolute AUC relative error | 5.5% |
| Contamination sensitivity | 50.8% |
| Contamination false-positive rate | 2.8% |
| Contamination ROC AUC | 0.795 |

The corresponding complete-profile Theoph rerun retained nearly every ordinary
observation. For the nine
profiles compatible with the single-dose time-zero semantics, reconstructed AUC-last
is 99.35–100.03% of observed AUC-last. Subjects 1, 7, and 10 have positive
concentration at declared oral time zero; their curves are now explicitly
`recommended_for_use = false`, with a prior-dose/baseline/timing warning, rather than
silently treated as in-domain. Across all 12 subjects, full-profile AUC-last mean
absolute relative change is 2.0%. One in-domain point crosses the 0.45 review
threshold: subject 2 at 0.27 h (observed 1.72 mg/L, clean median 3.41 mg/L).

![V4 observed and robustly reconstructed Theoph profiles](../../validation/ml/robust_reconstruction/theoph_robust_v4_observed_vs_clean.png)

This result is rejected. The reliability blend made raw-observation retention the
default, so the low exposure change and low false-positive rate did not demonstrate a
smooth latent curve; the visualization is essentially a connecting line through the
observations. The old gate omitted an ordinary-noise improvement requirement and did
not assess dense-grid curve shape.
Masked Theoph log RMSE is 0.321 versus 0.214 for linear interpolation, and nominal 90%
draw coverage is only 3.7%; posterior intervals are not calibrated. No checkpoint,
CLI, or R production surface is committed. See
[`robust_reconstruction_v4_summary.json`](../../validation/ml/robust_reconstruction/robust_reconstruction_v4_summary.json)
and [`theoph_robust_v4_auc_last.csv`](../../validation/ml/robust_reconstruction/theoph_robust_v4_auc_last.csv).

### V5 smooth neural-field optimization and Theoph rerun (failed)

V5 removes the raw-output bypass. A continuous time-conditioned attentive neural
field is anchored by a Gaussian log-concentration profile summary, with bounded neural
correction; a separate diagnostic-only head sees the raw-versus-local residual. The
presentation layer accepts dense within-support query grids. The gate now requires
improvement over ordinary noisy observations and agreement with latent synthetic
curvature, in addition to corruption, exposure, and discrimination checks.

The deterministic 512-profile/300-epoch run fails:

| Gate | V5 result |
|---|---:|
| Raw ordinary-point log RMSE | 0.150 |
| Reconstructed ordinary-point log RMSE | 0.164 |
| Ordinary RMSE reduction | -9.5% |
| Raw corrupted-point log RMSE | 1.277 |
| Reconstructed corrupted-point log RMSE | 1.097 |
| Corruption RMSE reduction | 14.1% |
| Median absolute AUC relative error | 9.6% |
| Normalized curvature RMSE | 0.232 |
| Contamination sensitivity / FPR / ROC AUC | 75.0% / 27.8% / 0.795 |

The dense Theoph assessment is worse than the control: masked log RMSE is 0.473 versus
0.214 for linear interpolation, nominal 90% coverage is 7.4%, and 83/132 observations
are flagged at 0.45. The dense curve contains plateaus and abrupt transitions.

![Failed V5 dense Theoph reconstruction](../../validation/ml/robust_reconstruction/theoph_smooth_v5_failed_observed_vs_clean.png)

V5 is not recommended for use. See
[`smooth_reconstruction_v5_failed_summary.json`](../../validation/ml/robust_reconstruction/smooth_reconstruction_v5_failed_summary.json).

### Empirical one-state neural ODE v1 (rejected: excessive smoothing)

The next candidate replaces V5's direct time-to-concentration field with a genuine
initial-value problem. A complete-profile encoder produces a latent context, and an
RK4 solver integrates one scalar relative log-concentration state through a learned,
non-autonomous derivative field:

```text
complete profile + route/event context -> latent context
dz/dt = neural_derivative(z, t, context, route/event context)
C(t) = profile_scale * exp(z(t))
```

This is empirical rather than a disguised compartment model. There are no learned or
fitted CL, V, F, lag, absorption-rate, depot, peripheral, or intercompartmental-flow
parameters. IV bolus, IV infusion, and extravascular indicators condition the same
derivative network. Dose, infusion duration, and whether an infusion is active are
event inputs; they do not select separate hard-coded disposition equations. The only
route-specific boundary rule is that a declared single extravascular dose or infusion
starts at zero concentration; a positive time-zero value is reported as out of domain
instead of being silently reconciled. The only test-time fit is a robust, one-number
multiplicative scale from all positive observations. It cannot bend the trajectory
through individual points.

The deterministic 512-profile/200-epoch result is substantially more robust and
smoother than V5, but does not meet the feature objective:

| Check | Empirical ODE result |
|---|---:|
| Raw ordinary-point log RMSE | 0.150 |
| Reconstructed ordinary-point log RMSE | 0.615 |
| Raw corrupted-point log RMSE | 1.277 |
| Reconstructed corrupted-point log RMSE | 0.503 |
| Corruption RMSE reduction | 60.7% |
| Median absolute AUC relative error | 9.3% |
| Contamination sensitivity / FPR / ROC AUC | 44.0% / 4.3% / 0.804 |
| Normalized curvature RMSE | 0.066 |

On the complete Theoph profiles, the model generates visibly smooth dense curves and
flags 5/132 observations at probability 0.45. Reconstructed AUC-last is 85.2–98.2% of
observed AUC-last (mean absolute relative change 5.7%). Subjects 1, 7, and 10 remain
review-only because positive concentrations at declared extravascular time zero imply
unrepresented prior-dose, baseline, or timing semantics.

![Empirical one-state neural-ODE Theoph reconstruction](../../validation/ml/empirical_ode/theoph_empirical_ode_v1_observed_vs_clean.png)

This candidate is rejected because it suppresses pharmacologically plausible sharp
peaks and behaves no better than a conventional smooth spline for the stated use. The
legacy masked-point test also remains
worse than interpolation (log RMSE 0.429 versus 0.214), nominal 90% draw coverage is
only 19.4%, and the model oversmooths low-noise ordinary synthetic points. Masked
prediction is outside the narrowed feature target, but the result is retained because
it exposes uncertainty and information-removal limitations. See
[`empirical_neural_ode_v1_summary.json`](../../validation/ml/empirical_ode/empirical_neural_ode_v1_summary.json).

### Peak-aware temporal neural ODE (failed corpus gate)

The follow-up did not use Theoph values in its loss, checkpoint selection, or
acceptance gate. Prior Theoph plots did influence the architectural diagnosis, though,
so Theoph is now development evidence rather than an untouched external validation
set. The model added mixed early-dense synthetic schedules, clean-truth Cmax/Tmax and
peak-region losses, and a masked GRU plus attention encoder so ordered rises and
declines survive profile compression. The same shared empirical ODE remains
conditioned on route/events and has no structural PK parameters. Model selection used
training loss only; locked synthetic holdouts were evaluated before any new Theoph
diagnostic.

The 512-profile/250-epoch log-state candidate fails that corpus gate:

| Held-out corpus result | Value |
|---|---:|
| Profiles | 192 |
| Log RMSE | 2.780 |
| Median Cmax relative error | 34.6% |
| Median normalized Tmax error | 2.0% |
| Median normalized half-height peak-width error | 17.5% |
| Segment-direction disagreement | 9.6% |
| Passing route/mechanism/joint strata | 2 / 51 |

Route errors show that this is not an oral-only tuning problem: extravascular, IV
bolus, and IV infusion Cmax errors are 25.3%, 33.2%, and 57.8%, respectively. The
candidate usually locates peaks and gets the rise/decline direction right, but does
not recover peak magnitude or width consistently.

At the user's request, the already-rejected checkpoint was subsequently plotted on
complete Theoph profiles. This is a development diagnostic, not untouched external
validation and not a model-selection input. The pointwise median trajectories can look
plausible, but the masked-point result is worse than interpolation (log RMSE 0.525
versus 0.214), nominal 90% coverage is only 5.6%, and the median ratio of draw-mean
reconstructed to observed AUC-last is 16.9 (range 1.05–34.2). The plot therefore
illustrates why visual agreement of a complete-profile median is not enough.

![Failed peak-aware neural-ODE Theoph diagnostic](../../validation/ml/empirical_ode/theoph_peak_aware_neural_ode_failed.png)

The compact route and absorption tables, thresholds, artifact hashes, Theoph metrics,
and anti-overfitting protocol are in
[`peak_aware_neural_ode_failed_summary.json`](../../validation/ml/empirical_ode/peak_aware_neural_ode_failed_summary.json).

This result points away from additional population-level epochs. The next informative
experiment is low-dimensional, robust per-profile latent adaptation under the learned
ODE prior, selected entirely on synthetic holdouts. That can personalize peak shape
without turning observations into interpolation knots.

Reproduce the peak-aware training, post-gate Theoph diagnostic, and figure with:

```sh
cargo run --release -p opnca-ml --features training --example train_empirical_ode -- \
  CHECKPOINT.safetensors TRAINING_REPORT.json 512 250 0.0005 log
cargo run --release -p opnca-ml --features training --example evaluate_theoph -- \
  THEOPH.csv CHECKPOINT.safetensors TRAINING_REPORT.json THEOPH_REPORT.json 5 50
Rscript scripts/plot_theoph_reconstruction.R \
  THEOPH_REPORT.json validation/ml/empirical_ode/theoph_peak_aware_neural_ode_failed.png \
  "peak-aware neural-ODE"
```

## Historical pinned Theoph result (2026-08-25)

The external assessment used 512 deterministic synthetic profiles, 200 training
epochs, five Theoph masking folds, and 50 coherent draws. It held out each of 108
internal observations once while retaining the first and last observation as context.

| Method | log RMSE | log MAE | nominal 90% interval coverage |
|---|---:|---:|---:|
| Profile reconstruction | 1.170 | 1.012 | 0.9% |
| Linear interpolation | 0.214 | 0.135 | n/a |

| Endpoint MARE | Profile reconstruction | Conventional observed-only |
|---|---:|---:|
| Cmax | 47.0% | 1.4% |
| AUC-last | 66.1% | 1.0% |
| AUC∞ (observed extrapolation) | 68.4% | 0.8% |
| Half-life | 25.6% | 1.6% |

For a more direct before/after comparison, the model was also conditioned on each
complete measured Theoph profile. “Before” is ordinary observed-only AUC-last over all
measured concentrations; “after” is the mean exact AUC-last across 50 reconstructed
clean-profile draws. Units are mg·h/L.

| Subject | Observed AUC-last | Reconstructed mean (90% interval) | After/before |
|---:|---:|---:|---:|
| 1 | 147.23 | 43.13 (42.31–43.96) | 29.3% |
| 2 | 88.73 | 37.26 (36.48–37.91) | 42.0% |
| 3 | 95.88 | 41.47 (40.78–42.04) | 43.3% |
| 4 | 102.63 | 38.94 (38.12–39.82) | 37.9% |
| 5 | 118.18 | 46.39 (45.45–47.42) | 39.3% |
| 6 | 71.70 | 27.72 (27.30–28.28) | 38.7% |
| 7 | 87.97 | 17.34 (16.94–17.68) | 19.7% |
| 8 | 86.81 | 36.08 (35.51–36.65) | 41.6% |
| 9 | 83.94 | 40.83 (40.13–41.47) | 48.6% |
| 10 | 135.58 | 29.11 (28.55–29.63) | 21.5% |
| 11 | 77.89 | 37.57 (36.96–38.12) | 48.2% |
| 12 | 115.22 | 37.99 (37.31–38.76) | 33.0% |

The reconstructed AUC is only 19.7–48.6% of observed AUC (mean 36.9%), and no
reconstructed 90% interval reaches the corresponding observed value. This shows a
systematic exposure collapse, not merely noisy held-out-point prediction. The exact
table is retained as
[`theoph_auc_last_before_after.csv`](../../validation/ml/latent_np/theoph_auc_last_before_after.csv).

![Observed Theoph concentrations overlaid with ML-predicted profiles for all 12 subjects](../../validation/ml/latent_np/theoph_observed_vs_ml.png)

The profile overlay makes the failure mode more concrete: the fitted trajectories
frequently miss the observed absorption peak and collapse too quickly during the
post-peak period. The very narrow 90% bands show that the problem is systematic model
bias and under-calibration, not just high reconstruction variance. Recreate the plot
from a generated evaluation report with:

```sh
Rscript scripts/plot_theoph_reconstruction.R \
  theoph-report.json validation/ml/latent_np/theoph_observed_vs_ml.png
```

This fails the external adoption gate. The synthetic-only prototype is substantially
worse than interpolation and conventional observed-only NCA, and its uncertainty is
severely under-calibrated. The existing occasion-lognormal MI baseline was attempted
but is inapplicable without altering the data: it requires positive quantifiable
observations, while Theoph contains observed zero predose concentrations. Those values
were not silently changed.

The pinned inputs, hashes, protocol, selected results, and limitations are in
[`validation/ml/theoph_assessment_summary.json`](../../validation/ml/latent_np/theoph_assessment_summary.json),
with the corresponding
[`training report`](../../validation/ml/latent_np/theoph_training_report.json). This result
rejects the current prototype; it is not a general claim that neural-process
reconstruction cannot work after changes to the model, training distribution, and
calibration.

## Post-assessment v2 training work

The pinned figure and table above describe the rejected v1 checkpoint. They have not
been overwritten by the following work.

The v2 training path addresses the specific failure mechanisms exposed by that plot:

- synthetic training now includes delayed, parallel fast/slow, and transit-chain oral
  absorption plus empirical tri-exponential disposition; these mechanisms occur in
  the training partition rather than only in a structural holdout;
- constant-rate IV infusions are generated across varying durations, with route and
  duration retained in both context and query tensors; tests assert rising
  concentration during infusion and decline after infusion stops;
- every epoch applies a new deterministic context/target mask, while the clean
  synthetic trajectory—not the noised observation—is the primary curve target;
- observed zero concentrations are valid informative context. This matters for oral
  and infusion predose boundaries and fixes the v1 behavior that gave Theoph's zero
  predose cells zero latent-pooling weight;
- `L_endpoints` now covers differentiable surrogates for AUC-last, Cmax, Tmax,
  AUMC-last, Clast, and a schedule-specific partial AUC. It combines clean-truth error
  with log-scale posterior-draw location/dispersion matching and a softer interval
  compatibility penalty. For a central 90% interval, the draw mean is matched to the
  transformed median and draw SD to `(upper - lower) / (2 × 1.645)`;
- four coherent posterior draws per profile are used by default during training.
  Exact endpoint assessment still occurs only after conversion to `f64` and readout
  through `TensorEngine<NdarrayBackend>`.

The objective is now conceptually:

```text
L = L_observation + λ_curve L_clean_curve + λ_KL L_KL
  + λ_endpoints (L_clean_endpoints + 0.5 L_summary_distribution
                 + 0.1 L_interval_hinge)
```

An NCA summary computed from the same raw profile is a deterministic compression of
that profile, not independent evidence. It is useful as an inductive bias and as a
place to attach externally estimated uncertainty, but must not be described as an
additional observation. The API preserves that distinction:

```rust,no_run
let endpoints = EndpointConditioningBatch::from_observed_nca(&batch)?;
let request = ReconstructionRequest::from_batch(&batch, &grid, 50, 8, seed)
    .with_endpoint_conditioning(&endpoints);
```

`from_observed_nca` intentionally produces point-only summaries (`lower == median ==
upper`, no interval probability). Use `with_intervals` only when defensible confidence
limits are available. Endpoint-conditioned v2 checkpoints reject inference requests
that omit the endpoint tensor, and its source, interval probability, and tensor hash
are recorded in reconstruction provenance.

Current infusion scope is a single constant-rate dose represented by amount and
duration. Multiple infusions and variable-rate event segments need a richer event
sequence and are not implied by this training update.

### Full v2 result: still rejected

The same 512-profile, 200-epoch, five-fold, 50-draw Theoph protocol was rerun after
these changes. The endpoint interval tensor included a separate availability mask:
point-only summaries constrain location, while posterior dispersion is matched only
where a real interval is supplied.

| Measure | v1 | v2 | Linear interpolation |
|---|---:|---:|---:|
| Held-out log RMSE | 1.170 | 2.650 | 0.214 |
| Held-out log MAE | 1.012 | 2.416 | 0.135 |
| Nominal 90% coverage | 0.9% | 0.0% | n/a |
| AUC-last MARE | 66.1% | 378.2% | n/a |
| Cmax MARE | 47.0% | 1306.1% | n/a |

Full-profile reconstructed AUC is 1.19–6.47 times observed AUC (mean 4.81). The v2
overlay shows that the model now often emits a large time-zero concentration followed
by an abrupt fall—an IV-like, route-inconsistent solution despite oral metadata and
informative predose zeros. Its intervals remain extremely narrow.

![V2 observed Theoph concentrations overlaid with ML-predicted profiles](../../validation/ml/latent_np/theoph_v2_observed_vs_ml.png)

This is not evidence that endpoint conditioning should be removed. It is evidence
that feeding endpoints to the current unconstrained decoder and adding endpoint loss
terms is insufficient. The next model iteration needs route-aware output
parameterization or experts, stronger posterior calibration, and synthetic validation
gates by mechanism before another external run. The compact v2 protocol, hashes, and
results are retained in
[`theoph_v2_assessment_summary.json`](../../validation/ml/latent_np/theoph_v2_assessment_summary.json).

## PK-informed neural-ODE prototype

`pk_ode` and `pk_ode_model` are the replacement-model path after the v2 rejection.
The model implements `ProfileReconstructor` and can be trained synthetically. Its
expanded synthetic gate and subsequent user-requested exploratory Theoph assessment
both failed, so it remains a rejected research model rather than an adopted path.

The differentiable state vector contains fast and slow oral depots, a two-stage
transit chain, central amount, peripheral amount, and deep amount. A neural parameter
head maps a future masked-profile embedding to positive clearance/volume/rate
parameters, bounded lag and bioavailability, and simplex absorption fractions. Route
semantics are enforced by the state/input operator:

- IV bolus initializes the central amount with the dose;
- constant-rate IV infusion initializes no central amount and supplies `dose/duration`
  only while the infusion is active;
- extravascular dose initializes only depot/transit states, so concentration at the
  declared dose time is exactly zero;
- concentration is central amount divided by positive central volume, rather than an
  unconstrained decoder output.

The positive transforms are centered so a raw parameter of zero maps to representative
PK scales (for example CL 1 L/h, central volume 10 L, peripheral volume 15 L), not to
the unscaled `softplus(0)` value. This makes the weak zero-centered population prior a
meaningful regularizer instead of an accidental small-volume prior.

The solver uses fixed-substep RK4 over profile-specific actual-time intervals. Each
time/substep operation advances the complete batch; it does not dispatch profiles as
independent execution units. The learned lag gate uses a narrow smooth transition so
lag remains differentiable. Tests cover an analytical one-compartment bolus decline,
oral zero/absorption behavior, infusion rise and post-stop decline, positive/bounded
parameter transforms, absorption-fraction normalization, and backpropagation through
the solver.

The amortized model adds a masked raw-observation encoder, a separately encoded NCA
endpoint tensor, a variational subject representation, and the constrained parameter
head. One latent draw selects one PK parameter vector and therefore one coherent ODE
trajectory; observation noise is learned for the likelihood but is not added to the
clean NCA trajectory. The synthetic objective is:

```text
L = λ_obs L_quantifiable+BLQ + λ_curve L_clean_curve
  + λ_endpoints (L_clean_AUC/Cmax/AUMC/Clast + 0.25 L_summary_interval)
  + λ_KL L_KL + λ_population ||raw_PK_parameters||²
```

Only training-partition profiles contribute gradients. The report evaluates every
held-out profile and emits log-RMSE gates stratified by route, absorption model,
disposition model, and holdout partition. It also lists required strata missing from
the corpus. `all_mechanism_gates_passed` requires both complete coverage and every
error below threshold; a failed or incomplete gate does not prevent saving a research
checkpoint, but it does prevent describing that checkpoint as adequate.

A 128-profile, 50-epoch development run reduced loss from 5.32 to 0.65 after the
parameter transforms were correctly centered. Every stratum present in this smaller
corpus cleared the default 1.0 log-RMSE threshold: oral 0.57, infusion 0.54, bolus
0.71, tri-exponential disposition 0.81, and compound holdout 0.70. The aggregate gate
still fails because that corpus does not contain every required absorption and OOD
partition stratum. This is preliminary implementation evidence, not a pinned
assessment result.

The expanded run used 1,024 profiles (640 training), 24 samples/profile, four draws,
and 200 epochs. Loss fell from 7.247 to 1.852 and every required stratum was present,
but the aggregate gate failed. Oral log-RMSE was 2.456; the worst stratum was lagged
first-order absorption at 3.373. IV bolus (0.436), IV infusion (0.850),
tri-exponential disposition (0.937), compound holdout (0.951), and structural OOD
(0.831) passed, while the remaining oral, one-/two-compartment, validation,
parameter-OOD, and schedule-OOD gates did not.

The exploratory Theoph run was performed despite that failed gate at the user's
request. Held-out log-RMSE was 17.046 versus interpolation's 0.214, AUC-last MARE was
126.1%, and full-profile reconstructed AUC-last averaged 2.245 times observed. The
model respected oral time-zero initialization but imposed an unsupported 2–4 hour
delay followed by excessive systemic exposure. Compact artifacts are
[`theoph_pk_ode_training_report.json`](../../validation/ml/pk_ode/theoph_pk_ode_training_report.json)
and
[`theoph_pk_ode_assessment_summary.json`](../../validation/ml/pk_ode/theoph_pk_ode_assessment_summary.json).

### Direct decoder diagnostic

To separate decoder expressivity from amortized encoder failure, `direct_fit` learns
one raw PK-parameter row for every profile/restart and advances all rows through the
same whole-batch ODE. It is deliberately an in-sample assessment tool, not a
`ProfileReconstructor`. Four restarts exercise fast, parallel, transit, and mixed oral
initializations. A second mode fixes oral `lag = 0` and `F = 1`, interpreting
clearance and volumes as apparent oral parameters.

On 40 clean held-out oral profiles drawn from a 320-profile corpus, the current
decoder fit to log-RMSE 0.024 (early-phase 0.033), compared with the amortized model's
2.456 oral gate. The `lag = 0`, `F = 1` ablation fit to 0.052 overall and 0.104 early.
The ablation was as good or better for first-order, lagged-first-order, and parallel
absorption; only the transit stratum materially worsened (0.112 versus 0.039).

Curve fit did not imply parameter recovery. Median absolute relative errors under the
unconstrained direct fit were 34.3% for clearance, 22.9% for central volume, 40.5% for
the primary absorption rate, and 99.9% for lag on known lagged profiles. The decoder
can therefore reproduce these sampled curves while substituting absorption and
disposition explanations—the original non-identifiability concern is confirmed.

The same direct fit closely reproduced Theoph after the declared dose time:
postdose log-RMSE was 0.077 for the current decoder and 0.082 for `lag = 0`, `F = 1`,
versus 16.270 for the amortized full-profile reconstruction. Three Theoph subjects
(1, 7, and 10) have positive concentrations at declared time zero. A single-dose oral
ODE initialized at that time is structurally zero, so those three points cannot be
fitted and inflate direct all-point log-RMSE to 3.985. They are retained and reported,
not silently removed.

![Amortized and directly fitted Theoph oral profiles](../../validation/ml/pk_ode/theoph_oral_ode_direct_fit_diagnostic.png)

This establishes the next priority: replace the pooling encoder and supervise
mechanism/parameters during a curriculum, while simplifying oral identifiability and
retaining a separate transit expert. It does not justify using direct fits as external
predictions or retaining the decoder unchanged. The compact diagnostic is
[`oral_ode_direct_fit_summary.json`](../../validation/ml/pk_ode/oral_ode_direct_fit_summary.json).

The figure above is generated from the latest expanded-corpus diagnostic. It remains
in the README deliberately: the visual difference between the failed amortized curve
and the two direct fits is the clearest evidence for where the failure occurs.

### Expanded nonlinear/multipeak corpus

The synthetic truth generator now adds the following as distinct, auditable factors:

- saturable depot input, `Vmax_abs × A_depot / (Km_abs + A_depot)`;
- saturable central elimination, `Vmax_elim × C / (Km_elim + C)`, assigned
  independently of disposition;
- a double-peak expert with separate fast and delayed-slow depots;
- mechanistic central/peripheral/deep three-compartment disposition, retained
  separately from the empirical positive tri-exponential mixture.

Unit tests assert dose-normalized saturation in the expected direction, a genuine
second peak, and a distinct three-compartment slow tail. Training reports now include
joint route × disposition × elimination gates and oral absorption × disposition ×
elimination gates, because marginal mechanism gates can hide combination-specific
failure.

On 1,024 profiles and 200 epochs, the prior `0.001` learning rate became non-finite at
epoch 69. Gradient clipping alone did not change that deterministic failure. The
default is therefore now `0.0005`; with a reported gradient norm limit of 5, training
completed (loss
5.073→1.259) but failed the aggregate gate. Marginal log-RMSE included double peak
0.460, Michaelis–Menten absorption 0.443, transit 0.357, and Michaelis–Menten
elimination 0.462; these values do not prove the current decoder learned the nonlinear
mechanisms. Joint gates ranged from 0.103 to 8.008, oral overall remained 2.325,
parallel absorption was 5.684, and three-compartment disposition 2.477.

Direct optimization on 40 clean held-out oral profiles from the expanded generator
still fit the sampled curves: log-RMSE was 0.0216 for the unconstrained decoder and
0.0188 for `lag = 0`, `F = 1`. Unconstrained stratum errors were 0.0272 for double
peaks, 0.0165 for Michaelis–Menten absorption, 0.0242 for profiles with
Michaelis–Menten elimination, and 0.0372 for three-compartment disposition. This is
approximation, not mechanistic recovery: among compatible truth/decoder parameters,
median relative errors were 58.8% for clearance, 47.6% for central volume, 536.5% for
two-compartment intercompartmental clearance, and 99.9% for lag.

The expanded results are retained in
[`expanded_mechanism_training_summary.json`](../../validation/ml/pk_ode/expanded_mechanism_training_summary.json)
and
[`expanded_oral_direct_fit_summary.json`](../../validation/ml/pk_ode/expanded_oral_direct_fit_summary.json).

![Expanded PK-ODE marginal mechanism gates](../../validation/ml/pk_ode/expanded_mechanism_gates.png)

The dashed line is the predeclared log-RMSE threshold of 1.0. This marginal view is
intentionally shown alongside the failed aggregate result: a green bar for a nonlinear
truth family means only that its held-out curves crossed the marginal error threshold,
not that the current decoder recovered that mechanism. Recreate the figure with
`scripts/plot_expanded_mechanism_gates.R` from the verbose training report.

### Public external dataset audits

`nlme::Phenobarb` is useful, but it is not a single-dose profile dataset. The local R
3.1-169 extraction contains 59 infants, 589 dose-event rows, and 155 concentration
rows; 56 infants have multiple doses. The data do not declare route. PK-ODE v0 rejects
explicit dose events, so a model score would require a multidose event solver and an
explicit route assumption. The event structure is preserved by
`scripts/extract_phenobarb.R`; the checksum-bearing result is
[`phenobarb_compatibility_audit.json`](../../validation/ml/external_audits/phenobarb_compatibility_audit.json).

The public dataset used by Admiral's ADPC/ADNCA example is simulated xanomeline PC/EX
data with repeated transdermal patch exposure. The audited official CSVs contain 254
subjects, 4,572 populated concentration records, and 365 positive exposure records;
144 subjects have multiple positive exposure records. PK-ODE v0 has neither a
transdermal input operator nor patch on/off event sequences, so it is currently an
I/O/event-semantics gate, not an oral reconstruction test. See
[`admiral_pk_compatibility_audit.json`](../../validation/ml/external_audits/admiral_pk_compatibility_audit.json).

Current v0 scope is one dose at time zero. IV infusion amount and positive duration
are supported structurally; explicit/multiple dose events and variable-rate infusion
segments are rejected rather than approximated.

## Features and workflows

```sh
# Core contracts, exact readout, data, and evaluation (no Burn dependency selected)
cargo test -p opnca-ml --no-default-features

# f32 Burn/Flex inference and deterministic SafeTensors checks
cargo test -p opnca-ml --features burn-flex

# Full-batch synthetic training, checkpoint plus JSON manifest/report
cargo run -p opnca-ml --features training --example train_synthetic -- \
  model.safetensors training-report.json 512 200

# PK-informed neural-ODE training plus mechanism-stratified gates
cargo run -p opnca-ml --features training --example train_pk_ode -- \
  pk-ode.safetensors pk-ode-training-report.json 1024 200

# Empirical one-state neural ODE for within-support smoothing
cargo run --release -p opnca-ml --features training --example train_empirical_ode -- \
  empirical-ode.safetensors empirical-ode-training-report.json 512 250 0.0005 log

# Bypass the encoder and compare the current decoder with lag=0/F=1 oral fitting
cargo run --release -p opnca-ml --features training --example diagnose_oral_ode -- \
  oral-diagnostic.json /tmp/theoph.csv theoph-pk-ode-report.json 320 400

# Preserve and audit the public multidose Phenobarb event data
Rscript scripts/extract_phenobarb.R /tmp/phenobarb.csv
cargo run -p opnca-ml --example audit_external_pk -- \
  phenobarb /tmp/phenobarb.csv phenobarb-audit.json

# With pharmaversesdtm installed, extract and audit Admiral's public PC/EX inputs
Rscript scripts/extract_admiral_pk.R /tmp/admiral-pc.csv /tmp/admiral-ex.csv
cargo run -p opnca-ml --example audit_external_pk -- \
  admiral /tmp/admiral-pc.csv /tmp/admiral-ex.csv admiral-audit.json

# Independently extract and evaluate Theoph; the dataset itself is not vendored
Rscript scripts/extract_theoph.R /tmp/theoph.csv
cargo run -p opnca-ml --features burn-flex --example evaluate_theoph -- \
  /tmp/theoph.csv model.safetensors training-report.json theoph-report.json 5 50
```

Only small deterministic SafeTensors fixtures are generated in tests; trained model
artifacts, extracted external data, and verbose draw-level reports are not committed.
The compact assessment and training reports are retained under `validation/ml/`.
There is intentionally no CLI or R-package integration: the external result does not
justify a production-facing surface.

## Flex engine experiment

`flex-nca-experiments` is a separate, research-only `f64` process mode for issue 19.
Burn device dtype is immutable after first tensor creation, so it must not share a
process with the `f32` reconstruction model. The Criterion target includes host↔tensor
conversion in every sample and asserts numerical equivalence before timing:

```sh
cargo bench -p opnca-benches --features flex-research --bench flex_backend -- --quick
```

On the 2026-08-25 development-machine quick run, Flex was 2.4–4.5x slower than the
direct eager ndarray control for the equivalent linear-AUC kernel across both N and T
sweeps. That is a clear negative result: the experiment does not meet the agreed
"any clear win" adoption gate, so `NdarrayBackend` remains the sole production
backend and no engine rewrite is warranted. It is one CPU/kernel measurement, not a
claim about Burn, Flex, or accelerators generally.

## Differentiable NCA and accelerator-resident simulation workflows (Issue #16)

Issue #16 explores expressing high-dimensional simulation studies, sensitivity
analyses, and continuous design optimization directly as multi-dimensional tensor
operators:

1. **End-to-End Batched Simulation Tensors (`[sim, design, subject, period, time]`)**:
   Batched 1-comp/2-comp population PK simulation with IIV, IOV, and RUV generates 5D
   tensor arrays. Whole-batch exposure reduction computes `[sim, design, subject, period]`
   summaries, followed by batched Two One-Sided Tests (TOST) bioequivalence decisions and
   empirical power aggregation without per-profile object unrolling.
   - Benchmark (`benches/simulation_resident.rs`) demonstrates ~3.4–4.8x speedup over
     the unrolled profile-wise baseline, avoiding millions of transient object allocations.
2. **Exact Analytical Jacobians in $f64$**:
   Closed-form gradients for linear and hybrid log-trapezoidal AUC/AUMC with respect to
   concentrations and actual sampling times, protected by truncated Taylor series
   expansions near equal concentration boundaries to eliminate catastrophic cancellation.
   - Differentiable terminal slope sensitivities ($\lambda_z, \text{AUC}_\infty$)
     evaluate gradients under the envelope theorem (frozen selection suffix).
   - End-to-end compartmental PK sensitivities $\frac{\partial \text{AUC}}{\partial \theta}$
     compose PK ODE sensitivities with exposure Jacobians via the multivariable chain rule.
3. **Nonsmooth Operator Taxonomy & Isolated Surrogates**:
   Discrete operations ($T_{\text{max}}$, $C_{\text{max}}$, BLQ thresholding) are non-smooth.
   Smooth surrogate objectives (`SoftCmax`, `SoftTmax`, `SoftBlqGate`) are encapsulated
   under a dedicated `SurrogateEvaluation` boundary and structurally barred from
   clinical NCA output streams.
4. **Gradient-Based Design & Dose Optimization**:
   Continuous sampling schedule optimization (`optimize_sampling_design_gradient`) using
   analytical time gradients $\frac{\partial L}{\partial t}$ achieves ~7.0x speedup per
   iteration over central finite differencing by eliminating $2K$ function evaluations.
   Target-exposure dose titration (`optimize_dose_gradient`) converges in $\le 3$
   Newton-Raphson iterations.
