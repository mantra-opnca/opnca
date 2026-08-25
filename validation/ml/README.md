# ML assessment artifacts

The current feature target is robust within-support reconstruction, not masked
forecasting or PK-parameter recovery. Its first 512-profile development gate is in
[`robust_reconstruction_v3_summary.json`](robust_reconstruction_v3_summary.json).
It is a negative adoption result: corrupted-point error improves slightly, but
ordinary-point and AUC preservation fail and the contamination score is not useful at
the declared threshold. No v3 checkpoint is vendored.

V4's query-aligned reliability blend passed its then-current synthetic gate, but the
Theoph overlay exposed a criterion failure: it retained essentially every ordinary
observation and therefore produced a glorified connecting line rather than a smooth
latent curve. Its compact synthetic and Theoph results remain in
[`robust_reconstruction_v4_summary.json`](robust_reconstruction_v4_summary.json), with
the per-subject AUC comparison in
[`theoph_robust_v4_auc_last.csv`](theoph_robust_v4_auc_last.csv).

![V4 observed and robustly reconstructed Theoph profiles](theoph_robust_v4_observed_vs_clean.png)

V4 is rejected, including for research review use. Its low AUC change measured
observation retention, not successful cleaning.

V5 removes the raw-output bypass, separates the contamination diagnostic from the
clean decoder, adds dense within-support queries, and adds ordinary-noise and curvature
gates. The full result is also negative:
[`smooth_reconstruction_v5_failed_summary.json`](smooth_reconstruction_v5_failed_summary.json).

![Failed V5 dense Theoph reconstruction](theoph_smooth_v5_failed_observed_vs_clean.png)

V5 increases held-out ordinary-point log RMSE from 0.150 to 0.164, has normalized
curvature RMSE 0.232, and improves corrupted-point RMSE by only 14.1%. On Theoph its
masked log RMSE is 0.473 versus 0.214 for linear interpolation, and 83/132 observed
points cross the 0.45 contamination threshold. The dense plot is smoother than V4's
literal point connection but contains nonphysiological plateaus and abrupt changes.
It is not recommended for automatic replacement, review-assisted cleaning,
imputation, or production integration. The checkpoints and verbose reports are not
vendored.

The empirical one-state neural ODE is the first candidate in this sequence that
produces a genuinely integrated, smooth trajectory without structural PK parameters
or a raw-observation output bypass. Route and infusion event values condition one
shared learned derivative field. It reduces synthetic corrupted-point log RMSE from
1.277 to 0.503, with 4.3% false-positive rate and normalized curvature RMSE 0.066.
It oversmooths ordinary synthetic points and suppresses sharp Theoph peaks, so it is
rejected rather than retained as a promising candidate. Compact configuration,
hashes, results, and limitations are in
[`empirical_neural_ode_v1_summary.json`](empirical_neural_ode_v1_summary.json).

![Empirical one-state neural-ODE Theoph reconstruction](theoph_empirical_ode_v1_observed_vs_clean.png)

The dense Theoph curves no longer connect the observations. Five of 132 observations
cross the 0.45 review threshold and AUC-last changes by 5.7% on average. The retained
masked-point comparison remains worse than interpolation (0.429 versus 0.214 log
RMSE), and nominal interval coverage remains inadequate at 19.4%; no production or
automatic-cleaning claim is made.

The peak-aware follow-up did not use Theoph numerically in training, checkpoint
selection, or acceptance, but prior plots influenced its architecture; Theoph is
therefore development evidence, not untouched external validation. It added
early-dense synthetic schedules, Cmax/Tmax/peak-region supervision, and a gated
temporal encoder, then applied locked route and mechanism gates. It failed 49/51 reported strata;
aggregate held-out log RMSE is 2.780 and Cmax error is 34.6%. Because the corpus gate
failed, a later user-requested Theoph run is a development diagnostic only, not a
model-selection or acceptance result.

![Failed peak-aware neural-ODE Theoph diagnostic](theoph_peak_aware_neural_ode_failed.png)

The complete-profile median trajectories look superficially plausible, but held-out
Theoph log RMSE is 0.525 versus interpolation's 0.214, nominal 90% coverage is 5.6%,
and draw-mean exposure is unstable. See
[`peak_aware_neural_ode_failed_summary.json`](peak_aware_neural_ode_failed_summary.json)
for route and absorption tables and the explicit anti-overfitting protocol.

The remaining artifacts below are historical experiments that motivated the scope
change.

The pinned 2026-08-25 external assessment is summarized in
[`theoph_assessment_summary.json`](theoph_assessment_summary.json); its corresponding
synthetic training configuration and loss report are in
[`theoph_training_report.json`](theoph_training_report.json).
The per-subject full-profile AUC-last comparison is in
[`theoph_auc_last_before_after.csv`](theoph_auc_last_before_after.csv).
The observed-versus-reconstructed profile overlay is generated by R and retained as
[`theoph_observed_vs_ml.png`](theoph_observed_vs_ml.png):

![Observed Theoph concentrations overlaid with ML-predicted profiles](theoph_observed_vs_ml.png)

The checkpoint, extracted Theoph CSV, and verbose generated report are not vendored.
Their hashes are retained in the summary. Reproduce them with the commands in
`crates/opnca-ml/README.md`; reproduce the plot from that report with
`scripts/plot_theoph_reconstruction.R`. The summary is deliberately a negative result: the
prototype failed the external adoption gate.

That pinned result is the v1 baseline. The subsequent v2 code expands oral absorption
and disposition families, retains constant-rate IV infusion training, randomizes
context masks, supervises clean synthetic trajectories, accepts typed observed-NCA or
external endpoint-summary tensors, and trains against a multi-endpoint objective.

The corresponding full v2 assessment is also a negative result. Its compact protocol
and hashes are in [`theoph_v2_assessment_summary.json`](theoph_v2_assessment_summary.json),
the training configuration is in
[`theoph_v2_training_report.json`](theoph_v2_training_report.json), and the full-profile
AUC table is in
[`theoph_v2_auc_last_before_after.csv`](theoph_v2_auc_last_before_after.csv).

![V2 observed Theoph concentrations overlaid with ML-predicted profiles](theoph_v2_observed_vs_ml.png)

V2 moved the failure from underexposure to severe overexposure: mean reconstructed
AUC-last is 4.81 times observed, held-out log RMSE is 2.650, and nominal 90% coverage
is 0%. The route-inconsistent time-zero spikes and narrow intervals reject the current
decoder/objective combination despite the richer training corpus.

The replacement PK-informed neural ODE also failed its expanded synthetic gate and a
user-requested exploratory Theoph run. The 1,024-profile training report is
[`theoph_pk_ode_training_report.json`](theoph_pk_ode_training_report.json), and the
compact external result is
[`theoph_pk_ode_assessment_summary.json`](theoph_pk_ode_assessment_summary.json).
Oral held-out log-RMSE was 2.456; Theoph held-out log-RMSE was 17.046, with a delayed
absorption peak and mean full-profile AUC-last 2.245 times observed.

A subsequent batched direct-fit diagnostic bypassed the encoder. On 40 clean held-out
synthetic oral profiles, direct decoder log-RMSE was 0.024; on Theoph postdose points
it was 0.077, compared with 16.270 for the amortized complete-profile reconstruction.
The `lag = 0`, `F = 1` ablation remained close at 0.052 synthetic and 0.082 Theoph
postdose log-RMSE. Known synthetic parameter recovery was nevertheless poor, including
99.9% median relative lag error, so curve expressivity does not resolve
non-identifiability. The compact result is
[`oral_ode_direct_fit_summary.json`](oral_ode_direct_fit_summary.json).

![Amortized versus directly fitted Theoph profiles](theoph_oral_ode_direct_fit_diagnostic.png)

The direct curves use complete targets and are diagnostic fits, not external
predictions. The figure also retains the positive declared-time-zero concentrations
for subjects 1, 7, and 10, which a single-dose oral ODE initialized at time zero
cannot structurally reproduce. Recreate it with
`scripts/plot_oral_ode_diagnostic.R` from the verbose diagnostic and exploratory
assessment reports; those large generated JSON files and the checkpoints are not
vendored.

The next corpus revision adds Michaelis–Menten absorption and elimination as separate
truth factors, independently delayed double peaks, and mechanistic three-compartment
disposition. Its 1,024-profile training run completed only after reducing the learning
rate from 0.001 (non-finite at epoch 69) to 0.0005. The completed run still failed:
oral log-RMSE was 2.325, parallel absorption 5.684, and three-compartment disposition
2.477. Joint mechanism gates expose errors as high as 8.008. See
[`expanded_mechanism_training_summary.json`](expanded_mechanism_training_summary.json).

![Expanded PK-ODE marginal mechanism gates](expanded_mechanism_gates.png)

The dashed log-RMSE threshold is 1.0. Marginal passes do not override the failed
aggregate and joint-mechanism gates or establish parameter recovery. Recreate this
figure from the verbose report with `scripts/plot_expanded_mechanism_gates.R`.

Direct fitting still approximates the expanded clean curves at 0.0216 log-RMSE, but
known compatible parameter recovery remains poor. That result is in
[`expanded_oral_direct_fit_summary.json`](expanded_oral_direct_fit_summary.json); it
reinforces decoder expressivity and non-identifiability simultaneously.

Two additional public sources were audited without flattening their event semantics:

- [`phenobarb_compatibility_audit.json`](phenobarb_compatibility_audit.json): 59
  neonatal subjects, 589 dose rows, 155 concentrations, and multiple doses in 56
  subjects; route is not declared.
- [`admiral_pk_compatibility_audit.json`](admiral_pk_compatibility_audit.json): the
  public Admiral example's simulated xanomeline PC/EX data use repeated transdermal
  patches, with 4,572 populated concentration records.

Both are external gates for future event-aware models. Neither is a valid single-dose
oral PK-ODE v0 assessment.
