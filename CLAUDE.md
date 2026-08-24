# opnca

`opnca` implements pharmacokinetic Noncompartmental Analysis (NCA) as a composition of
whole-batch tensor operators — scans, masked selections, reductions, gathers, small
batched optimizations — over named axes (study, subject, period, analyte, sampling
time, imputation replicate), instead of as an outer loop over individual
concentration-time profiles. Proposed method name: **Tensor-Native Operator
Noncompartmental Analysis (TNO-NCA)**.

## What opnca is (and isn't claiming)

Central thesis (spec §1.1): a broad, practically important class of NCA estimands can be
written as one batch computation `F_θ: (C, A, M, D, Q) → (Y, G)` — concentration tensor,
actual-time tensor, observation-state masks, dose/route/interval metadata, and
quantification-limit metadata in; estimates plus status/quality/provenance out — using a
modest, reusable vocabulary of tensor operators, with no outer scientific loop over
individual profiles.

The strong, defensible claim this project should actually make (spec §18), quoted
because it's easy to overstate if paraphrased loosely:

> A broad class of NCA calculations can be expressed as an explicit tensor-operator
> graph over actual sampling times, concentration values, and observation-state masks.
> For ordinary terminal-phase suffix selection, batch-wide reverse sufficient-statistic
> scans evaluate all eligible regression candidates in linear rather than naïvely
> quadratic work. Performance claims can be separated into mathematical reuse and
> tensor-execution effects by comparison with both naïve and rolling-sufficient-statistic
> profile-wise Rust reference implementations.

Claims to actively avoid (spec §18) — if a PR description, doc, or benchmark writeup
drifts toward any of these, stop and rephrase:

- "All NCA metrics are linear matrix multiplications." (Only linear AUC is; AUMC is
  generally quadratic in time, log-AUC is nonlinear in concentration — see spec §4.1.)
- "A tensor backend guarantees faster execution."
- "Subject-level parallelism is the methodological novelty." (It explicitly isn't —
  spec §Executive summary.)
- "A Rust-versus-R speed comparison proves an algorithmic advantage."
- "Censored all-candidate likelihood optimization has the same linear complexity as
  ordinary least-squares suffix scanning." (It doesn't in general — spec §7.7.)
- "Missing values can be recovered without identifying assumptions."
- "Actual-time handling requires reconstructing concentrations at nominal times." (It
  never does — spec §3.2, §5.3.)
- "Every GPU backend supports scientifically appropriate double precision."

## Source of truth

`docs/opnca_tensor_native_specification.md` (2,325 lines) is authoritative for anything
this file doesn't cover. This file is a map and a set of standing rules, not a
substitute. Section pointers for what comes up most often:

`docs/opnca_associative_pharmacokinetic_operators.md` (added 2026-08-24, issue #12) is
a companion research/design doc, not a replacement for the spec above — it formalizes
NCA summaries as ordered associative merge operators ("Associative Pharmacokinetic
Summary Operators", APSO) and lays out a 6-stage adoption roadmap. See "Current stage"
below for which stage has actually been implemented so far.

| Need | Spec section |
|---|---|
| Named tensor axes, mask taxonomy, layout choices | §3 |
| Tensor-operator vocabulary, the linear/bilinear/nonlinear operator algebra | §4 |
| Exposure integration (AUC/AUMC, partial intervals, threshold duration) | §5 |
| Metric-to-tensor-expression mapping (Cmax, CL, Vss, steady-state, urine) | §6 |
| Terminal-slope reverse-scan algebra, candidate selection, censored regression | §7 |
| Missingness/BLQ taxonomy, censored likelihood, multiple imputation | §8 |
| Sparse/destructive-sampling composite variance | §9 |
| Tensor-native execution definition, complexity table, where tensor loses | §10 |
| Rust workspace layout, backend/engine trait contracts, numerical policy | §11 |
| Reference-engine fairness invariants, benchmark matrix, PKNCA's role | §12 |
| CLI/config/R interface shapes | §13 |
| Validation layers, fixture design, reproducibility artifacts | §14 |
| Phased development plan and gates | §15 |
| Risk register | §17 |
| Exact claim wording | §18 |

## Non-negotiable constraints

These are load-bearing, not aspirational — pulled directly from the spec because
violating any of them quietly invalidates the project's actual scientific claim, even if
the code still "works":

- **The production tensor engine must never dispatch a per-profile loop as its execution
  unit** (spec §10.1). `for profile in batch.profiles() { calculate_one(profile) }`,
  parallelized or not, is explicitly *not* the tensor-native architecture — it's what
  the separate `reference` engine exists to be.
- **The `reference` engine must be independently implemented**, not sharing algorithm
  code with the tensor engine (shared low-level numerical helpers like a stable log-CDF
  are fine; the actual computations are not), and must support **both**
  `RefitEachSuffix` and `RollingSufficientStatistics` terminal modes (spec §7.5, §11.5,
  §12.3). Losing either mode breaks the three-condition benchmark story
  (`reference:refit` / `reference:rolling` / `tensor`) that separates "mathematical
  reformulation" from "tensor execution benefit" — the whole point of building a sister
  engine at all.
- **Benchmark fairness invariants** (spec §12.2): identical toolchain, release flags,
  hardware, `f64` semantics, policy config, and thread count — primarily **one thread**
  — for both engines in primary comparisons. **PKNCA is a scientific correctness
  comparator, never the speed baseline** (spec §12.7) — a Rust-vs-R timing comparison
  conflates language runtime with algorithmic improvement and must not be reported as
  evidence of the tensor claim.
- **Model-assisted estimates must always be distinguishable from observed-only
  estimates** in output (spec §8.3, §11.11 — `ModelAssistedEstimate` /
  `MultipleImputationEstimate` quality flags). Censored-likelihood or imputed values
  are a *different estimand*; never blend them into a plain result silently.
- **`f64` CPU (`ndarray` backend) is the default and only assumed-correct backend**
  (spec §11.7, §11.9). No claim of universal GPU/accelerator viability or double-precision
  support — any alternative backend must prove masked-scan/gather/reduction correctness
  and a measured (not assumed) advantage including transfer/compile/tensorization cost.
- **PKNCA is AGPL-3.** Don't vendor or redistribute its source in this repo; keep
  independently-generated comparison fixtures and independently-implemented `opnca`
  formulas clearly separated from it (spec §12.7).
- **No GitHub Actions until September 2026.** Don't create `.github/workflows/` files,
  don't check CI/Actions run status, and don't propose "add CI" as a blocker for
  anything in this window. Revisit after 2026-09-01 — this is a temporary account/tooling
  limitation, not a decision about the project.

## Current stage

**Phase 5 closed 2026-08-24 — Phase 6 (CLI, R frontend, and user diagnostics) is
next** (issue #7, spec §15).

**Phase 0** (issue #1): independent-reviewer sign-off against the existing spec text
(no spec edits needed) confirmed every performance/correctness claim is either a
closed-form proof, an explicit architectural contract, or hedged as requiring
measurement. Carried-forward note: spec §1.2 hypothesis 2 (actual-time irregularity
needs no tensor-native departure) is really an implementation-verification claim,
worth remembering during actual-time-handling code review.

**Phase 1** (issue #2) built the Cargo workspace and its first four crates —
`opnca-types`, `opnca-policy`, `opnca-backend-api`, `opnca-backend-ndarray` — with
`NdarrayBackend` implementing `TensorNcaBackend` (spec §11.3) over dense
`[profile, time]` arrays.

**Phase 2** (issue #3) added `opnca-reference-engine` and `opnca-tensor-engine`
(Cmax/Tmax/linear-AUC-last on both, plus real terminal-slope candidate selection —
spec §7.1-§7.4 — on the reference engine in both `RefitEachSuffix` and
`RollingSufficientStatistics` modes), `opnca-validation` (differential-testing
harness), and the `opnca-benches` Criterion package (`auc.rs`, `terminal.rs`). See
`crates/README.md` for current per-crate status and issues #2/#3's closing comments
for the full write-ups.

**Phase 3** (issue #4) added the fused exposure kernel
(`FusedNcaKernels::integrate_segments`, linear and linear-up/log-down, plus
`opnca-backend-ndarray::numerics`'s stable `phi1`/`phi2` helpers) and
`searchsorted_right_time`, then built Cmin/Tmin/Clast/Tlast, AUC/AUMC-last in both
integration methods, and `L=0`-only partial-interval AUC (both a cumulative-reuse
and a naive-reintegration form) independently on `opnca-tensor-engine::exposure` and
`opnca-reference-engine::exposure`. Gate met via analytical closed-form fixtures,
cross-engine differential proptests (which caught and fixed a real tensor-side
bridging bug in partial-AUC boundary snapping), algebraic property tests, and
`benches/partial_interval.rs` (~12x reuse-vs-naive win at K=64). See issue #4's
closing comment for the full write-up.

**Phase 4** (issue #5) added the terminal-slope/extrapolation surface.

- `opnca-backend-api`/`opnca-backend-ndarray` gained
  `FusedNcaKernels::reverse_terminal_statistics` (spec §7.2/§11.4): one backward pass
  updating all six running sufficient-statistic accumulators (`n, S_x, S_y, S_xx,
  S_xy, S_yy`) together, retained at every raw time position as that position's
  terminal-suffix candidate.
- `opnca-tensor-engine::terminal` and `opnca-reference-engine::terminal` both gained
  candidate scoring (Qxx/Qxy/Qyy, OLS slope/intercept, R²/adjusted R²), the PKNCA
  two-stage selection rule (best-adjusted-R² first, then a decaying-slope-and-near-
  best mask) with both `CompatibilityMode::Pknca` and `SignFirst` variants, and
  half-life/AUC∞/AUMC∞ diagnostics (both `_obs` and fitted-line `_pred` variants) plus
  percent-AUC-extrapolated — independently written (the tensor side composes
  `reverse_terminal_statistics` plus elementwise tensor ops and a composite-score
  `masked_argmax_time` reduction for the lexicographic selection; the reference side
  extends its existing per-profile `select_terminal`/`terminal_diagnostics`
  functions). `TerminalSelectionPolicy.min_adjusted_r2`, `.min_half_life_span`, and
  `.max_auc_extrapolated_pct` — a documented gap carried forward from Phase 2/3 — are
  now applied as candidate-eligibility filters in both engines.
- Gate ("All terminal candidates are produced by batch scans, and measured scaling
  distinguishes quadratic naïve behavior from linear sufficient-statistic behavior")
  is met by: `opnca-backend-ndarray`'s own `reverse_terminal_statistics` unit tests
  (hand-computed suffix sums); `opnca-tensor-engine::terminal`'s unit tests (exact
  monoexponential lambda_z/half-life/AUC∞ recovery, a `min_adjusted_r2`-rejection
  case); `opnca-validation/tests/analytical_terminal.rs` (the exact
  `AUC_last + Clast/lambda_z = C0/lambda_z` identity, both engines);
  `opnca-validation/tests/terminal_vs_reference.rs` (200-case proptest: tensor vs
  reference agreement on selected-candidate existence and every diagnostic when one
  is selected); and `benches/terminal.rs`'s completed three-condition comparison
  (`reference:refit`/`reference:rolling`/`tensor`, T=12..96, N=64) — a `--quick` run
  showed `refit` growing ~10.8x over T=12→96 (trending toward the predicted `O(T²)`)
  against `rolling`'s ~5.8x and `tensor`'s ~8.0x (both closer to linear); see
  `benches/README.md`'s "Latest measured results" for the full table, including the
  honest finding that `tensor` carries a higher constant-factor overhead than
  `rolling` at this N despite matching its asymptotic order — not claimed as a tensor
  speed win, per spec §18.
- `terminal_vs_reference.rs`'s proptest caught a real fixed-tolerance test bug (not an
  engine bug): near a decaying-but-nearly-flat candidate, `1/lambda_z`-scaled
  quantities (half-life, AUC∞) can legitimately swing by large absolute amounts from
  a `lambda_z` difference that's tiny in both absolute and relative terms — exactly
  the cancellation sensitivity spec §7.3 warns about. Fixed by asserting relative-or-
  absolute agreement (`close_enough`, relative once magnitude exceeds 1.0) instead of
  a fixed absolute tolerance for `half_life`/`auc_inf_obs`/`pct_auc_extrapolated_obs`.
- 51 `cargo test` cases pass across the workspace (several are `proptest` suites at
  200 cases each), `cargo clippy --workspace --all-targets` is clean, `cargo fmt
  --check` is clean, and all three bench targets build and run under `cargo bench
  --bench <name> -- --test`.
- `benches/README.md` now carries a dated "Latest measured results" table for all
  three bench targets (not just `terminal.rs`) — keep it updated whenever a change
  could plausibly move these numbers, rather than letting it drift stale.

**Phase 5** (issue #6) added the dose/route, steady-state, and urine surface.

- `opnca-tensor-engine::dose` and `opnca-reference-engine::dose` both gained CL/Vz
  (IV) or CL/F, Vz/F (extravascular), MRT∞, the infusion-duration-corrected
  MRT_system/Vss (spec §6.4); AUCtau (reusing Phase 3's `partial_auc_reuse`
  machinery, `BatchMetadata.interval_bounds` read as each profile's own dosing
  interval `tau`), steady-state Cmax/Cmin/Cavg, fluctuation/swing/peak-trough ratio,
  and the accumulation ratio via an explicit `BatchMetadata.first_dose_profile_index`
  join (spec §6.5); urinary amount/fraction excreted and renal clearance (spec §6.6,
  new `BatchMetadata.urine: Option<UrineCollectionData>`); and dose-normalized
  Cmax/AUC-last (spec §6.7, new `MetricId::CmaxDoseNormalized`/
  `::AucLastDoseNormalized`) — independently written per CLAUDE.md's non-negotiable
  constraint (the tensor side reduces urine-interval completeness via
  `masked_sum_time` with no per-profile loop at all; the reference side uses a direct
  per-profile `all(...)`-style check).
- Every route- or completeness-gated value carries a companion `Array2<bool>`
  (tensor) / `Option<f64>` (reference) identifiability signal computed the same
  batch-first way as every value itself (spec §11.11: "quality masks should be
  computed in batch ... gathered or expanded into output records only at the
  presentation boundary") — `QualityFlag::RouteMetricNotIdentifiable`/
  `::UrineCollectionIncomplete` (the latter new this phase) are what a Phase 6
  presentation layer would gather these into; that gathering step itself isn't
  implemented yet (no phase has wired `MetricResult`/`QualityFlag` output records to
  either engine so far — Phase 5 is the first phase to actually compute the
  underlying masks the gate's "useful quality flags" language calls for).
- Gate ("Route-specific identifiability rules are correct and unsupported metrics
  fail with useful quality flags") is met by: per-engine unit tests covering IV
  bolus (CL/Vz/Vss identifiable, CL/F not), extravascular (the reverse), IV infusion
  (MRT_system's duration correction), the `RoutePolicy.require_identifiable_
  systemic_volume` opt-out switch, steady-state AUCtau/extrema/ratios on a hand-
  computed linear ramp, the accumulation-ratio join, and urine completeness gating
  (both engines; 9 new tensor-side, 5 new reference-side); `opnca-validation/tests/
  analytical_dose.rs` (closed-form CL/Vz/Vss on a one-compartment IV-bolus
  monoexponential decline, both engines: `MRT_inf = 1/lambda_z` exactly, so
  `CL = dose·lambda_z/C0`, `Vz = Vss = dose/C0`); and `opnca-validation/tests/
  dose_vs_reference.rs` (five proptest suites: dose metrics under each of the three
  routes, steady-state metrics, and urine metrics — tensor/reference agreement on
  both identifiability and value). 71 `cargo test` cases now pass across the
  workspace (up from 51 at Phase 4 close), `cargo clippy --workspace --all-targets`
  is clean, and `cargo fmt --check` is clean.
- While writing `dose_vs_reference.rs`, `exposure_vs_reference.rs`'s
  `aumc_last_hybrid`/`aumc_last_linear` assertions were caught failing on a
  previously-unexplored random case (a fixed `1e-5` absolute tolerance is too tight
  once AUMC reaches magnitudes in the thousands) — the same cancellation-sensitivity
  class Phase 4 already fixed once for terminal quantities, not a Phase 5 change
  itself. Fixed the same way: relative-or-absolute agreement instead of a fixed
  absolute tolerance. Carried-forward note in case a similar scale-sensitive
  assertion surfaces again elsewhere.

Interpretive/scope decisions made during Phase 5, worth knowing before touching this
code:
- `BatchMetadata.interval_bounds` (`[profile, 1]`) is read as each profile's own
  dosing-interval duration `tau`, not given any other interpretation.
- Each profile is assumed to already hold exactly one steady-state dosing interval's
  worth of data for Cmax,ss/Cmin,ss — segmenting a longer multi-dose profile into
  per-interval occasions itself is not implemented (later-phase surface).
- Renal clearance uses `AUC_last` (plasma) as spec §6.6's `AUC_plasma,matched` —
  matching the urine collection window to an arbitrary plasma partial-AUC interval is
  deferred; only the common case (urine collection spans the whole observed plasma
  profile) is supported.
- `RoutePolicy.require_identifiable_systemic_volume` is read as an opt-out switch for
  whether `Vss` is ever computed at all, not as a relaxation of route identifiability
  — spec §6.4's ban on an identifiable systemic `Vss` under extravascular dosing is
  unconditional and always enforced regardless of this flag's value.
- Cross-analyte parent/metabolite ratios and period-to-period exposure ratios (spec
  §6.7) need an analyte/period join axis the dense `[profile, time]` representation
  doesn't yet materialize — deferred, not attempted. Dose-normalized Cmax/AUC, needing
  no join, are implemented.
- No new `benches/` target was added this phase — dose/steady-state/urine metrics are
  all `O(N)` elementwise-or-single-reduction computations with no complexity claim to
  demonstrate (unlike Phase 3's partial-AUC reuse or Phase 4's terminal scan). As a
  post-close follow-up (2026-08-24), `benches/auc.rs` gained a second bench group
  (`exposure_metrics`, alongside the original `simple_metrics`) closing a
  Phase-3-through-4 documentation gap noted below, and `benches/README.md`'s "Latest
  measured results" were refreshed for all three existing targets — see that file.

**Interlude between Phase 5 and Phase 6, 2026-08-24 (issue #12)** — not a new phase;
phases stay sequential per spec §15, and Phase 6 is still next.

- Added `docs/opnca_associative_pharmacokinetic_operators.md`, a companion doc
  formalizing NCA summaries as ordered associative merge operators (APSO) with a
  6-stage adoption roadmap (see "Source of truth" above). Reviewed and judged sound:
  appropriately hedged, doesn't drift into any of the "claims to actively avoid" list
  above, and largely formalizes what Phase 3-5 already built (the exposure
  bridge-merge machinery already *is* this algebra; the reverse sufficient-statistic
  scan already *is* a reverse associative scan).
- Implemented the doc's **Stage 3 only** ("centered terminal-regression states"):
  `TerminalStatistics` (`opnca-backend-api`/`opnca-backend-ndarray`) and the reference
  engine's `RollingSufficientStatistics` mode (`opnca-reference-engine::terminal`,
  `candidates_rolling`) both switched from raw sufficient-statistic sums
  `(n, S_x, S_y, S_xx, S_xy, S_yy)` to numerically stable centered-moment pairwise
  merges `(n, mean_t, mean_y, M_tt, M_ty, M_yy)`, via an online (Welford/Chan/Pébay)
  update — independently written in each crate, per the reference/tensor
  non-sharing constraint. `RefitEachSuffix` intentionally kept raw sums as the
  naive/complexity baseline. Both `opnca-tensor-engine::terminal` and
  `opnca-reference-engine::terminal`'s `ols_from_*` helpers were updated to consume
  the new fields; `Qxx/Qxy/Qyy` are now read directly as `M_tt/M_ty/M_yy` rather than
  computed via `S_xx - S_x^2/n`-style conversion. All prior terminal tests
  (hand-computed unit tests, the 200-case tensor-vs-reference differential proptest,
  the monoexponential analytical fixture) still pass; the two ndarray unit tests that
  hand-asserted raw sums were rewritten for the centered-moment fields, and a new
  `opnca-validation/tests/analytical_terminal.rs` fixture exercises a large
  log-concentration offset.
- **Honest scope caveat, worth remembering before citing this as a stability win**:
  the design doc's own motivating example (§13) is large *absolute timestamp*
  cancellation. That specific failure mode was already structurally prevented before
  this change — Phase 4's time-origin centering (spec §7.3) anchors every terminal
  candidate at the same last-eligible-time point, so an epoch offset cancels out
  regardless of sufficient-statistic representation; it was never a live bug here. The
  log-concentration axis has no analogous centering and was the honest target of this
  change, but empirically (`analytical_terminal.rs`'s new fixture, verified against a
  raw-sum simulation) the achievable magnitude-to-spread ratio on that axis is bounded
  by `f64`'s exponent range (`y = ln(C)` stays roughly within `[-700, 700]`), so the
  measured improvement over raw sums is a modest single-digit-to-low-hundreds factor,
  not orders of magnitude, and no fixture in this codebase demonstrates raw sums
  actually failing outright. Adopted anyway because it's the literature-standard,
  more-robust idiom the design doc recommends and removes the one axis with zero
  existing safeguard — not because it fixes a demonstrated bug.
- `benches/terminal.rs` was rerun (`--quick`) and `benches/README.md`'s table
  refreshed; new numbers are within normal run-to-run noise of the prior table (a few
  extra flops per accumulated point for online mean-tracking, not a complexity
  change) — see that file's "Latest measured results".
- Filed [issue #17](https://github.com/jprybylski/opnca/issues/17) for an unrelated
  pre-existing bug noticed while running the full test suite for this work: a
  proptest-discovered `aumc_last_hybrid` tensor-vs-reference tolerance mismatch in
  `exposure_vs_reference.rs`, confirmed (via `git stash`) to reproduce on unmodified
  `main` — not a regression from this change, not fixed here, out of scope.
- Doc stages deliberately **not** implemented here. Audited against currently open
  issues (2026-08-24) so this doesn't need re-deriving next time: Stage 2 (missing-
  value identity/barrier states, bridge vs. no-bridge) is substantively #8 (Phase 7).
  Stage 4's remaining piece (retaining a full PKNCA candidate frontier beyond the
  existing two-stage selection rule, which is already correct) isn't separately
  tracked but is low-priority per the doc's own "two-stage is likely simpler" framing.
  Stage 5 (execution-strategy exploration) is #13 (I/O-fusion)/#14 (SIMD)/#15
  (benchmark matrix). Stage 6's imputation-replicate axis is #10; differentiation/
  accelerator-resident work is #16. **Not tracked anywhere**: streaming updates (doc
  §23), segment-tree local point-correction (doc §24), and multi-dose segmented-scan
  resets for per-interval steady-state occasions (doc §21 — the mechanism for the gap
  already flagged in the Phase 5 notes above). Issue #12 was reopened 2026-08-24 to
  hold these three as next steps rather than opening a near-duplicate issue.

Interpretive/scope decisions made during Phase 4, worth knowing before touching this
code:
- The eligibility mask `B` (spec §7.1) is `usable & concentration > 0`, optionally
  excluding `Tmax` and earlier via `TerminalSelectionPolicy.exclude_tmax`. Manual
  override masks (spec §7.6), BLQ inclusion/exclusion, and a restricted manual
  terminal window are not implemented — later-phase surface (Phase 6/7).
- Time-origin centering (spec §7.3) is always applied, anchored at each profile's own
  last *eligible* time; `NumericalPolicy.time_origin_centering` is not wired up to
  disable it — same "documented, not wired" pattern as Phase 3's
  `IntervalPolicy.out_of_support`.
- The tensor engine expresses spec §7.4's lexicographic candidate selection (maximize
  point count, then adjusted R², then earliest start) as a single composite score
  (`n * 4.0 + normalize(adjusted_r2)`) reduced through the existing single-key
  `masked_argmax_time` primitive, whose own earliest-index tie-break supplies the
  tertiary rule for free — a documented technique for expressing multi-key
  lexicographic selection without a new "masked argmax by two keys" backend
  primitive.
- `.min_half_life_span` is read as spec §6.3's "number of terminal half-lives"
  (`terminal span / half_life`), not a raw time span — the more common PKNCA-style
  reading, but a naming ambiguity worth remembering if a fixture disagrees.
- Terminal span is measured to each profile's overall last usable observation
  (`Tlast`), not the log-slope centering anchor (last *eligible* time) — they
  coincide unless the very last usable point is itself ineligible (e.g. nonpositive
  concentration), a BLQ-adjacent case out of this phase's scope.
- `benches/auc.rs` benchmarked only Phase 2's original `compute_simple_metrics`
  through Phase 4 close, not Phase 3's richer `compute_exposure_metrics` — closed
  post-Phase-5 (2026-08-24) by adding a second `exposure_metrics` bench group
  alongside the original `simple_metrics` one, see `benches/README.md`.

Known gaps left open on purpose, carried into Phase 6/7/8:
- `MetricResult`/`QualityFlag`/`ResultStatus` output records are still not assembled
  by either engine — every phase so far (including Phase 5's route/completeness
  identifiability masks) computes the underlying batch masks but stops short of
  gathering them into presentation-layer records — explicitly Phase 6.
- Cross-analyte parent/metabolite ratios and period-to-period exposure ratios (spec
  §6.7) need an analyte/period join axis not yet materialized — no phase currently
  scheduled; revisit if a later phase's multi-analyte work makes it natural.
- Multi-dose profile segmentation into per-interval steady-state occasions (Phase 5
  assumes one profile row is already one dosing interval) is not implemented — no
  phase currently scheduled.
- BLQ handling is still absent from both engines — Phase 7.
- Censored terminal regression (spec §7.7) and manual/hybrid terminal override masks
  (spec §7.6) are not implemented — Phase 6 (CLI/manual overrides) and Phase 8
  (censored likelihood) respectively.

## Resuming work ("continue work")

Don't guess the next step from memory — re-derive it, since issue state is the source of
truth and this section will lag:

```
gh issue list --repo jprybylski/opnca --state open
gh project item-list <project-number> --owner jprybylski --format json
```

Unlike the sibling `~/postre` workspace (which has three genuinely parallel repos/tracks),
**opnca's phases are sequential**, per spec §15's gates — each phase's gate condition
should hold before the next phase's work starts. So the right next issue is normally just
the lowest-numbered open `Phase N` issue, unless the user names something else
explicitly. If a later phase's work seems to require something an earlier phase's gate
was supposed to guarantee, that's a signal the earlier phase isn't actually done — flag
it rather than working around it.

After finishing work on a phase (or a meaningful slice of one), update the "Current
stage" section above the way `~/postre`'s repos do: what's now real, what interpretive
decisions were made and why, what known gaps were left deliberately open. That narration
is what the next "continue work" session reads first — a stale or missing update here
costs the next session real re-derivation time.

## Repo layout

Single monorepo (spec §11.1's own proposed layout, adopted as-is):

```
opnca/
  CLAUDE.md
  README.md
  docs/opnca_tensor_native_specification.md   # authoritative spec
  crates/            # 4 of 11 planned crates exist (Phase 1); see crates/README.md
  bindings/r/        # not yet created — Phase 6; extendr R package
  benches/           # not yet created — Phase 2+; Criterion harness, 5 targets
  validation/
    analytical/      # Layer 1 — exact closed-form fixtures
    pknca-fixtures/  # Layer 3 — PKNCA comparison fixtures (AGPL-3, not vendored)
    randomized/      # Layer 2 — tensor-vs-reference differential testing
    reports/         # generated output only, nothing hand-written
```

## Setup

Standard Cargo workspace at repo root.

```
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```

`Cargo.lock` is gitignored (pre-existing repo decision, from when this was a
placeholder scaffold) — this is a library workspace with no binary crate yet, so an
uncommitted lockfile isn't a reproducibility problem the way it would be for the future
`opnca-cli` binary. Revisit once `opnca-cli` exists.
