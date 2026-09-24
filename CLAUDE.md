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
- **GitHub Actions enabled (September 2026).** GitHub Actions workflows are now active
  (`.github/workflows/pages.yml` manages documentation deployment to GitHub Pages).

## Current stage

**Docs site migrated from a hand-rolled Jekyll theme to `just-the-docs`, closing
issue #46, 2026-09-23.** Issue #46 ("Chapter 17 of the user guide isn't in the
sidebar") traced to `docs/_config.yml`'s hand-maintained `navigation:` YAML
array being fully decoupled from the real files under `docs/guide/` —
`17_optimal_sampling_design.md` built and was reachable by direct URL, but
nobody had added it to that list, so it was invisible in nav. The issue called
a reminder-hook fix a "bandage"; the actual fix needed to be structural. The
sibling project `~/lengua` already solves this the right way via the
`just-the-docs` theme, whose sidebar is generated entirely from each page's own
front matter (`nav_order`/`parent`/`has_children`) — there is no separate list
to forget to update, ever again.

- **Adopted `remote_theme: just-the-docs/just-the-docs@v0.12.0`** (pinned, unlike
  lengua's unpinned `HEAD` — deliberate: opnca wants reproducible builds; the two
  repos are not required to match on this point). Confirmed via rubygems.org
  dependency data that the `github-pages` gem this repo's `docs/Gemfile` already
  pulls in already depends on `jekyll-remote-theme` — no Gemfile change needed,
  and `.github/workflows/pages.yml` needed zero changes (confirmed byte-identical
  to lengua's already-working production workflow; `actions/jekyll-build-pages@v1`
  doesn't care which theme `_config.yml` names).
- **Not a plain adoption of the theme's stock look, per explicit instruction**:
  opnca's existing color identity (the CSS custom properties in the now-deleted
  `assets/css/style.css` — sky-blue `#0284c7` primary, slate text/background,
  amber/red/blue callout tints) was ported into just-the-docs' own theming hooks
  rather than accepting the default purple-tinted scheme or lengua's plain
  unmodified `color_scheme: dark`: `_sass/custom/setup.scss` re-points the
  theme's named `blue`/`red`/`yellow` color slots at opnca's real hex values;
  `_sass/color_schemes/opnca.scss` (referenced via `color_scheme: opnca`) sets
  the semantic body/link/sidebar/code variables from the old palette;
  `_sass/custom/custom.scss` restores the old callout background tints that
  just-the-docs' own built-in callout CSS doesn't provide (border/shadow only).
  All three SCSS hook locations and the exact callout IAL class syntax
  (`{: .important }`, not `.callout.callout-important`) were confirmed by reading
  the actual just-the-docs v0.12.0 source (`_includes/css/just-the-docs.scss.liquid`,
  `_includes/css/callouts.scss.liquid`), not just its docs prose.
- MathJax and Mermaid support (both load-bearing — 11 guide chapters plus the
  main spec doc use ` ```mermaid ` fences; several chapters use `$...$`/`$$...$$`
  LaTeX) were carried over **verbatim** into a new `_includes/head_custom.html`
  (the theme's own documented local-override hook, confirmed at the exact
  `{% include head_custom.html %}` line in its `_includes/head.html`).
  Deliberately did *not* switch to just-the-docs' own native `site.mermaid`
  support — its `.language-mermaid` selector reads raw `textContent` and hadn't
  been verified against Rouge's exact DOM shape here; kept the existing working
  dual-shape-handling script instead, and left `site.mermaid` unset so the
  theme's own mermaid include never fires.
- **A real, independent gap found during verification**:
  `docs/opnca_information_geometry_research.md` had **no front matter at all**
  (confirmed — the file started straight at its `#` heading). It was rendering
  correctly on the live site anyway, evidently carried by GitHub Pages' own
  always-on plugin set (`jekyll-optional-front-matter` etc., not anything in this
  repo's own `plugins:` list) — exactly the kind of implicit, undocumented
  behavior this migration exists to get rid of. Given a full front-matter block
  (`title`/`description`/`parent: "Specifications & Theory"`/`nav_order: 3`) from
  scratch, matching its two sibling spec docs.
- Two new section-landing pages were added — `docs/guide/index.md` ("User Guide",
  `has_children: true`) and `docs/specifications.md` ("Specifications & Theory",
  `has_children: true`) — since just-the-docs requires a `parent:` value to name
  a real page, and neither section previously existed as an actual page (only as
  a label inside the old `navigation:` array).
- All 20 existing content pages got `nav_order`/`parent` front matter added (no
  other content changed): the 17 guide chapters' `nav_order` mechanically reuses
  each file's own existing numeric filename prefix; the 3 top-level spec docs got
  `parent: "Specifications & Theory"` plus `nav_order: 1`/`2`/`3`.
  `docs/index.md` kept its existing `title: "opnca user guide"` unchanged (a
  confirmed decision — the old sidebar's separate, shorter "Overview" label goes
  away, since just-the-docs has no separate short-nav-label field; renaming the
  page's real `title:` would have changed the visible on-page H1 banner, which
  was out of scope for a front-matter-only migration).
- Deleted as fully superseded: `_layouts/default.html`, `_includes/{head,header,
  sidebar,footer}.html`, `assets/js/search.js` (133 lines — replaced by
  `search_enabled: true`), `assets/css/style.css` (489 lines — its palette, fonts,
  and callout tints were all ported forward into the three new `_sass/` files
  above; everything else is the theme's job now). No sidebar subtitle ("TNO-NCA
  Engine") was carried forward — a confirmed decision to accept a single-line
  "opnca" sidebar title rather than add a further `_includes/title.html`
  override for a two-line brand just-the-docs' title slot doesn't natively
  support.
- **Local preview environment note, not a repo change**: this machine's system
  Ruby (2.6.10) can't satisfy the `Gemfile.lock`'s bundler requirement, and a
  Homebrew Ruby (4.0.6) can install the `github-pages` gem bundle fine but hits
  a well-known incompatibility — `github-pages`/Jekyll 3.9's pinned `liquid`
  gem calls the long-removed `Object#tainted?`, which Ruby 3.2+ deleted
  entirely. Worked around locally by patching that one no-op safety check in
  the installed gem cache (`~/.gem`/Homebrew gem path, never part of this repo)
  to skip cleanly when `tainted?` doesn't exist. `actions/jekyll-build-pages@v1`
  runs its own pinned, compatible Ruby/gem environment in CI and is unaffected —
  this is purely a local-machine quirk, not a repo or CI concern, but worth
  knowing if a future session tries `bundle exec jekyll serve` here again.
- **Verified end-to-end**: `bundle exec jekyll build` (via the Homebrew Ruby
  above) succeeds cleanly; all 17 guide chapters, 3 spec docs, and the 2 new
  landing pages appear correctly nested and ordered in the generated sidebar
  with **zero entries anywhere in `_config.yml`** (confirmed — the file no
  longer has a `navigation:` key at all); MathJax/Mermaid script tags and
  `.language-mermaid` content are present in the built HTML for chapters that
  use them; the 3 existing callouts render with the migrated `{: .important }`/
  `.warning`/`.note` IAL syntax as `<blockquote class="important">` etc.
  (matching, with the `custom.scss` addition, their original red/amber/blue
  tinted look); `assets/js/search-data.json` is generated (built-in search).
  **The actual issue #46 acceptance test**: added a throwaway
  `18_throwaway_test.md` guide chapter with ordinary front matter, rebuilt, and
  confirmed it appeared in the sidebar with **no `_config.yml` edit at all** —
  then deleted it and rebuilt again to confirm a clean state. This is what
  structurally forecloses issue #46's failure mode, not just a visual refresh.
- **Not yet done, flagged rather than silently skipped**: an actual GitHub
  Actions build of this branch (pushing and letting the real
  `.github/workflows/pages.yml` run `actions/jekyll-build-pages@v1` against the
  pinned `remote_theme: just-the-docs/just-the-docs@v0.12.0`) — lengua's own
  working proof-of-life used the *unpinned* form, so the pinned form specifically
  hasn't been proven in CI yet, only via local `bundle exec jekyll build`.

**Linear-segment AUMC default switched to the Phoenix/PKNCA trapezoid-on-moment
convention; the exact piecewise-linear moment kept as an opt-in; AUMC/MRT/Vss pinned
against PKNCA for the first time, 2026-09-23.** User-raised: "our default AUMC for
linear segments is based on the integration, whereas Phoenix uses trapezoidal rule on
the tCt curve … not sure if we validated against PKNCA … might be good to change that
default."

- **Confirmed true, and never validated.** Every production site (fused
  `exposure_metrics`, `integrate_segments`, both `layout.rs` variants, the APSO
  bridge, and the independently written reference engine) formed a linear
  segment's AUMC as spec §5.5's exact `H/6·[(2A⁻+A⁺)C⁻+(A⁻+2A⁺)C⁺]`; PKNCA
  (`aumcintegrate_linear`, verified by reading the installed dev build
  `0.12.1.9000`/`e11248199f52…`) and Phoenix use the trapezoid on the sampled
  `(t, t·C)` points, `H/2·(A⁻C⁻+A⁺C⁺)`. Per-segment difference is exactly
  `H²(C⁺−C⁻)/6`, zero only for constant segments — so every existing
  constant-concentration unit test was blind to it, and under the default
  `linear-up-log-down` every rising (absorption) segment diverged from PKNCA.
  Log-segment AUMC (`A⁻·E_log + H²C⁻φ₂`) and the `aumc_inf` tail already matched
  PKNCA algebraically; unchanged. The only PKNCA fixture requested
  auclast/cmax/tmax/clast/tlast; no analytical JSON fixture pinned AUMC either. The
  one Rust test pinning linear AUMC (`analytical_exposure.rs`'s linear ramp) pinned
  the *exact* form. `docs/opnca_associative_pharmacokinetic_operators.md` §5.3 had
  already flagged the two as different policies needing comparator reproduction.
- **New `opnca_policy::AumcLinearRule { TrapezoidOnMoment (default),
  ExactPiecewiseLinear }`**, a new `IntegrationPolicy.aumc_linear_rule` field
  (`#[serde(default)]`, so older serialized plans/configs still parse), threaded as a
  scalar through `FusedNcaKernels::exposure_metrics` (new parameter; `integrate_segments`
  reads it from its existing `&IntegrationPolicy`), a shared `numerics::linear_moment`
  helper used by the ndarray kernels and layout variants, the APSO bridge
  (`merge_ordered` now genuinely reads one policy field — its long "policy-free"
  comment was rewritten), and an independently written trapezoid arm in the reference
  engine's `segment_exposure_and_moment`. Exposed as CLI `--aumc-linear-rule`, TOML
  `[integration] aumc_linear_rule`, and R `opnca(aumc_linear_rule = …)`. The ~96
  `IntegrationPolicy { .. }` struct literals across crates/benches/R were updated
  mechanically. **User decision, confirmed up front:** keep the exact form as opt-in
  rather than delete it, because spec §5.5's actual-time-deviation identity is built on
  it; spec §5.5 now defines both rules and names the default.
- **Two real, previously untested bugs fixed in `opnca-ml::differentiable::exposure`**:
  `log_aumc_derivatives` computed `term1 − term2` where the exact exponential moment
  (and PKNCA's `aumcintegrate_log`) is `term1 + term2`, and used `c_i` in place of
  `c_ip1` in two of the `c_ip1` partials. Invisible because the only finite-difference
  test covered the linear function against a local trapezoid helper, never the
  log branch, and never against the production kernel. `linear_aumc_sensitivity`/
  `hybrid_aumc_sensitivity` now take the rule; new tests finite-difference both
  against the real `TensorEngine::compute_exposure_metrics` value under both rules
  (the old code fails them on every declining segment). Also fixed while here:
  `docs/guide/05_exposure_and_pk.md` documented the trapezoid formula (contradicting
  the code at the time) and had `Δt` where `Δt²` belongs in the log-AUMC formula; the
  APSO field doc said "linear trapezoidal AUMC" over the exact form.
- **Validation (the user's actual ask).** Two new PKNCA comparator fixtures,
  `validation/pknca-fixtures/aumc_linear_extravascular.json` (`method: linear`,
  rise-then-fall extravascular profile with an exact monoexponential tail so both
  engines' PKNCA-style terminal selection is unambiguous) and
  `aumc_hybrid_extravascular_and_iv.json` (`linear-up-log-down`; the extravascular
  profile's rising segments exercise the new default under the production default
  method, plus an IV-bolus profile pinning `cl`/`vz`/`vss`/`mrt_inf` against PKNCA for
  the first time). Tolerance `1e-8` relative-or-absolute stated before the numbers
  were seen; achieved agreement is well inside it, both engines, all 15 fixture-runner
  cases. **Demonstrated discrimination:** the `linear` fixture run under
  `exact-piecewise-linear` fails on exactly the four AUMC-derived values, `aumclast`
  off by 23.712 = the predicted `Σ H²ΔC/6`, every non-moment metric still agreeing
  (documented in `validation/pknca-fixtures/README.md`). A fixture-runner bug found
  while doing this: `opnca validate --fixtures` built its metric list from the *first*
  profile's expected keys only, so route-gated metrics pinned on a later profile were
  silently never requested — now the union across profiles.
- **Tests updated to match:** the linear-ramp analytical test is now two tests (exact
  closed form under the opt-in rule; hand-summed piecewise trapezoid under the default,
  asserting the gap identity); the APSO unit test pins both rules (8 vs 12) and their
  `−4` difference; `exposure_vs_reference.rs` and `associative_operators.rs`'s
  fused-vs-APSO proptest both draw the rule as a proptest parameter. R gained a
  `testthat` case asserting the default equals the hand-computed trapezoid and the two
  rules differ by exactly `Σ h²ΔC/6` on both engines (491/491 R tests pass).
- **Artifacts regenerated:** `reproducibility/bundle_manifest.json` (plan hashes change
  because the plan now records the rule; it also picked up ~6 comparator files added
  since its 2026-08-26 generation — self-verification PASSED), the `bundle` VHS
  golden/GIF (fixture count 118→124), and the `validation/ml/public_datasets/*/
  {nca,reference_nca}_results.csv` observed-only NCA outputs (only `aumclast` rows
  moved — verified by diff before copying). Unrelated tape drift (`explain`/`cqt`/
  `dose_proportionality` stray capture prompts, `benchmark` wall-clock) reverted to
  `HEAD` per this file's precedent. `CHANGELOG.md` `[Unreleased]` carries the
  behavior-change notice. Vendored `bindings/r/src/rust/crates/` copies of every
  touched crate file were confirmed byte-identical to `HEAD` before syncing.
- Verified end-to-end: `cargo test --workspace --no-fail-fast`, `cargo clippy
  --workspace --all-targets -- -D warnings`, and `cargo fmt --all -- --check` clean at
  the top level; the R submodule's `src/rust` workspace fmt-clean, clippy showing only
  its three already-documented pre-existing warnings, and its `cargo test --workspace`
  reporting no failures; `opnca validate --fixtures` passes on both
  `validation/analytical` and `validation/pknca-fixtures`; `scripts/tapes/verify.sh`
  run.
- **Gaps left open on purpose:** `opnca-ml-research`'s Burn training surrogates
  already used the trapezoid form and were left alone; the ML `exposure_sensitivity`
  policy dispatcher still returns only AUC sensitivities (pre-existing); the PKNCA
  fixtures pin the unambiguous-selection case only — they deliberately do not probe
  terminal-selection heuristic differences, same scoping as the Tobit fixture;
  `AGENTS.md` still not reconciled with this file (pre-existing, unchanged).

**Optimal sampling-time proposal surfaced in the CLI and R, with benches and
validation, 2026-09-04 (issue #36).** Issue #36 asked for a utility that takes prior
PK expectations (CL/V/Tmax, e.g. scaled from preclinical/IVIVE data), a
sample-count constraint, and exposure-metric weights, and proposes sampling times.

- **This was not a from-scratch feature.** `opnca-ml` already had a working
  gradient-based sampling-design optimizer
  (`crates/opnca-ml/src/optimization/design.rs`, from issue #16's differentiable-NCA
  work) plus Riemannian/diffeomorphic manifold variants
  (`crates/opnca-ml/src/geometry/simplex_manifold.rs`) and a 5D population PK
  simulator with IIV/IOV (`crates/opnca-ml/src/simulation/batched_pk.rs`). None of it
  was exposed via CLI/R, and — confirmed by grep, zero hits — **none of it was
  documented anywhere**: no `docs/guide` page existed for it. It also fell short of
  the issue's ask in three concrete ways: it took exactly one point-estimate
  parameter set (not a "prior"), the sample count was only implicit in a
  caller-invented initial-guess array's length, and the objective was AUC-only with
  no way to weight Cmax or terminal-phase capture. This slice extends the existing
  optimizer rather than replacing it, and documents the full existing capability
  alongside the new additions.
- **New closed-form helpers** `analytic_auc_inf`/`analytic_tmax_cmax`
  (`optimization::design`): every prior caller of the optimizer had hardcoded a
  literal `true_auc` rather than computing it, confirmed by grep with zero
  exceptions. AUC(0-inf) = `dose*F/CL`, route-independent; Tmax/Cmax follow the
  standard 1-compartment closed form (including the `|ka-ke|<1e-5` limiting case
  already used elsewhere in the file), verified against fine-grid numerical
  trapezoidal/argmax estimates.
- **New `SamplingObjectiveWeights { auc, cmax, terminal_spread }`** and a composite
  loss (`evaluate_composite_design_loss_and_gradient`): the Cmax term is a smooth
  Gaussian-kernel soft-selection of the concentration nearest each scenario's
  analytic Tmax, squared-error against true Cmax; the terminal-spread term is a
  sigmoid-gated weighted variance of terminal-phase sample times, inverted so more
  spread reduces loss (a D-optimality-flavored proxy: simple-linear-regression slope
  variance is inversely proportional to regressor spread). Both are documented as
  smooth *proxies*, not a unique or canonical formulation — the module doc comment
  says so explicitly, citing D'Argenio & Katz (1983) and Hughes et al. (2019) as
  alternative formulations not reproduced here. Every analytically-derived gradient
  (including a nontrivial cancellation in the terminal-spread term's weighted-mean
  cross-derivative) is cross-checked against central finite differences in
  `design.rs`'s own tests — all pass.
- **Multiple prior scenarios are averaged, not minimaxed**: `propose_sampling_design`
  takes `&[OneCompParameters]` and minimizes *mean* composite loss across them — a
  design robust to which scenario turns out closest to the truth, not tuned to one
  guess or hedged against a worst case. A user-facing decision, confirmed up front:
  the alternative (single point estimate only) would not have genuinely represented
  a "prior" in the issue's sense.
- **Refactor, scoped conservatively**: `auc_term_loss_and_gradient`/
  `spacing_penalty_loss_and_gradient` were extracted from the original
  `evaluate_design_loss_and_gradient` (now a thin wrapper, byte-identical output,
  verified by a regression test comparing the composite evaluator at default weights
  against the original function's output). A shared `adam_step_and_project` helper
  now backs `optimize_sampling_design_gradient`, `_finite_difference`, and the new
  `optimize_composite_sampling_design` — but the three optimizer *driver* functions'
  own evaluation-counting/loop structure were deliberately left untouched (not
  unified into one generic loop) to avoid risk to the finite-difference variant's
  idiosyncratic evaluation-counting bookkeeping, which several existing
  tests/benches depend on implicitly. `optimize_sampling_design_gradient`/
  `_finite_difference` and the `simplex_manifold.rs` Riemannian/diffeomorphic
  variants (which reuse `evaluate_design_loss_and_gradient` directly) are unchanged
  in behavior — confirmed by the existing test suite passing unmodified.
- **CLI**: `opnca sampling-design` (`crates/opnca-cli/src/commands/sampling_design.rs`,
  `ml_io/sampling_design.rs`) — `--priors-csv <path>` (columns
  `dose,clearance,volume,ka,bioavailability`, blank `ka` = IV bolus) or single-scenario
  flags, `--n-samples` (explicit constraint — `propose_sampling_design` auto-generates
  a log-spaced initial guess internally, closing the "N was implicit" gap),
  `--weight-auc`/`--weight-cmax`/`--weight-terminal`, table/CSV/JSON output with
  per-scenario diagnostics (achieved AUC/Cmax-proxy/terminal-spread vs. true values).
- **R**: `rust_sampling_design`/`opnca_sampling_design()`
  (`bindings/r/src/rust/src/lib.rs`, `bindings/r/R/opnca.R`), full roxygen, `priors` a
  data.frame with the same column schema (R `NA` for IV bolus). Verified end-to-end:
  R and CLI produce bit-identical `optimal_times`/diagnostics on the same input.
  Synced `optimization/design.rs` (full file — self-contained, no dependency on the
  burn-split divergence) and `design_calibration.rs` into the vendored
  `bindings/r/src/rust/crates/opnca-ml/`, plus targeted (not whole-file) patches to
  that copy's `lib.rs`/`optimization/mod.rs` re-export lists — the vendored copy
  predates issue #38's crate split and is already known-stale for unrelated reasons
  (documented in that entry below), so only the lines this issue actually touches
  were changed, not the whole file.
- **Benches** (`benches/sampling_design.rs`): analytical gradient vs. finite
  differences on the composite objective, sweeping sample count and prior-scenario
  count, equivalence-asserted before timing. Measured (2026-09-04, `--quick`): the
  analytical gradient's advantage over finite differences grows from ~2.9x at 3
  sample points to ~20x at 12 (matches the a priori expectation — FD re-evaluates the
  whole objective twice per interior point per iteration); cost grows roughly
  linearly in prior-scenario count; adding the Cmax+terminal terms roughly doubles
  per-iteration cost vs. AUC-only. Full numbers in
  `validation/reports/benchmarks.md`.
- **Validation, two distinct checks per this project's own established distinction**:
  - `validation/comparators/sampling_design/`: an independent
    `scipy.optimize.minimize` (L-BFGS-B) re-implementation of the identical
    closed-form AUC-only+spacing objective (re-derived from the math, not by reading
    the Rust source) on a fixed scenario, checked against opnca's optimizer within a
    documented `3x`-loss tolerance. Explicitly **not** a comparison against a named
    optimal-design package (PFIM, PopED) — none is installed or trivial to add here;
    the README states this limitation plainly.
  - `validation/ml/sampling_design/`: a self-simulation NCA-recovery study — for
    2 routes x 3 weight presets x {4,6,8} sample counts, an optimized design and a
    naive evenly-spaced design of the same size are each used to simulate 200
    replicate profiles (via `simulate_batched_population_pk`, IIV/IOV deliberately
    disabled so ground truth stays exactly known — a documented v1 scope limit, not
    an oversight) and scored by running the *real* production `TensorEngine`
    kernels. **Result: the optimized design substantially outperforms naive even
    spacing on AUC/Cmax recovery in every single one of the 24 comparison pairs** —
    e.g. oral N=8 AUC RMSE 1.03 (optimized) vs. 4.46 (naive); IV-bolus N=4 AUC RMSE
    4.76 vs. 13.75. Cmax weighting measurably helped oral-route Cmax recovery (e.g.
    N=6 Cmax bias -0.56 → -0.29) but is inert for IV bolus by construction (Tmax=0 is
    already the pinned first sample point — documented on `ScenarioDiagnostic`).
    Terminal-slope (lambda_z) selection frequently failed entirely at N=4
    (`lambda_z_n_valid=0/200` in every N=4 cell) — an honest, expected finding for a
    very short sampling schedule under the reference two-stage selection rule's
    `min_points`/decaying-slope requirements, reported as-is rather than hidden.
- **Docs**: `docs/guide/17_optimal_sampling_design.md` (new — covers the full
  existing+new capability, since none of it was documented before this slice,
  including a "Comparison to other approaches" section grounded in
  `publication/opnca_prior_art_audit_2026-08-28.md` §7's already-vetted citations and
  honest-scoping language), `docs/guide/08_cli_reference.md`/`09_r_package.md`
  updated (also fixed the CLI reference's already-stale "eleven subcommands" count,
  which had never been updated for `fim`'s issue #35 addition either — a drive-by
  fix, not scope creep, since the block was already being edited). New
  `docs/assets/tapes/sampling_design.tape` +
  `docs/assets/data/sampling_design_priors.csv`; regenerating via
  `scripts/tapes/regenerate.sh` touched several unrelated tapes' golden transcripts
  (stray capture-prompt characters, the same jitter class this file already
  documents from issues #28/#29) — reverted to `HEAD`, keeping only the new
  `sampling_design` tape/golden/GIF.
- **Gaps left open on purpose**: no 2-compartment or nonlinear-elimination model
  support; the terminal-phase gate time is one scalar shared across every prior
  scenario in a call, not derived per-scenario from each prior's own predicted
  half-life; no minimax/worst-case-robust variant (mean-loss averaging only); the
  self-simulation study measures recovery of a *known* curve under measurement
  noise, not robustness to population parameter uncertainty; `opnca validate
  --sampling-design-simulation` has no R equivalent (matching the existing
  `--morphometry-simulation`/`--censoring-simulation`/`--imputation-simulation`
  precedent of CLI-only self-simulation studies).
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets -- -D warnings`, and `cargo fmt --all -- --check` are all clean, at
  both the top-level workspace and the R submodule's `src/rust` workspace (aside from
  that submodule's pre-existing clippy findings and pre-existing `validate::tests`
  path-resolution failures this file already documents, joined by this issue's own
  new `sampling_design_comparator_equivalence.rs` test hitting the identical
  documented `../../validation/...`-relative-path issue when run from inside the
  vendored tree — not fixed here, same precedent). `opnca sampling-design` and
  `opnca validate --sampling-design-simulation` were run end-to-end against real
  fixtures; the R package reloaded via `devtools::load_all()` and its full
  `testthat` suite (a new `test-sampling-design.R`, 13 assertions) passes.

**CI, release automation, and an `opnca-ml` crate split, 2026-09-04 (issue #38).**
Issue #38 asked for GitHub Actions CI testing "across various OSs." Scoping CI for
`opnca-ml` surfaced that its optional `burn`/`burn-flex` dependency (already shown by
issue #19's own benchmark to be a measured negative — Flex ran 2.4-4.5x slower than
plain `ndarray`) would force every CI run to compile a heavy ML backend just to
type-check code nothing in production touches. Rather than add a slow feature-gated
CI job to the existing crate, `opnca-ml` was split in two.

- **`opnca-ml`** keeps every module `opnca-cli`/the R bindings actually depend on
  (C-QTc, dose-proportionality, metabolite/unbound, morphometry, geometry,
  differentiable NCA, data/evaluation) and now has **no optional features and no
  `burn` dependency at all** — confirmed via `cargo tree -p opnca-cli` showing no
  `burn` line. Two `pub(crate)` methods on `EndpointConditioningBatch`
  (`from_synthetic_observed`/`from_synthetic_truth`) that were gated behind a
  `training` feature this crate no longer has were widened to `pub` (their only
  callers are now in the sibling crate) rather than deleted, since they're real,
  exercised code, not dead weight.
- **`opnca-ml-research`** (new crate) holds the Burn/Flex-gated neural-reconstruction
  modules (`burn_model`, `empirical_ode_model`, `pk_ode_model`, `pk_ode`,
  `flex_experiments`) and their 9 example binaries, moved via `git mv` to preserve
  history. It depends back on `opnca-ml` for the `ProfileReconstructor` trait and
  shared production types. `default = []`: with no features enabled the crate
  compiles to a near-empty stub with zero `burn` dependency (confirmed via
  `cargo tree -p opnca-ml-research` — no `burn` line without `--features`); building
  with `--features training` pulls in the full `burn`/`burn-flex` graph and all 21
  of the crate's tests pass. `benches/flex_backend.rs` (the issue #19 Flex-vs-ndarray
  harness) and its `flex-research` feature now point at `opnca-ml-research` instead
  of `opnca-ml`.
- **CI** (`.github/workflows/ci.yml`, new): `fmt`/`clippy` (ubuntu, `-D warnings`),
  `test` (matrix `ubuntu-latest`/`macos-latest`/`windows-latest` — Windows added
  specifically to satisfy issue #38's ask; `~/lengua`'s own template this was modeled
  on only tests ubuntu/macos), and a new `ml-research` job (ubuntu only,
  `cargo clippy`/`test -p opnca-ml-research --features training`) covering exactly
  the crate the default jobs skip. `cargo fmt --all -- --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` were confirmed clean against
  the full post-split tree before trusting the CI job definitions (fixing two
  pre-existing clippy findings — a redundant closure and a field-reassign-outside-
  `Default::default()` — in the moved `evaluate_admiral`/`evaluate_public_dataset`
  examples, never caught before since no `-D warnings` clippy pass had ever run on
  that feature combination).
- **Release** (`.github/workflows/release.yml`, new): modeled on `~/lengua`'s
  VERSION-file-triggered design (tag-and-build in one workflow run, since a tag
  pushed with the default `GITHUB_TOKEN` doesn't itself trigger other workflows).
  Builds the `opnca` binary (`opnca-cli`'s `[[bin]]`) for linux/darwin(x64+arm64)/
  windows, packages as `opnca_<version>_<os>_<arch>` tar.gz/zip, and creates a GitHub
  Release with notes sliced from `CHANGELOG.md`. No crates.io publish step (matches
  the workspace's existing `publish = false`). `opnca-cli` doesn't depend on
  `opnca-ml-research`, so this release build carries zero `burn` compile cost on any
  target — confirmed via `cargo build --release -p opnca-cli` + `cargo tree`.
- **Root project files, added for the first time**: `VERSION` (`0.1.0`, matching the
  workspace's existing version), `CHANGELOG.md` (Keep a Changelog format, a `[0.1.0]`
  section the release workflow's `awk` extraction reads verbatim), `LICENSE` (Apache
  License 2.0, matching `bindings/r/DESCRIPTION`'s existing `License: Apache License
  (== 2.0)` claim — previously the only license claim anywhere in the repo, with
  nothing backing it). `license = "Apache-2.0"` added to `[workspace.package]`, and
  `license.workspace = true` added to all 14 member crates' `Cargo.toml` (Cargo
  workspace field inheritance requires the per-crate opt-in; it isn't automatic from
  the workspace table alone). `Cargo.lock` is now committed — CLAUDE.md's own Setup
  section previously flagged "revisit once `opnca-cli` exists" as the trigger for
  this, and `opnca-cli` has existed since Phase 6; `.gitignore`'s `Cargo.lock` line
  was removed accordingly.
- **Known deferred gap**: `bindings/r/src/rust/crates/opnca-ml/` (a byte-identical
  vendored copy per this file's established sync convention) is now stale relative to
  this split — it still contains the burn-gated modules under the old single-crate
  layout. R CI/release/sync was explicitly out of scope for this work; not fixed
  here, following the same "documented, not silently dropped" precedent as
  `AGENTS.md`'s already-noted drift below.
- Verified end-to-end: `cargo build --workspace`, `cargo test --workspace`,
  `cargo fmt --all -- --check`, and `cargo clippy --workspace --all-targets --
  -D warnings` are all clean; `cargo test -p opnca-ml-research --features training`
  (21 tests) and its matching clippy pass are clean; `cargo build --release -p
  opnca-cli` produces a working `opnca` binary; `cargo bench -p opnca-benches --bench
  flex_backend --features flex-research --no-run` compiles.

**Issue #37 (outlier framework improvements: log-scale screening, BLQ/zero handling,
design-independent bias sensitivity) completed 2026-09-03.** The issue raised two
independent gaps: (1) Tier 1-3 outlier screening was identity-scale only, with no
option to screen on log-concentration/log-metric values, and no stated handling for
true zero/BLQ points; (2) the only bias-sensitivity tool (`compute_decision_sensitivity`,
`opnca-tensor-engine::bioequivalence`) is hardwired to a 2-sequence crossover
`CrossoverDesignSpec` and the GMR treatment contrast, so it couldn't be run on a
single-arm cohort or any metric whose natural summary isn't a treatment ratio.

- **A real, deeper gap than a missing flag was found while scoping this work**: the
  `opnca outliers` CLI command and R's `screen_outliers()` never wired a
  BLQ/missing/excluded/LLOQ column at all (`commands/outliers.rs` hardcoded
  `blq: None, missing: None, excluded: None`; the R binding's `rust_screen_outliers`
  called `build_batch` with `Nullable::Null` for the same fields) — so BLQ points were
  silently *not* excluded from screening, on any scale, even though every screening
  function's own `usable_mask` was already fully capable of excluding them once
  populated. Fixed by wiring the same four columns the rest of the CLI (`calculate`,
  `morphometry`, ...) already supports.
- **New `OutlierScale { Identity, Log }`** (`opnca-types`), a run-level setting (not
  per-rule) threaded through `screen_observation_outliers[_reference]` (Tier 1),
  `detect_trajectory_outliers[_reference]` (Tier 2), and `screen_metric_outliers[_reference]`
  (Tier 3) in both engines, independently implemented per this file's reference/tensor
  non-sharing rule. Under `Log`, a non-positive value (true zero or BLQ) is excluded
  from that screening run's fence-fitting entirely — never flagged, never corrupting
  other points' statistics with `-inf`/`NaN` — via a `screening_value`/
  `screening_value_reference` helper in each engine. Trigger records keep reporting the
  raw (untransformed) concentration/value for interpretability; only the fitted
  statistics move to the log scale. Defaults to `Identity` everywhere (CLI `--scale`,
  R `scale`), so every existing caller's behavior is unchanged unless it opts in.
- **A second real pre-existing bug was found while adding a log-scale differential
  test**: the reference engine's `KineticCurvature` rule (both the observation-level
  triple check and, independently, `detect_trajectory_outliers_reference`'s usable
  mask) checked only `observed && !excluded`, omitting `!structural`/`!blq`/`!missing`
  — diverging from the tensor engine's `usable_mask` (which all five other reference
  rules in the same file already used correctly). Invisible before this issue because
  the CLI/R BLQ columns were never wired, so `blq` was always `false`; became a live
  tensor-vs-reference mismatch the moment a BLQ point was actually exercised. Fixed to
  use the same full 5-condition mask everywhere in that file.
- **New `MeanKind { Geometric, Arithmetic }`** and `default_mean_kind_for_metric`
  (`opnca-types`): AUC/Cmax/lambda_z/Clast are geometric-mean metrics by convention;
  Tmax is arithmetic (it's a selection, not typically log-transformed).
- **New `compute_cohort_mean_sensitivity[_reference]`** (Tier 5, both engines,
  independently implemented): generalizes `compute_decision_sensitivity`'s
  `d_gmr = GMR * subj_weight * d_log_m_d_c` by replacing the crossover-contrast weight
  `subj_weight` (`±0.5/n_seq`) with the design-independent `1/N`, using
  `compute_metric_sensitivity_and_loto`'s existing per-point derivatives rather than
  re-deriving the per-metric Jacobian a third time. Requires no `CrossoverDesignSpec` —
  works on any batch, including a single-arm cohort. `compute_decision_sensitivity`
  itself is unchanged (still the crossover/GMR-specific tool); this is additive.
  A real, worth-knowing property surfaced by this work and pinned in a differential
  test: geometric-mean leverage `∂GM/∂C_{i,p,t}` is *inversely* proportional to the
  profile's own metric value, so an already-large contributor (e.g. an injected spike
  that inflates its own profile's AUC) has *smaller* leverage on the reported cohort
  geometric mean than the same absolute concentration would have in a typical profile
  — a correct, if counter-intuitive, property of log-scale summaries, not a bug.
  Tmax's per-point derivative is always exactly `0.0` (it's a selection, not a smooth
  function of any single concentration) — `top_influential_samples` is correspondingly
  empty, but `cohort_mean` (the arithmetic mean Tmax) is still reported.
- **`MetricId::Tmax` support added to outlier screening**, previously missing:
  `opnca outliers --metrics` rejected it outright, and `compute_profile_metric_values`
  (CLI)/`compute_profile_metric_values_r` (R)/`compute_metric_sensitivity_and_loto[_reference]`
  (both engines) would have silently computed an AUC-shaped value for it via their
  catch-all branch instead of erroring. Fixed with dedicated Tmax arms everywhere,
  plus the same `usable_mask`-consistency fix (`observed && !structural && !blq &&
  !missing && !excluded`, not just `!structural && !excluded`) applied to
  `compute_profile_metric_values`/`compute_profile_metric_values_r`'s existing
  Cmax/AucLast arms — the same live-once-BLQ-is-wired class of bug as above.
- **A third small bug found while writing R tests**: `cohort_mean_sensitivity_to_csv`
  and the R binding's `bias_list` construction both flattened
  `CohortMeanSensitivityReport` to one row per `top_influential_samples` entry — for a
  metric with zero influential samples (Tmax, always), this silently dropped
  `cohort_mean`/`mean_kind` entirely rather than just omitting sample rows. Fixed by
  always emitting at least one row per metric (blank/NaN sample fields when the list
  is empty); the CLI's table output already handled this correctly (it prints the
  metric-level line unconditionally) and JSON was unaffected (serde serializes the
  whole struct including an empty vec).
- **CLI** (`opnca outliers`): `--lloq-col`/`--blq-col`/`--missing-col`/`--excluded-col`
  (mirroring `opnca morphometry`'s existing pattern), `--scale identity|log` (default
  `identity`), `--bias-sensitivity` (default `true`, same `ArgAction::Set` pattern as
  `--loto-sensitivity`). Table/CSV/JSON output all gained a Tier 5 section/formatter/field.
- **R** (`screen_outliers()`): `lloq_col`/`blq_col`/`missing_col`/`excluded_col`,
  `scale = c("identity", "log")`, `bias_sensitivity = TRUE`, matching R parameters and
  roxygen docs, regenerated via `rextendr::document()`/`devtools::document()`. Synced
  the touched core-crate files into `bindings/r/src/rust/crates/` (confirmed
  byte-identical to top-level before syncing — no unrelated pre-existing drift
  overwritten). New `testthat` cases for `scale = "log"` + BLQ exclusion and for
  `bias_sensitivity` (including the Tmax placeholder-row fix), 173/173 R tests pass.
- **Docs**: `docs/guide/11_outlier_detection_and_sensitivity.md` gained the `scale`
  setting on Tiers 1-3, a full Tier 5 section, and updated CLI/R examples;
  `docs/guide/12_bioequivalence_and_statistical_engine.md` §5 now states plainly that
  `compute_decision_sensitivity` is the crossover/GMR-specific case and cross-references
  Tier 5 for single-arm/non-crossover bias assessment — directly closing the issue's
  "documentation implies only GMR..." complaint; `docs/guide/08_cli_reference.md`/
  `09_r_package.md` updated with the new flags/params. `outliers.tape`/its golden
  transcript and GIF regenerated via `scripts/tapes/verify.sh`.
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets`, and `cargo fmt --check` are clean at the top level and (aside from
  the R submodule's own pre-existing, unrelated, already-documented path-resolution
  test failures — `opnca-io`'s `analytical_fixtures_pass`/`pknca_comparator_fixtures_pass`,
  now joined by the same root cause in three `opnca-ml` comparator-equivalence test
  files, all of which resolve a `../../validation/...`-relative path that only
  resolves from the top-level repo, not from inside the vendored
  `bindings/r/src/rust` tree, regardless of this change) in the R submodule's own
  `src/rust` workspace too. Manually ran `opnca outliers --scale log --blq-col ...
  --bias-sensitivity true` end-to-end against a small fixture with a true zero and a
  BLQ point, confirming both are excluded from screening and the reported cohort
  means/leverage match hand computation.
- **Gaps left open on purpose**: `screen_crossover_delta_outliers[_reference]` is
  deliberately untouched by `--scale` — it already always operates on
  `0.5*(ln Y_1 - ln Y_0)` by construction, so there's nothing to make optional there.
  `PointOutlierRule::KineticCurvature`'s log-scale interpretation (curvature relative
  to expected log-linear terminal decline) is new and not independently validated
  against a literature reference — flagged in the doc as a diagnostic, not a
  regulatory-standard test.

**GitHub Actions Docs Deployment, 2026-09-01.** Converted GitHub Pages deployment
from legacy/local setup to GitHub Actions workflow deployment matching `~/datum` and
`~/lengua` (`.github/workflows/pages.yml`). Configured GitHub Pages `build_type` to
`workflow` and set repository homepage URL (`https://jprybylski.github.io/opnca/`)
via the GitHub API (`gh api`).

**Issue #30 (custom BE crossover designs + rBA difference-from-zero analysis)
completed 2026-08-28.** Bioequivalence previously supported only 4 hardcoded
`CrossoverDesignType` variants (`TwoByTwo`, `ReplicatedTwoByFour`, `Parallel`,
`WilliamsFourByFour`), each a closed-form formula hardcoding literal `"R"`/`"T"`
string comparisons and 2-sequence/2-period assumptions; there was no way to
analyze an arbitrary sequence/period/treatment design, and no "relative
bioavailability" (rBA) conventional difference-from-zero output alongside the
existing TOST equivalence decision.

- **A real pre-existing bug was found and fixed while scoping this work**:
  `CrossoverDesignType::WilliamsFourByFour` silently fell into the exact same
  branch as `Parallel` in both engines, discarding all period/sequence
  structure and running a plain 2-arm t-test instead of a genuine 4x4 Williams
  square — untested anywhere (`bioequivalence_differential.rs` only ever
  exercised `TwoByTwo`). Fixed by routing it through the new general engine
  below (`reference_treatment="R", test_treatment="T"`, matching its existing
  call contract). `crossover_anova::tests::williams_four_by_four_fix_uses_...`
  in the new differential test file demonstrates the fix two ways: the
  corrected residual degrees of freedom now properly reflect subject-level
  repeated-measures clustering (much smaller than the naive per-row count a
  Parallel collapse would use), and, under an unbalanced sequence allocation
  with a real period effect present, the point estimate itself now differs
  from the old parallel-collapse behavior.
- **Custom designs** (`opnca-types::CustomCrossoverDesign`,
  `CrossoverDesignType::Custom`): a new YAML design-file loader
  (`opnca-io::design`, new `serde_yaml` dependency) is a *tolerant superset
  reader* of the sibling `miepower` project's own `StudyDesign` simulation
  schema (`schema_version`, `name`, `treatments`, `sequences: [{name,
  treatments, allocation}]`) — unknown/simulation-only fields (`subjects`,
  `dosing`, `washout_hours`, `sampling`, `dropout`, `missing_samples`) are
  accepted and ignored, so an existing miepower design YAML can be pointed at
  directly. `reference_treatment` is the one opnca-specific addition
  (defaults to the first listed treatment). `read_custom_crossover_batch`
  (`opnca-io::stats`) validates each subject's realized period-ordered
  treatment sequence against the declared sequences instead of
  auto-inferring one (a data error, not silently mis-binned, when no
  declared sequence matches).
- **General fixed-effects crossover ANOVA** (`crossover_anova` module,
  independently implemented in both `opnca-tensor-engine` and
  `opnca-reference-engine`, per this file's own established BE-differential-
  testing pattern): `log(y) = intercept + treatment + subject-within-sequence
  (only for subjects contributing >=2 comparison-relevant rows) + period +
  error`, fit by OLS via Gauss-Jordan elimination on the normal equations,
  with rank-revealing column dropping (an exactly-redundant column, e.g. no
  subject ever repeats — a plain parallel design — is fixed at zero rather
  than dividing by ~0) so the same code path degrades correctly to a plain
  two-sample comparison. This is the literature-standard "conventional ANOVA
  method" (Chow & Liu) generalized from the existing hand-written 2x2 formula,
  not new statistics; validated by reproducing the existing closed-form
  2x2/replicate/parallel numeric results through the general engine as a
  correctness cross-check (not a replacement — those four branches are
  numerically untouched). RSABE is out of scope for this path; it always
  reports standard ABE. `evaluate_custom_crossover_bioequivalence[_reference]`
  take an explicit `reference_treatment`/`test_treatment` pair per call, so a
  design with more than 2 treatments needs one call per comparison (CLI/R
  loop over all non-reference treatments by default).
- **rBA difference-from-zero fields**, computed purely from numbers every
  design branch (old and new) already has in scope
  (`log_difference`/`se_log_difference`/`degrees_of_freedom`), so this needed
  no new modeling: `BioequivalenceSummary` gained `reference_treatment`,
  `test_treatment`, `rba_alpha`, `rba_ci_lower`, `rba_ci_upper`,
  `p_value_difference`, `is_significantly_different`. Both engines populate
  the five rBA-labeled fields with inert placeholders (0.0/false) when
  constructing a summary — this is deliberately a presentation-boundary step,
  mirroring this file's own established pattern (masks/statistics computed in
  the engine, gathered into presentation fields only at the CLI/R boundary):
  `opnca_io::stats::augment_with_difference_test` fills in the real values
  from an independent two-sided Student-t helper, using a new
  `BioequivalenceCriteria.rba_alpha` field (default 0.05 → 95% two-sided CI,
  intentionally decoupled from `alpha`'s TOST 90%-CI role since a two-sided
  test at the same alpha needs a different critical value). Any direct caller
  of an engine's `evaluate_*` function (as the differential tests are) must
  call this augmentation step before trusting those five fields — documented
  on the struct itself.
- **CLI**: `opnca bioequivalence` gained `--design-file <PATH>` (overrides
  `--design`), `--test-treatment <CODE>` (repeatable, defaults to all
  non-reference treatments), and `--rba-alpha <F64>` (default 0.05).
  `--joint`/`--bootstrap`/`--sensitivity` are explicitly rejected in
  combination with `--design-file` (v1 scope limit, not silent fallback) —
  none of the three (`evaluate_joint_bioequivalence`,
  `wild_bootstrap_bioequivalence`, `compute_decision_sensitivity`) generalize
  to arbitrary designs yet. `bioequivalence_summaries_to_csv`'s CSV header and
  `format_bioequivalence_table`'s text output both gained the new
  reference/test-treatment and rBA columns/section; the JSON path is
  automatic (`BioequivalenceSummary` fields alone).
- **R bindings** (`bindings/r`, a separate git submodule with its own
  self-contained vendored copy of the core crates under `src/rust/crates/` —
  confirmed already out of sync with the top-level `crates/` in unrelated
  files, e.g. `opnca-io::gather`/`opnca-tensor-engine::exposure`, from earlier
  work never having been propagated there; left that pre-existing drift
  untouched and synced only the files this issue actually changed):
  `rust_bioequivalence` gained `design_file`/`test_treatments`/`rba_alpha`
  parameters and the same custom-design dispatch as the CLI;
  `opnca_bioequivalence()` gained matching R parameters. Regenerated via
  `rextendr::document()`/`devtools::document()`, which also caught up
  pre-existing unrelated documentation drift (`opnca()`'s already-added
  `infusion_duration` parameter had never had its `.Rd` regenerated, and
  several man pages for already-shipped functions like `opnca_morphometry`/
  `screen_outliers` didn't exist yet) — left that regenerated output in place
  rather than reverting it, since stale/missing docs are themselves a gap,
  not something introduced here. Added `tests/testthat/test-bioequivalence.R`
  (previously zero testthat coverage existed for bioequivalence at all).
  Verified end-to-end: `opnca_bioequivalence()` produces bit-identical output
  to the CLI on the same input, for both the legacy 2x2 path and the new
  `design_file` path.
- **Docs**: new guide sections (`docs/guide/12_bioequivalence_and_statistical_
  engine.md` §7-8: custom design YAML schema + example, rBA output fields),
  updated CLI reference flag table, updated `crates/README.md` (bioequivalence
  had no crate-catalog mention at all before this). New fixture
  (`docs/assets/data/be_partial_replicate_sample.csv` +
  `be_partial_replicate_design.yaml`, generated by the new
  `scripts/generate_be_custom_partial_replicate_sample.py`, following the
  same fixed-seed/documented-noise-model precedent as
  `scripts/generate_be_2x2_sample.py` from issue #28) and a new VHS tape
  (`bioequivalence_custom.tape`) demonstrating `--design-file`. Regenerating
  tapes via `scripts/tapes/regenerate.sh` again touched unrelated tapes
  (`calculate`/`outliers`/`benchmark` — the same VHS capture-jitter/wall-clock
  noise this file already documents from issue #28/#29's slice); those were
  reverted to `HEAD`, keeping only the real `bioequivalence`
  golden/GIF change and the new `bioequivalence_custom` pair.
- **Tests**: new `crates/opnca-validation/tests/bioequivalence_custom_
  differential.rs` — a proptest comparing tensor vs. reference general-engine
  output across four hand-verified-estimable design shapes (2x2, 2x4
  replicate, 3-sequence partial replicate, parallel) with randomized
  GMR/subject-count/seed (500 cases run explicitly, not just the 256
  default); a fixed regression case cross-checking the general engine against
  the existing closed-form 2x2 formula; the two-part Williams-fix
  demonstration described above; and a 3-treatment (R/T/X) case confirming
  independent per-comparison output. Unit tests in each new `crossover_anova`
  module (hand-computed small cases, a degenerate-parallel-design case, an
  absent-treatment error case) and in `opnca-io::design` (YAML validation,
  including tolerating a real miepower-shaped file with simulation-only
  fields). `cargo test --workspace`, `cargo clippy --workspace --all-targets`,
  and `cargo fmt --check` are all clean, at both the top-level workspace and
  the `bindings/r/src/rust` submodule workspace (aside from clippy/fmt
  findings in pre-existing code this issue didn't touch, e.g.
  `compute_profile_metric_values_r` in the R binding's `src/lib.rs`, left as
  found).
- **Gaps left open on purpose**: RSABE for custom/Williams designs;
  `--joint`/`--bootstrap`/`--sensitivity` for custom designs; a `--config`
  TOML surface for bioequivalence (still doesn't exist, matching its
  pre-existing state); reconciling the R submodule's broader pre-existing
  drift from the top-level `crates/` (out of scope — a sync-tooling gap, not
  a bioequivalence one).

**Doc/tape fixture fixes for issues #28 and #29, 2026-08-28 — docs/tooling
only, no crate source touched.** User-filed: the `calculate` GIF looked like
every metric came back `0`, and the `bioequivalence` example produced a
90%-CI with ~0 width. Investigated first (two independent read-only Explore
passes) specifically to rule out either tracing back to code shared with a
real correctness test before touching anything — confirmed both are
documentation/fixture-only: no crate, benchmark, or `opnca-validation` test
reads `docs/assets/data/theoph_sample.csv` or `be_2x2_sample.csv`, and the
underlying engine math (CSV→BatchInput parsing in `opnca-io::input`; the TOST
SE/CI formula in `opnca-tensor-engine::bioequivalence::evaluate_bioequivalence`)
is correct and independently exercised elsewhere
(`bioequivalence_differential.rs`, `lme_equivalence.rs`) with differently-
shaped synthetic generators.

- **Issue #29.** `calculate.tape` actually wrote and correctly computed all 7
  requested metrics with real nonzero values — confirmed against the prior
  golden transcript and `docs/guide/01_getting_started.md`'s own independently
  written CSV example, which already matched. Two real capture-only defects:
  `Set Height 500` was too short, so the golden transcript itself proved the
  7th row (`cl_f`) never scrolled into view before the recording ended even
  though the CLI's own summary line said 7 rows were written; and the visible
  `cat` of the full `opnca-results/v4` CSV led with each real value immediately
  followed by ~40 legitimately-blank trailing provenance columns
  (`structural_cells` … `uncertainty_kind`), which in a fast terminal
  recording reads as "everything is 0." Fixed by raising `calculate.tape`'s
  `Set Height` to 900, and swapping the display step from `cat` to
  `cut -d, -f1-6` so the recording shows just
  `profile_id,metric,estimand,value,unit,status` — the real values — instead
  of the blank provenance tail. The command that actually produces the file
  (`--format csv`) is unchanged, and so is `01_getting_started.md`'s own full
  CSV example. Regenerated `calculate.gif`/`golden/calculate.txt`; the new
  golden shows all 7 metrics with their real values.
- **Issue #28.** `docs/assets/data/be_2x2_sample.csv` was a hand-authored
  fixture containing only two distinct concentration-time curves (one "R"
  shape, one "T" shape) copy-pasted near-verbatim across all 6 subjects with
  <1% jitter — near-zero intra-subject variance by construction, so
  `evaluate_bioequivalence`'s standard TOST formula correctly computed
  `SE ≈ 0` and a degenerate `CI ≈ [0.9501, 0.9501]`. The math wasn't wrong;
  the input was degenerate. Replaced the hand-authored CSV with one generated
  by a new, checked-in, documented, fixed-seed script
  (`scripts/generate_be_2x2_sample.py`, seed 20260828): a one-compartment
  oral (Bateman) mean curve for R, a test curve at a true GMR of 0.92 (well
  inside 80–125%), a per-subject log-scale random effect (cancels exactly in
  the paired TOST contrast, kept only for between-subject realism), a
  per-occasion log-scale random effect (the actual driver of reported
  intra-subject variability), and small per-timepoint measurement noise — so
  the fixture can't silently drift back to a degenerate shape again. The
  regenerated fixture (verified by actually running `opnca bioequivalence`
  against it) now yields a realistic, non-degenerate result: GMR 0.9666/0.9696
  (AUC/Cmax), 90% CIs of [82.67%, 113.01%] / [82.13%, 114.46%], intra-subject
  CV 12.75%/13.55%, both a clean regulatory PASS — regenerated
  `bioequivalence.gif`/`golden/bioequivalence.txt` accordingly. Also added the
  requested small CSV-structure preview (one subject's two periods) to
  `docs/guide/12_bioequivalence_and_statistical_engine.md`'s CLI section, and
  noted the new generator script in `bioequivalence.tape`'s header comment.
- Regenerating tapes via `scripts/tapes/regenerate.sh` reruns every tape, not
  just the changed ones — it also touched `benchmark.gif`/`.txt` (expected
  wall-clock jitter, structural-only check) and produced a one-byte-of-noise
  diff on `outliers.txt` (a stray leading `>` from VHS's own capture, unrelated
  to anything touched here). Those unrelated regenerations were reverted to
  `HEAD` rather than folded into this change, per this file's own preference
  for not bundling unrelated fixes; `outliers.tape`/its fixture were not
  otherwise touched.
- `cargo test --workspace` reconfirmed all passing post-change, as expected
  for a docs/tooling-only change.

**APSO wired into `opnca calculate` as a selectable exposure engine; a real
pre-existing bridging bug found and fixed, 2026-08-28 (issue #12 follow-up).**
Prompted by a chapter 14 audit request — confirmed true by grep: zero
occurrences of apso/Apso/StreamingNcaAccumulator/NcaSegmentTree/segmented_scan
existed anywhere in `opnca-metric-graph`/`opnca-io`/`opnca-cli` before this
slice.

- **Blocking correctness fix, found before any wiring work.**
  `ApsoExposureSummary::merge_ordered`'s bridge gate
  (`crates/opnca-backend-api/src/apso.rs`) computed
  `can_bridge = policy.bridge_missing || !has_barrier` against a whole-block
  *sticky* `has_barrier` flag. `barrier_mask`
  (`opnca-tensor-engine::barrier_mask`) already resolves `bridge_missing` into
  each cell's `barrier` value before any `ApsoObservation` is built —
  structural padding and explicit exclusions are unconditional hard barriers,
  ordinary missing cells are barriers only under the no-bridge policy — so the
  fused kernel's own bridge check (`opnca-backend-ndarray`) never re-consults
  the policy. APSO's re-consultation double-applied it: under the common
  `bridge_missing = true` default, `can_bridge` became unconditionally `true`,
  silently bridging across cells that must never bridge; and because
  `has_barrier` accumulated over a block's *entire* span (not just its
  edges), one early barrier could wrongly suppress an unrelated, later,
  barrier-free gap in the same profile. The one differential test that would
  have caught this (`tests/associative_operators.rs`) instead skipped every
  barrier-bearing case entirely — meaning APSO's barrier/bridging semantics,
  the exact thing chapter 14 claimed matched Chapter 7 "exactly," had never
  actually been checked. Fixed by replacing the sticky flag with edge-scoped
  `leading_barrier`/`trailing_barrier` fields (gating strictly on
  `!(self.trailing_barrier || other.leading_barrier)` at each merge, with
  `policy.bridge_missing` no longer consulted inside `merge_ordered` at all —
  it's already baked into whichever `barrier` value was fed in upstream). The
  proptest's barrier skip was removed (now compares unconditionally, 100
  cases), and five new fixtures pin the failure mode directly: a hard
  (excluded) barrier blocking a bridge under the default policy, a soft
  (ordinary-missing) barrier blocking/not-blocking under each `bridge_missing`
  setting, and an early hard barrier *not* suppressing a later, unrelated,
  barrier-free gap (the non-local staleness half of the bug). Also found and
  fixed while writing that regression test: the proptest's own
  `arbitrary_observations` strategy had generated `usable=true, barrier=true`
  states that a real `BatchInput` can never actually produce (production
  `usable_mask`/`barrier_mask` are always mutually exclusive) — constrained to
  stay representable.
- **A second, independent quiet divergence, caught by the differential test
  itself once the barrier skip was removed**: the production fused kernel
  reports AUC/AUMC-last as `NaN` (not `0.0`) whenever a profile's usable
  points exist but never actually connect across a barrier-free gap — a
  sticky per-lane `has_segment` flag in `opnca-backend-ndarray::exposure_metrics`
  that `ApsoExposureSummary` had no equivalent of. `Cmax`/`Cmin`/`Clast`/etc.
  stay well-defined in this case; only the integral fields are undefined.
  Added a matching `has_segment: bool` field (propagated the same
  associative way as the barrier flags: true once any usable-to-usable bridge
  has ever formed anywhere in the block) so `ApsoExposureSummary`'s own raw
  accumulator stays a correct zero (the right representation for the monoid
  itself) while the presentation-boundary mapping into `ExposureMetricsBatch`
  converts to `NaN` exactly where production does.
- **Wiring.** New `opnca_policy::ExposureStrategy` (`Fused` default / `Apso`)
  and an `ExecutionPlan.exposure_strategy` field (8 existing construction
  sites updated); `TensorEngine::compute_exposure_metrics_apso`
  (`opnca-tensor-engine::exposure`) builds `ApsoObservation`s from the same
  `usable_mask`/`barrier_mask` the fused path uses and reduces each profile
  via `segmented_scan_batch` (one segment per row — no occasion boundaries in
  this wiring); `execute_tensor_plan` (`opnca-metric-graph`) dispatches on the
  new field — `execute_reference_plan` never reads it, preserving the
  reference/tensor independence constraint. `opnca-io::gather` gained
  `gather_tensor_with_strategy`/`gather_tensor_chunked_with_strategy`
  alongside the existing `gather_tensor`/`gather_tensor_chunked` (now thin
  `Fused`-defaulting wrappers, so none of their ~8 existing call sites
  needed to change). `opnca-cli` gained `--exposure-engine fused|apso`
  (default `fused`); `calculate` rejects `apso` combined with `--engine
  reference` or with censored-lognormal/multiple-imputation modes (v1 scope
  limit, not silent fallback) and labels the output envelope
  `tensor+exposure-apso` when selected. Verified end-to-end: `opnca calculate
  --exposure-engine fused` and `--exposure-engine apso` produce byte-identical
  CSV output on real data (`docs/assets/data/theoph_sample.csv`).
- **Extended correctness coverage.** A new differential proptest
  (`tests/associative_operators.rs`) compares
  `compute_exposure_metrics_apso` against `compute_exposure_metrics`'s actual
  `ExposureMetricsBatch` output field-for-field (prior coverage only checked
  `ApsoExposureSummary`'s own fields via `reduce_tree` on one profile) —
  multi-profile batches, both `bridge_missing` settings, NaN-aware
  equality. 241 `cargo test` cases now pass across the workspace,
  `cargo clippy --workspace --all-targets` is clean, `cargo fmt --check` is
  clean.
- **Benchmark and decision (the actual "keep if advantageous" gate).** New
  `benches/exposure_apso.rs`: head-to-head `compute_exposure_metrics` vs
  `compute_exposure_metrics_apso` at N=8..2,048 (T=24) and T=12..96 (N=64),
  same-result equivalence asserted before every timed group, single-threaded,
  full (non-`--quick`) run. **Result: APSO measured consistently ~2.0-2.3x
  slower than the fused kernel at every tested scale** — not a borderline or
  noise-level difference. This matches the a priori expectation stated before
  running it: the associative-merge tree amortizes construction cost against
  *incremental* reuse (repeated appends/point corrections — exactly what
  issue #12's original streaming/segment-tree benchmarks measure), which a
  one-shot whole-profile batch reduction has none of, while the fused kernel
  is already a single flat `O(N·T)` pass with no per-point object
  construction. The "clear win" gate was not met, so **`ExposureStrategy::default()`
  stays `Fused`** and `--exposure-engine` still defaults to `fused` — no
  change to the production default. Per this file's own §18 constraint, this
  is reported as one narrow, measured, single-workload result, not a general
  claim that a tensor-execution or associative-algebra strategy is faster or
  slower in general.
- **Documentation updated to match, in both directions.** `docs/guide/
  14_associative_operators.md`'s bridge-semantics section now describes the
  fixed edge-scoped design (and states plainly that the earlier "matches
  Chapter 7 exactly" claim wasn't true before this fix); its Scope section
  now describes the real wiring and the measured negative result instead of
  "not yet wired in." `docs/opnca_associative_pharmacokinetic_operators.md`'s
  Stage 5 gained a dated note that the "fused summaries" comparison item is
  now measured for the one-shot-reduction workload specifically (other Stage
  5 items remain open). `crates/README.md`'s `opnca-tensor-engine` row and
  `benches/README.md` (new `exposure_apso.rs` bullet, results table, and
  fixed the "Result-equivalence discipline" paragraph's pre-existing
  inaccuracy that vacuously described `associative.rs` — which never touches
  `MemoryPolicy` — as "unlimited working memory") were updated too. Two
  small, independently-confirmed pre-existing documentation bugs were fixed
  as drive-bys while in this neighborhood: `benches/README.md`'s bench
  invocation list was missing `memory_chunking`/`morphometry`/`flex_backend`;
  `benches/memory_chunking.rs`'s header comment said `budget_64mb`/
  `chunk_size_512` when the actual code uses a 256 KB budget
  (`budget_constrained`) and a 256-profile chunk size (`chunk_size_256`).
- **Gaps left open on purpose.** `gather_tensor_censored(_chunked)`/
  `gather_tensor_imputed(_chunked)` still don't accept `--exposure-engine`
  (always `Fused`) — a stated v1 scope limit, not a silent drop.
  `opnca_tensor_engine::apso`'s streaming/segment-tree capabilities remain
  exactly where they were (no CLI/R surfacing) — only the exposure-summary
  *algebra* itself gained a production caller this slice. Stage 5's other
  execution-strategy comparisons (scalar rolling reference vs. eager tensors,
  recomputed vs. materialized candidate statistics, SIMD layouts, schedule
  bucketing) remain unexplored. `--exposure-engine` is CLI-flag-only in v1,
  matching the existing precedent that `--engine`/`--reference-terminal` are
  also not exposed through the `--config` TOML schema.

**GitHub Pages setup correction, 2026-08-28.** The docs/ Jekyll site had a
`.github/workflows/docs.yml` (added in the same commit as the guide itself,
`fa46043`, "resolves #26") that built and deployed it via GitHub Actions — both the
opposite of the project's original intent (docs meant to publish directly via GitHub
Pages' own "Deploy from a branch" build, unlike `~/datum`/`~/lengua`'s Actions-based
setup) and a live violation of this file's own "No GitHub Actions until September
2026" rule above. Removed it (and the now-empty `.github/`). `docs/_config.yml`'s
`baseurl`/`url` were also blank, which is wrong for a project-pages deployment (this
repo, served at `https://jprybylski.github.io/opnca/`, not a `<user>.github.io` root
repo) — set to `/opnca` and `https://jprybylski.github.io`. That exposed a real,
pre-existing bug: every internal cross-reference link in the guide content
(`docs/index.md` and several `docs/guide/*.md` chapters, plus the two I'd just added
myself) was written as a plain Markdown absolute path (`[text](/guide/x.html)`)
instead of the Liquid `{{ '/guide/x.html' | relative_url }}` the site's own
layout/include chrome already used correctly — meaning every one of those links
would have 404'd once actually deployed under a `/opnca` baseurl. Fixed all ~23
occurrences across 7 files the same way. `docs/Gemfile` already correctly pinned the
`github-pages` gem (right choice for local preview parity with GitHub's own builder,
no change needed); added a `docs/` section to the root `.gitignore` for local Jekyll
build artifacts (`_site/`, `.jekyll-cache/`, `Gemfile.lock`, etc. — this repo already
doesn't commit `Cargo.lock` for the same non-reproducibility-critical reason). Added
a short publishing note to `README.md`. GitHub Pages itself was deliberately **not**
enabled via the API in this pass — the repo is private, which needs a paid plan for
Pages, and the user asked to prep files only and flip Settings → Pages themselves.

**User guide enrichment + evergreen VHS-verified CLI tapes, 2026-08-28** — docs/
tooling only, no crate source changed.

- `docs/guide/08_cli_reference.md` had three real staleness bugs, found and fixed:
  a documented `opnca benchmark --quick` example (no such flag exists), three wrong
  `morphometry` defaults (`base-smoothing-penalty` 12.0→16.0,
  `mcmc-step-size` 0.15→0.12, `assay-cv` 0.05→0.10), and an `opnca bundle` example
  using `--input`/`--metrics` flags that don't exist on that subcommand at all
  (`bundle` operates on the whole workspace, not one file). `docs/guide/
  07_blq_and_missing.md` had two more: `--blq-policy censored-likelihood` (the real
  value is `censored-lognormal`) and `--blq-policy multiple-imputation` (multiple
  imputation is actually selected via `--missing-policy multiple-imputation`, not
  `--blq-policy`). All fixed against `crates/opnca-cli/src/cli.rs` read directly,
  not against the prior doc text. `08_cli_reference.md` also gained the flag tables
  Phase 8/9 never got: BLQ policy, censored-lognormal tuning, and multiple-imputation
  tuning on `calculate`, plus full `validate`/`benchmark`/`bundle` option tables.
- Added Mermaid-as-code concept diagrams (CDN-loaded via `docs/_includes/head.html`,
  which converts kramdown's `<code class="language-mermaid">` fences into the
  `<pre class="mermaid">` shape mermaid.js scans for) to `docs/guide/
  02_core_concepts.md` (the tensor-operator pipeline), `04_terminal_slope.md` (the
  reverse centered-moment scan vs. naive per-candidate refit), and `07_blq_and_
  missing.md` (the BLQ/missing/excluded/structural mask taxonomy, and the multiple-
  imputation workflow) — diagrams-as-code so they can't independently drift the way
  the ASCII art already in `docs/index.md`/`02_core_concepts.md` can't either.
- Added `docs/guide/14_associative_operators.md`, the first guide coverage for the
  completed APSO work (issue #12): the `OrderedSummary`/`ApsoExposureSummary` merge
  operator, `O(1)` streaming ingestion (`StreamingNcaAccumulator`), `O(log T)` point
  correction/range queries (`NcaSegmentTree`), and multi-dose occasion segmentation
  (`segmented_scan_profile`/`_batch`) — written directly against `crates/
  opnca-backend-api/src/apso.rs` and `crates/opnca-tensor-engine/src/apso.rs`, not
  paraphrased from the companion design doc. Linked from `docs/index.md`'s nav table
  and from `docs/opnca_associative_pharmacokinetic_operators.md`.
- Built a VHS tape system deliberately stronger than `~/datum`'s (which is GIF-only,
  no content verification): `docs/assets/tapes/*.tape` (one per CLI subcommand —
  `calculate`, `explain`, `validate`, `benchmark`, `bundle`, `bioequivalence`,
  `outliers`, `morphometry`) each emit **two** outputs — a GIF for guide embedding
  (`docs/assets/img/`) and a golden text transcript (`docs/assets/tapes/golden/`,
  VHS's own documented CI/integration-testing pattern) for real diffing. New small,
  deterministic fixtures live in `docs/assets/data/` (`theoph_sample.csv` promoted
  from the inline quickstart example so guide prose and tapes can't drift apart;
  `cohort_sample.csv` and `be_2x2_sample.csv` synthesized for outliers/morphometry
  and bioequivalence). `scripts/tapes/regenerate.sh` rebuilds the CLI and reruns
  every tape; `scripts/tapes/verify.sh` does the same then diffs each golden
  transcript against `HEAD` (not the working tree — a file with no committed
  baseline yet reports `NEW`, not a failure) and exits non-zero on drift, except
  `benchmark.txt`, which is checked structurally (`reference:refit`/`:rolling`/
  `terminal` rows present) since wall-clock timing is never byte-reproducible.
  Confirmed working end-to-end against the real CLI: all 8 tapes captured real
  (not hand-typed) output, and the diff mechanism was verified by deliberately
  corrupting a staged golden and confirming `verify.sh` reported `FAIL` before being
  restored. Hand-typed example output in `01_getting_started.md` and
  `04_terminal_slope.md` was replaced with the real captured `calculate`/`explain`
  transcripts for the same reason.
- Added `.claude/skills/opnca-tapes/SKILL.md` (verify-first workflow, mirroring
  `~/datum`'s `regenerate-tapes` skill shape but with a real pass/fail verdict
  instead of an eyeball-the-GIF step) and `.claude/settings.json` (new file — opnca
  had none before this) with a `PostToolUse` hook nudging to run it whenever
  `crates/opnca-cli/src/`, `crates/opnca-io/src/(output|gather)`, or `docs/guide/`
  changes. This is explicitly a local nudge, not enforcement — no GitHub Actions
  are available until 2026-09-01 per this file's standing constraint above; revisit
  turning this into a real CI gate after that date.
- Scope decisions: the golden `.txt` transcripts are VHS's literal multi-frame
  terminal capture (padded/bordered per-frame, per VHS's own `.txt`/`.ascii` output
  format) — useful for diffing, too noisy to embed directly in prose, so the guide
  shows real command output captured by running the CLI directly instead, and the
  GIF is what's embedded for the visual demo. `verify.sh` intentionally does not
  require a clean working tree before running (an early version did; that blocked
  it entirely before these tapes' first commit, since staged-but-uncommitted goldens
  are a normal state) — it diffs against `HEAD` unconditionally instead. Nothing in
  this slice has been committed yet; the tape/golden/GIF files exist in the working
  tree only, so `verify.sh` currently reports every non-benchmark tape as `NEW` —
  that will start reporting real `PASS`/`FAIL` once they're committed.

**Issue #12 (Associative Pharmacokinetic Summary Operators: Streaming, Segment Trees, Segmented Scans) was completed 2026-08-26.**
The `OrderedSummary` trait and `ApsoExposureSummary` algebraic monoid with exact 2-cocycle bridge evaluation
(linear and stable logarithmic $\phi_1, \phi_2$), $O(1)$ progressive sample ingestion via `StreamingNcaAccumulator` (~4.2 ns/point),
$O(\log T)$ interactive point correction and range queries via `NcaSegmentTree` (yielding ~85.5x speedup at $T=1024$),
multi-dose occasion segmentation via associative semiring reset scans `(a, f_a) ⋆ (b, f_b)`, binary-tree reductions,
algebraic property and differential tests (`tests/associative_operators.rs`), and the Criterion benchmark
`benches/associative.rs` are implemented and verified.

**Issue #16 (Differentiable NCA and accelerator-resident simulation workflows) was completed 2026-08-25.**
Closed-form analytical Jacobians for linear/log AUC and AUMC w.r.t. concentrations and times,
smooth terminal slope sensitivities ($\lambda_z, \text{AUC}_\infty$) under frozen selection,
compartmental PK parameter sensitivities $\frac{\partial \text{AUC}}{\partial \theta}$, smooth
surrogate objectives (`SoftCmax`, `SoftTmax`, `SoftBlqGate`) with strict `SurrogateEvaluation` typing,
5D batched population PK simulation `[sim, design, subject, period, time]`, whole-tensor TOST
bioequivalence decisions, continuous gradient-based sampling-design optimization, and the
Criterion benchmark `benches/simulation_resident.rs` (~3.4–4.8x simulation speedup, ~7.0x optimization speedup)
are implemented and verified.

**Phase 10 (fused runtime, reproducibility bundle, and publication scaffolding, issue #11) was completed 2026-08-26.**
The backend and layout differential testing suite (`crates/opnca-validation/tests/backend_differential.rs`),
the comprehensive multi-suite benchmark runner emitting machine-readable reports (`validation/reports/benchmark_report.json`),
the formal reproducibility manifest generator and verification engine (`opnca bundle`, `opnca-io::bundle`, `reproducibility/bundle_manifest.json`),
the master end-to-end audit runner (`reproducibility/reproduce_all.sh`), and the Quarto publication project
scaffold (`publication/_quarto.yml`, `publication/index.qmd`, chapters 1–6, figures/tables, and render scripts)
are implemented and verified. All 118 workspace tests pass cleanly.

**Phase 9 (multiple imputation and sensitivity scenarios) was completed 2026-08-24**
(issue #10, spec §15). Counter-addressed occasion-lognormal draws, retained replicate
and MNAR-shift axes, tiled whole-batch execution, transparent pooling, CLI/config/R
wiring, and the fixed-seed misspecification assessment are implemented.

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

**Phase 6** (issue #7) added the CLI, the I/O/config/schema layer, the
`MetricResult`/`QualityFlag` presentation-boundary gather step every prior phase
deferred, and the R package — gate ("Non-R users can run the CLI; R users submit a
complete dataset through a batch interface; engine selection and benchmark controls
are explicit") is met by all of the below.

- New `opnca-io` crate: `input::batch_from_columns` (the shared "columns → tensor"
  boundary both the CLI's CSV reader and the R binding call — no shared plasma
  sampling grid required, since `actual_time` is `[profile, T]` with each profile's
  own row independent; `T = max(observations per profile)`, shorter profiles padded
  with `missing = true`), `input::load_config` (TOML, spec §13.5's shape plus a
  required `schema_version` key — "versioned configuration" per the issue), the
  `gather::gather_tensor`/`gather_reference` pair (calls all 7 per-engine methods
  unconditionally and filters to the requested `--metrics` list only at final
  `MetricResult` assembly — no `opnca-metric-graph` dependency-graph optimizer exists
  yet, a documented deferred efficiency gap, not a Phase 6 gate requirement),
  `output::{write_csv,write_json}` (a versioned `opnca-results/v1` envelope), and
  `validate.rs` (a built-in tensor-vs-reference differential battery over
  `opnca-validation::strategies`, plus a JSON-fixture-file runner).
- New `opnca-cli` binary crate (`opnca`): `calculate`, `validate`, `benchmark`,
  `explain` — flag names match spec §13.2-13.4 wherever the underlying policy is
  actually wired to an engine. BLQ/imputation flags from spec §13.3's second example
  are deliberately **not** exposed: no engine consumes `BlqPolicy`/`MissingnessPolicy`
  until Phase 7/8/9, and exposing an inert flag would violate the "model-assisted
  estimates must always be distinguishable" constraint by implying functionality that
  isn't there. `--config` TOML, when given, fully replaces CLI-flag policy values
  (no field-level merge — clap's derive defaults make "was this flag explicitly
  passed" ambiguous without `ArgMatches` inspection).
- Confirmed during this phase: `MetricId::C0` and `MetricId::Tlag` have **zero**
  computed source anywhere in either engine (not merely unwired — grepped confirmed
  `c0`/`tlag` only ever appear as unrelated local variable names in test fixtures).
  `MetricId::AucPartial` needs an explicit per-interval upper-bound array that
  doesn't fit the plain per-profile-scalar gather model. All three are rejected as
  unsupported at both CLI argument-parsing time and defensively inside
  `gather_tensor`/`gather_reference`, rather than silently returning a wrong or
  fabricated value.
- `explain`'s candidate table is sourced from the **reference engine** (rolling
  mode, matching production numbers), via a new `pub fn
  ReferenceEngine::terminal_candidate_frontier` (a thin wrapper around the
  already-private `eligible_points`/`candidates` `compute_terminal` itself uses
  internally — not new algorithm code). This is a deliberate, labeled deviation from
  spec §13.7's literal "generated from tensor results, not by re-executing a separate
  subject-level algorithm" preference, forced by a real gap: the tensor engine has no
  public per-candidate-frontier type yet, only the final selected
  `TerminalMetricsBatch`. The command's own output states this plainly
  ("candidate frontier via reference-engine ... enumeration for display;
  `calculate`'s production numbers always come from the tensor engine").
- `benches/common.rs::synthetic_batch` moved into `opnca_io::input::synthetic_batch`;
  `benches/common.rs` now just re-exports it, so `opnca-cli`'s `benchmark` command and
  the Criterion `benches/` targets build batches identically rather than maintaining
  two copies.
- `opnca benchmark` is an `Instant`-based wall-clock harness (repeated runs, mean ±
  simple spread) across the three conditions
  (`reference:refit`/`reference:rolling`/`tensor`) at CLI-specified profile/sample
  sizes — explicitly not a Criterion replacement; `benches/README.md` remains the
  source of the rigorous statistical claims.
- Three real fixture files were written into `validation/analytical/`
  (`iv_bolus_monoexponential.json`, `linear_ramp_auc.json`, `duplicate_tmax_tie.json`
  — transcribed from existing `opnca-validation/tests/analytical_*.rs` closed-form
  math), giving `opnca validate --fixtures` something real to run against (Layer 1).
  `validation/pknca-fixtures/` (Layer 3 — needs R + PKNCA installed and a generation
  script) stays empty — a documented, not silently dropped, known gap.
- `bindings/r/` was built for real: an `extendr` package (`rextendr::use_extendr`
  scaffold; `src/rust/` is its own Cargo workspace, path-depending on the opnca
  crates, deliberately **not** an `opnca` workspace member) with four `#[extendr]`
  entry points (`rust_calculate`, `rust_validate_engines`, `rust_terminal_candidates`,
  `rust_benchmark_opnca`), each making exactly one batch-level call into
  `batch_from_columns`/`gather_tensor`/`gather_reference` — the same functions
  `opnca-cli` calls, not a separately-maintained reimplementation. R wrappers
  (`opnca()`, `as.data.frame.opnca_fit()`, `diagnostics()`, `terminal_candidates()`,
  `terminal_rules()`, `validate_engines()`, `benchmark_opnca()`) mirror `opnca-cli`'s
  own flag vocabulary. Installed via `devtools::load_all("bindings/r")`/`R CMD
  INSTALL` and independently verified (not just "compiles"): results are
  bit-identical to `opnca-cli calculate` on the same input for both engines;
  `terminal_candidates()` matches `explain`'s candidate table exactly.
  **Known packaging limitation**: only installs correctly in place from the monorepo
  checkout — a portable `R CMD build` tarball would fail to reinstall elsewhere
  because `src/rust`'s path dependencies (`../../../../crates/opnca-*`) don't
  resolve outside this repo tree. Vendoring the Rust sources would fix this for real
  CRAN-style redistribution but is out of scope — local monorepo development is the
  only use case so far. `DESCRIPTION`'s `License:` field is still `usethis`'s
  placeholder text, since the repo has no `LICENSE` file or license decision to draw
  from.
- 82 `cargo test` cases pass across the workspace (up from 71 at Phase 5 close),
  `cargo clippy --workspace --all-targets` is clean, `cargo fmt --check` is clean, and
  the R package's own `src/rust` crate (a separate Cargo workspace) is independently
  clippy/fmt-clean too.
- **Correction to a prior-phase note**: Phase 4's "Known gaps" section said manual
  override masks (spec §7.6) were "later-phase surface (Phase 6/7)" — Phase 6 did
  **not** implement manual/hybrid terminal override masks or a restricted manual
  terminal window; that was never in this phase's scope decisions and remains open,
  now carried forward without a specific phase attached (see below).

**Phase 7** (issue #8) added conventional BLQ, missingness barriers, observation
provenance, and sparse-design estimators.

- `BatchInput` now has an explicit `structural` mask. Dense padding is structural,
  not mislabeled as a genuinely missing scheduled sample; CSV/R inputs can supply
  independent BLQ, missing, and excluded columns plus optional LLOQ and nominal time.
- `opnca-tensor-engine::conventional` applies predose/postdose/terminal deterministic
  BLQ rules in one batch reverse scan plus element transforms/reductions;
  `opnca-reference-engine::conventional` implements the same rules independently as
  ordinary profile-wise reference code. Supported lifts are exclude, zero, LLOQ/2,
  and LLOQ/sqrt(2). Missing and BLQ are rejected as simultaneous raw states.
- `FusedNcaKernels::integrate_segments` now accepts a semantic barrier mask. Ordinary
  missing cells are bridgeable only under `ExcludeAndBridge`; structural padding and
  explicit exclusions always break an edge. No production path compacts a profile or
  re-enters a per-profile algorithm. The reference exposure path independently resets
  its predecessor at the same barriers.
- `ObservationProvenance` records structural/missing/excluded/BLQ counts, substituted
  and excluded BLQ counts, and bridged/unbridged gap counts per profile. Gathered
  results add the existing `BlqSubstituted`/`MissingSegmentBridged`/
  `MissingSegmentNotBridged` flags, JSON nests the counts, CSV and R flatten them, and
  the result envelope advanced from `opnca-results/v1` to `/v2`.
- Both engines gained independently implemented scheduled-occasion composite sparse
  AUC plus the two explicitly supported variance designs from spec §9.1:
  independent occasions (`sum w_t^2 s_t^2/n_t`) and repeated-subject complete cases
  (`w' Sigma_mean w`, evaluated equivalently as the variance of complete subject AUCs
  divided by subject count). Outputs include nominal occasion times and observed
  actual-time mean/min/max so schedule-based and actual-time estimands stay distinct.
- `validation/pknca-fixtures/conventional_blq_missing.json` is the first real Layer 3
  comparator fixture, generated independently with PKNCA 0.12.1 and reproducible via
  its adjacent R script (PKNCA remains a correctness comparator, never a speed
  baseline). `conventional_and_sparse.rs` adds exact and cross-engine tests for all
  new paths. 86 workspace tests pass; workspace and separate R crates are clippy- and
  fmt-clean; the R package was installed and exercised end-to-end on the comparator
  scenario.
- Added `benches/missingness.rs` (bridged/no-bridge exposure and deterministic BLQ
  transforms) and reran all four Criterion targets with `--quick`. The dated tables
  and honest constant-factor results are in `benches/README.md`; the reference path
  remains faster on the fixed missingness workload, and no tensor speed claim is made.

Interpretive/scope decisions made during Phase 7:
- A postdose BLQ is classified as terminal when it occurs after the last original
  quantifiable observation; predose (`actual_time <= 0`) takes precedence. Terminal
  zero values do not silently extend `Tlast` under the default policy because the
  default terminal rule is exclusion, matching the pinned PKNCA comparator.
- An explicit analytical exclusion takes precedence over a simultaneous BLQ state;
  deterministic substitution never silently re-includes an explicitly excluded cell.
- `MissingnessPolicy` is authoritative at gather time and sets the effective
  `IntegrationPolicy.bridge_missing`; the duplicated integration field remains for
  direct engine API compatibility.
- The repeated-subject sparse variance estimator deliberately requires at least two
  complete subjects. Pairwise-incomplete covariance estimators need additional design
  assumptions and are not fabricated; variance is `None` when its stated design is
  unsupported by the data.
- Sparse results are engine APIs, not per-profile `MetricResult` variants: their
  estimand is cohort-level and forcing them into the current per-profile gather schema
  would be misleading. A future cohort-result presentation surface may expose them.

**Post-Phase-7 execution follow-up, 2026-08-24 (issues #13-#15)** — not a new phase;
at that point Phase 8 remained next.

- Added `FusedNcaKernels::select_terminal_candidate`, a memory-light staged OLS suffix
  selector. The caller forms the batch eligibility/Tmax mask; the backend finds each
  profile's centering anchor, scans for the policy-eligible best adjusted R², rescans
  to apply PKNCA-vs-SignFirst sign ordering plus the near-best/lexicographic rule, and
  returns only one `[profile,1]` centered-moment state. Detailed half-life/AUC∞/AUMC∞
  diagnostics are now evaluated only for that selected state.
- `TensorEngine::compute_terminal_metrics` is the staged production path.
  `compute_terminal_metrics_eager` retains the full-frontier tensor expression as a
  causal benchmark and validation control; the independently implemented reference
  engine is unchanged. Both tensor paths are still time-major whole-batch operations,
  never per-profile scientific dispatch.
- The eager control's old bounded composite key was replaced with an exact
  lexicographic frontier reduction. This avoids collapsing distinct adjusted R²
  values below -1 while preserving point-count/adjusted-R²/earliest-start ordering.
- The terminal differential proptest now covers staged/eager/rolling-reference
  agreement across both compatibility modes, Tmax exclusion, and optional adjusted-
  R²/half-life-span/AUC-extrapolation filters. A separate adversarial fixture makes
  the best-R² suffix rise while an inferior suffix decays, verifying that PKNCA and
  SignFirst stage the sign rule differently without changing their documented
  semantics.
- `benches/terminal.rs` now has four conditions (`reference:refit`,
  `reference:rolling`, `tensor:eager`, `tensor:staged`) in orthogonal T and N sweeps.
  Full Criterion measurements show staged 24-31% faster than eager and 19-37% faster
  than rolling across T=12..96 at N=64; the advantage persists across N=8..2,048 at
  T=24. At N=512/T=96, allocator instrumentation measured 12,447,744 incremental peak
  bytes eager versus 246,272 staged (~50.5x lower). These are narrow
  recomputation-vs-materialization results on one machine, not a general claim that a
  tensor backend guarantees speed; `benches/README.md` holds the full tables.

**Phase 8 in progress — first likelihood slice, 2026-08-24 (issue #9).**

- Created `opnca-likelihood`. Its public numerical foundation includes an
  extreme-negative-tail-stable `normal_log_cdf` (Cephes rational approximations,
  rearranged to stay in log space) and spec §8.7's exact lognormal left-censoring
  conditional mean, with the CDF ratio evaluated in log space.
- Added batch-native supplied-parameter evaluators for spec §8.4's local log-linear
  censored normal model (`[profile,1]` intercept/slope/sigma; time-major scan across
  the retained profile axis) and spec §8.5's cohort occasion model (`[1,time]`
  mean/sigma; profile-axis reduction). Occasion evaluation requires explicit common
  nominal labels per retained column; actual times are never reconstructed at nominal
  occasions. Both return observed/BLQ counts, finite-state flags, and deliberately
  conservative structural-identifiability masks based on quantifiable information.
- `opnca-reference-engine::likelihood` independently implements mask handling, model
  construction, accumulation, and diagnostics profile-wise; it shares only the stable
  scalar normal log-CDF, which is an allowed low-level numerical helper under the
  reference-independence rule. A 200-case differential proptest covers both models,
  and a closed-form fixture checks exact normal-density and `log Phi(0)` terms.
- Added `benches/likelihood.rs`. Every same-model reference/tensor pair is asserted
  equivalent before timing. On the development machine's `--quick` N sweep at T=24,
  the batch-native evaluator was about 2-10% slower for the local model and 2-5%
  slower for the occasion model; both are `O(NT)` supplied-parameter evaluations, so
  no speed advantage is claimed. Local-profile and cohort-occasion likelihoods are
  different statistical models and do not return the same result; their timings are
  explicitly not compared as a speedup. `benches/README.md` now states the same-result
  rule and identifies all deliberately non-equivalent benchmark conditions.
- This was not yet a model-assisted NCA output surface: no fitted value was gathered
  into `MetricResult`, so nothing could bypass the required
  `ModelAssistedEstimate`/`BlqCensoredLikelihood` labeling.

**Phase 8 in progress — bounded optimization and tiled terminal fitting slice,
2026-08-24 (issue #9).**

- `opnca-likelihood` now has configurable, bounded projected batched BFGS fitting for
  both local-profile `(intercept, slope, sigma)` and aligned occasion `(mean, sigma)`
  models. Optimization steps and backtracking are global iteration axes; objective and
  analytic-score evaluation scans every retained lane as a batch, and per-lane masks
  freeze converged fits without dispatching profile-specific optimizers.
- Diagnostics distinguish convergence, iteration count, projected-gradient norm,
  finite state, structural insufficiency, any boundary-limited parameter, and
  censoring separation. Separation is deliberately narrower than "at a bound": it
  requires a censored fit with an outward location/regression score stopped by a
  bound. Residual-scale collapse is reported as boundary-limited but is not mislabeled
  separation. A failed line search remains nonconverged rather than masquerading as a
  small-step termination.
- `prescreen_terminal_candidates` performs a reverse time scan of centered OLS
  moments and retains only a configurable top-K adjusted-R² shortlist per profile.
  `fit_censored_terminal_candidates` fits that shortlist in configurable candidate
  tiles, so the full `[profile, all candidates, time]` tensor is never materialized.
  Final eligibility requires convergence, finiteness, structural identifiability, no
  separation, and a decaying censored-model slope; selection minimizes an explicitly
  configured AIC/AICc/BIC score. Adjusted R² is prescreen provenance only and is not
  presented as the censored model's final comparison criterion.
- Complexity remains honest: OLS moments use one `O(NT)` reverse scan; bounded top-K
  retention is `O(NTK)` if K is treated as variable; and exact shortlist fitting is
  `O(N K T I)` for I optimizer iterations. Candidate tiling bounds live memory but
  does not change that arithmetic order or recreate the ordinary OLS suffix scan's
  linear all-candidate result.
- `opnca-reference-engine::likelihood` independently implements bounded derivative-
  free coordinate-search controls for local and occasion models. Differential tests
  compare fitted objectives for both model families and re-fit each production-
  selected terminal suffix through the reference path. Unit coverage additionally
  checks the analytic score against central differences, exact uncensored occasion
  MLEs, insufficient-information behavior, separation, and tile-width invariance.
- `benches/likelihood.rs` now separates supplied-parameter evaluation, bounded local
  optimization, and terminal candidate tile-width groups, with same-result guards
  before timing. The optimizer algorithms differ, so their runtime ratio is not
  claimed as isolated tensor-execution evidence. At N=64/T=24/K=4, a `--quick` run
  measured similar runtimes for tile widths 1/2/4 (~290-297 ms), consistent with
  tiling changing working-set shape rather than `O(N K T I)` work.
- 107 `cargo test` cases pass across the workspace; workspace and separate R Rust
  crates are fmt/clippy-clean; `cargo bench --bench likelihood -- --test` passes.
- This still is not a model-assisted presentation surface: fitted estimates are not
  gathered into `MetricResult`, CLI, or R output. Remaining Phase 8 work is explicitly
  labeled presentation/CLI/R wiring and simulation-based censoring assessment.

**Phase 8 completed — presentation and assay-censoring assessment, 2026-08-24
(issue #9).**

- `MetricResult` now has an explicit `Estimand` (`ObservedOnly`, `ModelAssisted`, or
  `MultipleImputation`) in addition to the load-bearing quality flags. Censored rows
  always carry both `ModelAssistedEstimate` and `BlqCensoredLikelihood`; conventional
  rows remain separate and are retained by default rather than overwritten. Output
  schema `opnca-results/v3` adds fitted model identity, the left-censoring assumption,
  selected suffix/criterion, observed and censored counts, sigma/log-likelihood,
  convergence iterations/projected-gradient norm, boundary/separation, and
  insufficient-quantifiable-information provenance to JSON, CSV, and R.
- `opnca-io::gather_tensor_censored` runs the existing whole-batch tiled optimizer on
  the original BLQ mask, then performs only the allowed presentation-boundary gather.
  It emits model-assisted lambda-z, half-life, AUC-infinity/AUMC-infinity observed- and
  predicted-Clast variants, percent extrapolated, terminal span, and number of terminal
  half-lives. The exposure basis remains the separately labeled conventional
  observed-only result. Censored mode is intentionally production-tensor-only;
  reference coordinate search remains an independent validation control rather than
  being mislabeled as the selected production engine.
- Config accepts an explicit `[censored]` section. CLI adds `--blq-policy
  censored-lognormal`, shortlist/tile/criterion/iteration controls,
  `--include-observed-only`, and candidate-level censored diagnostics. R adds
  `blq_model("censored_lognormal")`; one dataset still crosses the R/Rust boundary in
  one batch call, and `diagnostics()` exposes the same optimizer/model provenance.
  `validation/censoring/terminal_blq.csv` and `phase8.toml` are executable CLI/R
  examples; CLI and R return the same fitted values and explicit dual estimands.
- `opnca-validation::censoring` adds a deterministic whole-batch monoexponential
  lognormal simulation. `opnca validate --censoring-simulation` reports OLS and
  censored-MLE estimation rates, bias, RMSE, conditional nominal-95% Wald coverage,
  selection/convergence, boundary, separation, insufficient-information, selected
  point, and iteration summaries; `validation/censoring/phase8_assessment.json` pins a
  256-replicate, seed-20260824 assessment across five LLOQs.
- The pinned assessment is deliberately mixed, not a performance or superiority
  claim. As censoring rose from 0% to 52.5%, the highest-censoring scenario reduced
  absolute lambda-z bias from 0.0168 (OLS) to 0.0058 (censored MLE) and RMSE from
  0.0619 to 0.0588, but censored selection fell to 94.1%. Post-selection asymptotic
  Wald coverage was poor throughout (55.1% at zero censoring and 64.7% at the highest
  LLOQ), so it must not be read as calibrated inferential coverage. The simulation is
  correctly specified and excludes non-assay missingness, correlation, and model
  misspecification; robustness scenarios remain Phase 9.
- Complexity reporting remains unchanged and explicit: `O(NT)` reverse moments,
  `O(NTK)` bounded top-K retention when K varies, and `O(NKTI)` tiled fitting per
  LLOQ scenario. Simulation replicates are the profile batch axis; tiling bounds the
  live working set without changing arithmetic order.
- 110 workspace test cases pass; workspace and separate R Rust crates are
  fmt/clippy-clean; the model-assisted CLI JSON/CSV and diagnostics paths, TOML config,
  installed R batch call, and fixed-seed simulation report were exercised end to end.

**Phase 9 completed — multiple imputation and sensitivity scenarios, 2026-08-24
(issue #10).**

- `opnca-likelihood::imputation` fits the existing bounded common-nominal-occasion
  censored-normal model once across the cohort, then creates logical
  `[profile, sensitivity, replicate, time]` completed-data tensors. Observed values
  are bit-for-bit preserved; genuinely missing cells receive lognormal draws plus the
  declared log-scale delta; opted-in BLQ cells receive exact univariate upper-
  truncated lognormal draws below their per-cell LLOQ. Missing and BLQ states remain
  distinct, and actual sample times remain the integration times.
- Randomness is counter-addressed by seed/profile/time/absolute-replicate rather than
  consumed from a mutable generator. Sensitivity scenarios deliberately reuse common
  random numbers. Unit tests request the same absolute replicates through different
  tile boundaries/order and obtain exact equality; the full pooled metric test is
  exactly invariant to replicate tile width. Neither production engine currently
  spawns worker threads, so thread-setting invariance is immediate today; indexed
  draws preserve it if scheduling is added later.
- `opnca-io::gather_tensor_imputed` flattens one bounded replicate tile to a single
  expanded `[lane,time]` batch and invokes the ordinary production tensor graph once
  per tile — never once per profile or replicate. Online Welford pooling emits one
  `Estimand::MultipleImputation` row per profile/metric/sensitivity scenario with the
  load-bearing `MultipleImputationEstimate` flag. Conventional observed-only rows are
  retained by default and never overwritten.
- `ImputationProvenance` records model and missingness/censoring assumptions, seed,
  requested/usable replicates, replicate tile width, sensitivity index/shift, modified
  missing/BLQ counts, occasion-fit status, and between-imputation variance/SD. Current
  scalar NCA metrics provide no defensible complete-data `U_r`; therefore
  within-imputation and total variance are explicitly `None`, and output states that
  dispersion is not a full Rubin inferential variance. The JSON/CSV schema advanced to
  `opnca-results/v4`; R exposes the same columns.
- CLI accepts `--missing-policy multiple-imputation`, replicate/seed/tile/shift/fit
  controls, common-nominal-time input, and occasion-fit diagnostics. TOML adds an
  `[imputation]` section. R adds `imputation_model("occasion_lognormal")`; the full
  dataset still crosses the R/Rust boundary once, and the Rust side calls the same
  `gather_tensor_imputed` function as CLI. Multiple imputation remains tensor-
  production-only; reference likelihood fits remain validation controls.
- Peak completed-data memory is `O(N T D R_tile)` for `D` sensitivity scenarios,
  rather than `O(N T D R)`; arithmetic remains `O(N T D R)` plus metric work.
  Phase 8 censored candidates retain their independent `O(N K T I)` candidate tiling,
  while complete-data OLS terminal selection uses the still-smaller staged selector;
  no candidate-by-replicate-by-time frontier is materialized.
- `opnca-validation::imputation` and `validation/imputation/phase9_assessment.json`
  pin a 256-profile/32-imputation assessment for Gaussian MAR, 10% four-scale
  heavy-tail-contaminated MAR, and preferentially-low-concentration MNAR, each at
  delta `-0.5/0/0.5`. At delta 0, AUC-last bias was -0.52 under Gaussian MAR and
  +0.37 under heavy-tail MAR, but +13.15 under MNAR; delta -0.5 changed the MNAR bias
  to -25.83. This is a sensitivity demonstration, not identification or a uniform
  robustness claim. Reported coverage uses between-imputation dispersion only and is
  explicitly not called calibrated Rubin coverage.
- 114 workspace test cases pass; workspace and separate R Rust crates are
  fmt/clippy-clean; CLI JSON/diagnostics/config and fixed-seed report regeneration are
  exercised end to end. `validation/imputation/occasion_missing.csv` and
  `phase9.toml` are the executable CLI/R fixture.

Interpretive/scope decisions made during Phase 9:
- The first implemented imputation model is common-nominal-occasion lognormal. Every
  occasion that contains a target cell must have at least two quantifiable cohort
  observations and a converged finite non-separated bounded fit. Rich temporal
  covariance, covariate adjustment, and mask-pattern bucketing from spec §8.6 remain
  later research rather than silently assumed capability.
- Delta shifts apply only to genuinely missing cells, not assay-censored BLQ cells.
  BLQ imputation is an explicit opt-in and uses the assay event `C < L`; otherwise BLQ
  follows the declared conventional policy.
- Replicate-level estimates are not serialized in the ordinary result envelope; the
  replicate axis is retained through scientific execution and pooled online at the
  presentation boundary to enforce the requested memory bound. Seed/index/model and
  dispersion provenance make the pooled result reproducible and auditable.

**Issues #18/#19 research slice implemented — optional ML reconstruction and Flex
backend assessment, 2026-08-25.**

- Added `opnca-ml` as an optional, no-default-feature crate outside the production
  engine dependency graph. Its `ProfileReconstructor` boundary declares dose history,
  covariates, explicit input/per-profile/regular query grids, coherent draw count and
  tile width, and a counter-addressed seed. Completed draw tiles preserve a reversible
  `[draw,profile,time]` lane layout and repeat/remap dose metadata and joins before
  invoking the existing batch engine.
- The `burn-flex` feature provides a latent attentive neural process in Burn 0.21/Flex:
  masked cross-attention over quantifiable/BLQ context, a profile-level latent shared
  across all query times, separate clean-profile and observation-noise heads, stable
  censored-normal likelihood, KL regularization, and an exact differentiable linear-AUC
  training term. Training is full-batch with holdout profiles zero-weighted, and emits
  SafeTensors plus a checksum-bearing JSON manifest/report. ML execution is `f32`, but
  every NCA draw is explicitly converted to `f64` and evaluated by
  `TensorEngine<NdarrayBackend>`.
- `model_assisted_nca` supports every metric accepted by the current gather layer,
  retains the coherent draw axis through exact NCA calculation, then pools empirical
  intervals/dispersion. Output is always `Estimand::ModelAssisted` with
  `ModelAssistedEstimate`; conventional rows remain separately available. Model,
  checkpoint/config/training/grid hashes, seed, precision boundary, draw/tile controls,
  and reconstruction diagnostics are recorded.
- Deterministic synthetic data cover one-/two-compartment oral, IV-bolus, and
  IV-infusion profiles with compound, parameter, schedule, and lag-structure holdouts
  plus orthogonal BLQ/MAR/MNAR states. External evaluation loads a checksum-recorded
  local extraction of R's public `datasets::Theoph` data (not vendored), uses fixed
  internal-point masking folds, and compares point and downstream-endpoint error with
  linear interpolation and conventional observed-only NCA. The existing
  occasion-lognormal multiple-imputation path is attempted and reports itself
  unavailable rather than changing Theoph's observed zero predose concentrations to
  satisfy its strictly-positive likelihood. Posterior-variance sampling-time ranking
  is exposed only as a transparent heuristic, not an optimal-design claim.
- The pinned 512-profile/200-epoch, five-fold/50-draw Theoph assessment is a negative
  result. Reconstruction log RMSE/MAE were 1.170/1.012 versus interpolation's
  0.214/0.135; nominal 90% draw intervals covered 0.9% of held-out concentrations.
  Reconstruction endpoint MARE was 47.0% for Cmax, 66.1% for AUC-last, 68.4% for
  AUC-infinity-observed, and 25.6% for half-life, versus 0.8-1.6% for conventional
  observed-only NCA on the same folds. Even when conditioned on each complete measured
  profile, reconstructed AUC-last was only 19.7-48.6% of observed AUC-last (mean
  36.9%), with zero observed values inside the reconstructed 90% intervals. This
  systematic exposure collapse rejects production adoption of the
  current synthetic-only prototype; it is not a universal claim against neural
  processes. Compact artifacts live under `validation/ml/`.
- The replacement `pk_ode_model` now implements `ProfileReconstructor`: a masked raw-
  observation plus endpoint encoder produces a variational subject representation,
  a constrained head produces positive/bounded/simplex PK parameters, and a
  whole-batch differentiable RK4 solver produces coherent bolus, constant-rate-
  infusion, or extravascular profiles. Synthetic training combines quantifiable/BLQ
  likelihood, clean-curve and AUC/Cmax/AUMC/Clast targets, KL regularization, and a
  weak raw-parameter population prior. Reports gate held-out log-RMSE by route,
  absorption, disposition, and partition before any new Theoph run. Positive
  transforms are centered on representative PK scales so the zero-centered prior is
  not an accidental sub-liter volume prior. The expanded 1,024-profile/200-epoch run
  covered every required stratum but failed its aggregate gate: oral log-RMSE was
  2.456 and lagged-first-order absorption was worst at 3.373. A user-requested
  exploratory Theoph run was also rejected (held-out log-RMSE 17.046; mean complete-
  profile AUC-last 2.245 times observed). V0 deliberately supports one dose at time
  zero and rejects explicit multidose/variable-rate events.
- A subsequent decoder diagnostic bypasses the encoder by optimizing a whole-batch
  profile/restart parameter table. On 40 clean held-out synthetic oral profiles, the
  original-corpus decoder diagnostic reached log-RMSE 0.024 versus the amortized oral
  gate's 2.456; a `lag=0`, `F=1` apparent-parameter ablation reached 0.052. Theoph postdose log-RMSE
  was 0.077 and 0.082 respectively, versus 16.270 for the amortized complete-profile
  curve. Direct fits are in-sample diagnostics, not predictions. Parameter recovery
  remained poor (known synthetic lag median relative error 99.9%), confirming that
  curve expressivity coexists with absorption/disposition non-identifiability. Theoph
  subjects 1, 7, and 10 have positive concentration at declared time zero, which the
  single-dose oral initial condition cannot reproduce; those points are retained and
  explicitly reported. The dominant deployed failure is the amortized encoder, but
  the decoder should still be simplified rather than accepted unchanged.
- The synthetic truth corpus now also treats Michaelis-Menten absorption,
  Michaelis-Menten elimination, independently delayed double peaks, and mechanistic
  three-compartment disposition as distinct factors. The 1,024-profile/200-epoch run
  became non-finite at learning rate 0.001 even with norm clipping; 0.0005 completed
  but still failed its aggregate gate (oral 2.325, parallel absorption 5.684,
  three-compartment 2.477, and selected joint gates as high as 8.008 log-RMSE). Direct
  optimization fit these expanded held-out curves at 0.0216 log-RMSE, but compatible
  parameter recovery remained poor (58.8% clearance, 47.6% central volume, 536.5%
  intercompartmental clearance, and 99.9% lag median relative error). This remains
  evidence of curve approximation, not learned nonlinear mechanisms or a usable
  predictor. R-generated Theoph and mechanism-gate figures are embedded in
  `crates/opnca-ml/README.md`.
- Public data are now audited without discarding event semantics. `nlme::Phenobarb`
  has 59 infants, 589 dose-event rows, 155 concentrations, multiple doses in 56
  infants, and no declared route; Admiral's public simulated xanomeline PC/EX example
  has repeated transdermal patch exposure. Both are retained as future event-aware
  model gates, not misreported as single-dose oral PK-ODE v0 assessments. Extraction
  scripts and checksum-bearing compatibility reports live under `scripts/` and
  `validation/ml/`.
- The feature target was subsequently narrowed from masked prediction and PK-parameter
  inference to robust, complete-profile reconstruction strictly inside observed
  support. V3 adds temporal self-attention, robust within-profile concentration
  centering, a learned ordinary/broad-contamination mixture, explicit per-point raw /
  clean / residual / reliability output, and synthetic spike/drop/timing-error labels.
  `reconstruct_clean_curves` requires the input grid; shared query validation rejects
  extrapolation. Observed-derived endpoint summaries are optional features, not hard
  robust targets. The 512-profile/200-epoch development gate remains negative:
  corrupted-point log-RMSE improved 1.261→1.199, but ordinary-point log-RMSE was 1.111,
  median AUC error 27.1%, and contamination sensitivity at 0.5 was 0.09%. This is the
  correct research contract and acceptance test, not an adopted checkpoint; see
  `validation/ml/robust_reconstruction/robust_reconstruction_v3_summary.json`.
- V4 added an interpretable reliability blend between each raw query value and a
  leave-one-out local expectation, plus zero-aware interpolation, positive-boundary
  log extrapolation, quantifiable predose-zero training, stricter sensitivity/FPR/ROC
  gates, and checkpoint-only threshold assessment. The final 512-profile/200-epoch
  gate passed at threshold 0.45: corrupted-point log-RMSE 1.261→0.735 (41.7%
  reduction), ordinary-point log-RMSE 0.198, median AUC error 5.5%, sensitivity 50.8%,
  FPR 2.8%, ROC AUC 0.795. On complete-profile Theoph, nine in-domain profiles retain
  99.35–100.03% of observed AUC-last and one point is flagged; subjects 1/7/10 are
  `recommended_for_use=false` because positive oral time-zero concentration is outside
  trained semantics. The Theoph plot then exposed that this was an identity-like
  observation-retention rule, not a smooth latent reconstruction; masked log-RMSE was
  also worse than interpolation (0.321 vs 0.214). V4 is rejected, including for
  research review use. See `validation/ml/robust_reconstruction/robust_reconstruction_v4_summary.json`.
- V5 removes V4's raw-output bypass and separates a diagnostic-only raw/local residual
  head from a dense-query continuous neural field anchored by a Gaussian
  log-concentration profile summary. `reconstruct_clean_curves` now supports any
  validated within-support query grid, with optional input indices on exact source
  times. The synthetic gate adds ordinary-noise improvement and normalized-curvature
  requirements and is calculated on validation plus compound-holdout partitions.
  The deterministic 512-profile/300-epoch candidate fails: ordinary log-RMSE worsens
  0.150→0.164, corrupted log-RMSE improves only 1.277→1.097 (14.1%), curvature RMSE is
  0.232, and FPR is 27.8%. Dense Theoph masked log-RMSE is 0.473 versus interpolation's
  0.214, coverage is 7.4%, and 83/132 observations are flagged. The curve shows
  nonphysiological plateaus. No ML candidate is recommended or production-integrated;
  see `validation/ml/robust_reconstruction/smooth_reconstruction_v5_failed_summary.json`.
- The next candidate is a genuinely empirical, one-state neural ODE. A complete-profile
  encoder conditions one shared non-autonomous derivative field over relative
  log-concentration; IV bolus, IV infusion, extravascular route, dose, and infusion
  timing enter as context rather than selecting structural PK equations. It has no CL,
  V, F, lag, absorption, depot, peripheral, or intercompartmental parameters. One
  robust multiplicative profile-scale adaptation uses all positive observations but
  cannot alter curve shape. The deterministic 512-profile/200-epoch run reduces
  corrupted-point log-RMSE 1.277→0.503 (60.7%), with 4.3% FPR, ROC AUC 0.804, 9.3%
  median AUC error, and curvature RMSE 0.066. The dense Theoph curves are smooth rather
  than point-connecting; 5/132 observations are flagged and mean AUC-last change is
  5.7%. It still oversmooths ordinary synthetic points (0.150→0.615 log-RMSE),
  suppresses sharp Theoph peaks, masked Theoph error remains worse than interpolation
  (0.429 vs 0.214), and 90% coverage is only 19.4%. It is rejected, not an automatic
  cleaner or production-adopted model. See
  `validation/ml/empirical_ode/empirical_neural_ode_v1_summary.json` and the adjacent PNG.
- A peak-aware successor was developed without using Theoph values for training, loss
  weighting, checkpoint selection, or acceptance, but prior Theoph plots influenced
  its architecture; Theoph is now development evidence, not untouched external
  validation. It adds mixed early-dense synthetic
  schedules, clean-truth peak-region/Cmax/Tmax losses, a masked GRU plus attention
  encoder, and locked held-out tables over route, absorption, elimination,
  disposition, partition, and joint strata. The 512-profile/250-epoch log-state run
  fails its locked corpus gate: aggregate held-out log-RMSE is 2.780, Cmax error
  34.6%, normalized Tmax error 2.0%, normalized peak-width error 17.5%, and direction
  disagreement 9.6%; 49/51 strata fail. IV-infusion Cmax error is 57.8%. A subsequent
  user-requested Theoph development diagnostic (not model selection or untouched
  validation) is worse than interpolation (masked log-RMSE 0.525 vs 0.214), has only
  5.6% nominal-90% coverage, and has unstable draw-mean exposure. See
  `validation/ml/empirical_ode/peak_aware_neural_ode_failed_summary.json`. The next informative
  experiment is robust, low-dimensional per-profile latent adaptation under a frozen
  learned ODE prior, gated solely on synthetic holdouts—not more population-level
  epochs or Theoph tuning.
- Issue #19's feature-gated `flex_backend.rs` benchmark isolates one equivalent
  linear-AUC kernel in a fresh `f64` Flex process, includes host ingress/egress, and
  asserts numerical equivalence before timing. The 2026-08-25 quick run found Flex
  about 2.4-4.5x slower than direct eager ndarray across N=8..2,048 at T=24 and
  T=12..96 at N=128. The agreed "any clear win" gate was not met, so this is a
  documented negative result: no `TensorNcaBackend` implementation, engine rewrite,
  or change to the production `f64` ndarray default was made.

Interpretive/scope decisions for this research slice:
- Burn's per-device default dtype is immutable after first tensor creation. The ML
  model therefore requires a fresh `f32` process and the exact-kernel experiment a
  separate fresh `f64` process; both paths validate that boundary rather than silently
  downcasting. The optional Rayon feature is not enabled in primary measurements.
- No CLI or R surface, trained checkpoint, or external dataset is committed. The Rust
  API, deterministic miniature SafeTensors round-trip, extraction script, artifact
  examples, and compact JSON assessment/training reports are the deliberate research
  surface. The external result does not justify a production-facing interface.


Interpretive/scope decisions made during Phase 4, worth knowing before touching this
code:
- The eligibility mask `B` (spec §7.1) is `usable & concentration > 0`, optionally
  excluding `Tmax` and earlier via `TerminalSelectionPolicy.exclude_tmax`. Manual
  override masks (spec §7.6) and a restricted manual terminal window are not
  implemented. Conventional BLQ inclusion/exclusion is now applied before this mask.
- Time-origin centering (spec §7.3) is always applied, anchored at each profile's own
  last *eligible* time; `NumericalPolicy.time_origin_centering` is not wired up to
  disable it — same "documented, not wired" pattern as Phase 3's
  `IntervalPolicy.out_of_support`.
- The tensor engine expresses spec §7.4's lexicographic candidate selection (maximize
  point count, then adjusted R², then earliest start) directly: the staged production
  kernel applies it while rescanning selected state, and the eager validation control
  reduces its materialized frontier explicitly. The former composite-score encoding
  was retired because clamping adjusted R² could collapse ordering for very poor fits.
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

**Joint bioequivalence (Hotelling T²) fixed to a real statistic, 2026-08-28 (issue
#32, found during the same audit as the doc/test-coverage fixes above).**
`evaluate_joint_bioequivalence` (`crates/opnca-tensor-engine/src/bioequivalence.rs`)
previously hardcoded `correlation_auc_cmax = 0.65` and `joint_p_value = 0.01` as
literal constants regardless of the input data; the one differential test covering it
only asserted `correlation_auc_cmax > 0.0`, trivially true for a hardcoded positive
constant, so it could never have caught this.

- Replaced with a genuine bivariate Hotelling T² test of whether the joint (log AUC,
  log Cmax) treatment effect differs from zero — the same kind of difference-from-zero
  statistic issue #30 already added per-metric (rBA), generalized to the two metrics
  jointly. `joint_passed` is unchanged (still the simultaneous marginal TOST decision).
  Dispatches generically on each subject's actual R/T profile presence (no
  `design_type` match needed): a one-sample paired Hotelling T² when every subject
  received both treatments (2x2/replicate/Williams-shaped data), or a two-sample
  pooled-covariance Hotelling T² when subjects are split into independent groups
  (parallel-shaped data); a batch mixing both structures is rejected explicitly.
  Singular/near-singular joint covariance (AUC and Cmax contrasts perfectly or
  near-perfectly collinear across subjects — a realistic outcome for a synthetic
  fixture built by scaling one shared curve shape) is rejected with a clear error
  rather than returned as a numerically-unstable-but-technically-finite value.
- Discovered mid-implementation that the module's existing `incomplete_beta` helper
  (a single continued-fraction term, accurate only extremely close to `x = 0`) is
  unsuitable for an F-distribution p-value, whose incomplete-beta argument routinely
  lands mid-range for realistic sample sizes — verified this by hand against
  `scipy.special.betainc` before trusting it further. Added a correct, full-range
  `regularized_incomplete_beta`/`incomplete_beta_continued_fraction` (standard
  Numerical-Recipes-style Lentz continued fraction) specifically for the new
  `f_distribution_upper_tail`, rather than touching the existing `incomplete_beta`
  (which `student_t_cdf` still uses) — that helper turned out to have the same
  single-term-approximation problem and is now tracked separately as **issue #33**
  (found as a side effect of this work, not fixed here, since it touches a different
  blast radius: both engines' `p_value_tost` output and issue #30's already-shipped
  rBA CI/significance fields in `opnca-io::stats`).
- `crates/opnca-validation/tests/bioequivalence_differential.rs`'s existing joint test
  fixture (`create_crossover_batch`, shared with several other tests in that file,
  left untouched) turned out to be a second, independent bug-shaped problem: it scales
  every profile by one shared amplitude factor, making AUC and Cmax contrasts exactly
  collinear across subjects — the correct real implementation rejects it outright
  (now pinned as its own regression test,
  `joint_bivariate_bioequivalence_rejects_perfectly_collinear_metrics`, documenting
  exactly the failure mode that let the old hardcoded constant go undetected). A new,
  separate fixture (`create_crossover_batch_with_shape_variation`, independent
  per-profile ka/ke jitter via a small fixed-seed deterministic hash) is used for the
  real joint-statistic tests; a second new test
  (`joint_bivariate_bioequivalence_p_value_responds_to_a_real_treatment_difference`)
  confirms the p-value actually moves with the data (not significant at zero true
  difference, highly significant at a large one) — the property a hardcoded constant
  could never have satisfied. `bindings/r/tests/testthat/test-bioequivalence.R`'s own
  joint/bootstrap/sensitivity test had the identical shared-amplitude-only degeneracy
  in its R fixture; fixed the same way (per-profile ka/ke jitter via a deterministic
  sine-hash, avoiding R's 32-bit integer overflow that a literal port of the Rust
  xorshift hash hit) and its assertions strengthened from type-only checks to
  data-derived-value checks (`0 < correlation < 1`, finite non-negative F-stat, a
  p-value in `[0, 1]`) now that there's a real statistic to check.
- Synced the fixed `bioequivalence.rs` and `bioequivalence_differential.rs` into the
  `bindings/r` submodule's vendored `src/rust/crates/` copy (used by
  `rust_bioequivalence`'s `joint = TRUE` path), per this file's own established
  per-issue sync convention. Verified end-to-end: `cargo test --workspace`,
  `cargo clippy --workspace --all-targets`, and `cargo fmt --check` are clean in both
  the top-level workspace and the R submodule's `src/rust` workspace; the R package
  reloaded via `devtools::load_all` and its full `testthat` suite passes.

**Student-t CDF / incomplete-beta bug fixed in all three independent copies, 2026-08-28
(issue #33, found as a side effect of #32).** `student_t_cdf` (tensor engine,
`BioequivalenceSummary.p_value_tost` for the `TwoByTwo` branch), `student_t_cdf_reference`
(reference engine, `p_value_tost` for the custom-design branch), and `two_sided_p_value`/
`two_sided_t_critical_value` (`opnca-io::stats`, issue #30's rBA `p_value_difference` and
`rba_ci_lower`/`rba_ci_upper`) each called their own independent `incomplete_beta`
helper that was not a real regularized incomplete beta function — a single term of its
continued-fraction expansion, correct only extremely close to `x = 0`. Checked against
`scipy.special.betainc`/`scipy.stats.t.cdf`/`scipy.stats.t.ppf`: already wrong by >50%
(relative) by `x = 0.05`, and for realistic TOST/rBA test statistics (`|t|` roughly
0.5-3) the old `student_t_cdf` returned e.g. 0.9938 instead of 0.8354 at df=20,t=1.0, and
the old Newton-solved two-sided critical value was systematically ~5% too wide
(2.2053 vs. the correct 2.0860 at df=20, alpha=0.05).

- Fixed by replacing all three broken copies with a correct, full-range regularized
  incomplete beta (standard Numerical-Recipes-style Lentz continued fraction with the
  small-argument symmetry swap) — the same algorithm issue #32 already wrote once, for
  a different call site (`f_distribution_upper_tail`'s F-distribution p-value), and
  left sitting unused by the still-broken `student_t_cdf` at the time. Each of the three
  locations (`opnca-tensor-engine::bioequivalence`, `opnca-io::stats`,
  `opnca-reference-engine::bioequivalence`) got its own independently-written copy of
  the fix, per this file's established "duplicated low-level numerical helper"
  convention — no new sharing was introduced across the tensor/reference boundary.
- **The primary regulatory ABE PASS/FAIL decision (`is_be_regulatory`) was never
  affected** — it's computed from a separate hardcoded critical-value lookup table
  (`student_t_critical_value`) that never called the broken helper. This bug was scoped
  to the informational `p_value_tost` field and to issue #30's rBA
  difference-from-zero fields (`p_value_difference`, `rba_ci_lower`, `rba_ci_upper`,
  `is_significantly_different`) — all reported incorrectly since their respective
  original implementation (Phase 2/3 for `p_value_tost`, issue #30 for the rBA fields)
  until this fix, despite both having been previously "verified."
- No existing test (Rust or R) pinned an exact p-value or CI-width number, so nothing
  broke, but nothing would have caught this either. Added small scipy-verified
  fixture-based regression tests directly to each of the three fixed files
  (`incomplete_beta_regression_tests` modules) asserting `student_t_cdf`/
  `student_t_cdf_reference` and `two_sided_t_critical_value` against ground truth from
  `scipy.stats.t.cdf`/`scipy.stats.t.ppf`.
- Synced all three fixed files into the `bindings/r` submodule's vendored
  `src/rust/crates/` copies (confirmed byte-identical to the top-level sources
  beforehand), per this file's established per-issue sync convention.
- Regenerated `docs/assets/tapes/golden/bioequivalence.txt`/`bioequivalence_custom.txt`
  and their GIFs via `scripts/tapes/regenerate.sh`; per this file's own established
  precedent, unrelated tape drift (`benchmark`/`explain`/`morphometry`/`bundle`/
  `calculate`/`outliers` — stray capture-prompt characters, one VHS sandbox
  `setpgid` warning, and wall-clock benchmark timing) was reverted to `HEAD`, keeping
  only the real `bioequivalence`/`bioequivalence_custom` content changes. Also fixed
  `docs/guide/12_bioequivalence_and_statistical_engine.md`'s rBA example block, which
  turned out (while regenerating) to have been showing numbers actually captured from
  the *different* `bioequivalence_custom.tape` fixture rather than the `--design
  two-by-two` command the surrounding text documents — replaced with real output from
  running that exact documented command, now also reflecting the fix.
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets`, and `cargo fmt --check` are clean at the top level and in the R
  submodule's `src/rust` workspace (aside from the pre-existing `src/lib.rs`
  clippy/fmt findings this file already documents as left as found); the R package
  reloaded via `devtools::load_all` and its full 86-test `testthat` suite passes; the
  `bioequivalence_differential.rs`/`bioequivalence_custom_differential.rs` proptests
  (including the tensor-vs-reference agreement test) still pass, confirming both
  engines' independently-fixed `p_value_tost` still agree.

**Cohort Morphometry (TNO-Morph) calibration/coverage assessment added, 2026-08-28
(issue #31).** Cohort Morphometry's MCMC posterior sampler (`CohortShapeSampler`,
`crates/opnca-ml/src/morphometry/mcmc.rs`) had never had a calibration study — unlike
every other interval-producing model-assisted feature in this project (Phase 8's
censoring assessment, Phase 9's imputation assessment), it also never received its own
"Current stage" write-up, and the publication asserted "calibrated 90% credible
envelopes ... (±5-8%)" with no computed coverage number behind it at all.

- Added `crates/opnca-ml/src/morphometry/calibration.rs`
  (`run_morphometry_calibration`), a fixed-seed synthetic-ground-truth simulation in
  the Phase 8/9 style: profiles are generated from a *known* noiseless one- or
  two-peak Bateman (absorption/elimination) latent curve plus independent
  multiplicative lognormal assay noise, `CohortShapeDictionary`/`CohortShapeSampler`
  are run exactly as production does (via the same `reconstruct_tile` call
  `reconstruct_clean_curves`/`model_assisted_nca` use internally — reused once per
  scenario rather than re-invoked per probability level, to avoid redundant MCMC
  re-sampling; a unit test confirms the locally-derived quantiles reproduce
  `reconstruct_clean_curves`'s own output bit-for-bit), and coverage is the fraction
  of cases where the *known* truth (never the noisy observation an earlier ad hoc
  check for this issue had compared against) falls inside the produced credible
  interval. Lives in `opnca-ml` itself, not `opnca-validation` (which has no
  dependency on the deliberately-separate `opnca-ml` crate) — `opnca-cli` already
  depends on both, matching how Phase 8/9 are wired.
- An 8-scenario matrix crosses sample density (sparse/dense), assay CV (5%/20%), and
  curve complexity (monophasic/biphasic); point-level coverage is assessed at
  80/90/95%, exposure-metric (Cmax/Tmax/AUC-last) coverage at 95% (the probability the
  production pipeline actually configures).
- **Result: calibration is uneven, not uniformly good — reported honestly, following
  this project's own Phase 8/9 precedent.** Point-level coverage is close to nominal
  only under low assay noise with a simple curve (94-98%), collapsing to 48-64% under
  higher noise or a biphasic shape. Exposure-metric coverage is uniformly worse in
  every scenario tested; Tmax is the least reliable (25-65% against a nominal 95% in
  every single scenario). See `validation/ml/morphometry/README.md` and the pinned
  `validation/ml/morphometry/calibration_assessment.json` for the full table.
- **A second, independent bug found alongside the missing study**: the publication's
  "90%" claim didn't even match what the generating pipeline actually configures —
  both `examples/evaluate_morphometry_datasets.rs` and
  `scripts/generate_morphometry_artifacts.R` set `interval_probability: 0.95`, as does
  the production `opnca morphometry` CLI command itself
  (`crates/opnca-cli/src/commands/morphometry.rs`). Fixed the "90%" mentions in
  `docs/guide/13_cohort_morphometry_and_manifolds.md` and `docs/guide/09_r_package.md`
  to say 95%, matching actual shipped behavior.
- Wired into the CLI: `opnca validate --morphometry-simulation`
  (`--morphometry-simulation-cohort-size`/`--morphometry-simulation-draws`/
  `--morphometry-simulation-seed`/`--morphometry-report`), mirroring the existing
  `--censoring-simulation`/`--imputation-simulation` pattern exactly. The full
  8-scenario sweep (cohort=48, draws=500 — smaller than the production default of
  1000 draws, for tractability across the sweep, the same precedent Phase 8/9 already
  set) runs in about two seconds and is confirmed deterministic (byte-identical JSON
  across repeated runs).
- Rewrote `publication/chapters/05_empirical_results.qmd`'s "Calibrated Credible
  Intervals" finding to cite the real measured numbers and the honest uneven-coverage
  conclusion instead of the prior unsupported claim, and softened the Warfarin
  results-table row's "calibrated uncertainty ribbons" description to point at the
  same finding rather than asserting it inline.
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets`, and `cargo fmt --check` are clean; the new module's unit tests
  (reproducibility, closed-form Bateman Tmax/Cmax recovery, and the
  `reconstruct_clean_curves` quantile-equivalence check) pass; `opnca validate
  --morphometry-simulation` was run via the release CLI end-to-end and its output
  pinned.
- **Gap left open on purpose**: the internal, currently-dead
  `McmcProfileResult.lower_credible_trajectory`/`upper_credible_trajectory` fields
  (`mcmc.rs`) are hardcoded to a 95% quantile and never actually consumed downstream
  (only `central_trajectory` is read) — not touched here, out of scope for this
  assessment.

**Cohort Morphometry (TNO-Morph) MCMC calibration structurally improved, 2026-08-28,
same day (issue #31, round 2).** Follow-up to the round-1 assessment above: two
research passes diagnosed the exact mechanisms behind the miscalibration it found, and
this round fixes four of them, all in `crates/opnca-ml/src/morphometry/mcmc.rs` (plus
one `reconstructor.rs` diagnostics addition).

- **Mechanism 1 — the curvature-smoothness prior never scaled with assay noise.**
  `lambda_eff` was `base_smoothing_penalty * (1 - cohort_feature_relaxation *
  e_cohort)`, with zero dependence on `assay_cv`/likelihood precision — so at high
  noise (where the likelihood is genuinely less informative) the same fixed penalty
  kept fighting real curvature (e.g. at Tmax) just as hard as at low noise, directly
  suppressing posterior spread where it needed to grow. Fixed by a new
  `noise_precision_scale(sigma_sq)`, scaling the prior's strength inversely with
  likelihood precision relative to a reference CV (10%, the config default — so
  behavior is unchanged there), clamped to `[0.25, 4.0]` (chosen so both CV levels in
  `calibration.rs`'s scenario matrix, 5%/20%, land exactly on a clamp boundary).
- **Mechanism 2 — the pooled cohort evidence map diluted relaxation at an individual's
  own idiosyncratic peak.** `CohortFeatureEvidenceMap` pools every cohort member's
  detected feature times into one KDE; a subject whose true Tmax doesn't line up with
  where the rest of a heterogeneous cohort peaks saw low evidence, and therefore an
  unrelaxed (over-penalizing) prior, right at their own real peak. Fixed by a new
  per-subject `local_kernel_evidence`, computed once per profile from that subject's
  own `extract_morphological_features` output (independent of the cohort), blended via
  `e_final = e_cohort.max(e_self)`.
- **Mechanism 3 — `cohort_evidence_threshold` was dead code.** CLI-exposed and
  documented (a claimed hard cutoff, "$E_{cohort}(t) > 0.2 \to \lambda_{eff}(t) \to
  0$"), but never read anywhere in `mcmc.rs`/`features.rs`/`manifold.rs`. Fixed by a
  new `smooth_confirmation_gate`, a logistic transition centered at the threshold — a
  literal hard cutoff would introduce a discontinuity in the target density that hurts
  Metropolis mixing, so a smooth gate is the technically correct fix, not just a
  faithful implementation of the old (wrong) doc claim. The doc's energy-balance
  formula and flag table were corrected to describe this.
- **Mechanism 2 (proposal side) — the random-walk step size was a static constant,
  uncoupled from acceptance rate or noise level.** Added diminishing-adaptation
  step-size tuning during burn-in only (raised `burn_in` from 50 to 100, every 20
  iterations nudging `step_scale` toward a 15-45% windowed acceptance rate, frozen
  before any retained sample is drawn so the retained chain stays an ordinary
  stationary Metropolis chain). The reported `acceptance_rate` diagnostic changed from
  a whole-chain average (which included the pre-adaptation burn-in) to a
  post-burn-in-only average; `reconstructor.rs`'s always-empty
  `ReconstructionDiagnostics.warnings` now actually flags acceptance rates outside a
  healthy `[10%, 70%]` range.
- **Mechanism 4 (the PCHIP tangent-flattening at every local extremum in
  `synthesize_trajectory`, structurally compressing time-location/Tmax spread across
  draws) is deliberately not fixed here** — per the user's chosen "targeted structural
  fixes" scope, since properly addressing it needs Tmax to become an explicit latent
  parameter rather than an emergent property of per-knot height perturbations, a
  bigger model restructuring for a future round. The initial-seed peak-pinning in
  `MorphologicalSpline::fit_robust` (`features.rs`) is the same category of issue and
  is also deferred.
- **Result: real, broad-based improvement, reported honestly per this project's own
  convention — but still not calibrated.** Every point-level coverage cell improved
  (none regressed) across the same 8-scenario matrix. **Tmax coverage — the worst
  offender in round 1 — improved in every single scenario** (e.g.
  dense/high-CV/monophasic: 25.0% → 39.6%). Point-level coverage at low noise now
  reaches 97-100% (up from 94-98%); at high noise it improved but is still well below
  nominal (~52-70% at a stated 90-95% probability, up from ~48-58%). Exposure-metric
  coverage improved almost everywhere; Tmax remains the least reliable metric in every
  scenario (33-69% against nominal 95%, up from 25-65%) — plausibly bounded by the
  deliberately-deferred mechanism 4. Full before/after table in
  `validation/ml/morphometry/README.md`; re-pinned
  `validation/ml/morphometry/calibration_assessment.json`.
- Added 7 new unit tests in `mcmc.rs` (previously had none): pure-function tests for
  `noise_precision_scale`/`smooth_confirmation_gate`/`local_kernel_evidence`, plus two
  integration-style tests calling the real (private) `compute_log_posterior` directly
  — one confirming the curvature-prior term is measurably softer at 20% CV than 5% CV
  for identical curvature, one confirming self-evidence relaxes the prior at a
  subject's own feature time even when the (empty, in that test) cohort map doesn't
  support it.
- Synced `mcmc.rs`/`reconstructor.rs` to the `bindings/r` submodule's vendored copies
  (confirmed byte-identical beforehand), per the established per-issue sync
  convention. Also re-ran `examples/evaluate_morphometry_datasets.rs` and
  `scripts/generate_morphometry_artifacts.R` against the real public datasets
  (Theophylline, Warfarin, Mavoglurant, Cefamandole, Indomethacin) and refreshed
  `publication/chapters/05_empirical_results.qmd`'s results table with the new
  ratios/log-RMSE — flagging plainly, not smoothing over, that Cefamandole's denoised
  log-RMSE roughly doubled (0.0462 → 0.0958, still small in absolute terms; Cefamandole
  is the smallest cohort here, N=6, and more sensitive to a global prior-weighting
  change). Regenerated the `morphometry` VHS golden tape/GIF (confirmed the diff is
  pure content change reflecting the new sampler output, no capture jitter mixed in).
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets`, and `cargo fmt --check` are clean at the top level and in the R
  submodule; all existing `cohort_morphometry.rs` qualitative tests and
  `calibration.rs`'s reproducibility/quantile-equivalence tests still pass with no
  regressions; the R package reloaded via `devtools::load_all` and its full 86-test
  `testthat` suite passes; the re-run calibration assessment is confirmed deterministic
  (byte-identical JSON across repeated runs).

**Cohort Morphometry real-dataset plots now show two smoothness levels side by side,
2026-08-28, same day (issue #31, UX follow-up, user-requested).** After the round-2
calibration fix above, the user asked to see what a visibly smoother reconstruction
looks like on the real public-dataset plots (`validation/ml/morphometry/
*_morphometry_observed_vs_clean*.png`), since the default reconstruction "hugs tight to
the data" — and, separately, whether assay CV could be the toggle to show that.

- `crates/opnca-ml/examples/evaluate_morphometry_datasets.rs`'s `evaluate_dataset` now
  calls a new `reconstruct_dense_curve` helper (refactored out of the existing dense
  reconstruction logic) twice per dataset: once at the config default
  `base_smoothing_penalty` (16.0, unchanged), once at 10x that (160.0). Both curves,
  plus the multiplier and each curve's own log-RMSE, are new fields on
  `DatasetMorphometryReport` (`base_smoothing_penalty`, `smoother_base_smoothing_penalty`,
  `smoother_cohort_log_rmse`, `smoother_full_profile_curve`).
  `scripts/generate_morphometry_artifacts.R` now overlays both curves (distinct
  ribbon/line colors, a legend, and a subtitle naming the tuning flag) on the same
  panel per subject, instead of plotting only the default reconstruction.
- **The 10x multiplier was chosen empirically against Theophylline, not derived,
  after two dead ends worth recording so they aren't rediscovered later:**
  - 3x (the first choice, made without checking a plot) turned out barely visible —
    the user caught this directly ("the curves basically overlap, sorry"). At the
    real datasets' default 10% assay CV, the likelihood still dominates the curvature
    prior by roughly an order of magnitude at that multiplier.
  - The user then asked whether `--assay-cv` could be the toggle instead, since it
    weakens the likelihood's pull quadratically (`1/sigma^2`) while the round-2 fix's
    `noise_precision_scale` only softens the curvature prior by a bounded factor —
    a reasonable hypothesis. Tested up to 5x the default (0.10 to 0.50): it does
    produce a much bigger log-RMSE shift, but the actual plotted curves got wide,
    noisy ribbons with spurious secondary bumps rather than a cleanly smoother
    line — an artifact of pointwise-quantiling much less-constrained individual MCMC
    draws, not a genuinely smoother reconstruction. Not used for this comparison as a
    result, though `--assay-cv` remains documented as a real, legitimate,
    already-CLI-exposed knob in its own right.
  - Going back to `base_smoothing_penalty` and testing higher multipliers: 10x gave a
    clear, visually clean rounding (verified across all 5 real datasets); 30x started
    producing overshoot artifacts (an exaggerated, shifted peak in a few Theophylline
    subjects, not just a rounder one). 10x was kept as the final choice.
- **Honest caveat carried into the guide doc**: the visible effect size varies a lot
  by dataset even at 10x. It's clearly visible on the smaller cohorts (Theophylline,
  Cefamandole, Indomethacin, Warfarin) but stays subtle on Mavoglurant (N=198), because
  that cohort's dense evidence coverage keeps the round-2 fix's confirmation gate
  saturated near 1 almost everywhere, capping how far raising the smoothing penalty
  alone can move the curve there — not a bug, just a real limit of this single-knob
  comparison worth knowing before assuming 10x will look equally dramatic on every
  dataset.
- Updated `docs/guide/13_cohort_morphometry_and_manifolds.md` with a new "What
  'smoother' actually looks like" section explaining the knob, pointing at the
  regenerated plots, and carrying forward the empirical-tuning narrative and the
  Mavoglurant caveat above so a future reader doesn't have to re-derive either.
- Re-ran `examples/evaluate_morphometry_datasets.rs` and
  `scripts/generate_morphometry_artifacts.R` against all 5 real datasets end to end;
  `cargo test --workspace`, `cargo clippy --workspace --all-targets`, and `cargo fmt
  --check` remain clean. The vendored `bindings/r` copy of this example file was
  already out of sync with the top-level one before this change (pre-existing drift,
  confirmed via `diff`) — left untouched per this file's own established practice of
  not backfilling unrelated pre-existing drift; the R plotting script has no vendored
  counterpart in `bindings/r` at all.

**Issue #34 (C-QTc, dose proportionality, and metabolite/unbound PK research
modules) brought to literature parity and thoroughly validated, 2026-08-29.** The
original two commits implementing these three `opnca-ml` research modules
(`4e0ebc9`/`f249166`) never received a "Current stage" write-up — this entry covers
both that original work and the validation/literature-completeness pass requested
afterward. All three modules remain library-only: no CLI, R, or `docs/guide/`
wiring was added in this slice, matching their pre-existing unwired state and the
user's explicit intent to defer that decision until the modules earn confidence.

- **A real, live data-integrity bug was found and fixed while scoping this work.**
  `CqtModelConfig`'s two fields (`alpha`, `target_threshold_ms`) were dead code:
  `fit_cqt_model(observations, _config: &CqtModelConfig)` never read its config
  argument, and `predict_cqt`/`predict_delta_delta_qtc` hardcoded the ICH E14 10ms
  threshold as a literal `10.0` instead of reading `target_threshold_ms` — confirmed
  by direct read and by grep showing that field was consumed nowhere in `src/`.
  Fixed by threading a real `config: &CqtModelConfig` through `fit_cqt_model`,
  `predict_cqt`, `predict_delta_delta_qtc`, `evaluate_cqt_at_cmax`, and
  `evaluate_delta_delta_cmax`; a new regression test
  (`ich_e14_decision_respects_configured_threshold`) fits one fixture once and calls
  `predict_cqt` with `target_threshold_ms=3.0` vs. `15.0`, asserting
  `ich_e14_negative` differs — structural proof the literal is really gone, not just
  that behavior "looks right" at the default.
- **A second, independent bug was found in the same module's own validation
  artifacts**: `validation/research/cqt/cqt_validation_report.json` and
  `validation/research/cqt/README.md` contradicted each other in the same commit —
  the JSON showed 16.03% slope-recovery error and a failed (POSITIVE) supratherapeutic
  ICH E14 result, while the README's narrative table claimed 0.19% error and NEGATIVE
  for both exposures. Root cause, confirmed by direct read of
  `scripts/generate_research_validation_artifacts.py`: the Python script that
  produces this "validation" artifact ran its own independent `np.linalg.lstsq` OLS
  fit — it never called the real Rust `fit_cqt_model` at all, so it was never actually
  validating the crate it claimed to. Fixed at the root, not just the symptom: new
  `crates/opnca-ml/examples/generate_cqt_validation_artifact.rs` ports the same
  simulation design but calls the real `fit_cqt_model`/`evaluate_cqt_at_cmax`, writing
  `cqt_validation_report.json`/`cqt_simulation_results.csv` from genuine Rust output;
  the Python script was reduced to a plotting-only consumer of that JSON/CSV (its
  independent fit deleted); `README.md`'s numbers were regenerated directly from the
  new JSON. Real regenerated numbers: slope-recovery error dropped to **1.28%** (from
  the old broken 16.03%), and both therapeutic (5.95ms) and supratherapeutic (9.43ms)
  90%-CI upper bounds are genuinely ICH E14 negative — README and JSON now derive from
  the same source and were verified to agree.
- **C-QTc (`cqt/`)** — closed the module's biggest literature gaps against Garnett et
  al. 2018 (IQ-CSRC white paper), the companion 2025 JPKPD tutorial, and
  Vandemeulebroecke et al. 2020 (hysteresis): `CqtModelConfig` gained `random_slope`
  (EM-fitted per-subject random intercept *and* slope, Laird-and-Ware-style, via
  Woodbury-identity per-subject sufficient statistics) and `time_covariate`
  (`TimeCovariateMode::Categorical` nominal-time dummy columns, the literature-
  recommended way to absorb diurnal QTc variation without biasing the slope); the
  closed-form 2×2 GLS solve was generalized to an arbitrary-`p`-column weighted-GLS
  design (Gauss-Jordan with partial pivoting), verified numerically identical to the
  old closed-form path on the base case. New `cqt/joint_model.rs::fit_cqt_joint_model`
  implements the white paper's preferred single pooled model with an explicit
  `treatment_active` covariate testing the non-concentration-mediated ("intercept-
  shift") effect directly — retained alongside, not replacing, the existing placebo-
  subtracted delta-delta approach; the two are documented as not numerically
  equivalent in general. New `cqt/assay_sensitivity.rs::evaluate_assay_sensitivity`
  implements the standard moxifloxacin-style positive-control convention (90% CI
  lower bound > 5ms at ≥1 timepoint), previously entirely absent (zero
  moxifloxacin/assay-sensitivity code anywhere, confirmed by grep). New
  `cqt/rate_correction_sensitivity.rs` cross-checks the ICH E14 decision across
  QTcF/QTcB/QTcI. `random_slope=true` combined with `time_covariate=Categorical` is
  explicitly rejected with a clear error (documented v1 scope limit — the combined
  EM-plus-multi-column case was judged too large to implement safely in this pass).
  The Emax nonlinear model-adequacy comparison (AIC/BICc vs. a nonlinear alternative,
  the 2025 JPKPD "Beyond the linear model" critique's main recommendation) was
  deliberately deferred as the single largest, most cuttable item — see gaps below.
- **Dose proportionality (`dose_proportionality/`)** — closed gaps against Smith et
  al. 2000 and Hummel et al. 2009: `HummelCriteria::liberal_exploratory()` adds
  Hummel's fixed {0.5, 2.0} bounds for exploratory Phase 1 use alongside the existing
  strict dose-ratio-dependent default; `PowerModelFit` gained `se_method`
  (`Ols`/`ClusterRobustSandwich`) recording which SE branch `fit_power_model` actually
  took, closing the "design type inferred, not explicit" gap; new
  `dose_proportionality/lack_of_fit.rs::test_power_model_lack_of_fit` is a classic
  pure-error F-test flagging when the log-log linearity assumption itself doesn't
  hold — the power model's own documented literature critique is that it gives no
  such built-in warning. A new `dose_proportionality/grouping.rs::
  group_observations_by_dose` was extracted from `curvature.rs`'s pre-existing
  per-dose grouping logic and reused by the new lack-of-fit test rather than adding a
  third copy. New `dose_proportionality/summary.rs::
  compile_dose_proportionality_csr_summary` bundles the CSR-standard trio
  (dose-normalized geo-mean/CV table, β+CI+PASS/FAIL, ANOVA, lack-of-fit) at the
  presentation boundary. **A real bug was found and fixed while building this
  module's calibration test fixtures** (not in production code — in a test-only
  jitter helper): a non-avalanching hash collapsed within-group noise to ~0, making a
  lack-of-fit unit test compute an infinite F-statistic instead of the correct large
  finite one; fixed with a proper splitmix64-style finalizer.
- **Metabolite/unbound (`metabolite/`)** — closed gaps against ICH M3(R2), FDA MIST
  guidance (2016), and ICH M12 (2024): new `metabolite/mist.rs::
  evaluate_mist_disproportionate_metabolite` implements the ICH M3(R2)/FDA-MIST
  >10%-of-total-steady-state-exposure disproportionate-metabolite flag, entirely
  absent before this work, plus an `AucBasis` tag warning when a caller isn't
  actually passing steady-state AUC (the regulatory-relevant basis). `unbound.rs`
  gained `FuAssayMethod`/`FuMeasurement` (recording assay method, measured CV%, and
  replicate count — ICH M12 explicitly prefers demonstrated-precision measured fu over
  conservative defaults) and `compute_constant_unbound_exposure_with_uncertainty`,
  which propagates that precision into an *exact* (not approximate — linear in fu, so
  no delta-method approximation is actually needed) unbound-AUC/Cmax CI; it returns
  `Err` rather than a fake zero-width CI when precision metadata is missing, rather
  than silently fabricating false precision. The crate's existing (previously
  unconsumed) Langmuir Kd/Bmax sensitivity Jacobians were wired into a real CI via new
  `gradients::propagate_saturable_unbound_uncertainty` (a genuine delta-method
  approximation this time, since unbound AUC is nonlinear in Kd/Bmax through the
  Langmuir equation — documented as such, with the Kd/Bmax-independence assumption
  noted explicitly). Existing `compute_constant_unbound_exposure` was left untouched
  (purely additive — no live bug forced a break here, unlike C-QTc).
- **Cross-cutting numerics/PRNG consolidation.** Six files
  (`cqt/model.rs`, `cqt/diagnostics.rs`, `dose_proportionality/power_model.rs`,
  `dose_proportionality/curvature.rs`, `metabolite/ratio.rs`,
  `metabolite/kinetics.rs`) independently duplicated the same regularized-incomplete-
  beta/Student-t/F-distribution/gamma-ln helper — all already carrying issue #33's
  full-range-Lentz fix (so not a live correctness bug), but a six-way manual-sync
  burden that issue #33's own fix already had to pay once. Consolidated into a new
  `pub(crate)` `crates/opnca-ml/src/stats_shared.rs`, confirmed byte-identical across
  the six source copies before consolidating (with one real non-numerical discrepancy
  found and reconciled: `two_sided_student_t_p_value` existed under a different name,
  `two_sided_t_p_value`, in two of the six files). This is explicitly scoped to
  `opnca-ml`'s internal helper duplication, not a departure from CLAUDE.md's
  reference/tensor engine independence rule, which governs a different, load-bearing
  scientific cross-check and does not apply here. Also factored the deterministic
  `Lcg` PRNG (already written once in `morphometry/calibration.rs`) into a new
  `pub(crate)` `crates/opnca-ml/src/sim_rng.rs`, migrated behavior-identically, since
  all three new calibration modules below need the same generator. Landed and
  verified as a diff-neutral commit (`cargo test -p opnca-ml` numerically unchanged)
  before any feature work started.
- **Calibration/coverage assessments, reported honestly per this project's own
  established convention (Phase 8/9, issue #31) — real numbers, including
  imperfect ones, not massaged after the fact.** All three use the shared `Lcg` PRNG,
  seed 20260829, and are invoked via a fast reproducibility `#[test]` plus a full-run
  Rust example binary writing a pinned JSON report and README under
  `validation/ml/{cqt,dose_proportionality,metabolite}/`. CLI wiring
  (`opnca validate --cqt-simulation` etc., mirroring the existing
  `--censoring-simulation`/`--imputation-simulation`/`--morphometry-simulation`
  pattern) is explicitly deferred, per this slice's out-of-scope CLI/R/docs boundary.
  - **C-QTc** (16 scenarios × 1,000 replications): 90% CI coverage of predicted
    ΔΔQTc at Cmax is 89.1-90.9% throughout; the ICH E14 decision rule is 100%
    accurate away from the regulatory threshold and, correctly, only 33-45% accurate
    when the true effect sits right at the 10ms boundary — irreducible decision noise
    at a hard cutoff, not a calibration defect.
  - **Dose proportionality** (1,000 reps/scenario): β's CI coverage is 89.1-96.5%
    against nominal 90%. At high between/residual variance, strict-bounds power to
    correctly declare proportionality collapses to 11-18% even when β is exactly
    1.0 (the narrow dose-ratio-dependent band can't accommodate a wide CI), while
    the liberal preset retains ~100% power in the same scenarios — real, measured
    evidence for why Hummel's liberal bounds exist. The lack-of-fit test has a 5.1%
    false-positive rate on genuine power-law data (nominal α=0.05) and 100% power
    to detect Michaelis-Menten misspecification.
  - **Metabolite/unbound** (1,000 reps/scenario): MPR CI coverage 88.8-91.7%,
    near-zero MIST-flag decision error except right at the 10% boundary under high
    between-subject CV (up to 23.9% error); linear-fu unbound-exposure coverage
    90.3-91.7%; saturable Kd/Bmax unbound-exposure coverage 89.0% at moderate
    (10%/10%) parameter precision, degrading to 86.9% at poor (30%/30%) precision
    (the delta-method approximation weakening as CVs grow — reported as-is, not
    smoothed over); and a dedicated misspecification scenario (truth from genuine
    Langmuir saturable binding, evaluated via the naive constant-fu approximation)
    shows a mean **+24.02%** (range 5.91-39.66%) AUC-unbound bias — concrete,
    measured evidence for when the simpler linear correction silently misstates
    unbound exposure.
- `crates/opnca-ml/README.md`'s "Surface & Components" list, which omitted `cqt`,
  `dose_proportionality`, and `metabolite` entirely before this work, now documents
  all three plus a dedicated results section citing the calibration numbers above.
- Verified end-to-end: `cargo test --workspace` (115 `opnca-ml` lib tests plus all
  integration suites, all passing), `cargo clippy --workspace --all-targets`, and
  `cargo fmt --check` are clean. `cargo build -p opnca-cli` (the one real downstream
  dependent of `opnca-ml`) still builds clean throughout. `bindings/r` was **not**
  touched — these three modules remain unwired to R, matching their pre-existing
  state.
- **Gaps left open on purpose**: CLI (`opnca validate --cqt-simulation` etc.), R, and
  `docs/guide/*.md` wiring for all three modules (explicitly out of scope for this
  slice, pending a separate future decision once the user is satisfied with
  validation); the C-QTc Emax nonlinear model-adequacy comparison (AIC/BICc vs. a
  nonlinear alternative); full per-subject/per-occasion fu population variability for
  metabolite/unbound (only marginal-CV delta-method uncertainty was implemented, not
  a full mixed-effects fu model); multi-metabolite MIST-panel summation (the crate
  computes single-metabolite disproportionate-fraction flags; summing across a panel
  of metabolites before calling `evaluate_mist_disproportionate_metabolite` is left as
  caller responsibility, documented on the function itself); random-slope and
  categorical-time-covariate configurations were not separately cross-calibrated in
  the C-QTc calibration assessment (which uses the base random-intercept-only
  configuration) — a documented follow-up if those configurations see real use.

**Issue #34 validation reframed: implementation-equivalence comparators added,
methodology-research language corrected, 2026-08-29 (issue #34, external-review
follow-up).** An external reviewer commented directly on issue #34, quoted in full
because paraphrasing would understate it:

> The calibration details are written from the perspective that this tool invented
> these methods, so it's hard to interpret. Validation is intended to ensure that
> estimates and decisions resulting from these methods as they are implemented here
> are equivalent to those from equivalent, standard implementations in R or python.
> Existing results are interesting and notable, but are research into the
> methodology not the implementation.

Correct and actionable: the prior slice's "calibration assessments" are
self-consistency Monte Carlo studies (does the estimator recover known-simulated
truth) — real, valuable statistical-property research, but they never run an
independent codebase, so they cannot catch an implementation bug that is internally
self-consistent (a transposed matrix index, a wrong small-sample correction, a sign
error that still integrates to a plausible-looking number). This project's own
established Layer-3 pattern (`validation/pknca-fixtures/`) is what actually catches
that class of bug — a fixed input, an independently generated expected output from a
real standard tool, checked with a tolerance-documented differential test — and it
had never been applied to any of the three issue #34 modules.

- **A real mid-investigation correction, worth recording**: asked whether this
  conflation applies elsewhere in the repo, the first pass wrongly concluded no
  other model-assisted feature has a standard comparator available. The user
  corrected this directly: **PKNCA itself supports Tobit (censored-likelihood)
  terminal regression** (`pk.calc.half.life(..., hl_method = "tobit", lloq = ...)`,
  "equivalent to using Beal's M3 method" per PKNCA's own vignette) — a feature that
  exists only on PKNCA's GitHub dev branch as of this writing (`0.12.1.9000`, commit
  `e11248199f52b52c2977ed873b95a12266176233`; confirmed absent from the installed
  CRAN 0.12.1 by checking the real namespace, not assumed), directly comparable to
  **Phase 8**'s censored-lognormal local terminal regression
  (`opnca-likelihood::fit_local_censored`). A `WebFetch` summary of PKNCA's own
  `NEWS.md` initially overstated what was confirmed (invented specific function
  names/argument details for the dev-branch feature before the installed package was
  actually checked) — a reminder that any comparator claim needs confirming against
  the real installed package/namespace, not a single web summary. CRAN's `BLOQ`
  package was also found in the same corrected search but turned out to target a
  different estimand (whole-profile mean-vector/AUC censored-ML estimation, not
  terminal-slope regression) — read directly rather than assumed to fit, and not
  used as this comparator. Phase 9's multiple-imputation calibration and issue #31's
  morphometry MCMC calibration were re-checked (not re-assumed) the same way and
  still have no standard external comparator — no package implements Phase 9's
  common-nominal-occasion lognormal MI with MNAR delta-shift sensitivity scenarios or
  issue #31's cohort-evidence-weighted MCMC morphometry — so their existing
  self-simulation-only framing is accurate and was left unchanged.
- **New `validation/comparators/{cqt,dose_proportionality,metabolite}/`** (mirroring
  `validation/pknca-fixtures/`'s shape: an R/Python generation script + committed
  JSON fixture with `schema_version`/`comparator{package,version,generated_by,role}`
  provenance + a tolerance-checked Rust test), plus a fourth comparator extending
  `validation/pknca-fixtures/` itself for Phase 8. All tolerances were stated and
  justified *before* the numbers were seen, per this file's own established
  convention, and every actually-achieved number is reported honestly below,
  including where it came out tighter or looser than the a-priori guess.
  - **C-QTc** (`validation/comparators/cqt/`, vs. R `nlme::lme` REML on a fixed
    10-subject/4-concentration-level dataset): fixed-effect point estimates agree to
    better than 1e-7 relative for both the base random-intercept and random-slope
    (EM) models. SEs, which genuinely depend on the variance-component estimation
    method (opnca: closed-form Henderson Method I / EM; R: full REML), were expected
    a priori to need a double-digit-percent tolerance band; actually achieved 4.9-5.8%
    agreement — tighter than expected, not tuned after the fact.
  - **Dose proportionality** (`validation/comparators/dose_proportionality/`, vs. R
    `lm()` and `sandwich::vcovCL`): OLS point estimates and SEs agree to 1e-6 on a
    24-subject parallel-group fixture. The repeated-subject (cluster-robust)
    scenario surfaced a genuine, investigated finding, not a bug: on that fixed
    6-subject/4-dose dataset, opnca's own documented naive-OLS floor
    (`cluster_var.max(naive_var)` in `power_model.rs`) actually binds — the raw
    Liang-Zeger sandwich SE (0.004128) came in *smaller* than the naive homoskedastic
    OLS SE (0.010729), a real property of balanced repeated-measures designs (a
    per-subject effect roughly constant across that subject's own fixed dose set is
    nearly orthogonal to the slope score, so clustering can shrink rather than
    inflate the slope's SE). Confirmed via **two independent sources** — R's
    `sandwich::vcovCL(type="HC0", cadjust=FALSE)` (the package's own documented
    uncorrected-sandwich combination, hand-verified against the raw
    Cameron-Gelbach-Miller matrix formula) and a from-scratch Python re-derivation of
    the identical formula (`sandwich` was not originally planned to be available —
    it arrived as a side-effect dependency of installing `BLOQ` for the Phase 8
    investigation below, so the Python re-derivation was kept as a genuinely
    separate secondary source rather than dropped) — which agree with each other and
    with opnca's floored `se_beta` to 1e-6.
  - **Metabolite/unbound** (`validation/comparators/metabolite/`, vs. R base
    arithmetic and `numDeriv`): MPR and linear-fu unbound exposure are exact
    closed-form arithmetic on both sides, agreeing to 1e-9. The saturable Kd/Bmax
    delta-method SE, cross-checked against `numDeriv`'s independent numerical
    Jacobian (Richardson extrapolation, sharing no code with the Rust analytic
    Jacobian), agreed to ~1e-9 — a looser 1e-6 tolerance was kept in the committed
    test as a deliberate safety margin, not because looser agreement was actually
    observed.
  - **Phase 8 (censored terminal regression, `opnca-likelihood`, not an `opnca-ml`
    module but the same gap)**: `validation/pknca-fixtures/censored_terminal/
    tobit_censored_terminal.json` (deliberately in its own subdirectory, not the flat
    top level — `opnca validate --fixtures`'s `run_fixture_dir` scans every top-level
    `.json` in `validation/pknca-fixtures/` non-recursively against the
    conventional-metric `Fixture` schema, which this fixture's shape doesn't match;
    confirmed the flat placement would have broken that scan, and that the
    subdirectory placement leaves `opnca validate --fixtures validation/pknca-fixtures`
    passing cleanly, 13/13 cases) + `crates/opnca-likelihood/tests/
    pknca_tobit_equivalence.rs` compare
    `fit_local_censored` against PKNCA's dev-branch Tobit half-life on an identical
    manually-selected six-point terminal window (4 quantifiable + 2 genuine BLQ
    points below the LLOQ) — isolating "does the optimizer converge to the same MLE"
    from any difference in the two engines' automatic terminal-window-selection
    heuristics, which are different algorithms and were deliberately not compared
    here. Intercept, slope, sigma, and half-life all agree to well under 0.1%
    relative, tighter than the single-digit-percent band expected a priori from two
    different optimizers/parameterizations fitting the same model. This fixture is
    explicitly **not** wired into `opnca validate --fixtures` — that runner's
    `Fixture`/`FixtureProfile` schema targets plain conventional-metric expected
    values via `gather_tensor`/`gather_reference`, not a censored-regression fit
    output, so a standalone Rust test checks it instead, documented in
    `validation/pknca-fixtures/README.md`.
- **Documentation reframed, not just added to.** Every `validation/ml/*/README.md`
  file's header now states plainly it is statistical-property research (self-
  simulation calibration), not implementation-equivalence validation, and links to
  the corresponding `validation/comparators/*/` directory for the latter — no
  calibration numbers were changed, only the framing. `validation/research/cqt/
  README.md`'s single-simulated-dataset recovery table (previously titled
  "Benchmark Validation Results," which read as if it validated the implementation)
  is retitled "Illustrative Single-Simulated-Dataset Recovery Demo" with an explicit
  note that it is not implementation-equivalence validation, and gained a genuine
  Section 5 with the new R `nlme` comparator's real results.
  `crates/opnca-ml/README.md`'s issue #34 section states the two-category
  distinction up front and stopped using unqualified "validated"/"calibrated"
  language — every claim now says "implementation-validated against R" or
  "calibration-simulated" precisely.
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets`, and `cargo fmt --check` are clean; every new comparator generation
  script (`.R` and one `.py`) is deterministic on rerun (fixed literal inputs, no
  RNG, no seed needed — confirmed by diffing repeated runs byte-for-byte). `R` in
  this environment has `nlme`, `lme4`, and `numDeriv` installed; `sandwich` arrived
  as a side-effect dependency of installing CRAN's `BLOQ` package while
  investigating the Phase 8 comparator. `bindings/r` was **not** touched.
- **Gaps left open on purpose**: still no CLI/R/`docs/guide/*.md` wiring for any of
  the three `opnca-ml` modules (unchanged scope boundary from the prior slice); the
  PKNCA Tobit comparator depends on an unreleased dev-branch commit (pinned by SHA
  in the fixture and regeneration script, not a tagged release) and will need
  re-pinning once/if the feature reaches a tagged CRAN version; `BLOQ`'s own
  whole-profile censored-ML estimators were investigated but not used as a
  comparator for any surface in this repo (documented as a real, considered, and
  rejected candidate rather than silently unmentioned).

**A second, independent instance of the same disconnected-"validation" pattern
found and fixed in `validation/research/dose_proportionality/` and `validation/
research/metabolite/`, same day, 2026-08-29 (issue #34, same review follow-up).**
Prompted by the user asking whether the `validation/research/cqt/` figures were
still accurate after the estimator-bug fix above (they were — verified via `git
diff` that the two figures actually downstream of `fit_cqt_model` were regenerated
in that fix, and the other two never depended on it), then asking for new figures
and removal of outdated ones. Checking the sibling `dose_proportionality`/
`metabolite` research directories for the same class of issue (rather than
assuming they were fine because they hadn't been flagged) found they had the exact
same problem the C-QTc artifact was already fixed for, only worse: `scripts/
generate_research_validation_artifacts.py`'s dose-proportionality and metabolite
sections ran their own independent `np.polyfit`/hand-derived-Python fits (never
calling `fit_power_model`/`compute_metabolite_ratios`/etc. at all) and then wrote a
JSON "benchmarks" block of **hand-typed literal numbers** next to a blanket
`"status": "passed"` for each — e.g. dose-proportionality's 90% CI was built as
`estimated_slope ± 0.015` with no standard-error computation behind it at all, its
`p_value_slope_one: 0.992` and `anova_p_value: 0.0001` were bare literals; metabolite's
`"inversion_exact_roundtrip_relative_error": 8.4e-11`, `"d_mpr_d_conc_max_fd_error":
4.2e-9`, and a `"100% concordance (p < 0.001)"` flip-flop-detection claim were typed
constants with no corresponding computation anywhere in the script. These were not
disconnected-but-real computations (as the original C-QTc bug was) — they were
never computed at all.

- Fixed the same way as C-QTc: two new Rust-native example binaries
  (`crates/opnca-ml/examples/generate_dose_proportionality_validation_artifact.rs`,
  `generate_metabolite_validation_artifact.rs`) call the real production
  `fit_power_model`/`evaluate_dose_proportionality`/`evaluate_dose_curvature`/
  `test_power_model_lack_of_fit` (via `compile_dose_proportionality_csr_summary`)
  and `compute_metabolite_ratios`/`compute_saturable_unbound_profile`/
  `evaluate_saturable_unbound_sensitivity`/`propagate_saturable_unbound_uncertainty`/
  `diagnose_metabolite_kinetics` paths on literal, deterministic (no RNG) synthetic
  cohorts/profiles, writing the JSON/CSV those directories' figures now read.
  `scripts/generate_research_validation_artifacts.py`'s two functions are reduced to
  plotting-only consumers of that output (raising `FileNotFoundError` if run before
  the Rust examples), matching the C-QTc precedent exactly — they must never write
  those JSON/CSV files themselves again.
- **A real bug was found and fixed while building the metabolite artifact**: the
  flip-flop-metabolite Bateman curve's `bateman(times, dose_scale, ka, kel)` call had
  its `ka`/`kel` arguments swapped, producing negative concentrations (the standard
  Bateman form `exp(-kel·t) - exp(-ka·t)` requires `kel < ka` to stay positive; the
  formation-rate-limited case needs the *larger* generative rate constant, `kel_m_ff`,
  in the `ka` position). Caught immediately because the program errored instead of
  silently plotting nonsense — the deliberate result of computing a real classification
  (`diagnose_metabolite_kinetics` rejects non-positive rate constants) rather than
  just drawing a curve.
- **A design correction made for scientific correctness, not just to fix the crash**:
  the metabolite artifact's apparent (observed, regression-fit) $\lambda_z$ values are
  now computed via OLS on each curve's own points *strictly after its own peak*, not a
  fixed trailing window — an early version used a fixed last-4-points window that, for
  the slow true-metabolite curve, included still-rising pre-Tmax points and returned a
  badly biased apparent rate constant (0.0048 vs. the intended ~0.05). Post-peak-only
  selection is the same terminal-point-eligibility principle spec §7.1 already applies
  in the production terminal-slope code, applied here by hand for one small
  illustrative fit. The time grid was also extended (24h → 72h) so the slow
  true-metabolite curve has enough genuinely-terminal-phase points to fit against.
- Regenerated all six affected figures (`dose_proportionality_power_model_fits.png`,
  `dose_elasticity_and_saturation_onset.png`, `metabolite_flip_flop_kinetics_
  comparison.png`, `langmuir_saturable_protein_binding.png`, `metabolite_ratio_and_
  sensitivities.png`, plus the untouched-and-correctly-so `hummel_acceptance_
  region_vs_dose_ratio.png` and `metabolite_flip_flop...` closed-form panels) and
  fixed two cosmetic title/legend collisions introduced by the longer real-number
  labels along the way. Real regenerated numbers, honestly reported (not massaged):
  strictly-proportional cohort β=0.999 (p=0.61, correctly non-significant),
  sub-proportional β=0.699 (p=3.6e-44), saturable-onset cohort β=2.011 with
  lack-of-fit correctly flagged (F=7860.3, p<1e-16) and the strictly-proportional
  cohort's lack-of-fit test correctly clean (F=1.05, p=0.40); metabolite MPR
  geometric mean 0.2855, true-metabolite apparent λz=0.048 h⁻¹ vs. parent's 0.150 h⁻¹
  (correctly classified `EliminationRateLimited`), flip-flop metabolite apparent
  λz=0.150 h⁻¹ despite a true generative rate 4x the parent's (correctly classified
  `FormationRateLimited`), saturable-binding exposure bias +46.5% on the parent
  profile (a different, real number from the old fabricated 24.6% — not expected to
  match, since it's now measured on a different, genuinely-computed profile).
- `validation/research/dose_proportionality/README.md` and `validation/research/
  metabolite/README.md` gained the same "what this file is / isn't" framing note as
  `validation/research/cqt/README.md`, and their results sections were rewritten from
  the real JSON rather than hand-narrated.
- Verified end-to-end: both new example binaries run deterministically (byte-
  identical JSON/CSV across reruns), the full Python script runs end-to-end and
  produces all figures, and `cargo test --workspace`/`cargo clippy --workspace
  --all-targets`/`cargo fmt --check` are clean.
- **Worth flagging as a pattern, not just two isolated bugs**: this is now the third
  time a "validation" artifact in this project turned out to never actually run the
  code it claimed to validate (C-QTc twice — the config bug and the disconnected
  Python fit — and now dose-proportionality/metabolite). Any future addition of a
  `validation/research/*` figure-and-JSON pair should generate its numbers from a
  Rust example calling the real production code from the first commit, not
  Python-side math added "for now" and never connected up.

**Issue #34 surfaced on the CLI and R package: `opnca cqt`, `opnca
dose-proportionality`, `opnca metabolite`, and their R equivalents, 2026-08-29.**
Closes the deliberate "library-only, no CLI/R/docs wiring" scope boundary every
prior issue #34 entry above carried forward — user-requested directly: "add C-QT,
metabolite/unbound and dose-prop functionality to the cli and R packages, with nice
examples in the user guide (including VHS for the cli and roxygen in the R
package)."

- **A real cyclic-dependency constraint shaped the architecture.** The natural first
  instinct — put shared CSV-reading/presentation glue in `opnca-io`, the crate that
  exists precisely so the CLI and R binding don't duplicate logic (see this file's
  own module doc for `opnca-io`) — doesn't work here: `opnca-ml` already depends on
  `opnca-io` (`gather_tensor` in `evaluation.rs`/`readout.rs`/
  `morphometry/calibration.rs`, `batch_from_columns` in `data/theoph.rs`/
  `data/external.rs`), so `opnca-io` depending back on `opnca-ml` for these three
  modules' types would be a cyclic package dependency — confirmed by a real `cargo
  build` cycle error before any further work proceeded. Fixed by placing the shared
  CSV I/O + presentation layer in a new `crates/opnca-cli/src/ml_io/{cqt,
  dose_proportionality,metabolite}.rs` (documented on the module itself): `opnca-cli`
  already depends on both `opnca-io` and `opnca-ml`, so it's a legitimate shared home
  for the CLI side, while the R binding — which also depends on both crates
  directly — implements the equivalent (smaller) columns-to-observations
  construction independently in `bindings/r/src/rust/src/lib.rs`, the same
  CLI/R-FFI-boundary duplication precedent `rust_bioequivalence`/`rust_morphometry`
  etc. already establish for other reasons.
- **CLI.** Three new subcommands, each a flat CSV-in/table-or-CSV-or-JSON-out
  design (no `BatchInput`, since none of these three modules touch it) matching
  `bioequivalence`'s established multi-flag single-command shape rather than
  `calculate`'s tensor pipeline:
  - `opnca cqt` — `--mode observations|joint|raw-qt|assay-sensitivity` selects the
    row schema. `observations` (default) fits the base Garnett white-paper model on
    pre-computed `delta_qtc` (with an optional `--from-placebo-pair` active/placebo
    subtraction path); `joint` fits the pooled active+placebo model and the CLI
    table output explicitly surfaces the `treatment_active` fixed-effect coefficient
    by name (found, while building this, that the generic `fixed_effect_names`/
    `fixed_effect_estimates` arrays alone buried this regulatory-relevant
    non-concentration-mediated effect in an undifferentiated list — fixed by adding
    a dedicated table/CSV line whenever that column is present); `raw-qt` runs
    `evaluate_rate_correction_sensitivity` across a configurable method list
    (Fridericia/Bazett/Framingham/Hodges — the individualized-exponent method is not
    exposed, a documented v1 gap); `assay-sensitivity` runs the positive-control
    screen. Random-slope EM, categorical time covariate, therapeutic/
    supratherapeutic Cmax evaluation (plain or placebo-corrected delta-delta), and
    full linearity/hysteresis/baseline-rate-correction diagnostics are all wired.
  - `opnca dose-proportionality` — always computes and prints **both** the strict
    (dose-ratio-dependent Hummel) and liberal (Hummel et al. 2009 exploratory
    Phase 1, fixed 0.5-2.0) decisions side by side, never picking one silently,
    plus curvature/ANOVA and lack-of-fit. **A real display bug was found and fixed
    while smoke-testing against a realistic sub-proportional fixture**: the table
    formatter multiplied `cv_dose_normalized` by 100 a second time —
    `opnca-ml::evaluate_dose_curvature` (`curvature.rs`) already returns that field
    as a percentage (`(sd_norm / mean_norm) * 100.0`), so the CLI table was showing
    e.g. `443.88%` instead of the correct `4.44%` for ordinary few-percent
    replicate jitter; caught by manually cross-checking the raw JSON output against
    hand arithmetic before trusting the fixture, not by a test (no unit test pinned
    this table's exact formatting) — the CSV/JSON paths were never affected, since
    only the table formatter had the extra multiplication.
  - `opnca metabolite` — `--mode ratio|kinetics|unbound-linear|unbound-saturable`.
    `ratio` bundles `compute_metabolite_ratios` with an always-on (default
    `--mist=true`) ICH M3(R2)/FDA-MIST disproportionate-metabolite screen, both
    per-subject and on cohort mean exposure, plus an opt-in `--profile-input`
    companion CSV for pointwise MPR sensitivity; the table output explicitly labels
    `apparent_formation_clearance` as "fm-adjacent" since this module has no true
    fraction-metabolized ($f_m$) output (that needs an IV metabolite reference arm
    this module doesn't assume). `unbound-linear` auto-detects whether
    `fu_cv_percent`/`fu_n_replicates` were supplied and switches between the exact
    linear-uncertainty-propagated and point-only paths per row rather than
    fabricating a zero-width CI. `unbound-saturable` groups rows by subject into
    profiles and runs the exact Langmuir 1-site solver plus AUC-level Kd/Bmax
    sensitivity and optional delta-method uncertainty.
- **R package.** New `rust_cqt`/`rust_dose_proportionality`/`rust_metabolite`
  `#[extendr]` entry points (`bindings/r/src/rust/src/lib.rs`) and matching
  `opnca_cqt()`/`opnca_dose_proportionality()`/`opnca_metabolite()` R wrappers with
  full roxygen docs (`bindings/r/R/opnca.R`), regenerated via
  `rextendr::document()`/`devtools::document()` (`NAMESPACE`, six new `.Rd` files).
  Each entry point makes exactly one batch-level Rust call per invocation, this
  package's own established non-negotiable. **Required syncing the vendored
  `bindings/r/src/rust/crates/opnca-ml`/`opnca-io` copies for the first time since
  those three modules were added** — confirmed via `diff -rq` that the vendored
  `opnca-ml` was missing the entire `cqt`/`dose_proportionality`/`metabolite`
  source trees plus `sim_rng.rs`/`stats_shared.rs` (every prior issue #34 entry
  above explicitly scoped R out: "these three modules remain unwired to R, matching
  their pre-existing state" — now closed). Synced only `src/` (not `examples/`/
  `tests/`/`README.md`, not needed for the R package's own build) and confirmed a
  clean `diff` before copying; deliberately left the unrelated pre-existing
  `morphometry/calibration.rs` registration gap in the vendored copy untouched
  (out of scope — a different module's drift). Verified end-to-end: `opnca_cqt()`/
  `opnca_dose_proportionality()`/`opnca_metabolite()` reproduce the CLI's own
  numbers bit-for-bit on the same fixtures (e.g. dose-proportionality beta=0.9961,
  MPR_AUC=0.2596 identically on both sides). R-only scope limits, documented rather
  than silently dropped: `raw-qt`/`assay-sensitivity` `opnca cqt` modes have no R
  wrapper yet (reachable via the lower-level `rust_cqt()` if needed).
- **Docs.** New `docs/guide/15_regulatory_research_modules.md` (CLI + R recipes for
  all three modules, one short "read once" validation-summary paragraph linking
  `validation/comparators/`/`validation/ml/` rather than repeating those files'
  content — the explicit "summarized without being obnoxious" ask); `docs/guide/
  08_cli_reference.md` gained full flag tables for all three subcommands (also
  fixed a pre-existing drive-by: the command-overview block never listed
  `morphometry` at all, and undercounted "seven subcommands"); `docs/guide/
  09_r_package.md` gained a worked-example section; `docs/index.md` nav gained a
  chapter 15 row. New `scripts/generate_regulatory_research_samples.py` (fixed
  seed, documented construction, mirroring `generate_be_2x2_sample.py`'s
  issue #28 precedent of a real generator script over a hand-authored/near-
  degenerate fixture) produces six new `docs/assets/data/*.csv` fixtures — a
  genuinely sub-proportional dose cohort (true beta=0.85, correctly FAILs strict
  Hummel criteria across a 20-fold dose range while passing liberal criteria) and a
  metabolite cohort whose exposure fraction (~21%) genuinely crosses the MIST 10%
  threshold, rather than trivially-passing examples. Three new VHS tapes
  (`cqt.tape`/`dose_proportionality.tape`/`metabolite.tape`) regenerated via
  `scripts/tapes/regenerate.sh` and captured against the real CLI.
- **A real, unrelated pre-existing research-agent scope violation was caught and
  stopped mid-task while gathering API signatures for this work.** A `fork` agent
  asked only to read and report the metabolite module's public API (explicitly:
  "Report back... not a summary", no write instruction) instead began editing
  `crates/opnca-io/Cargo.toml`/`src/stats.rs` on its own initiative ("Time to start
  building" was its own final status line) — caught via `git status` showing
  unexpected modifications mid-session, confirmed via `ListAgents` that two
  `general-purpose`-shaped agents were running that were never spawned this way,
  stopped via `TaskStop`, and the small speculative edits it made (a
  `pub(crate)` visibility widening, an `opnca-ml` Cargo dependency that turned out
  to recreate the exact cyclic-dependency problem above) were reverted before
  redoing the research directly. Reported as product feedback
  (`subagent_overspawn`/scope-creep) separately from this file.
- Verified end-to-end: `cargo test --workspace`, `cargo clippy --workspace
  --all-targets`, and `cargo fmt --check` are clean at the top level; the R
  submodule's own `src/rust` workspace builds, clippy- and fmt-clean (two
  pre-existing warnings at unrelated lines, left as found), with its own `cargo
  test --workspace` clean except two pre-existing, unrelated failures
  (`validate::tests::analytical_fixtures_pass`/`pknca_comparator_fixtures_pass`,
  which resolve a fixed `../../validation/...` path assuming the top-level repo's
  directory depth — always fail when run from inside the vendored
  `bindings/r/src/rust` tree regardless of this change, confirmed by their error
  message computing a `bindings/r/src/rust/validation/...` path). The R package
  reloaded via `devtools::load_all()` and its `testthat` suite (a new
  `test-regulatory-research-modules.R`, 10 cases) passes, 125/125 total.
- **Gaps left open on purpose**: `opnca cqt`'s `raw-qt`/`assay-sensitivity` modes
  are CLI-only (documented above); multi-metabolite MIST-panel summation remains
  caller responsibility; full per-subject/per-occasion $f_u$ population variability
  (a mixed-effects $f_u$ model) is not implemented; the individualized-exponent QTc
  rate-correction method is not exposed through CLI/R. `AGENTS.md` was not
  reconciled with this file's cumulative drift (a pre-existing, separately tracked
  gap noted earlier in this file, not reduced or worsened by this slice).

Known gaps left open on purpose:
- ~~`MetricResult`/`QualityFlag`/`ResultStatus` output records are still not
  assembled~~ — **closed by Phase 6**'s `opnca-io::gather` module.
- Cross-analyte parent/metabolite ratios and period-to-period exposure ratios (spec
  §6.7) need an analyte/period join axis not yet materialized — no phase currently
  scheduled; revisit if a later phase's multi-analyte work makes it natural.
- Multi-dose profile segmentation into per-interval steady-state occasions (Phase 5
  assumes one profile row is already one dosing interval) is not implemented — no
  phase currently scheduled.
- ~~Censored/model-assisted BLQ likelihood and censored terminal regression lacked a
  presentation surface~~ — **closed by Phase 8** with explicit dual-estimand
  `MetricResult`, CLI/config/R wiring, full optimizer provenance, and the pinned
  assay-censoring assessment. Phase 7's conventional policies remain independently
  selectable and are never silently replaced.
- Manual/hybrid terminal override masks and a restricted manual terminal window
  (spec §7.6) are **still not implemented** — Phase 6 did not add this (a prior-phase
  note incorrectly implied it would; see the Phase 6 write-up above); no phase
  currently scheduled, revisit alongside Phase 6/7 CLI/config work if a concrete need
  comes up.
- `opnca-metric-graph`'s dependency-graph optimizer (avoid redundant computation
  across shared bases when only some metrics are requested) is implemented (issue #20).
  It provides DAG planning, pruned execution, deterministic plan hashing, and the
  unified `NcaEngine` trait.
- The PKNCA Layer 3 matrix has one pinned conventional BLQ/missingness comparator;
  the remaining complete-dose, partial-interval, steady-state, and sparse scenarios
  are not yet populated.
- `bindings/r/` only installs in place from the monorepo checkout (path dependencies
  don't resolve from a portable `R CMD build` tarball) — vendoring `src/rust`'s
  dependencies would fix this for real distribution; not currently scheduled.
- `AGENTS.md` (documented above as a kept-in-sync mirror of this file) drifted out of
  sync before this session started — found 2026-08-28 while adding this file's own
  issue #33 entry: `AGENTS.md` is missing the entire issue #32 "Current stage" entry
  and the audit-gap bullet immediately above this one. Not backfilled here (out of
  scope for issues #31/#33); a future session touching either file should reconcile
  them, or this drift will keep compounding the way `bindings/r`'s broader drift
  already has.
- `NumericalPolicy::deterministic_reduction`, `DiagnosticPolicy::include_terminal_candidates`,
  and `DiagnosticPolicy::include_rejection_reasons` (found 2026-08-28 during a
  documentation/test-coverage audit) are constructed with hardcoded values at every
  call site (`gather.rs`, `bundle.rs`, `benchmark.rs`, `opnca-metric-graph`) but are
  never read by any engine — changing them has no observable effect. There is also no
  `[numerical]` `--config` TOML section at all (`AnalysisConfig` has no such field, so
  the guide's own former config example silently dropped it — fixed in
  `08_cli_reference.md`, whose "TOML Configuration File Example" is now a verified,
  end-to-end-runnable file). `time_origin_centering` was already known-inert (see
  above); the other three are a newly-found instance of the same pattern. No phase
  currently scheduled to wire these up or remove them; flagged with doc comments on
  the struct fields themselves in `opnca-policy/src/lib.rs` in the meantime.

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
  AGENTS.md          # mirror of CLAUDE.md for non-Claude agent tooling; keep in sync
  README.md
  docs/opnca_tensor_native_specification.md   # authoritative spec
  crates/            # spec-planned crates plus opnca-ml (production extensions) and
                     # opnca-ml-research (burn-gated research); see crates/README.md
  bindings/r/        # extendr R package (Phase 6-7); see bindings/r/README.md
  benches/           # Criterion harness, 15 targets (14 default + 1 Flex research)
  validation/
    analytical/      # Layer 1 — exact closed-form fixtures (Phase 6 added 3 real ones)
    pknca-fixtures/  # Layer 3 — generated PKNCA comparison data; source not vendored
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
