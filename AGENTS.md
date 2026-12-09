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

`docs/opnca_tensor_native_specification.md` is authoritative for anything this file
doesn't cover. This file is a map and a set of standing rules, not a substitute.
Section pointers for what comes up most often:

`docs/opnca_associative_pharmacokinetic_operators.md` is a companion research/design
doc formalizing NCA summaries as ordered associative merge operators ("Associative
Pharmacokinetic Summary Operators", APSO) and laying out its streaming/segment-tree
implementation.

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
  independently-generated comparison fixtures and independently-implemented `opnca`.
- **Automated CI/CD and release workflows are active.** Multi-OS testing, formatting,
  clippy, documentation deployment to GitHub Pages (`.github/workflows/pages.yml`),
  and automated cross-platform releases (`.github/workflows/release.yml`) are configured.

## Current stage: Project status & mature capabilities

All planned developmental phases (Phases 0–10 from spec §15) have been completed, verified,
and consolidated. The codebase is at v0.3.1 and mature for production release.

Key implemented capabilities across the workspace:

- **Dual-Engine Architecture**:
  - `opnca-tensor-engine`: Whole-batch tensor operators executing scans, reductions,
    and masked gathers over contiguous memory with no per-profile iteration.
  - `opnca-reference-engine`: Profile-wise reference implementation providing both
    naive $O(T^2)$-per-profile `RefitEachSuffix` and linear-time `RollingSufficientStatistics`
    baselines for differential validation and fair benchmarking.
  - `opnca-metric-graph`: Dependency-directed acyclic graph (DAG) planner, shared-node
    pruning, execution plan hashing, and unified `NcaEngine` trait abstraction.
- **Exposure & Extrema**:
  - Linear, log, and linear-up/log-down trapezoidal integration for AUC and AUMC.
  - Default linear-segment AUMC convention matches Phoenix WinNonlin / PKNCA
    trapezoid-on-moment (`trapezoid-on-moment`), with `exact-piecewise-linear`
    retained as a configurable policy.
  - Extrema metrics ($C_{\max}$, $T_{\max}$, $C_{\min}$, $C_{\text{last}}$,
    $T_{\text{last}}$), partial intervals, and concentration-threshold durations.
  - IV-bolus profiles with no sample at the dose time get the dose-time-to-first-sample area from a
    log-linear back-extrapolated $C_0$ by default (`--iv-bolus-c0 back-extrapolate|none`, spec §5.8),
    flagged `C0BackExtrapolated` / `LeadingAreaMissing`; the extrapolated $C_0$ never feeds
    $C_{\max}$ or the terminal fit, and `ObservedOnly` estimands stay distinguishable by the flag.
- **Terminal Elimination & Extrapolation**:
  - Linear-time suffix scans via batch-wide reverse sufficient statistics.
  - Automated suffix selection via adjusted $R^2$ / minimum-points criteria.
  - Elimination rate $\lambda_z$, half-life $t_{1/2}$, $AUC_{\text{last}}$,
    $AUC_{\infty}$ (observed and predicted), percent extrapolation, clearance ($CL$,
    $CL/F$), volume of distribution ($V_z$, $V_z/F$, $V_{\text{ss}}$).
- **Steady-State & Urine Excretion**:
  - Steady-state accumulation ratios ($R_{\text{ac}}$, $R_{\text{ac},C_{\max}}$),
    peak-trough fluctuation, swing, $AUC_{\tau}$, $C_{\max,\text{ss}}$, $C_{\min,\text{ss}}$.
  - Urine PK: amount excreted ($Ae$), fraction excreted ($fe$), renal clearance ($CL_r$).
- **Scientific Policies & Censoring**:
  - Full BLQ rule taxonomy (rules M1–M7) and explicit observation barriers.
  - Missingness handling distinguishing structural padding, scheduled missing, and
    unbridgeable barriers.
  - Censored-likelihood terminal fitting (interval-censored regression / Tobit) via
    `opnca-likelihood`.
  - Rubin-compliant multiple imputation over replicate batches with explicit
    `MultipleImputationEstimate` flagging.
- **Associative PK Operators (APSO)**:
  - Exposure metrics formalized as ordered associative monoids (`ApsoExposureSummary`).
  - Streaming accumulation (`StreamingNcaAccumulator`), segment trees (`NcaSegmentTree`),
    and segmented scans, selectable via `opnca calculate --exposure-engine apso`.
- **Bioequivalence & Statistical Engine**:
  - Standard closed-form designs: 2x2 crossover, 2x4 replicate, parallel, and 4x4
    Williams square.
  - General fixed-effects crossover ANOVA via OLS with rank-revealing column dropping,
    supporting arbitrary multi-sequence/multi-period study designs loaded from YAML
    (`--design-file`, schema-compatible with `miepower`).
  - Two One-Sided Tests (TOST) for Average Bioequivalence (ABE, 80.00%–125.00%).
  - Conventional Relative Bioavailability (rBA) difference-from-zero hypothesis tests
    with configurable $\alpha$, confidence intervals, and p-values.
  - Hotelling's $T^2$ joint bioequivalence ($C_{\max}$ + $AUC$), wild cluster bootstrap,
    and sample-size decision sensitivity.
  - BE and outlier screening share `calculate`'s exposure path: per-profile `AUClast`/`Cmax`
    come from `profile_metric_values` (BLQ/missingness handling, then each engine's own
    exposure integration) under an `ExposureSpec` (`--integration`, `--blq-*`,
    `--missing-policy`), never from an inline trapezoid. Decision-sensitivity and LOTO
    Jacobians differentiate the actual integration rule (`auc_sensitivity`).
- **Outlier Diagnostics & Screening**:
  - Multi-tier screening: Tier 1 observation fences, Tier 2 trajectory kinetic
    curvature, Tier 3 metric fences.
  - Identity and Log scale screening with rigorous non-positive / BLQ exclusion rules.
  - Tier 5 design-independent cohort-mean sensitivity analysis alongside crossover
    GMR sensitivity.
  - Group-aware comparisons (issue #72, R: opnca-r#55): `opnca outliers --group-col`, MCP
    `outliers.group_by`, R `screen_outliers(group_by =)` fit the cohort-relative tiers
    (1, 2, 3, 5) within each comparison stratum; unset is the pooled default with
    byte-identical output. Tier 4 and `KineticCurvature` are within-profile and never
    stratified (curvature keeps a raw-scale, dose-sensitive threshold). A stratum under
    3 profiles (Tier 2) or 2 (Tier 5) gets an explicit status, never silently pooled.
    One implementation of the strata: `opnca_io::grouping::ProfileGroups::stratum_map`
    -> `opnca_types::StratumMap`; the tensor engine's `outliers_stratified` runs each
    stratum as one whole batch through the pooled operators (not a per-profile loop) and
    the reference engine has its own independent `outliers_stratified`. Crossover-delta
    screening is pooled-only.
- **Morphometry & Optimal Sampling Design**:
  - Information-geometric structural screening, robust initial parameter estimation,
    and SRVF shape-space trajectory analysis (`opnca morphometry`).
  - Prior-driven, metric-weighted optimal sampling-time proposal (`opnca sampling-design`,
    `opnca_sampling_design`).
- **Regulatory PK Extensions**:
  - Concentration-QTc (C-QTc) linear mixed-effects modeling and diagnostics (`opnca cqt`).
  - Dose-proportionality power model assessment with Hummel criteria and lack-of-fit
    testing (`opnca dose-proportionality`).
  - Metabolite and unbound PK analysis (MIST screening, free-fraction propagation)
    (`opnca metabolite-pk`).
- **Crate Architecture & Negative-Result Isolation**:
  - Production code in `opnca-ml` has zero external machine learning framework
    dependencies.
  - Deliberately negative-result research (neural reconstruction models V1-V5 and
    Flex tensor backends evaluated as about 2.5-4.5x slower than `ndarray`) is isolated in
    `crates/opnca-ml-research`, feature-gated under `--features training` / `burn-flex`
    and excluded from the default build graph.
- **Interfaces & Documentation**:
  - CLI: `opnca` binary with subcommands for calculation, bioequivalence, diagnostics,
    validation, and benchmarking.
  - Analysis-tensor export: `opnca tensors` writes the aligned concentration/time/mask
    batch (input and policy-prepared stages) as `.npz` + JSON manifest via the
    engine-independent `AnalysisTensorSnapshot` (conventional, observed-only data only).
  - R Package: `bindings/r` extendr package providing native R functions over the Rust core.
  - Documentation: Just-the-docs Jekyll documentation site on GitHub Pages with executable
    guides and VHS-recorded terminal demo tapes.

- **Excluded, predose and undosed rows (R: opnca-r#60)**:
  - A profile's dose, route, infusion duration and interval are read from its first *retained*
    (non-excluded) row, never an excluded one; an excluded row may leave them blank. Only that
    row is read (the application's `inconsistent_metadata` check and the R app QC report
    profiles whose retained rows differ). A fully excluded profile is `insufficient_data` +
    `no_quantifiable_observation` in both engines and is skipped by cohort-relative screens
    (`BatchInput::without_fully_excluded_profiles`). Output is unchanged when nothing is
    excluded (`batch_from_columns_resolved` reports the resolution).
  - FIM fitting takes observation states (`FimProfile::from_observations`): excluded/missing
    rows dropped, predose rows omitted and counted (never clamped to t = 0), BLQ censored at a
    per-profile LLOQ, never an assumed LLOQ.

- **Grouping columns (issue #68, R: opnca-r#21)**:
  - Arbitrary grouping columns (cohort, arm, dose, ...) are profile metadata, separate from
    profile identity: `calculate --group-col` (repeatable) + `--group-summary`, `tensors
    --group-col`, MCP `mapping.groups` + `get_output kind=groups`, R `opnca(group_by =)` +
    `summary()`. One implementation, `opnca_io::grouping` (validation, normalisation,
    grouped summaries keyed by tuple x metric x estimand x sensitivity variant x unit).
  - Grouping never enters `RawColumns`/`BatchMetadata`, so estimates, `plan_hash` and
    `input_hash` are unchanged; output is byte-identical when no column is selected.

- **Caller-declared unit labels (issue #71, R: opnca-r#32)**:
  - Direct calculations can declare concentration, time and dose labels instead of the fixed
    `ng/mL`, `h`, `mg`: `calculate`/`tensors`/`explain --concentration-unit/--time-unit/--dose-unit`,
    R `units = opnca_units(...)`, app settings. Labels only: no UCUM, no inference from columns or
    values, no rescaling, no per-row units; one label per role per batch. One shared validator
    (`opnca_types::validate_unit_label`: trimmed, non-empty, no control characters, at most 64
    characters, case/Unicode kept).
  - `opnca_io::input::batch_from_columns_with_units` (and an explicit `UnitSpecification` argument on
    the chunked gather functions) carries them to `BatchMetadata.units`; `batch_from_columns` keeps
    the defaults. Units are input metadata, not `AnalysisSettings`: label-only changes change
    `input_hash`, never an estimate or `plan_hash`. `unit_for` composes every derived label.
  - The application/MCP `Mapping.units` / `Units::CANONICAL` / `convert_units` contract (a closed
    set of declared source units with verified conversion) is separate and unchanged.

- **MCP Server & Application Service (issue #66)**:
  - `opnca-application`: the protocol-independent service shared by the CLI and the MCP
    server (one settings registry/resolver for CLI flags, TOML v1/v2 and MCP requests;
    capability matrix; immutable datasets with lineage; frozen plans; review records;
    durable runs; run diagnostics; scenarios; bundles with offline replay; R/ggplot2 code).
    It contains no scientific algorithm; every number comes from the engines via `opnca-io`.
  - `opnca-evidence`: curated evidence corpus with deterministic, abstaining retrieval.
    Regulatory claims stay `proposed` until a human records a review
    (`opnca evidence review`); implementation facts are `verified_by_test`.
  - `opnca-mcp` (Cargo feature `mcp` on `opnca-cli`, on in releases): stdio server, no LLM.
    The server can only *request* a plan review; `opnca review approve` needs a TTY.
  - Isolation: no scientific or R-vendored crate may depend on rmcp/tokio/HTTP/schemars or
    the new crates, and the default CLI build has no MCP stack
    (`scripts/check_r_isolation.sh`). Parity of `calculate`/`tensors`/`explain` with the
    pre-refactor binary is pinned by `crates/opnca-cli/tests/cli_parity.rs`.
  - Agent evaluation harness: `evals/mcp/` (opt-in; evaluated agents must use Sonnet 5 or
    Opus < 5, never the Opus 5.x family).

## Known limitations & deliberately deferred items

- **Multi-dose profile segmentation**: Current implementation assumes each input profile
  row represents one dosing interval. Automated multi-interval splitting from continuous
  multi-dose profiles is deferred.
- **Parent/metabolite and period-to-period exposure ratios (spec §6.7)**: Awaiting an
  explicit multi-analyte/multi-period join axis.
- **Custom crossover designs**: General crossover ANOVA handles standard ABE; RSABE,
  joint BE, wild bootstrap, and sample-size sensitivity for custom designs are deferred.
- **Manual terminal windows**: Automated suffix selection is fully supported; manual
  user-specified override masks and windows (spec §7.6) are deferred.
- **Inert policy fields**: `NumericalPolicy::time_origin_centering` (centering is applied
  unconditionally) and `deterministic_reduction`; `DiagnosticPolicy::include_terminal_candidates`
  and `include_rejection_reasons` (diagnostics are gathered unconditionally). Documented in
  `opnca-policy/src/lib.rs`.
- **R package on CRAN**: `bindings/r/` (opnca-r) builds standalone from its own synced copy
  of the crates (`scripts/sync_r_crates.sh`). `tools/build_release_packages.sh` there makes the
  vendored source package (`src/rust/vendor.tar.xz`, `--locked --offline -j 2`) that goes to
  CRAN; opnca-r's `cran-check.yaml` checks that tarball as CRAN does (r-devel, `--as-cran
  --run-donttest`, manual, NOTE allowlist in `.github/cran-expected-notes.txt`). After a
  re-sync that changes `Cargo.lock`, regenerate `inst/AUTHORS` with `tools/vendor-authors.R`;
  the release build fails while it is stale. Submission itself is manual (opnca-r#12).

## Workflow & contribution guidelines

### Resuming work or checking tasks

```bash
gh issue list --repo mantra-opnca/opnca --state open
```

### Pre-commit verification checklist

Before committing code or preparing a release, verify:

1. **Workspace build, tests, and lints**:
   ```bash
   cargo test --workspace
   cargo clippy --workspace --all-targets
   cargo fmt --check
   ```
2. **R bindings check** (if touching R bindings or shared interfaces):
   ```bash
   cd bindings/r && Rscript -e "devtools::test()"
   ```
3. **CLI tapes check** (if touching CLI output, formatting, or presentation):
   Ensure terminal recordings in `docs/assets/tapes/` remain evergreen (see skill `opnca-tapes`).
4. **Algorithmic independence**:
   Never share scientific algorithm implementations between `opnca-tensor-engine` and
   `opnca-reference-engine`.
5. **Result integrity**:
   Never silently blend model-assisted or imputed estimates into observed-only results.
   Ensure quality flags (`ModelAssistedEstimate`, `MultipleImputationEstimate`) are set.
6. **Documentation & Changelog**:
   Keep `CHANGELOG.md` updated following Keep a Changelog. Keep `CLAUDE.md` and `AGENTS.md`
   synchronized.

## Repo layout

Single monorepo:

```
opnca/
  CLAUDE.md          # Primary developer/agent guide for Claude Code (mirror of AGENTS.md)
  AGENTS.md          # Developer/agent guide for non-Claude agent tooling (mirror of CLAUDE.md)
  CHANGELOG.md       # Keep a Changelog formatted release history
  VERSION            # Semantic version string
  Cargo.lock         # Committed workspace lockfile
  README.md          # Project overview and quickstart
  docs/              # Authoritative specs and Just-the-docs documentation site
  crates/            # Workspace crates (see crates/README.md)
    opnca-types/           # Domain data models, batch inputs, results
    opnca-policy/          # Scientific policies and configuration
    opnca-backend-api/     # Backend contracts and APSO summary types
    opnca-backend-ndarray/ # ndarray f64 tensor primitives & fused kernels
    opnca-tensor-engine/   # Production whole-batch tensor operators
    opnca-reference-engine/# Independent profile-wise reference implementations
    opnca-metric-graph/    # Dependency DAG planning and plan hashing
    opnca-likelihood/      # Censored-likelihood fitting and multiple imputation
    opnca-io/              # CSV/YAML parsing, result gathering, output formatting
    opnca-validation/      # Analytical, differential, and comparator test suites
    opnca-application/     # Protocol-independent service shared by the CLI and MCP server
    opnca-evidence/        # Curated evidence corpus and retrieval (no engine dependencies)
    opnca-mcp/             # Optional stdio MCP server (feature `mcp` of opnca-cli)
    opnca-cli/             # Command-line application binary
    opnca-ml/              # Production NCA extensions (C-QTc, morphometry, etc.)
    opnca-ml-research/     # Feature-gated research experiments (negative results)
  bindings/r/        # extendr R package
  benches/           # Criterion benchmark targets (15 targets)
  validation/        # Layer 1 analytical, Layer 2 differential, Layer 3 PKNCA fixtures
  scripts/           # Validation and fixture generation scripts
```

## Setup

Standard Cargo workspace at repo root.

```bash
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```
