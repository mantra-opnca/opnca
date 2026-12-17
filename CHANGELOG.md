# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Garbled inline math on the documentation site. kramdown read pairs of `_` inside `$…$` as emphasis, which split the formula on the Steady State page ("Supplying τ") and on three lines of the tensor-native specification. It also dropped the backslash from `\{`/`\}`, so set braces vanished in Core Concepts and the information-geometry companion. The underscores are now escaped as `\_`, following the convention in the terminal-slope chapter, and the braces use `\lbrace`/`\rbrace`.
- Two Mermaid diagrams were shrunk to an illegible 23–39% of their width: the compartmental model grammar (FIM chapter) and the route identifiability chart (Exposure and PK). Each subgraph now stacks its nodes vertically, so both diagrams fit the content column at a readable size.

## [0.3.2] - 2026-12-14

### Added

- A root `CITATION.cff`, so GitHub shows a "Cite this repository" entry and Zenodo archives this release with a software DOI (#73). The concept DOI [10.5281/zenodo.25209795](https://doi.org/10.5281/zenodo.25209795) (all versions) and the v0.3.2 version DOI 10.5281/zenodo.25209796 are recorded in `CITATION.cff`, and `README.md` has a DOI badge and a Citation section. The R package (opnca-r) is unchanged by this release.

### Changed

- The documentation site no longer sends readers to the development specification or the research companions (#60). The home page "Technical background" section, the footer's "Formal Specification" link and the "Specifications & Theory" sidebar section are gone; the pages remain in the repository and at their URLs. Guide chapters 2, 4, 5, 8 and 14 no longer cite specification sections: the explanations stand on their own, and the censored-likelihood BLQ policy links to the BLQ and missing-data chapter.
- `README.md` points to the releases page instead of a hard-coded, outdated version number.
- The CI, release and Pages workflows run on GitHub-hosted runners (`ubuntu-24.04`, `macos-15`, `windows-2025`) and `actions/checkout`, instead of Blacksmith's runners and `useblacksmith/checkout`, now that the repository is public.
- `scripts/sync_r_crates.sh` ends with a reminder to regenerate opnca-r's `inst/AUTHORS` (the vendored crates' authors and licenses, which opnca-r's release build now checks against `Cargo.lock`) when a re-sync changes `bindings/r/src/rust/Cargo.lock`. `CLAUDE.md` and `AGENTS.md` describe the R package's CRAN packaging in place of the old "standalone R distribution is deferred" limitation (opnca-r#12).

### Fixed

- CI's clippy jobs (`clippy` and `mcp feature`) pass again on Rust 1.100, whose `needless_range_loop` lint flagged an index loop in `opnca-application`'s capability check and in the stratified outlier differential test. The test now also asserts that the stratified result has one entry per stratum before comparing them.
- CI's R jobs (`R and default-CLI isolation`, `R integration`) fetch opnca-r without the `OPNCA_R_TOKEN` secret, now that opnca-r is public, and no longer skip when the secret is missing.

## [0.3.1] - 2026-11-09

Core changes behind opnca-r#60 (ADaM-style tables that keep predose, BLQ, missing and excluded rows).

### Fixed

- Per-profile metadata no longer comes from an excluded row. `opnca_io::input::batch_from_columns_with_units` read dose, route, infusion duration and dosing interval from a profile's earliest row before applying the excluded mask, so an excluded predose row with a blank or invalid route or dose blocked a retained profile or supplied its dose. They are now read from the profile's first retained (non-excluded) row, in time order. As before, only that row is read: a profile whose rows state different values is still reported by the application's `inconsistent_metadata` check and the R app QC (both now judge retained rows only), not rejected by the batch builder, so existing analyses of such data are unchanged. A profile with no excluded rows is read exactly as before. A blank dose, infusion duration, interval, LLOQ or concentration on an *excluded* row is accepted by `read_csv` and the crossover reader instead of failing the file; the same blank on a retained row is still an error. The same rule applies to the application's `inconsistent_metadata` and route checks (`opnca-application::dataset`) and to subject, period, treatment and sequence in the crossover reader, so an excluded row cannot define a period.
- A profile whose every sampled cell is excluded is reported by both engines as `insufficient_data` with the `no_quantifiable_observation` flag on every metric (the flag existed but was never emitted), and is left out of the cohort-relative screens (`opnca outliers`, `opnca morphometry`, application outlier runs) through `BatchInput::without_fully_excluded_profiles`, so it neither fails them nor counts in a cohort denominator. Outlier screening also ignores non-finite metric values instead of panicking while sorting them.

### Added

- `opnca_io::input::batch_from_columns_resolved` and `ProfileResolution`, which report whether a profile was fully excluded and which row its metadata came from; `batch_from_columns_with_units` delegates to it.
- Observation states for FIM fitting in `opnca-ml`: `FimObservation`, `ObservationState` (quantified, BLQ, missing, excluded), `PredosePolicy` (omit by default, or error) and `FimAccounting`, with `FimProfile::from_observations`. Excluded and missing rows are dropped, retained predose rows are omitted and counted (never moved to t = 0 or fitted as postdose data), a BLQ row is kept as a censored observation at the profile LLOQ, and a BLQ row with no LLOQ is an error rather than an LLOQ/2 guess. `FimProfile` has a new optional `lloq` that replaces the configured LLOQ for that profile in the lognormal model, so profiles measured with different LLOQs can be fitted together; `None` keeps the previous behaviour. The physical model still requires nonnegative times and a positive dose.
- `opnca-cli` test `cli_excluded_rows` and unit tests for each of the above. The 31 pinned CLI parity goldens are unchanged.

### Changed

- The data-format guide and CLI reference describe the retained-row rule instead of "the first row".
- Not changed: the `opnca fim` CLI reader still takes the cohort's first positive dose and has no excluded, BLQ or missing columns; use the R interface for those.

## [0.3.0] - 2026-11-08

### Added

- R application: a Bioequivalence view for `opnca_bioequivalence()` (opnca-r#33), with a design builder that reads the study layout from the data and drafts a custom design. The core is unchanged. The view surfaced that the core returns a fixed TOST p-value of 0.01 for the parallel and 2x4 designs and for the reference engine on 2x2 (the decision uses the confidence interval and is unaffected); the app shows that value as not available.
- Group-aware outlier screening (issue #72; R interface: opnca-r#55). The cohort-relative outlier checks (Tier 1 point fences, Tier 2 trajectory shape, Tier 3 parameter fences, Tier 5 cohort-bias sensitivity) can be fitted within comparison groups instead of across the whole file: `opnca outliers --group-col` (repeatable), MCP `outliers.group_by` (columns declared in `mapping.groups`), and R `screen_outliers(group_by = )`. The tuple of group values defines the stratum, a missing value is its own stratum, and each flag, status and sensitivity row carries the stratum label and its profile count; profile identity stays the global `profile_id`/`profile_index`, so exclusion actions key to the same profile as in a pooled run. A stratum under 3 profiles is reported as not screened for trajectory shape (2 for cohort bias; also when a geometric-mean exposure is not positive), never pooled and never affecting other strata. Kinetic curvature and leave-one-timepoint-out sensitivity are within-profile and are not stratified; curvature keeps its raw-scale, dose-sensitive threshold (documented, not normalized). Crossover-delta screening is pooled-only and is refused together with grouping. New operators: `opnca_tensor_engine::outliers_stratified` (each stratum is one whole batch through the pooled operator, written back at global indices; no per-profile loop) and an independent `opnca_reference_engine::outliers_stratified`; `opnca_io::grouping::ProfileGroups::stratum_map`; `opnca_types::{StratumMap, StratumStatus, Stratified*Report}` and `BatchInput::select_profiles`. Grouped output adds `stratum`/`stratum_n_profiles` columns and a per-stratum status table (CSV, table and JSON), and `outliers.json` gains `group_by`, `comparison_strata` and per-stratum statuses; the grouped table header states that it counts flagged points and rule triggers separately. The plan digest binds `outliers.group_by`, so exports replay with the same grouping, and generated R code passes `group_by`. Selecting no grouping column leaves every output unchanged (the pooled `opnca outliers` table, csv and json are now pinned byte-for-byte by `cli_parity`).
- Caller-declared unit labels for direct calculations (issue #71; R interface: opnca-r#32). `opnca calculate`, `opnca tensors` and `opnca explain` accept `--concentration-unit`, `--time-unit` and `--dose-unit` (defaults `ng/mL`, `h`, `mg`), so data in another internally consistent unit system is no longer reported with the wrong label, which mattered most for clearance and volume. The labels are display and provenance metadata only: no UCUM, no inference from column names or values, no rescaling of any input, and one label per role per batch. A label is trimmed, must not be empty or contain control characters or newlines, and may be at most 64 characters; case and Unicode such as `µg/L` are kept, and nothing is canonicalised or checked for dimensional validity. An invalid label stops the command before any file is read and the error names the flag. The shared pieces are `opnca_types::{UnitSpecification::new, validate_unit_label}` and `opnca_io::input::batch_from_columns_with_units`, which `batch_from_columns` wraps with the defaults. Units are input metadata, not a scientific setting: they are not part of `AnalysisSettings`, so a label-only change alters `input_hash` (units already participated in it) but never an estimate or `plan_hash`. Derived units are composed from the three labels in every output (CSV, JSON, grouped summaries, tensor-snapshot manifest `metadata.units`); grouped summaries still keep rows with different labels apart. The application and MCP conversion contract (`Mapping.units`, `Units::CANONICAL`, `convert_units`) is unchanged.
- Grouping columns (issue #68; R interface: opnca-r#21). Any number of study groupings such as cohort, arm or dose can be selected as profile metadata, separate from the columns that identify a profile, and are carried into the results and grouped summaries. `opnca calculate --group-col COL` (repeatable) writes the values after `profile_id` in the CSV and as `group_columns` / per-profile `groups` in the JSON; `--group-summary <PATH>` writes descriptive statistics (`opnca-group-summary/v1`, CSV or JSON) by the full tuple of selected values. Each summary row is specific to one group, metric, estimand, imputation sensitivity variant and unit, so observed-only, model-assisted and multiple-imputation results are never pooled; only `ok` results with a finite value contribute, and `n_profiles`, `n_contributing` and the count of every other status are reported beside the statistics. A value that changes within a profile is an error; a blank or `NA` value is kept as its own missing group, with a note. `opnca tensors --group-col` records `profile_groups` in the manifest. The shared implementation is `opnca_io::grouping`.
- MCP and application service: `mapping.groups` declares grouping columns (validated per profile, with the new `missing_group_value` warning; written to the prepared files as `GROUP:<column>`). Because they are part of the mapping, they are bound by the mapping, dataset and plan digests, so runs, branches, bundles and offline replay use the same selection. Result rows carry `groups` separately from `identity`, the row filter accepts group values, `get_output` has the kind `groups` (full tuple or a `group_by` subset; undeclared columns are rejected), calculate runs write `group_summary.json` / `group_summary.csv` (compared on replay), comparisons add per-group deltas, the generated R script passes `group_by` and checks the grouped summary, ggplot2 spaghetti plots can be coloured by a declared group, and `methods.md` lists the grouping. The server instructions and prompts tell clients to use only declared grouping columns, never to infer a group from a profile id, and never to pool estimands or statuses.
- `docs/assets/data/grouped_sample.csv` (generated by `scripts/generate_grouped_sample.py`): twelve profiles with `COHORT`, `ARM` and `DOSE` columns.

### Changed

- The units of `C0`, `Tlag` and `AucPartial` (concentration, time and concentration times time) are no longer empty in `unit_for`; no engine computes these metrics yet, so no current output changes.
- `opnca_io::gather::gather_*_chunked` and `batch_from_columns_chunked` take an explicit `&UnitSpecification` argument (pass `&Default::default()` for `ng/mL`, `h`, `mg`); `opnca_application::execute::run_calculation_with_units` is the explicit-label form of `run_calculation`.
- The evidence claim `opnca.limit.csv-units-fixed` (revision 2) now states that the direct CSV labels default to `ng/mL`, `h` and `mg` and can be declared; it was rewritten rather than retired. Evidence bundle `2026.11.0` is immutable and still carries revision 1.
- Selecting no grouping column leaves every output unchanged (the 31 pinned CLI parity cases are byte-identical), and selecting one never changes an estimate, `plan_hash` or `input_hash`.

### Fixed

- Tier 2 trajectory screening in the `reference` engine now takes its flag cutoff as the linear-interpolated quantile of the cohort's Mahalanobis distances, the definition the tensor engine (and the reference engine's own Tier 1 IQR and Tier 3 fences) already used. It previously took a rounded order statistic, so the two engines agreed only when `(n - 1) * q` was an integer; at the default `--trajectory-quantile 0.90` and six profiles they disagreed. The tensor engine's output is unchanged, and so is the reference engine's wherever `(n - 1) * q` is an integer. The pinned `outliers_cohort_reference_csv` parity golden was re-blessed for this (one line: `cohort-03` is now flagged, as in the tensor engine). This is groundwork for group-aware outlier screening (issue #72), where small strata make the difference routine.

## [0.2.0] - 2026-11-03

### Added

- MCP server for evidence-grounded, auditable NCA workflows (issue #66). `opnca mcp` (Cargo feature `mcp`, enabled in release binaries) and the companion `opnca-mcp` binary serve the Model Context Protocol over stdio (rmcp 3.8.0; protocol revisions 2026-07-28 and 2025-11-25) with 24 typed tools, `opnca://` resources and five prompts, inside one approved workspace directory. The workflow covers immutable CSV import, inspection with stable issue codes and original row numbers, declarative preparation with row lineage (declared units with explicit conversion to ng/mL, h and mg; composite study/subject/period/analyte/occasion identity; documented exclusions), frozen plans with the origin of every setting, review requests, durable runs in worker processes (idempotency keys, real cancellation, restart recovery), diagnostics from the run's own engine, diagnostic-only outlier screening, labelled sensitivity branches with paired comparisons (including the BE evaluable-subject set), run bundles with offline replay verification, reproducing R scripts, ggplot2 recipes and an R API reference. The server contains no language model; every value keeps its status, flags, estimand and provenance. Design decisions: `docs/decisions/0001-mcp-adapter.md`; guide: `docs/guide/19_mcp_server.md`.
- New crates: `opnca-application` (the protocol-independent service shared by the CLI and the MCP server: settings registry and resolver, capability matrix, datasets, plans, reviews, runs, diagnostics, scenarios, export/verify, R code), `opnca-evidence` (a curated, versioned evidence corpus with applicability-filtered, abstaining retrieval; 36 implementation facts verified against the code by tests and 18 ICH M13A / M10 claims, reviewed and published as evidence bundle 2026.11.0, applying to ICH, EU and US contexts) and `opnca-mcp`. None of them is used by the R package, and the default CLI build has no MCP or async-runtime dependencies (`scripts/check_r_isolation.sh`, CI job `isolation`).
- `opnca review approve|reject|status` (interactive terminal only; decisions bind plan, dataset, settings, evidence and build and record `identity_verified: false`), `opnca evidence list|review|publish|verify`, and `opnca run verify <bundle>`.
- TOML config `schema_version = 2`: strict, the same defaults as the CLI and the MCP server, with `[engine] exposure` and `[blq] analysis`.
- Reference engine: `terminal::evaluate_terminal_candidates` (every candidate with the rules it failed; `select_terminal` is its selected entry, so selection is unchanged) and `ReferenceEngine::terminal_candidate_evaluations`. Tensor engine: `TerminalMetricsBatch::anchor_time`, the time origin of `intercept`.
- `opnca explain --format json` and calculate's BLQ, missingness, integration and terminal options for `explain`.
- Opt-in agent evaluation of the MCP server, `evals/mcp/`. It covers 15 scenarios, from basic NCA to bioequivalence under pressure to exclude a subject, plus R and ggplot2 tasks and declining to quote an unverifiable source. Three arms run in Docker: the MCP server, the CLI and R package without it, and no opnca. Truth comes from the reference engine or closed forms. Graders are deterministic, and validity gates check each trial's tools, MCP servers, plugins and model. Opus 5.x models are refused. `selfcheck.py` solves every scenario from its prompt without opnca. Not run in CI. First run (2026-11-03, `claude-sonnet-5`, 3 trials): 45/45 passed with the MCP server, 44/45 with the CLI and R package, 43/45 without opnca; every failure came from code the agent wrote itself (`validation/reports/mcp_agent_eval.md`).
- CI jobs `mcp` (three operating systems), `isolation` and `r-integration` (syncs the current crates into the R package, installs it, and runs every generated R script and ggplot2 recipe). Release archives include `THIRD_PARTY_LICENSES.txt`.

### Changed

- Breaking: `calculate` and `tensors` resolve settings through one shared resolver. With `--config`, a CLI flag that contradicts the config is now an error (it was silently ignored), a flag that repeats it prints a note, and a flag that would have no effect (for example a censored option on a conventional analysis) is an error. Unknown TOML keys are errors in both schema versions. Results of every invocation that still runs are byte-identical to before (31 pinned parity cases); TOML v1 keeps its own defaults and prints a `note:` about them and about inert keys.
- `opnca explain` now prepares the profile exactly as `calculate` does, shows the tensor engine's production selection and whether the reference candidate table agrees, and gives each candidate the rule it failed; the previous output labelled every non-selected candidate "eligible".

### Fixed

- The Linux release binary required glibc 2.39 or newer, because it was built on Ubuntu 24.04, and failed on older systems with missing `GLIBC_2.3x` symbols. It is now a static musl build (`x86_64-unknown-linux-musl`) and runs on any x86_64 Linux. The asset name `opnca_<version>_linux_amd64.tar.gz` is unchanged.
- The `[engine]` section of a TOML config (`name`, `reference_terminal`) was parsed and then ignored; `calculate` always used the CLI flags. It is now honoured, so a config with `name = "reference"` runs the reference engine.

### Added

- `input_hash` in metric provenance (`opnca_types::MetricProvenance`, JSON `provenance` object): the SHA-256 of the input batch before any policy is applied (`opnca_metric_graph::compute_input_hash`). The CSV output gains the trailing columns `plan_hash` and `input_hash`; `plan_hash` was previously present in the JSON output only. Values in structural padding cells are hashed as zero, so the CLI and R interface agree on the same data. `plan_hash` still covers the calculation specification only and is unchanged.
- `--exposure-engine blocked` (`opnca_policy::ExposureStrategy::Blocked`, R interface `exposure_engine = "blocked"`): the fused exposure kernel run on the blocked `[N/8, T, 8]` layout that was previously exercised only by the `layout_simd` benchmark. New `FusedNcaKernels::exposure_metrics_blocked` (default: the profile-major kernel; `NdarrayBackend` packs, runs `exposure_metrics_blocked_aosoa`, and returns profile order) and `TensorEngine::compute_exposure_metrics_blocked`. Results equal those of `fused` to rounding; property tests in `opnca-validation/tests/exposure_blocked_layout.rs` and a CLI test pin it. Rejected with `--engine reference` and with the censored and multiple-imputation modes, as `apso` is (issue #63, R interface: opnca-r#19).

### Fixed

- `reproducibility/bundle_manifest.json` carried the checksums of five `validation/ml/public_datasets` outputs from before the IV-bolus fix (e543001), so `opnca bundle --verify` failed; the manifest is regenerated and verifies 126 of 126 fixtures.
- Speed-claims audit (#65). The `simulation_resident` benchmark compared a scalar loop with an inline trapezoid (labelled "tensor-resident") with a baseline that built a full `BatchInput` for every profile; the 3.4-4.8x quoted for it measured that construction, not tensor versus profile-wise execution, and is withdrawn. It now times three pipelines whose results are asserted equal before timing: `run_inline_loop_pipeline` (the former `run_tensor_resident_simulation_pipeline`, kept as a deprecated alias), `run_whole_batch_engine_pipeline` (one tensor-engine call per design), and `run_profile_wise_unrolled_pipeline` (labelled as construction overhead). Module documentation no longer mentions accelerators or host-loop-free execution. The analytical-versus-finite-difference gradient ratios (`simulation_resident`, `sampling_design`) and the tridiagonal-versus-dense ratios (`information_geometry`) are algorithm effects, not tensor effects, and are labelled so in `validation/reports/benchmarks.md` and the information-geometry report; the finite-difference arm of `sampling_design` now asserts gradient agreement with the analytical gradient, and `information_geometry` also times a dense elimination solve. The trajectory-Mahalanobis comparison against the profile-wise reference is withdrawn (the reference recomputes leave-one-time-point-out areas by brute force, so it is an oracle and not a timing baseline) and `statistical_tensor` times only the tensor implementation there. The reference engine's crossover and outlier code looked up each subject's profiles with a scan over all profiles (quadratic in subjects) and now uses a lookup built once; with it the tensor crossover projection is 2.2 times slower than the profile loop at 1,024 subjects, not 1.27-1.70 times faster (re-run on a cloud virtual machine; `validation/reports/benchmarks.md`). Wording that read as an unqualified speed claim (R `DESCRIPTION`, the blocked-layout comment in `opnca-backend-ndarray`, the Flex and refit-complexity statements in `CLAUDE.md`/`AGENTS.md`) was corrected.
- The `layout_simd` benchmark timed different work in different layouts: the profile-major and time-major `kernel_only` conditions included the terminal-slope candidate selection, the blocked one did not, so the blocked-over-profile-major ratio (about 0.4 to 0.5) was not a layout effect. Every layout now has an `exposure_only` condition doing the same work (and the `exposure_terminal` conditions are named as what they time); on a local check the blocked layout runs at the speed of the profile-major layout and the time-major layout is slower (issue #64).

### Changed

- `execute_tensor_plan` passes the exposure metrics it has computed (fused or blocked) to the terminal-slope selection (`TensorEngine::compute_terminal_metrics_with_exposure`) instead of computing them a second time; results are unchanged.

### Fixed

- `opnca calculate` listed profile ids with a linear scan per input row, so the listing cost grew with the square of the number of profiles (about 17 of 18 s for 50,200 profiles of 11 samples); ids are now collected in first-seen order in linear time. Output is unchanged. Engine timings are unaffected, since the benchmark harnesses do not pass through this code (issue #62, R interface: opnca-r#18).
- IV-bolus profiles whose first sample is after the dose time (no `t = 0` row) silently started integration at the first sample and returned `status = ok` with no flag, so `AUClast`, `AUMClast`, `AUCinf`, `%AUCextrap`, `CL`, `Vz`, `Vss` and `MRT` were biased (area low, clearance and volumes high; on the six base-R `Indometh` profiles `AUClast` was 18-31% below NonCompart's). The area from the dose time to the first sample is now added by default from a log-linear `C0` back-extrapolated from the first two samples (`C1 > C2 > 0`), in both engines, in the fused, eager and APSO tensor exposure paths, and in the BE/outlier exposure path including its sensitivity/LOTO derivatives (chain rule through `C0`). Affected metrics carry the new `C0BackExtrapolated` flag; when the area cannot be added (`--iv-bolus-c0 none`, or `C0` not estimable) they carry `LeadingAreaMissing` and `calculate` prints a warning naming the profiles. `Cmax`/`Tmax`/`Clast` and the terminal fit never use the extrapolated `C0`. **Results change for IV-bolus profiles without a dose-time sample; all other profiles and routes are unchanged**, and `--iv-bolus-c0 none` restores the previous numbers (now flagged). Canonical plan hashes, `reproducibility/bundle_manifest.json` and the `indometh/` and `cefamandole/` pinned NCA outputs were regenerated. Closed-form fixtures `validation/analytical/iv_bolus_no_t0*.json` and differential/sensitivity tests in `opnca-validation/tests/leading_area_iv_bolus.rs` pin it (issue #58, R interface: opnca-r#15).
- `--integration log-down` (R `integration = "log-down"`, TOML `[integration] method`) was silently identical to `linear-up-log-down` for `AUClast`, `AUMClast`, `AUCinf`, dose-normalised AUC, urine renal clearance and every BE/outlier analysis: the fused exposure output carried only a linear and a linear-up/log-down variant, and every consumer mapped `Linear => linear, _ => hybrid`. It is now a distinct rule (log on every positive, unequal segment, rising ones included) end to end, in both engines and in the APSO streaming/segment-tree path. **Results under `log-down` change; `linear` and `linear-up-log-down` are unchanged.** Both engines used to agree on the alias, so the differential tests could not see it; new tests pin `log-down` against closed-form exponential segments, against `linear` and `linear-up-log-down` on rising profiles, and across tensor, reference, time-major, blocked and APSO kernels (issue #57).
- `opnca explain` hard-coded `IntegrationMethod::LogDown` as a stand-in for the default rule; it now states `LinearUpLogDown` explicitly, so its output is unchanged.

### Added

- `IvBolusC0Policy { BackExtrapolate (default), None }` as `IntegrationPolicy::iv_bolus_c0` (CLI `--iv-bolus-c0` on `calculate`, `bioequivalence` and `outliers`; TOML `[integration] iv_bolus_c0`), `QualityFlag::{C0BackExtrapolated, LeadingAreaMissing}` (`c0_back_extrapolated`, `leading_area_missing` in output), `LeadingAreaStatus`, and `leading_area_status` on both engines. **Breaking (Rust API):** `IntegrationPolicy` gains a field and `QualityFlag` two variants. Spec §5.8.
- `ExposureMetricsBatch::{auc_last_log, aumc_last_log}` and `ExposureMetricsTensorSet` / `ApsoExposureSummary::{auc_log, aumc_log}` (and the reference engine's `ExposureMetrics::{auc_last_log, aumc_last_log}`), with `auc_last_for` / `aumc_last_for` selectors over all three rules on both engines' exposure types. **Breaking (Rust API):** the new public fields extend those structs.
- `SegmentRule::LogDown` in `opnca_tensor_engine::auc_sensitivity` and `opnca_ml::log_down_auc_sensitivity` (also dispatched by `exposure_sensitivity`), so BE decision sensitivity, outlier derivatives and LOTO deltas differentiate the pure rule, rising segments included.
- User guide section "Pure Log-Down Rule" documenting the rule and that it has no PKNCA/WinNonlin comparator.
- `opnca_io::input::realistic_batch(n_profiles, n_time, seed)`: a deterministic batch of noisy oral-dose profiles (one-compartment model with between-profile variability, log-normal error, a 24 h grid with jittered actual times, about 3% missing samples and a few terminal-tail BLQ samples). `synthetic_batch` is unchanged.
- Shared agreement checks in `benches/common.rs`. The `auc` (exposure groups), `terminal`, `layout_simd`, `exposure_apso`, and `associative` (segment-tree update) harnesses now compare the implementations on every batch before timing, fail on a scaled difference above 1e-9, and print one `AGREEMENT` line per batch into the Criterion log (issue #59).

### Changed

- Repository, documentation-site, submodule and issue links now point at the `mantra-opnca` organization instead of the personal `jprybylski` account (`.gitmodules`, `docs/_config.yml`, footer, guide chapters, `CLAUDE.md` / `AGENTS.md`, `scripts/sync_r_crates.sh`).
- User guide prose rewritten to the maintainers' documentation style: no em dashes, contractions or emphasis bold, fuller explanatory sentences, and no development-history wording. Unqualified speed claims, benchmark ratios and implementation file paths were removed from chapters 3, 5, 9, 12, 14 and 16; chapter 15 and 17 validation notes were reduced to a single pointer each. Section headings in chapter 15 ("3.1 `ratio`", "3.2 `kinetics`") and chapter 5 ("Cumulative-Reuse Integration") lost their dash or "Fast" wording, so their anchors changed.
- Supersedes the 0.1.4 note that `LogDown` follows the linear/hybrid mapping and that a separate pure-log rule is not provided.
- The `auc` exposure groups, `terminal`, `layout_simd`, `exposure_apso`, and `associative` harnesses, and the `terminal_memory` test, now run on `realistic_batch` instead of the noiseless monoexponential declines of `synthetic_batch`, which took the logarithmic branch on every segment and fitted every terminal suffix almost perfectly (issue #59). `layout_simd` derives its usable and barrier masks from the batch instead of treating every sample as usable. Timings from earlier releases are not comparable.

## [0.1.4] - 2026-10-12

### Fixed

- Bioequivalence and outlier screening integrated `AUClast` with a hard-coded linear trapezoid, ignoring the exposure kernel and `IntegrationPolicy`, so they analysed a different exposure than `calculate` reports under the default linear-up/log-down rule (on the shipped `be_2x2_sample.csv` the `auclast` GMR was 0.966567 instead of 0.966104). Per-profile `Cmax`/`Tmax`/`Clast`/`AUClast` for BE (`evaluate_bioequivalence`, the custom-crossover and joint tests, the wild bootstrap, decision sensitivity) and for outlier screening (trajectory LOTO swing, crossover-delta screen, metric sensitivity/LOTO, cohort mean sensitivity) now come from `TensorEngine::profile_metric_values` / `ReferenceEngine::profile_metric_values`: conventional BLQ/missingness handling followed by each engine's own exposure integration, with `bridge_missing` derived from the missingness policy exactly as plan execution does. Both engines were affected, so the tensor-vs-reference differential tests could not detect it; new tests compare against plan execution (`calculate`) under every integration method (issue #56).
- `opnca outliers` in crossover mode silently dropped `--lloq-col/--blq-col/--missing-col/--excluded-col`: the crossover CSV readers (`read_crossover_batch`, `read_custom_crossover_batch`) now read those columns and `--infusion-duration`.
- Decision sensitivity used the padded `t-1`/`t+1` neighbours (wrong next to unusable cells), a hard-coded `1.71` critical value and 2x2 weights for every design. It now differentiates the actual integration rule between neighbouring usable points (including log segments), uses the Student-t critical value at `criteria.alpha`, and returns an error for non-2x2 designs.
- `aucinf_obs` (BE) and `aucinf_obs`/`lambda_z` (outlier metrics) silently returned `AUClast`; they are now rejected with an explicit error.

### Changed

- **Breaking (Rust API):** `evaluate_bioequivalence`, `evaluate_custom_crossover_bioequivalence`, `evaluate_joint_bioequivalence`, `wild_bootstrap_bioequivalence`, `compute_decision_sensitivity` (now also takes `criteria`), `detect_trajectory_outliers`, `screen_crossover_delta_outliers`, `compute_metric_sensitivity_and_loto` and `compute_cohort_mean_sensitivity`, and their `_reference` counterparts, take the engine first and an `&ExposureSpec` last. `ExposureSpec` (`opnca-policy`) bundles the integration rule with the BLQ and missingness policies (defaults match `calculate`); `opnca_policy::effective_integration` is the one definition of the `bridge_missing` derivation shared with plan execution.
- **Numbers change under the default policy** for BE and outlier AUC-based results (linear-up/log-down instead of linear). Pass `--integration linear` (CLI) to reproduce the previous values.
- `d_ci_width_d_conc` in the decision-sensitivity report is now the exact derivative of the ratio-scale CI width (`ci_upper - ci_lower`), including the dependence of the standard error on each concentration, instead of an approximation with a fixed critical value.
- `LogDown` follows the same linear/hybrid mapping every other `AUClast` consumer uses (`ExposureMetricsBatch::auc_last_for`), so BE equals `calculate` by construction; a separate pure-log rule is not provided.

### Documentation

- State throughout that opnca is a research tool, not validated for clinical, diagnostic or regulatory use, and that verifying its results for a given application is the user's responsibility: new "Intended use" sections in the README and user-guide home, a callout on the guide index, getting-started, CLI and R chapters, and a notice at the end of `opnca --help` (issue #45).

### Added

- `opnca bioequivalence` and `opnca outliers` accept `--integration`, `--blq-predose/--blq-postdose/--blq-terminal` and `--missing-policy` (multiple imputation is rejected: it is a model-assisted estimand), with `calculate`'s defaults. `opnca bioequivalence` also accepts `--lloq-col/--blq-col/--missing-col/--excluded-col`.
- `TensorEngine::auc_last_sensitivity` (`opnca_tensor_engine::auc_sensitivity`): whole-batch `∂AUClast/∂C` and leave-one-timepoint-out deltas for the linear and linear-up/log-down rules, barrier-aware, validated against finite differences, the Euler identity and brute-force exclusion.

## [0.1.3] - 2026-10-02

### Fixed

- Route parse errors now name the offending profile and the real data row (previously always row 0), say when a blank route is the problem, and list every accepted spelling; accepted values are documented in the data-formats guide (issue #53).
- One route parser everywhere: `opnca fim` and the SDTM EX loader no longer use substring matching or silently default an unrecognised, blank or missing route to oral/extravascular; they use `opnca_io::input::parse_route` and error instead (issue #54). `opnca fim` without a route in the data or `--route` is now an error.
- Dose-normalised metrics (`cmax_dn`, `auclast_dn`) now report a per-dose unit (e.g. `ng/mL/mg`, `ng/mL*h/mg`) built from the batch's dose unit instead of the plain concentration/AUC unit (issue #52).
- R `opnca_fim(target_model = ...)`: a value that matches no candidate is now an error instead of silently falling back to a default structure, and any `ranked_candidates$structure` string (e.g. `"2-Comp Oral / 2-stage transit"`, `"1-Comp Oral / saturable absorption"`) now selects exactly that structure (issue #49).

### Changed

- `scripts/sync_r_crates.sh` now records `bindings/r/src/rust/UPSTREAM` (version and commit), aligns the vendored Cargo manifests/lockfile through opnca-r's `check-crate-versions.sh --fix`, and no longer copies or deletes the version-consistency tests that differ between the monorepo and the vendored tree.

### Added

- `opnca tensors` and a versioned, engine-independent `AnalysisTensorSnapshot` (`opnca-types`, schema `opnca-analysis-tensors/v1`) expose the aligned `[profile, time]` batch as data: concentration, actual time, optional nominal time / LLOQ, and the `structural`, `observed`, `blq`, `missing`, `excluded` masks, with explicit axes, coordinates, units, layout and policies. `--stage input|prepared|both` keeps the as-parsed state separate from the post-policy state, which adds the effective `usable`, `barrier` and `blq_substituted` masks; `--fields` selects what is copied. Output is an uncompressed `.npz` (`f64`/`bool`, no pickled arrays) plus a `<stem>.manifest.json` sidecar. Tensor and reference engines (`TensorEngine::prepared_snapshot`, `ReferenceEngine::prepared_snapshot`, implemented independently) export identical prepared snapshots. Conventional data only: censored-likelihood and multiple-imputation configurations are rejected. The stage/selection/engine assembly is `opnca_io::tensors::snapshots_for`, shared by the CLI and the R binding. See user guide chapter 18 (issue #55).
- Per-row dosing interval (tau) input: `RawColumns.interval` / `CsvColumns.interval` populate `BatchMetadata.interval_bounds` (first row per profile), and `opnca calculate` gains `--interval-col <NAME>` and `--tau <HOURS>` (mutually exclusive), so AUCtau, Cavg,ss, fluctuation, swing, peak/trough ratio and Racc are computable from CSV input. No config schema change (issue #51).
- R `opnca_fim(mode = "profile", top_k = k)` returns long-format `fitted_curves` and `candidate_parameters` for the top-`k` ranked candidates so models can be compared visually (issue #50).

## [0.1.2] - 2026-09-30

### Fixed

- Interior observations flagged `excluded` no longer drop the adjacent interval from `AUC_last`/`AUC_inf`/`AUMC`: under the default `exclude-and-bridge` missingness policy they now bridge like `missing` cells (and like a deleted row); `exclude-no-bridge` still treats them as barriers, and structural padding is a barrier under both. Applied to the tensor and reference engines and the APSO path; bridged/unbridged gap provenance follows (issue #48).
- Fixed workspace package version desynchronization where `opnca --version` reported `0.1.0` despite `VERSION` being `0.1.1` (issue #47).
- Added pre-build version synchronization step (`scripts/sync_version.sh`) in release workflow (`.github/workflows/release.yml`) so binaries built by CI always match `VERSION`.
- Enhanced release workflow (`.github/workflows/release.yml`) to trigger on all pushes/merges to `main`: when `VERSION` is new, it creates a new tag and release; when `VERSION` is unchanged, it advances the tag to the new commit, rebuilds binaries, and updates release assets.
- Added automated CI check and integration test `version_consistency` verifying `VERSION` matches `Cargo.toml`'s `[workspace.package]`.
- Updated version references and command outputs in `README.md` and `docs/guide/01_getting_started.md`.

## [0.1.1] - 2026-09-23

### Changed

- **Linear-segment AUMC now defaults to the trapezoid on the sampled `(t, t·C)`
  points** (`IntegrationPolicy.aumc_linear_rule = trapezoid-on-moment`; CLI
  `--aumc-linear-rule`, TOML `[integration] aumc_linear_rule`, R
  `aumc_linear_rule`), the Phoenix WinNonlin / PKNCA convention. Every prior
  release used the exact integral of `t·C(t)` for a linearly interpolated `C`,
  which differs by `dt²·(C₂−C₁)/6` per linear segment — so `aumclast`,
  `aumcinf_obs/pred`, `mrt_inf`, `mrt_system`, and `vss` change on any profile
  with a non-constant linearly-integrated segment (every rising segment under
  the default `linear-up-log-down`). The previous formula remains available as
  `exact-piecewise-linear`. Log-integrated segments are unaffected. New PKNCA
  comparator fixtures (`validation/pknca-fixtures/aumc_*.json`) pin
  AUMC/MRT/Vss against PKNCA for the first time. Execution-plan hashes (and
  therefore `reproducibility/bundle_manifest.json`) change because the plan
  now records the rule. The pinned observed-only NCA outputs under
  `validation/ml/public_datasets/*/` were regenerated (only `aumclast` rows
  changed).

### Fixed

- `opnca-ml::differentiable::exposure::log_aumc_derivatives` (the log-down AUMC
  Jacobian) subtracted its second term instead of adding it and used `C₁` in
  place of `C₂` in two partials; the linear-segment Jacobians now take the same
  `aumc_linear_rule` as the engine. Both are pinned by finite differences
  against the production `TensorEngine` value.
- `opnca validate --fixtures` now requests the union of every profile's expected
  metrics, not just the first profile's, so route-gated metrics can be pinned on
  a subset of a fixture's profiles.

## [0.1.0] - 2026-09-04

Initial release.

### Added

- A tensor-native noncompartmental analysis (NCA) engine expressing whole-batch
  computation over concentration, actual sampling time, observation-state masks,
  and dose/route/interval metadata, paired with an independently implemented
  profile-wise reference engine for differential validation.
- Exposure and extrema metrics, partial intervals, terminal-slope selection and
  extrapolation, clearance, volume, steady-state, and urine metrics.
- Explicit scientific policies for BLQ observations, missing samples, censored
  terminal likelihoods, and multiple imputation.
- Bioequivalence analysis for built-in and custom crossover designs, relative
  bioavailability summaries, and outlier/sensitivity diagnostics, including
  log-scale screening and design-independent bias sensitivity.
- Cohort morphometry: information-geometric structural screening, robust initial
  parameter estimates, and shape-space (SRVF) trajectory analysis.
- Regulatory research modules: concentration-QTc (C-QTc) modeling and diagnostics,
  dose-proportionality assessment (power model, Hummel criteria, lack-of-fit),
  and metabolite/unbound PK analysis (MIST screening, free-fraction propagation).
- A command-line interface (`opnca`) and an R package over the same batch-level
  Rust core.
- A separate, feature-gated `opnca-ml-research` crate preserving Burn/Flex-based
  neural-reconstruction and tensor-backend experiments as documented negative
  results (issues #18/#19); excluded from the default build graph.
