# opnca

**Tensor-Native Operator Noncompartmental Analysis (TNO-NCA)** — a Rust engine that
implements pharmacokinetic noncompartmental analysis (NCA) as a composition of
whole-batch tensor operators (scans, masked selections, reductions, gathers) over named
axes (subject, period, analyte, sampling time, imputation replicate), rather than as a
loop over individual concentration-time profiles.

The full design, scientific theory, execution architecture, and validation/benchmark
protocol live in [`docs/opnca_tensor_native_specification.md`](docs/opnca_tensor_native_specification.md).
[`CLAUDE.md`](CLAUDE.md) has the condensed working rules and current project status.

A rendered user guide lives in `docs/` as a Jekyll site (`docs/index.md` +
`docs/guide/*.md`), published via GitHub Pages' own "Deploy from a branch" build
(Settings → Pages → Source: Deploy from a branch → Branch: `main`, folder: `/docs`) —
deliberately not a GitHub Actions build, so no workflow file is needed or expected
here. `docs/Gemfile` pins the same `github-pages` gem GitHub's builder uses, for local
preview parity (`cd docs && bundle install && bundle exec jekyll serve`).

Status: The workspace contains independent tensor and profile-wise reference engines,
conventional BLQ/missingness, censored terminal likelihood, explicitly labeled occasion-lognormal
multiple imputation, clinical bioequivalence decision analysis (2x2, 2x4 with RSABE, parallel, Williams,
joint bivariate TOST, wild bootstrap-t, decision sensitivities), and multi-tiered outlier screening
(observation point rules, trajectory Mahalanobis distance, metric outliers, crossover deltas, LOTO leverage).
Both the CLI (`opnca calculate`, `opnca bioequivalence`, `opnca outliers`) and the R package
(`opnca()`, `opnca_bioequivalence()`, `screen_outliers()`) provide complete, no-recompilation access
to these features over a unified batch-level I/O boundary. An optional, Rust-only [`opnca-ml`](crates/opnca-ml/README.md)
research crate targets curve reconstruction. See [`AGENTS.md`](AGENTS.md) for the exact current
surface, validation gates, honest benchmark/simulation results, and Phase 10 scope.
