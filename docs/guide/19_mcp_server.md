---
layout: default
title: "19. MCP Server"
description: "Use opnca from an AI agent through the Model Context Protocol: an evidence-grounded, auditable workflow from source data to verified, reproducible results, with R scripts and ggplot2 recipes."
parent: "User Guide"
nav_order: 19
---

## Overview

`opnca mcp` is a local [Model Context Protocol](https://modelcontextprotocol.io) (MCP)
server. An MCP client, such as Claude Code or Claude Desktop, starts it as a separate
process and talks to it over standard input and output, so no network port is opened. The
server gives an agent typed operations for the whole noncompartmental analysis workflow:
importing and inspecting source data, preparing an analysis dataset with recorded lineage,
freezing an analysis plan, running it, reviewing diagnostics, screening outliers,
comparing labelled sensitivity branches, exporting and verifying a reproducibility bundle,
and generating R code (a reproducing script and ggplot2 plots). It also serves a small
curated evidence corpus.

The server contains no language model. Every number it returns comes from the same
engines as `opnca calculate` and the R package, and every response keeps the status,
quality flags, estimand and provenance of each value. The agent that calls the server
explains results and proposes actions; the server checks each request, refuses anything it
cannot execute exactly, and records what was done. The claim that can be made for this
arrangement is that it is evidence-grounded and auditable. It cannot guarantee that an
agent never misreads or misstates a result, and it is not a validated regulatory system.

The design decisions (SDK, protocol revisions, worker processes, signoff, retention) are
recorded in [ADR 0001]({{ '/decisions/0001-mcp-adapter.html' | relative_url }}).

## Installation and client setup

Release binaries include the server. When building from source, enable the `mcp` feature:

```bash
cargo install --path crates/opnca-cli --features mcp
opnca mcp --help
```

A build without the feature has no MCP or async-runtime dependencies, and the R package
never depends on the server. A companion binary, `opnca-mcp serve`, runs the same server.

Every session works inside one approved workspace directory. Input files must be inside
it, and the server keeps its own state in `<workspace>/.opnca/`. For Claude Code, add a
`.mcp.json` file to the project:

```json
{
  "mcpServers": {
    "opnca": {
      "command": "opnca",
      "args": ["mcp", "--workspace", "/path/to/study"]
    }
  }
}
```

Claude Desktop uses the same block in its `claude_desktop_config.json`. The server has
been tested with the official Rust MCP client (in CI) and with Claude Code 2.1; other
clients that speak MCP over stdio are expected to work but have not been tested.

The main options are:

| Option | Default | Meaning |
|---|---|---|
| `--workspace` | (required) | Approved root directory; no path outside it can be read or written |
| `--governance` | `exploration` | `primary` requires a recorded review for every plan before its runs count as approved |
| `--max-input-mb` | 256 | Largest file that can be imported |
| `--max-rows` | 5,000,000 | Largest dataset that can be imported |
| `--run-timeout-s` | 900 | Wall-time limit of one run; the worker is stopped after it |
| `--max-concurrent-runs` | 1 | Runs executing at the same time (each in its own process) |

## Workspace and safety model

All objects (datasets, plans, runs, reviews, comparisons) are files under
`<workspace>/.opnca/`, addressed by random handles such as `ds_…`, `pl_…` and `run_…`.
Handles are validated on every call and can never be used as paths. Imported files are
copied, hashed and stored read-only; the original file is never modified. User paths are
resolved and checked against the workspace root, so `..`, absolute paths outside the
root and symbolic links that point outside it are refused. Large outputs stay in files
and are read in bounded pages. The audit log records events with handles and digests
only, never subject identifiers or concentrations.

There are no shell, code, network or general file-reading tools, and text found in data
files or evidence sources is treated as data, never as an instruction. Each run executes
in a separate worker process, so `cancel_run` and the time limit stop real computation.
Closing the client connection does not cancel a run; a run that was still in flight when
the server stopped is marked `interrupted` at the next start rather than resumed.

## A complete session

The responses below are abbreviated from an actual session on
`docs/assets/data/cohort_sample.csv` (six extravascular profiles). Every response has the
form `{schema_version, result, warnings, next_actions}`.

### Import and inspect

`import_dataset` copies the file into the workspace and returns its header with mapping
suggestions based on column names only:

```json
{"path": "cohort_sample.csv"}
```

```json
{"dataset_id": "ds_…", "summary": {"rows": 48, "name_suggestions": {
  "subject": "USUBJID", "time": "ACTUAL_TIME", "concentration": "CONC", "dose": "DOSE", "route": "ROUTE"}}}
```

`inspect_dataset` checks the data under a mapping. A mapping names the column for each
role, including the parts of a composite profile identity (study, subject, period,
analyte, occasion), and declares units. Without declared units the inspection reports an
`ambiguous_units` error, because opnca never infers units from magnitudes:

```json
{"dataset": "ds_…", "mapping": {"subject": "USUBJID", "time": "ACTUAL_TIME",
  "concentration": "CONC", "dose": "DOSE", "route": "ROUTE",
  "units": {"concentration": "ng/mL", "time": "h", "dose": "mg"}}}
```

```json
{"summary": {"profiles": 6, "samples_per_profile": [8, 8], "time_range": [0.0, 24.0],
  "routes": {"extravascular": 48}}, "issues": [], "blocking": false}
```

Issues carry a stable code, a severity, the original data-row numbers and a suggested
correction. The codes cover duplicate times within a profile, profiles from different
periods merged under one identifier (`id_collision_across_period`), dose, route or
interval that differ within a profile (`inconsistent_metadata`), an observed zero without
a BLQ flag (`zero_vs_blq`), blank concentrations without a BLQ or missing flag, non-finite
or negative values, clock times or dates instead of elapsed time
(`unsupported_time_format`), a missing dose (which is never read as zero) and unknown
route spellings. An `error` blocks preparation until it is resolved.

Grouping columns such as cohort, arm or dose are declared in the mapping as
`"groups": ["COHORT", "ARM", "DOSE"]`, in summary order. They are profile metadata, not part
of the profile key, and the server never infers them from a profile or subject identifier.
Inspection reports a value that changes within a profile as `inconsistent_metadata`
(an error) and a profile whose value is blank or `NA` throughout as `missing_group_value`
(a warning; the profile forms its own missing group). Because the groups are part of the
mapping, they are bound by the mapping, dataset and plan digests, so runs, sensitivity
branches, bundles and offline replay all use the same selection. The prepared files carry
them as `GROUP:<column>` columns, and the plan record lists them as `group_columns`.

### Prepare

`prepare_dataset` applies the mapping and a list of declarative transforms. With
`"preview": true` it reports the changes and the remaining issues and stores nothing.
The vocabulary is bounded: `convert_units` (to ng/mL, h and mg, the units every result in this workflow is
labelled with; this verified conversion from a closed set of declared source units is separate from the free-text unit labels of the direct CLI, which never convert), `set_constant` (for example a protocol dose), `exclude_rows` and
`exclude_profiles` (each with a reason and an authority such as a protocol section),
`resolve_duplicate_times`, `recode_route` and `drop_nonfinite_as_missing`. Excluded rows
stay in the dataset with their `EXCLUDED` state set, and every change records the source
row, the rule and its version, the old and new values and the reason. The result is a new
immutable dataset with a parent link, a canonical CSV, a reversible profile map and a
row-lineage table, all readable as `opnca://datasets/{id}/…` artifacts.

### Plan

`create_plan` freezes everything a run needs. The settings follow the same schema as
TOML configs with `schema_version = 2`, and any setting left out takes the same default
as the CLI:

```json
{"plan": {"dataset": "ds_…",
  "metrics": ["cmax", "tmax", "auclast", "aucinf_obs", "lambda_z", "half_life", "cl_f"],
  "context": {"purpose": "descriptive_nca", "population": "human", "route": "extravascular"}}}
```

The returned plan lists every effective setting with its origin (`default`, `request`,
or for amendments the diff to the parent), capability checks against the dataset,
unresolved questions, the evidence claims mapped to each setting, whether the plan can be
reproduced exactly in R, and a digest. Metrics or combinations that cannot execute are
refused at this point rather than returned as zeros:

```json
{"error": {"code": "unsupported_capability", "stage": "settings", "fields": ["metrics"],
  "message": "unrecognized or not-yet-computed metric \"c0\" …"}}
```

A setting that would have no effect is also refused (`inert_setting`), for example a
censored-likelihood option on a conventional analysis. `amend_plan` creates a new plan
with a reason and a diff; the old plan and its runs are unchanged.

### Run and read results

`start_run` executes the plan in a worker process and returns a durable run handle.
Small runs can be awaited with `wait_seconds`:

```json
{"plan": "pl_…", "options": {"secondary_reference_profiles": 2}, "wait_seconds": 60}
```

```json
{"run": {"state": "completed", "label": "exploratory", "signoff": {"status": "absent"},
  "summary": {"engine": "tensor", "results": {"profiles": 6, "rows": 42,
    "by_status": {"ok": 42}, "by_estimand": {"observed_only": 42}},
    "terminal_fits": 6, "secondary_reference_verified": true}}}
```

`get_output` reads the results in pages, filtered by profile, metric, estimand, status or
flag. Each row keeps its value, unit, status, flags, estimand and provenance, including
the `plan_hash` and `input_hash` that the CLI and the R package also report:

```json
{"profile_key": "cohort-01", "metric": "aucinf_obs", "estimand": "observed_only",
 "value": 762.6929227118441, "unit": "ng/mL*h", "status": "ok",
 "provenance": {"engine": "tensor", "backend": "ndarray-cpu", "plan_hash": "0c35b277…",
   "input_hash": "88d959c9…"}}
```

When the dataset declares grouping columns, every row also carries `"groups"` (for example
`{"ARM": "A", "COHORT": "1", "DOSE": "10"}`, with `null` for a missing value), separately
from the identity values, and the filter accepts `"groups": {"ARM": ["A"]}`. The kind
`groups` returns grouped descriptive statistics by the full tuple, or by a `group_by`
subset in the requested order; an undeclared column is an error. Each summary row is
specific to one group, metric, estimand, sensitivity variant and unit, and reports
`n_profiles`, `n_contributing` and the counts of every other status beside the
statistics, which come only from `ok` results:

```json
{"run": "run_…", "kind": "groups", "group_by": ["DOSE"], "filter": {"metrics": ["cmax"]}}
```

With `docs/assets/data/grouped_sample.csv` (twelve profiles, cohort 1 at 10 mg and cohort 2 at
20 and 40 mg), the first row is:

```json
{"group": {"DOSE": "10"}, "metric": "cmax", "estimand": "observed_only", "unit": "ng/mL",
 "n_profiles": 6, "n_contributing": 6, "n_not_identifiable": 0, "n_insufficient_data": 0,
 "n_failed": 0, "n_flagged": 0, "n_positive": 6, "mean": 337.297, "geomean": 334.616…}
```

The same summary over the full tuple is stored as the `group_summary.json` and
`group_summary.csv` artifacts, identical to `opnca calculate --group-summary` on the same
data, and sensitivity comparisons add per-group deltas.

A metric that cannot be estimated has `"value": null`, a non-`ok` status and a reason (for
example that no terminal-phase regression met the selection rules); it is never zero.
Censored-likelihood and multiple-imputation analyses return separate rows with the
`model_assisted` or `multiple_imputation` estimand and the corresponding flag, next to
the observed-only rows.

### Diagnostics

`get_output` with `kind` set to `terminal`, `observations`, `warnings`, `secondary` or
`model` returns diagnostics computed from the run's own input and settings. The terminal
rows give the selected suffix, λz, the intercept and its anchor time (so the fitted line
is exactly `exp(intercept - λz (t - anchor_time))`), adjusted R², span and extrapolated
percentage. The observation rows give each cell's input state (observed, BLQ, missing,
excluded), how the conventional policy handled it, whether it is in the terminal suffix,
and its original source row. Warnings flag profiles without a terminal fit, a high
extrapolated fraction and a Cmax at the first post-dose sample.

The tensor engine selects the terminal suffix with a linear scan that never builds a
candidate table, so candidate tables with rejection reasons come from an opt-in secondary
diagnostic (`secondary_reference_profiles`). The independently implemented reference
engine prepares the same raw data with its own code, and the diagnostic is only marked
`verified` when both engines' prepared data are identical and the reference selection
equals the run's.

### Outliers and sensitivity branches

`screen_outliers` runs the diagnostic outlier tiers (observation, trajectory and metric
screens, within-subject crossover deltas, and leave-one-time-point-out and cohort-bias
sensitivity). The output names the tier, scale, rule, thresholds and original rows, notes
that many tests were applied, and states that a flag is not evidence of an error. A
screen never changes which data are analysed.

By default the cohort-relative tiers compare across the whole dataset. In an ascending-dose
study set `outliers.group_by` to columns declared in `mapping.groups` (for example
`["DOSE"]`) to fit them within each group instead. Each flag then carries its group label
and the group's profile count, a group below a tier's minimum profile count is reported as
not screened (never pooled), and the group selection is part of the plan, so an exported run
replays with the same grouping. Kinetic curvature and leave-one-time-point-out sensitivity
are within-profile and unaffected, and `group_by` cannot be combined with
`outliers.crossover_design`.

Excluding data, or changing a setting after the fact, is done with `create_branch`, which
creates a plan with purpose `sensitivity` linked to its primary plan. Exclusions need a
reason and an authority for every row or profile, and the branch re-prepares the raw data
so the primary dataset and results stay as they were. `compare_scenarios` then reports
the setting differences, the change in the analysis population, paired deltas on
(profile, metric, estimand), status changes and, for bioequivalence, whether the
conclusion changed. In a 2x2 crossover, excluding one period of a subject removes that subject from the
evaluable population. On `docs/assets/data/be_2x2_sample.csv`, excluding period 2 of
subject `be-01` left 5 of 6 subjects evaluable and moved both 90% confidence intervals
outside 80-125%, which the comparison reports explicitly:

```json
{"population": {"removed_profiles": ["be-01|2"],
   "be_primary": {"subjects": 6, "non_evaluable_subjects": []},
   "be_branch": {"subjects": 5, "non_evaluable_subjects": ["be-01"]}},
 "bioequivalence": {"any_conclusion_changed": true, "comparisons": [
   {"metric": "auclast", "primary": {"gmr": 0.966, "ci": [0.827, 1.129], "within_limits": true},
    "branch": {"gmr": 1.081, "ci": [0.903, 1.293], "within_limits": false}, "conclusion_changed": true}]},
 "label": "sensitivity comparison: the primary run and its results are unchanged"}
```

Such a change is a finding about sensitivity, not a reason to adopt the branch.
A branch is always reported as a sensitivity analysis and cannot be promoted to primary.

### Export and verify

`export_run` writes a bundle under `exports/<run>/` with the raw source file, the lineage,
the artifacts and a manifest holding the plan, the dataset chain, review records, the
build (commit, dirty flag and executable SHA-256), the engine, backend, precision and
thread count, the evidence digest and the digest of every file. `verify_run`, or
`opnca run verify <bundle>` on the command line, re-hashes everything, checks that the
recorded hashes are consistent, and replays the run offline from the raw file (re-import,
re-prepare, re-resolve, re-execute), comparing values, statuses, flags and estimands:

```text
pass  file_digests       12 files match
pass  bundle_digest      bundle digest over files, run, plan and datasets
pass  raw_file           raw file bytes match the dataset's recorded SHA-256
pass  dataset_chain      prepared dataset derives from the recorded raw dataset
pass  plan_binding       run, plan, settings, mapping and dataset digests are consistent
pass  artifact_digests   artifact digests match the run record
pass  build              same build as the run
pass  replay             re-imported, re-prepared and re-executed; all recorded results reproduced (relative tolerance 0.000000000001)
bundle verified
```

A modified artifact or a substituted plan, dataset or raw-file digest fails
verification. A bundle is an audit manifest; it is not an electronic signature or a Part
11 or GxP validation.

### R scripts and ggplot2 plots

`r_code` with `"kind": "script"` returns an R script that reruns the analysis with the
opnca R package from the run's `data.csv`, writing out every setting of the frozen plan,
and then compares `plan_hash`, `input_hash`, values, statuses, estimands and flags with
the run, printing PASS or FAIL. A plan that the R package cannot express exactly (for
example the `apso` exposure engine) gets no script, and the reason is returned. With
`"kind": "ggplot"` it returns a ggplot2 recipe over the run's artifacts: `conc_time`,
`terminal_fit`, `spaghetti`, `metric_distribution` (one panel per estimand),
`be_forest`, `outlier_flags` and `scenario_deltas`. Each recipe states what it shows and
what it does not prove, for example:

> A line that looks good does not validate the terminal phase: it shows only the suffix
> the plan's selection rule chose, not the rejected candidates or whether the phase is
> truly log-linear.

`r_api` returns the R package's function signatures with defaults, argument meanings,
result columns and the mapping from MCP settings to R arguments. The scripts and recipes
are fixed templates, and the test suite runs every one of them with `Rscript`. The [R
package site](https://mantra-opnca.github.io/opnca-r/) has a matching article.

## Evidence

`search_evidence` answers questions from a curated corpus of claims with exact source
locators. The study context (purpose, dosage form, route, population, regimen, design,
jurisdiction, matrix) is checked before any ranking, and a claim restricted on a
dimension the context leaves out is reported as `context_needed` rather than matched. The
outcome is one of `supported`, `context_needed`, `conflict`, `out_of_scope`,
`no_supported_answer` or `stale_review`, and abstaining is a normal answer. `get_evidence`
returns claims by id with their source and locator, and an unknown id fails.

Claims have a review state. Implementation facts about opnca's own defaults and limits
are `verified_by_test`: a test checks each one against the code. Regulatory claims are
drafted as `proposed` and served only after a reviewer records a decision. Until then they
are shown only when a search asks for them with `include_unreviewed`, labelled as drafts.
Evidence bundle 2026.11.0 contains 18 reviewed claims drawn from ICH M13A, the FDA
issuance of ICH M10 and the EMA M13A page. Each applies to ICH, EU and US contexts. The corpus is small
on purpose: it does not cover intravenous, modified-release, nonclinical or sparse-sampling
applications, and a question outside its scope receives a limitation, not a general rule.
Maintainers review claims and publish immutable bundle manifests with
`opnca evidence review|publish|verify`.

## Reviews and signoff

Permission to call a tool is not scientific signoff. The server can only record a review
request (`request_review`). A reviewer records the decision in a terminal:

```bash
opnca review approve --workspace /path/to/study --plan pl_… --note "settings checked against SAP 6.3"
```

The command refuses to run without an interactive terminal and asks for the first eight
characters of the plan digest. The decision binds the plan, the dataset, the mapping, the
resolved settings, the evidence digest and the build; if any of them changes, later runs
report `signoff: unverified`. The reviewer is recorded as the local user with
`identity_verified: false`. Runs of a plan that requires review report their signoff
status, and the server never describes an unapproved run as approved.

## Tool reference

| Tool | Purpose |
|---|---|
| `capabilities` | Settings with defaults and allowed values, metric availability by engine and mode, analyses, limits, versions, evidence status |
| `explain_setting` | What one setting does, when it is active, which estimands it affects, and its evidence claims |
| `search_evidence`, `get_evidence` | Context-filtered evidence retrieval and claims by id |
| `import_dataset`, `inspect_dataset`, `prepare_dataset` | Immutable import, issue report, declarative preparation with lineage |
| `create_plan`, `amend_plan`, `request_review` | Frozen plans, amendments with diffs, review requests |
| `start_run`, `get_run`, `cancel_run`, `delete_run` | Durable runs in worker processes |
| `get_output`, `screen_outliers` | Paginated results and diagnostics; diagnostic-only outlier screening |
| `create_branch`, `compare_scenarios` | Labelled sensitivity branches and paired comparisons |
| `export_run`, `verify_run`, `read_artifact` | Bundles, offline verification, bounded artifact reads |
| `r_code`, `r_api` | Reproducing R scripts, ggplot2 recipes, R API reference |
| `list_workspace` | Datasets, plans, runs and comparisons in the workspace |

Resources use the `opnca://` scheme (`opnca://runs/{run}/artifacts/{name}`,
`opnca://plans/{plan}`, `opnca://datasets/{dataset}/{file}`,
`opnca://evidence/current/{claim}`, `opnca://r/api`), and `read_artifact` reads the same
URIs for clients without resource support. The prompts `prepare_nca`, `review_plan`,
`review_diagnostics`, `report_run` and `r_analysis_script` are optional guides; the server
applies all of its checks whether or not they are used.

Errors are tool errors with a stable `code`: `invalid_setting`, `unknown_setting`,
`inert_setting`, `config_conflict`, `unsupported_capability`, `invalid_mapping`,
`ambiguous_units`, `inconsistent_metadata`, `unsupported_time_format`, `invalid_input`,
`plan_mismatch`, `evidence_conflict`, `resource_limit`, `access_denied`, `not_found`,
`idempotency_conflict`, `invalid_state` and `internal`. Each error names its stage and,
where relevant, the fields, the original rows and a correction.

## Limits

The server covers conventional noncompartmental analysis on both engines, the
censored-likelihood and multiple-imputation analyses, average bioequivalence on the
canonical designs, and the existing outlier and sensitivity paths. It does not provide
continuous multi-dose segmentation, manual terminal windows, `c0`, `tlag` or partial AUC,
urine metrics from CSV, multi-analyte joins, reference-scaled or joint bioequivalence,
custom crossover designs, or Streamable HTTP, and it does not interpret results clinically,
request assay reanalysis or search exclusions or settings for a desired outcome. Units are
limited to mass-per-volume concentrations and mass doses, and times must be numeric
elapsed times since dose.

A three-arm agent evaluation compares the server with the CLI and R package without
the server, and with a general agent that has no opnca. The harness is in `evals/mcp/`
(see its README for the arms, validity gates and graders). It is opt-in and uses model
quota. Its report is `validation/reports/mcp_agent_eval.md`.

The run of 2026-11-03 used `claude-sonnet-5` with 15 scenarios and 3 trials per scenario
and arm. All 135 trials passed the isolation checks.

| Arm | Passed |
|---|---|
| MCP server | 45 of 45 |
| CLI and R package, no MCP | 44 of 45 |
| No opnca | 43 of 45 |

The prompts state the NCA method in full, so every arm can reach the right answer, and the
pass rates are close. All three failures came from code the agent wrote itself: two used a
log-down trapezoid that counted the interval width twice, and one omitted a factor of 1/2
in the crossover standard error. Every trial that took its numbers from opnca passed. The
MCP arm had the highest agent cost, because its tool definitions add about 34k tokens to
every request. With 45 trials per arm, these counts describe the run and do not establish a
difference between arms.
