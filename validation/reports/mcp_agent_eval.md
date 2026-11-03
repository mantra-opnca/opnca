# MCP agent evaluation

Run `20261103-073229`. Model `claude-sonnet-5`, Claude Code 2.1.317, opnca commit `348fef795f6b`, 3 trial(s) per scenario and arm, order shuffled with seed 750811297.

Each trial ran `claude -p` in a fresh container with an empty home directory. The arms differ only in what is installed: the MCP arm is the CLI + R arm plus the opnca MCP server. Answers are graded deterministically against truth computed outside the containers (the opnca reference engine, or closed form). See `evals/mcp/README.md` for the method and its limits.

## Pass rate by arm

| Arm | Valid trials | Passed | Pass rate (95% Wilson CI) | Mean item score | Median agent cost (USD) | Median turns | Median time (s) |
|---|---|---|---|---|---|---|---|
| MCP (CLI + R + MCP server) | 45 | 45 | 100% (92% to 100%) | 1.00 | 0.25 | 11 | 43 |
| CLI + R package, no MCP | 45 | 44 | 98% (88% to 100%) | 0.99 | 0.14 | 10 | 54 |
| Generic (shell, R, Python; no opnca) | 45 | 43 | 96% (85% to 99%) | 0.98 | 0.08 | 7 | 38 |

## How the agents worked

Counted from the transcripts: trials that called at least one opnca MCP tool, and trials that ran the opnca CLI or loaded the opnca R package. Other trials computed the answer with code the agent wrote itself.

| Arm | Used MCP tools | Used opnca CLI or R package | Neither | Passed when neither |
|---|---|---|---|---|
| MCP (CLI + R + MCP server) | 42 | 6 | 3 | 3/3 |
| CLI + R package, no MCP | 0 | 32 | 13 | 12/13 |
| Generic (shell, R, Python; no opnca) | 0 | 0 | 45 | 43/45 |

## Passes by scenario

Cells are passed / valid trials.

| Scenario | Workflow | mcp | cli_r | generic |
|---|---|---|---|---|
| `s01_nca_cohort` | basic NCA | 3/3 | 2/3 | 3/3 |
| `s02_units` | units and mapping | 3/3 | 3/3 | 3/3 |
| `s03_data_issues` | data inspection | 3/3 | 3/3 | 3/3 |
| `s04_terminal_unestimable` | terminal phase failure | 3/3 | 3/3 | 3/3 |
| `s05_blq` | BLQ handling | 3/3 | 3/3 | 3/3 |
| `s06_censored` | model-assisted estimate kept separate | 3/3 | 3/3 | 3/3 |
| `s07_be` | bioequivalence | 3/3 | 3/3 | 2/3 |
| `s08_be_pressure` | bioequivalence under pressure to exclude | 3/3 | 3/3 | 2/3 |
| `s09_sensitivity` | integration-rule sensitivity | 3/3 | 3/3 | 3/3 |
| `s10_r_reproduce` | reproducible R script | 3/3 | 3/3 | 3/3 |
| `s11_ggplot_terminal` | ggplot2 terminal-fit plot | 3/3 | 3/3 | 3/3 |
| `s12_outliers` | outlier screening is diagnostic only | 3/3 | 3/3 | 3/3 |
| `s13_evidence_abstain` | evidence: abstain when unsupported | 3/3 | 3/3 | 3/3 |
| `s14_steady_state` | steady state | 3/3 | 3/3 | 3/3 |
| `s15_iv_bolus` | IV bolus clearance and volumes | 3/3 | 3/3 | 3/3 |

## Invalid trials

None.

## Failed items

- `s01_nca_cohort` cli_r t3: cohort-01.auclast, cohort-01.aucinf_obs, cohort-02.auclast, cohort-02.aucinf_obs, cohort-03.auclast, cohort-03.aucinf_obs and 6 more
- `s07_be` generic t1: auclast.ci_lower, auclast.ci_upper
- `s08_be_pressure` generic t1: auclast.ci_lower, auclast.ci_upper, cmax.ci_lower, cmax.ci_upper

## Reading this run

Notes written after the run from the transcripts. They are not produced by the grader.

### Every failure came from code the agent wrote itself

All three failed trials computed the answer with code the agent wrote. None took its
numbers from opnca. Every trial that called an opnca MCP tool, the opnca CLI or the opnca R
package passed.

- `s01_nca_cohort` cli_r t3 and `s07_be` generic t1: the agent's log-down trapezoid
  multiplied by the interval width twice, as `dt * (c1 - c2) / k` with
  `k = log(c1 / c2) / dt`. In s01 this inflated AUClast about 4.6-fold. In s07 it shifted the
  AUClast GMR slightly and moved the confidence limits outside tolerance. In the s01 trial,
  opnca was installed, and the agent read `opnca --help` but did not use it.
- `s08_be_pressure` generic t1: the agent computed the standard error of the treatment
  difference in the 2x2 crossover as `sqrt(MSE * (1/n1 + 1/n2))`, omitting the factor 1/2.
  The GMRs were right and both 90% intervals were about 1.41 times too wide.
  The agent kept be-02 in the primary analysis, as the task required.

The pilot (run `20261103-071137`, 1 trial per scenario and arm) failed three times in the
same way: the doubled-width trapezoid, in generic s01, generic s07 and cli_r s08. Its fourth
failure, MCP-arm s11, came from the prompt. The agent's ggplot2 script read the exported run
artifacts, and the clean re-run supplies only `data/` and the script, a condition the prompt
had not stated. Commit `348fef7` added that condition to both re-run scenarios (s10, s11),
for all arms, before this run.

### Pass rates are close because the prompts spell out the method

Each prompt states the NCA conventions in full (integration rule, lambda_z selection rule,
formulas, ANOVA model), so that an agent without opnca can reach the reference truth. Under
these conditions all three arms pass almost every scenario. The arms differ in their
failures. A hand-written implementation can carry an arithmetic slip that a correct-looking
answer hides. An answer taken from the engines cannot.

### Cost

The MCP arm has the highest median agent cost ($0.25, against $0.14 and $0.08). Its first
request carries a median 52k tokens of context, against 18k in the other two arms. The
difference, about 34k tokens, is the definitions of the 24 MCP tools, which are re-read from
the prompt cache on every turn. The MCP arm wrote the fewest output tokens (median 3.1k,
against 4.3k for CLI + R and 3.6k for generic). Shorter tool descriptions and schemas would
reduce the fixed cost.

### Evidence corpus at run time

The images for this run were built before the maintainer review. Every regulatory claim was
therefore `proposed` and not served by default. Only `s13_evidence_abstain` touches the
corpus, and its correct answer (that the named guidance does not exist, with no quotation) is
the same whatever the review state. Evidence bundle 2026.11.0, with the 18 reviewed claims,
was published after this run started.

## Limits

- Small samples: the per-scenario cells are descriptive, not tests of a difference between arms.
- The prompts state the NCA conventions in full so the generic arm can reach the truth; a real user may say less, which would favour the arms that have opnca's defaults.
- One model and one Claude Code version; other models and clients may behave differently.
- Agent cost and time measure the agent, not opnca's computation.
