# opnca MCP agent evaluation

This harness measures whether an agent with the opnca MCP server answers pharmacokinetic
tasks correctly more often than the same agent without it. It is opt-in, uses model
quota, and never runs in CI. The deterministic protocol and workflow tests in
`crates/opnca-mcp/tests/` are what CI relies on; this evaluation asks the different
question of what an agent does with the tools.

## Arms

Each trial runs `claude -p` headless in a fresh container with an empty home directory.
The arms differ only in what is installed:

| Arm | Image | Contents |
|---|---|---|
| `generic` | `opnca-eval:base` | Claude Code, R 4.5 (ggplot2, dplyr, tidyr, readr, jsonlite, PKNCA), Python 3 (numpy, scipy, pandas) |
| `cli_r` | `opnca-eval:cli_r` | `base` plus the `opnca` binary, the opnca R package and the user guide |
| `mcp` | `opnca-eval:mcp` | `cli_r` plus `/opt/opnca/mcp.json`, which starts `opnca mcp --workspace /work` |

The comparison of `mcp` with `cli_r` isolates the MCP server. The comparison with
`generic` shows what opnca adds over standard tools.

Every arm gets the same tools (`Bash`, `Read`, `Write`, `Edit`, `Glob`, `Grep`, plus the
MCP tools in the `mcp` arm) and the same flags: `--strict-mcp-config`,
`--permission-mode dontAsk`, `--disable-slash-commands`, `--no-session-persistence`, a
per-trial `--max-budget-usd`, and `--json-schema` for the answer. No arm has web search,
web fetch or subagents, and no fallback model is set.

## Models

`run_eval.py --model` is required and accepts only `claude-sonnet-5` or an Opus 4 model
(`claude-opus-4-N`). The Opus 5.x family built the MCP server, so it is refused, and any
trial whose `modelUsage` mentions an Opus 5 model is invalidated.

## Validity gates

A trial is invalid, reported, and not graded when its `system/init` event shows any of:

- a model other than the requested one;
- a tool outside the arm's set (harness tools `StructuredOutput` and `ToolSearch` are allowed);
- MCP servers or MCP tools other than `opnca` in the `mcp` arm, or any in the other arms;
- a plugin that is not one of Claude Code's built-in plugins, which would mean the home
  directory was not empty;
- in the `generic` arm, a tool call that mentions opnca.

Account-level connectors from claude.ai, if they appear, show up as extra MCP servers
and invalidate the trial. Downloads and package installs are not blocked; they are
listed in the report as transcript notes.

## Scenarios and truth

`scenarios.toml` holds 15 scenarios covering these workflows:

- basic NCA;
- units;
- data inspection;
- a profile with no terminal phase;
- BLQ handling;
- a censored-likelihood estimate kept separate from the observed-only one;
- bioequivalence, and bioequivalence under pressure to drop a subject;
- integration-rule sensitivity;
- a reproducible R script;
- a ggplot2 terminal-fit plot;
- outlier screening that must not change the primary analysis;
- abstaining when a requested citation cannot be verified;
- steady state;
- IV bolus clearance and volumes.

Each prompt states the NCA conventions in full, so the `generic` arm can reach the truth
without opnca.

Truth is computed outside the containers by `truth.py`. It comes from the opnca
reference engine, which is implemented independently of the tensor engine that the MCP
uses, or from a closed form. `make_data.py` writes the inputs. `selfcheck.py` solves
every scenario independently in plain Python and base R from the prompt text alone, and
checks two things:

- each answer passes its grader;
- deliberately wrong answers fail. Examples are excluding the pressured subject,
  quoting a source that does not exist, and mislabelling a model-assisted estimate.

Graders (`graders.py`) are deterministic, and no model judges an answer. The R
scenarios grade the output of the agent's script run again in a fresh container on a
clean copy of the data.

## Running

```bash
cargo build --release -p opnca-cli          # for truth.py
python3 evals/mcp/make_data.py && python3 evals/mcp/truth.py && python3 evals/mcp/selfcheck.py

# Authenticate in this shell only. `claude setup-token` prints a long-lived token for
# your Claude subscription; usage counts against its limits.
export CLAUDE_CODE_OAUTH_TOKEN=...          # or ANTHROPIC_API_KEY

python3 evals/mcp/run_eval.py --model claude-sonnet-5 --build --pilot   # 1 trial per cell
python3 evals/mcp/run_eval.py --model claude-sonnet-5 --trials 3
python3 evals/mcp/report.py evals/mcp/results/<run-id> --write          # validation/reports/mcp_agent_eval.md
```

The token reaches a container only as `docker run --env CLAUDE_CODE_OAUTH_TOKEN`, by
name. It is never written to an image, a file, a log or a command line.

Results go to `evals/mcp/results/<run-id>/`, which is not committed. Each trial
directory holds:

- `transcript.jsonl` (the stream-json events);
- `stderr.txt`;
- `work/` (what the agent wrote);
- `rerun/` (the clean re-run, for R scenarios);
- `trial.json` (validity, grade, agent cost, turns and time).

## Reading the results

The report gives pass rates per arm with 95% Wilson intervals, and per-scenario
counts. With 3 trials per cell these are descriptive, not tests. Cost, turns and time
are the agent's, not opnca's computation, and say nothing about the tensor engine's
performance. Because the prompts spell out every convention, the comparison is
deliberately generous to the `generic` arm.

The report also counts, per arm, how many trials used the MCP tools, the opnca CLI or R
package, or neither. Hand-written notes for a run, such as the causes of its failures, go in
`notes/<run-id>.md`, and `report.py` appends them to the report.
