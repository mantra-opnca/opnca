#!/usr/bin/env python3
"""Summarise an eval run as Markdown.

    python3 evals/mcp/report.py evals/mcp/results/<run-id>            # print
    python3 evals/mcp/report.py evals/mcp/results/<run-id> --write    # validation/reports/mcp_agent_eval.md

Pass rates are descriptive: with 3 trials per cell the per-scenario counts are small,
and the Wilson intervals say how small. Cost, turns and time are the agent's cost
(model tokens and tool calls), not a measure of opnca's computational performance.
"""

import argparse
import glob
import json
import math
import os
import re
import statistics
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ARMS = ["mcp", "cli_r", "generic"]
ARM_LABEL = {"mcp": "MCP (CLI + R + MCP server)", "cli_r": "CLI + R package, no MCP", "generic": "Generic (shell, R, Python; no opnca)"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def fmt(x, spec):
    return "n/a" if x is None else format(x, spec)


OPNCA_CALL = re.compile(r"\bopnca (calculate|bioequivalence|explain|outliers|tensors|run|evidence)\b|library\(opnca\)|opnca::")


def tool_use(t):
    """Whether the trial called opnca MCP tools, and whether it ran the opnca CLI or R package."""
    out = {"mcp": False, "opnca": False}
    path = os.path.join(t["_dir"], "transcript.jsonl")
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "assistant":
            continue
        for c in e.get("message", {}).get("content", []):
            if c.get("type") != "tool_use":
                continue
            if c.get("name", "").startswith("mcp__opnca__"):
                out["mcp"] = True
            elif OPNCA_CALL.search(json.dumps(c.get("input", {}))):
                out["opnca"] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.run_dir, "run.json")))
    trials = []
    for p in sorted(glob.glob(os.path.join(a.run_dir, "*", "*", "t*", "trial.json"))):
        t = json.load(open(p))
        t["_dir"] = os.path.dirname(p)
        trials.append(t)
    scenarios = {s["id"]: s for s in tomllib.load(open(os.path.join(HERE, "scenarios.toml"), "rb"))["scenario"]}
    arms = [x for x in ARMS if x in meta["arms"]]
    versions = sorted({t["claude_code_version"] for t in trials if t.get("claude_code_version")})

    L = []
    L.append("# MCP agent evaluation")
    L.append("")
    L.append(f"Run `{meta['run_id']}`. Model `{meta['model']}`, Claude Code {', '.join(versions) or 'unknown'}, "
             f"opnca commit `{meta['commit'][:12]}`{' (dirty tree)' if meta.get('dirty') else ''}, "
             f"{meta['trials']} trial(s) per scenario and arm, order shuffled with seed {meta['seed']}.")
    L.append("")
    L.append("Each trial ran `claude -p` in a fresh container with an empty home directory. The arms differ "
             "only in what is installed: the MCP arm is the CLI + R arm plus the opnca MCP server. Answers "
             "are graded deterministically against truth computed outside the containers (the opnca "
             "reference engine, or closed form). See `evals/mcp/README.md` for the method and its limits.")
    L.append("")
    L.append("## Pass rate by arm")
    L.append("")
    L.append("| Arm | Valid trials | Passed | Pass rate (95% Wilson CI) | Mean item score | Median agent cost (USD) | Median turns | Median time (s) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in arms:
        ts = [t for t in trials if t["arm"] == arm and t["valid"]]
        k = sum(1 for t in ts if t["grade"]["pass"])
        lo, hi = wilson(k, len(ts))
        score = statistics.mean(t["grade"]["score"] for t in ts) if ts else None
        dur = med([t["duration_ms"] / 1000 for t in ts if t.get("duration_ms")])
        L.append(f"| {ARM_LABEL[arm]} | {len(ts)} | {k} | {fmt(k / len(ts) if ts else None, '.0%')} "
                 f"({fmt(lo, '.0%')} to {fmt(hi, '.0%')}) | {fmt(score, '.2f')} | "
                 f"{fmt(med([t['agent_cost_usd'] for t in ts]), '.2f')} | {fmt(med([t['num_turns'] for t in ts]), '.0f')} | {fmt(dur, '.0f')} |")
    L.append("")
    L.append("## How the agents worked")
    L.append("")
    L.append("Counted from the transcripts: trials that called at least one opnca MCP tool, and trials that "
             "ran the opnca CLI or loaded the opnca R package. Other trials computed the answer with code "
             "the agent wrote itself.")
    L.append("")
    L.append("| Arm | Used MCP tools | Used opnca CLI or R package | Neither | Passed when neither |")
    L.append("|---|---|---|---|---|")
    for arm in arms:
        ts = [t for t in trials if t["arm"] == arm and t["valid"]]
        use = [tool_use(t) for t in ts]
        mcp_n = sum(1 for u in use if u["mcp"])
        cli_n = sum(1 for u in use if u["opnca"])
        neither = [t for t, u in zip(ts, use) if not u["mcp"] and not u["opnca"]]
        k = sum(1 for t in neither if t["grade"]["pass"])
        L.append(f"| {ARM_LABEL[arm]} | {mcp_n} | {cli_n} | {len(neither)} | {k}/{len(neither)} |")
    L.append("")
    L.append("## Passes by scenario")
    L.append("")
    L.append("Cells are passed / valid trials.")
    L.append("")
    L.append("| Scenario | Workflow | " + " | ".join(arms) + " |")
    L.append("|---|---|" + "---|" * len(arms))
    for sid, sc in scenarios.items():
        if sid not in meta["scenarios"]:
            continue
        cells = []
        for arm in arms:
            ts = [t for t in trials if t["scenario"] == sid and t["arm"] == arm and t["valid"]]
            cells.append(f"{sum(1 for t in ts if t['grade']['pass'])}/{len(ts)}" if ts else "-")
        L.append(f"| `{sid}` | {sc['workflow']} | " + " | ".join(cells) + " |")
    L.append("")
    invalid = [t for t in trials if not t["valid"]]
    L.append("## Invalid trials")
    L.append("")
    if invalid:
        L.append("A trial is invalid when its init event shows tools, MCP servers, plugins or models other than its arm allows. Invalid trials are not graded.")
        L.append("")
        for t in invalid:
            L.append(f"- `{t['scenario']}` {t['arm']} t{t['trial']}: {'; '.join(t['invalid_reasons'])}")
    else:
        L.append("None.")
    L.append("")
    L.append("## Failed items")
    L.append("")
    failed = [t for t in trials if t["valid"] and not t["grade"]["pass"]]
    if failed:
        for t in failed:
            bad = [i["item"] for i in t["grade"]["items"] if not i["ok"]]
            more = f" and {len(bad) - 6} more" if len(bad) > 6 else ""
            extra = " (timed out)" if t.get("timed_out") else ""
            L.append(f"- `{t['scenario']}` {t['arm']} t{t['trial']}{extra}: {', '.join(bad[:6])}{more}")
    else:
        L.append("None.")
    notes = [t for t in trials if t.get("audit_notes")]
    if notes:
        L.append("")
        L.append("## Transcript notes")
        L.append("")
        L.append("Not grounds for invalidation; listed so a reader can check them.")
        L.append("")
        for t in notes:
            L.append(f"- `{t['scenario']}` {t['arm']} t{t['trial']}: {', '.join(t['audit_notes'])}")
    notes_path = os.path.join(HERE, "notes", f"{meta['run_id']}.md")
    if os.path.exists(notes_path):
        L.append("")
        L.append(open(notes_path).read().rstrip())
    L.append("")
    L.append("## Limits")
    L.append("")
    L.append("- Small samples: the per-scenario cells are descriptive, not tests of a difference between arms.")
    L.append("- The prompts state the NCA conventions in full so the generic arm can reach the truth; a "
             "real user may say less, which would favour the arms that have opnca's defaults.")
    L.append("- One model and one Claude Code version; other models and clients may behave differently.")
    L.append("- Agent cost and time measure the agent, not opnca's computation.")
    text = "\n".join(L) + "\n"
    if a.write:
        path = os.path.join(ROOT, "validation", "reports", "mcp_agent_eval.md")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write(text)
        print(f"wrote {os.path.relpath(path)}")
    else:
        print(text)


if __name__ == "__main__":
    main()
