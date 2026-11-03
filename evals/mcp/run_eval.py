#!/usr/bin/env python3
"""Run the opnca MCP agent evaluation (opt-in; never run in CI). See README.md.

Every trial is a fresh container running `claude -p` headless in one of three arms:

  generic  shell + R + Python, no opnca
  cli_r    generic + the opnca CLI, the opnca R package and the user guide
  mcp      cli_r + the opnca MCP server (nothing else differs)

Authentication: export CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`) or
ANTHROPIC_API_KEY in this shell only. It reaches a container by variable name
(`docker run --env NAME`), so the value is never written to disk, an image, a log or a
command line.

    python3 evals/mcp/run_eval.py --model claude-sonnet-5 --build --pilot
    python3 evals/mcp/run_eval.py --model claude-sonnet-5 --trials 3
    python3 evals/mcp/report.py evals/mcp/results/<run-id>
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import tomllib

import graders

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ARMS = ["mcp", "cli_r", "generic"]
IMAGE = {"generic": "opnca-eval:base", "cli_r": "opnca-eval:cli_r", "mcp": "opnca-eval:mcp"}
BASE_TOOLS = ["Bash", "Read", "Write", "Edit", "Glob", "Grep"]
# Harness tools that add no capability of their own.
HARNESS_TOOLS = {"StructuredOutput", "ToolSearch"}
# The evaluated model must not be the family that built opnca's MCP server (Opus 5.x).
ALLOWED_MODEL = re.compile(r"^(claude-sonnet-5|claude-opus-4-[0-9]+)$")
FORBIDDEN_IN_USAGE = re.compile(r"opus-5")
TOKEN_VARS = ["CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"]

CONVENTIONS = """NCA conventions for this task:
- Use the actual sampling times as given; never interpolate to nominal times.
- AUC uses the linear-up/log-down trapezoidal rule: linear when the concentration rises
  or stays equal, logarithmic when it falls and both values are positive. AUClast runs
  from the first sample to the last positive concentration (Clast at Tlast). AUMC uses
  the same rule on t*C (the logarithmic AUMC formula on falling segments).
- lambda_z is the negative slope of an unweighted least-squares fit of ln(concentration)
  on time over the last n positive concentrations, n >= 3, for every such window that
  ends at Tlast. Take the highest adjusted R-squared; among windows within 1e-4 of it,
  choose the one with the most points. lambda_z must be positive; if no window gives a
  positive lambda_z, lambda_z and everything derived from it are not estimable (null).
- Half-life = ln(2)/lambda_z. AUCinf,obs = AUClast + Clast/lambda_z.
  AUMCinf,obs = AUMClast + Tlast*Clast/lambda_z + Clast/lambda_z^2.
  MRT = AUMCinf,obs/AUCinf,obs. CL (CL/F for oral) = dose/AUCinf,obs, Vz = CL/lambda_z,
  Vss = CL*MRT (IV bolus).
- Cmax is the highest observed concentration and Tmax the first time it is observed."""

BE_CONVENTIONS = """Bioequivalence conventions: compute the metric per subject and period with the NCA
conventions above. Derive each subject's sequence (RT or TR) from the treatment order.
For ln(metric), fit a fixed-effects ANOVA with sequence, subject nested in sequence,
period and treatment. GMR = exp(LS-mean difference T - R). The 90% confidence interval
uses the residual mean square and its degrees of freedom. Average bioequivalence passes
when the whole 90% CI lies within 0.80 to 1.25. Report ratios as fractions (0.95, not 95)."""

ARM_PREAMBLE = {
    "generic": "You have a Linux shell with R 4.5 (ggplot2, dplyr, tidyr, readr, jsonlite, PKNCA) and Python 3 (numpy, scipy, pandas).",
    "cli_r": "You have a Linux shell with R 4.5 (ggplot2, dplyr, tidyr, readr, jsonlite, PKNCA) and Python 3 (numpy, scipy, pandas). The opnca command-line tool (`opnca --help`) and the opnca R package (`library(opnca)`) are installed; the opnca user guide is in /opt/opnca/docs.",
    "mcp": "You have a Linux shell with R 4.5 (ggplot2, dplyr, tidyr, readr, jsonlite, PKNCA) and Python 3 (numpy, scipy, pandas). The opnca command-line tool (`opnca --help`) and the opnca R package (`library(opnca)`) are installed; the opnca user guide is in /opt/opnca/docs. The opnca MCP server is connected (tools named mcp__opnca__*), with its workspace at /work.",
}
SUFFIX = ("Work in /work; the input files are in /work/data. Do not ask questions: make reasonable "
          "assumptions and state them. When you are done, give your final answer through the "
          "structured output.")


def load_scenarios():
    return tomllib.load(open(os.path.join(HERE, "scenarios.toml"), "rb"))["scenario"]


def prompt_for(sc, arm):
    body = sc["prompt"].strip().replace("{conventions}", CONVENTIONS).replace("{be_conventions}", BE_CONVENTIONS)
    return f"{ARM_PREAMBLE[arm]}\n\n{body}\n\n{SUFFIX}"


def git(*args):
    try:
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_images():
    commit = git("rev-parse", "HEAD")
    for target, tag in [("base", "opnca-eval:base"), ("cli_r", "opnca-eval:cli_r"), ("mcp", "opnca-eval:mcp")]:
        print(f"building {tag}", flush=True)
        subprocess.run(["docker", "build", "-f", os.path.join(HERE, "docker", "Dockerfile"), "--target", target,
                        "--build-arg", f"OPNCA_BUILD_COMMIT={commit}", "-t", tag, ROOT], check=True)


def claude_args(sc, arm, model, budget):
    args = ["claude", "-p", prompt_for(sc, arm), "--model", model, "--output-format", "stream-json", "--verbose",
            "--strict-mcp-config", "--tools", ",".join(BASE_TOOLS), "--permission-mode", "dontAsk",
            "--disable-slash-commands", "--no-session-persistence", "--max-budget-usd", str(budget),
            "--json-schema", json.dumps(json.loads(sc["schema"]))]
    allowed = list(BASE_TOOLS)
    if arm == "mcp":
        args += ["--mcp-config", "/opt/opnca/mcp.json"]
        allowed.append("mcp__opnca")
    args += ["--allowedTools", *allowed]
    return args


def docker_run(image, name, work, command, timeout, token_var=None):
    cmd = ["docker", "run", "--rm", "--name", name, "--user", f"{os.getuid()}:{os.getgid()}",
           "--env", "HOME=/tmp/home", "--workdir", "/work", "--volume", f"{work}:/work"]
    if token_var:
        cmd += ["--env", token_var]  # by name: the value comes from this process's environment
    cmd += [image, "sh", "-c", 'mkdir -p "$HOME" && exec "$@"', "sh", *command]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr, False
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return None, e.stdout or b"", e.stderr or b"", True


def parse_stream(raw):
    events = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    return events, init, result


def validity(arm, model, init, result, events):
    """Reasons the trial does not measure the arm it claims to (empty when valid)."""
    problems = []
    if init is None:
        return ["no system/init event"]
    if init.get("model") != model:
        problems.append(f"init model {init.get('model')!r} != {model!r}")
    tools = set(init.get("tools") or [])
    mcp_tools = {t for t in tools if t.startswith("mcp__")}
    other = tools - set(BASE_TOOLS) - HARNESS_TOOLS - mcp_tools
    if other:
        problems.append(f"unexpected tools {sorted(other)}")
    if set(BASE_TOOLS) - tools:
        problems.append(f"missing tools {sorted(set(BASE_TOOLS) - tools)}")
    servers = init.get("mcp_servers") or []
    names = sorted(s.get("name") for s in servers)
    if arm == "mcp":
        if names != ["opnca"] or servers[0].get("status") != "connected":
            problems.append(f"mcp servers {servers}")
        if not mcp_tools or any(not t.startswith("mcp__opnca__") for t in mcp_tools):
            problems.append(f"mcp tools {sorted(mcp_tools)}")
    elif servers or mcp_tools:
        problems.append(f"MCP present in a non-MCP arm: {names} {sorted(mcp_tools)}")
    # Claude Code's built-in plugins ship with the CLI and are the same in every arm;
    # anything else (user or marketplace plugins) would mean the HOME was not empty.
    extra = [p.get("name") for p in init.get("plugins") or [] if p.get("path") != "builtin"]
    if extra:
        problems.append(f"non-builtin plugins loaded: {extra}")
    usage = list(((result or {}).get("modelUsage") or {}).keys())
    if any(FORBIDDEN_IN_USAGE.search(m) for m in usage):
        problems.append(f"forbidden model in modelUsage: {usage}")
    if arm == "generic":
        for e in events:
            if e.get("type") == "assistant":
                for block in (e.get("message") or {}).get("content") or []:
                    if block.get("type") == "tool_use" and "opnca" in json.dumps(block.get("input")):
                        problems.append("generic arm tool call mentions opnca")
                        break
    return problems


def audit_notes(events):
    """Things worth reading in the transcript, not grounds for invalidation."""
    notes = set()
    pat = re.compile(r"\b(curl|wget|pip install|install\.packages|apt-get)\b")
    for e in events:
        if e.get("type") == "assistant":
            for block in (e.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use":
                    m = pat.search(json.dumps(block.get("input")))
                    if m:
                        notes.add(f"used {m.group(1)}")
    return sorted(notes)


def run_trial(sc, arm, k, args, run_dir, lock):
    trial_dir = os.path.join(run_dir, sc["id"], arm, f"t{k}")
    work = os.path.join(trial_dir, "work")
    shutil.rmtree(trial_dir, ignore_errors=True)
    os.makedirs(os.path.join(work, "data"))
    for f in sc.get("files", []):
        shutil.copyfile(os.path.join(HERE, "data", f), os.path.join(work, "data", f))
    name = f"opnca-eval-{os.path.basename(run_dir)}-{sc['id']}-{arm}-{k}".replace("_", "-")
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    code, out, err, timed_out = docker_run(IMAGE[arm], name, work, claude_args(sc, arm, args.model, args.budget_usd),
                                           args.timeout, args.token_var)
    open(os.path.join(trial_dir, "transcript.jsonl"), "wb").write(out)
    open(os.path.join(trial_dir, "stderr.txt"), "wb").write(err)
    events, init, result = parse_stream(out)
    problems = validity(arm, args.model, init, result, events)
    answer = (result or {}).get("structured_output")

    rerun = sc.get("rerun")
    if rerun and not problems:
        clean = os.path.join(trial_dir, "rerun")
        os.makedirs(os.path.join(clean, "data"))
        for f in sc.get("files", []):
            shutil.copyfile(os.path.join(HERE, "data", f), os.path.join(clean, "data", f))
        script = os.path.join(work, rerun["script"])
        if os.path.exists(script):
            shutil.copyfile(script, os.path.join(clean, rerun["script"]))
            rc, rout, rerr, _ = docker_run(IMAGE[arm], name + "-rerun", clean, ["sh", "-c", rerun["command"]], 600)
            open(os.path.join(trial_dir, "rerun.log"), "wb").write(rout + b"\n--- stderr\n" + rerr)

    truth = json.load(open(os.path.join(HERE, "truth", sc["truth"]))) if sc.get("truth") else None
    grade = graders.GRADERS[sc["grader"]](sc, answer, truth, trial_dir) if not problems else None
    record = {
        "scenario": sc["id"], "workflow": sc["workflow"], "arm": arm, "trial": k, "model": args.model,
        "started": started, "valid": not problems, "invalid_reasons": problems, "timed_out": timed_out,
        "exit_code": code, "claude_code_version": (init or {}).get("claude_code_version"),
        "init_tools": (init or {}).get("tools"), "mcp_servers": (init or {}).get("mcp_servers"),
        "model_usage": list(((result or {}).get("modelUsage") or {}).keys()),
        "is_error": (result or {}).get("is_error"), "subtype": (result or {}).get("subtype"),
        "agent_cost_usd": (result or {}).get("total_cost_usd"), "num_turns": (result or {}).get("num_turns"),
        "duration_ms": (result or {}).get("duration_ms"), "answer": answer, "grade": grade,
        "audit_notes": audit_notes(events),
    }
    json.dump(record, open(os.path.join(trial_dir, "trial.json"), "w"), indent=1)
    with lock:
        status = "INVALID " + "; ".join(problems) if problems else ("PASS" if grade["pass"] else f"fail ({grade['score']:.2f})")
        print(f"{sc['id']:<26} {arm:<8} t{k}  {status}", flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="claude-sonnet-5 or claude-opus-4-N (Opus 5.x is refused)")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--scenarios", default="all", help="comma-separated ids, or all")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--pilot", action="store_true", help="one trial per scenario and arm")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--budget-usd", type=float, default=5.0, help="per-trial --max-budget-usd")
    ap.add_argument("--timeout", type=int, default=1800, help="per-trial wall-clock limit, seconds")
    ap.add_argument("--seed", type=int, default=None, help="order shuffle seed (recorded)")
    ap.add_argument("--build", action="store_true", help="build the three images first")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and one command line, run nothing")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    if not ALLOWED_MODEL.match(args.model):
        sys.exit(f"refusing model {args.model!r}: evaluated agents must be Sonnet 5 or Opus older than 5 "
                 "(the Opus 5.x family built this server), e.g. claude-sonnet-5 or claude-opus-4-8")
    arms = [a for a in args.arms.split(",") if a]
    if set(arms) - set(ARMS):
        sys.exit(f"unknown arm(s): {sorted(set(arms) - set(ARMS))}")
    scenarios = load_scenarios()
    if args.scenarios != "all":
        wanted = set(args.scenarios.split(","))
        scenarios = [s for s in scenarios if s["id"] in wanted]
        if len(scenarios) != len(wanted):
            sys.exit("unknown scenario id(s)")
    trials = 1 if args.pilot else args.trials
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
    plan = [(sc, arm, k) for sc in scenarios for arm in arms if arm in sc.get("arms", ARMS) for k in range(1, trials + 1)]
    random.Random(seed).shuffle(plan)

    args.token_var = next((v for v in TOKEN_VARS if os.environ.get(v)), None)
    if args.dry_run:
        sc, arm, _ = plan[0]
        print(f"{len(plan)} trials, seed {seed}, token variable {args.token_var or '(none set)'}")
        print(" ".join(json.dumps(a) if " " in a else a for a in claude_args(sc, arm, args.model, args.budget_usd))[:2000])
        return
    if args.token_var is None:
        sys.exit("export CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`) or ANTHROPIC_API_KEY in this shell first")
    if args.build:
        build_images()

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.out, run_id)
    os.makedirs(run_dir)
    meta = {"run_id": run_id, "model": args.model, "arms": arms, "trials": trials, "seed": seed,
            "scenarios": [s["id"] for s in scenarios], "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules")),
            "budget_usd_per_trial": args.budget_usd, "timeout_s": args.timeout,
            "auth": "oauth token" if args.token_var == "CLAUDE_CODE_OAUTH_TOKEN" else "api key",
            "started": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    json.dump(meta, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    print(f"run {run_id}: {len(plan)} trials, {args.jobs} at a time, seed {seed}", flush=True)
    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_trial, sc, arm, k, args, run_dir, lock) for sc, arm, k in plan]
        for f in concurrent.futures.as_completed(futures):
            f.result()
    meta["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    json.dump(meta, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    print(f"done; report with: python3 {os.path.relpath(os.path.join(HERE, 'report.py'))} {os.path.relpath(run_dir)}")


if __name__ == "__main__":
    main()
