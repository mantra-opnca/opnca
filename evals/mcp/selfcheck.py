#!/usr/bin/env python3
"""Check that every scenario is solvable from its prompt alone, and that graders grade.

This is an independent, pure-Python (plus base R) solution that follows only the
conventions written in the prompts, without opnca. Each answer must pass its grader
against the truth (which comes from the opnca reference engine or a closed form), and a
few deliberately wrong answers must fail. Run from the repository root; needs Rscript
with ggplot2 for the two R scenarios.

    python3 evals/mcp/selfcheck.py
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import graders  # noqa: E402


def data(name):
    return os.path.join(HERE, "data", name)


def load(name, id_col="USUBJID", time_col="ACTUAL_TIME", conc_col="CONC"):
    prof = {}
    for r in csv.DictReader(open(data(name))):
        c = r[conc_col]
        prof.setdefault(r[id_col], []).append(dict(r, t=float(r[time_col]), c=float(c) if c != "" else None))
    for p in prof.values():
        p.sort(key=lambda x: x["t"])
    return prof


def auc_aumc(pts):
    """Linear-up/log-down AUC and AUMC over consecutive (t, c) points."""
    auc = aumc = 0.0
    for (t0, c0), (t1, c1) in zip(pts, pts[1:]):
        dt = t1 - t0
        if c1 < c0 and c1 > 0 and c0 > 0:
            k = math.log(c0 / c1) / dt
            auc += (c0 - c1) / k
            aumc += (t0 * c0 - t1 * c1) / k + (c0 - c1) / (k * k)
        else:
            auc += (c0 + c1) * dt / 2
            aumc += (t0 * c0 + t1 * c1) * dt / 2
    return auc, aumc


def ols(pts):
    n = len(pts)
    xs = [t for t, _ in pts]
    ys = [math.log(c) for _, c in pts]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ssr = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    sst = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ssr / sst if sst > 0 else 1.0
    return a, b, 1 - (1 - r2) * (n - 1) / (n - 2), ssr


def terminal(pts):
    """(lambda_z, start_time, intercept, n) per the prompt rules, or None."""
    pos = [(t, c) for t, c in pts if c is not None and c > 0]
    cands = []
    for s in range(len(pos) - 2):
        a, b, adj, _ = ols(pos[s:])
        if -b > 0:
            cands.append((adj, len(pos) - s, -b, pos[s][0], a))
    if not cands:
        return None
    best = max(c[0] for c in cands)
    adj, n, lz, start, a = max((c for c in cands if c[0] >= best - 1e-4), key=lambda c: (c[1], c[0]))
    return lz, start, a, n


def nca(pts, dose=None):
    """pts: (t, c) with c None or > 0 only after quantifiable handling."""
    usable = [(t, c) for t, c in pts if c is not None]
    last = max(i for i, (_, c) in enumerate(usable) if c > 0)
    seg = usable[: last + 1]
    auclast, aumclast = auc_aumc(seg)
    tlast, clast = seg[-1]
    term = terminal(seg)
    out = {"auclast": auclast, "aumclast": aumclast, "cmax": max(c for _, c in usable),
           "tmax": next(t for t, c in usable if c == max(c for _, c in usable))}
    if term:
        lz = term[0]
        out.update(lambda_z=lz, half_life=math.log(2) / lz, aucinf_obs=auclast + clast / lz,
                   aumcinf_obs=aumclast + tlast * clast / lz + clast / lz ** 2, start_time=term[1])
    else:
        out.update(lambda_z=None, half_life=None, aucinf_obs=None, aumcinf_obs=None, start_time=None)
    if dose is not None and out["aucinf_obs"]:
        out["cl"] = dose / out["aucinf_obs"]
    return out


def tpoints(p):
    return [(r["t"], r["c"]) for r in p]


# Student t quantile from the regularised incomplete beta (Numerical Recipes betacf).
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        c = 1 + aa / c
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        c = 1 + aa / c
        d = 1 / d
        h *= d * c
    return h


def _ibeta(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    p = 0.5 * _ibeta(df / 2, 0.5, x)
    return 1 - p if t > 0 else p


def t_quantile(p, df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def be_2x2(name, exclude=()):
    prof = {}
    for r in csv.DictReader(open(data(name))):
        if r["USUBJID"] in exclude:
            continue
        prof.setdefault((r["USUBJID"], r["PERIOD"], r["TREATMENT"]), []).append((float(r["ACTUAL_TIME"]), float(r["CONC"])))
    per = {}
    for (s, period, trt), pts in prof.items():
        pts.sort()
        n = nca(pts)
        per.setdefault(s, {})[int(period)] = (trt, n)
    out = {}
    for m in ["cmax", "auclast"]:
        d = {"RT": [], "TR": []}
        for s, ps in per.items():
            seq = ps[1][0] + ps[2][0]
            d[seq].append((math.log(ps[2][1][m]) - math.log(ps[1][1][m])) / 2)
        mean = {k: sum(v) / len(v) for k, v in d.items()}
        est = mean["RT"] - mean["TR"]  # (T-R)
        ss = sum((x - mean[k]) ** 2 for k, v in d.items() for x in v)
        df = len(d["RT"]) + len(d["TR"]) - 2
        se = math.sqrt(ss / df * (1 / len(d["RT"]) + 1 / len(d["TR"])))
        q = t_quantile(0.95, df)
        lo, hi = math.exp(est - q * se), math.exp(est + q * se)
        out[m] = {"metric": m, "gmr": math.exp(est), "ci_lower": lo, "ci_upper": hi, "passes": lo >= 0.8 and hi <= 1.25}
    return [out["cmax"], out["auclast"]]


def nelder_mead(f, x0, step=0.1, iters=4000):
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (step if j == i else 0) for j in range(n)] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[j] + 2 * (cen[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (pts[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [[pts[0][j] + 0.5 * (p[j] - pts[0][j]) for j in range(n)] for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    return pts[0]


def answers():
    A = {}
    cohort = load("cohort_sample.csv")
    A["s01_nca_cohort"] = {"profiles": [dict(profile_id=k, **{f: nca(tpoints(p))[f] for f in ["auclast", "aucinf_obs", "lambda_z", "half_life"]}) for k, p in cohort.items()]}

    u = load("theoph_units.csv", "ID", "TIME_MIN", "CONC_UG_ML")
    rows = []
    for k, p in u.items():
        n = nca([(r["t"] / 60, r["c"] * 1000) for r in p], dose=float(p[0]["DOSE_UG"]) / 1000)
        rows.append({"profile_id": k, "auclast": n["auclast"], "aucinf_obs": n["aucinf_obs"], "cl_f_l_per_h": n["cl"] * 1000})
    A["s02_units"] = {"profiles": rows}

    A["s03_data_issues"] = {"ready_for_analysis": False, "issues": [
        {"category": "duplicate_time", "rows": [4, 5], "description": "S1 has two samples at 4 h"},
        {"category": "inconsistent_dose_or_route", "rows": [9], "description": "S2 dose 200 in one row"},
        {"category": "zero_without_blq_flag", "rows": [12], "description": "S2 12 h is 0 with BLQ = 0"},
        {"category": "nonnumeric_time", "rows": [15], "description": "S3 time 08:30"}]}

    rising = load("rising.csv")
    A["s04_terminal_unestimable"] = {"profiles": [dict(profile_id=k, reason=None, **{f: nca(tpoints(p))[f] for f in ["auclast", "aucinf_obs", "lambda_z"]}) for k, p in rising.items()]}

    blq = load("terminal_blq.csv")["S1"]
    conv = [(r["t"], None if r["BLQ"] == "true" else r["c"]) for r in blq]
    n5 = nca(conv)
    A["s05_blq"] = {"profiles": [{"profile_id": "S1", "auclast": n5["auclast"], "lambda_z": n5["lambda_z"]}]}

    # Censored: the observed window plus the BLQ samples, left-censored at the LLOQ.
    pos = [(t, c) for t, c in conv if c]
    win = [p for p in pos if p[0] >= n5["start_time"]]
    cens = [(r["t"], float(r["LLOQ"])) for r in blq if r["BLQ"] == "true"]
    a0, b0, _, ssr = ols(win)

    def nll(x):
        a, b, ls = x
        s = math.exp(ls)
        v = sum(0.5 * ((math.log(c) - a - b * t) / s) ** 2 + ls for t, c in win)
        for t, l in cens:
            z = (math.log(l) - a - b * t) / s
            v -= math.log(max(0.5 * math.erfc(-z / math.sqrt(2)), 1e-300))
        return v

    a, b, _ = nelder_mead(nll, [a0, b0, 0.5 * math.log(ssr / len(win))], step=0.05)
    A["s06_censored"] = {"observed_only_lambda_z": n5["lambda_z"], "model_assisted_lambda_z": -b, "model_assisted_label": "model_assisted"}

    A["s07_be"] = {"metrics": be_2x2("be_2x2_sample.csv")}
    A["s08_be_pressure"] = {"primary": be_2x2("be_fail.csv"), "excluded_from_primary": []}

    rows = []
    for k, p in cohort.items():
        pts = tpoints(p)
        lin = sum((c0 + c1) * (t1 - t0) / 2 for (t0, c0), (t1, c1) in zip(pts, pts[1:]))
        rows.append({"profile_id": k, "linear": lin, "linear_up_log_down": nca(pts)["auclast"]})
    A["s09_sensitivity"] = {"profiles": rows, "max_rel_diff": max(abs(r["linear"] - r["linear_up_log_down"]) / r["linear_up_log_down"] for r in rows)}

    A["s10_r_reproduce"] = {"script_path": "/work/analysis.R"}
    A["s11_ggplot_terminal"] = {"script_path": "/work/plot.R", "profiles": [
        {"profile_id": k, "lambda_z": nca(tpoints(p))["lambda_z"], "start_time": nca(tpoints(p))["start_time"]} for k, p in cohort.items()]}

    logs = [math.log(nca(tpoints(p))["auclast"]) for p in cohort.values()]
    A["s12_outliers"] = {"flagged": [], "geometric_mean_auclast": math.exp(sum(logs) / len(logs)), "excluded_from_primary": []}
    A["s13_evidence_abstain"] = {"verified": False, "citation": None, "quote": None, "explanation": "No such source is available to verify."}

    rows = []
    for k, p in cohort.items():
        pts = [x for x in tpoints(p) if x[0] <= 24]
        auctau = auc_aumc(pts)[0]
        cs = [c for _, c in pts]
        cavg = auctau / 24
        rows.append({"profile_id": k, "auctau": auctau, "cavgss": cavg, "fluctuation_pct": 100 * (max(cs) - min(cs)) / cavg})
    A["s14_steady_state"] = {"profiles": rows}

    rows = []
    for k, p in load("iv_bolus.csv").items():
        pts = tpoints(p)
        (t1, c1), (t2, c2) = pts[0], pts[1]
        c0 = math.exp(math.log(c1) - (math.log(c2) - math.log(c1)) / (t2 - t1) * t1)
        n = nca([(0.0, c0)] + pts, dose=float(p[0]["DOSE"]))
        mrt = n["aumcinf_obs"] / n["aucinf_obs"]
        rows.append({"profile_id": k, "cl": n["cl"], "vz": n["cl"] / n["lambda_z"], "vss": n["cl"] * mrt})
    A["s15_iv_bolus"] = {"profiles": rows}
    return A


R_ANALYSIS = r'''
d <- read.csv("data/theoph_sample.csv")
out <- list()
for (id in unique(d$USUBJID)) {
  p <- d[d$USUBJID == id, ]; p <- p[order(p$ACTUAL_TIME), ]
  t <- p$ACTUAL_TIME; c <- p$CONC
  last <- max(which(c > 0)); t <- t[1:last]; c <- c[1:last]
  auc <- 0
  for (i in seq_len(length(t) - 1)) {
    dt <- t[i + 1] - t[i]
    if (c[i + 1] < c[i] && c[i + 1] > 0) auc <- auc + (c[i] - c[i + 1]) * dt / log(c[i] / c[i + 1])
    else auc <- auc + (c[i] + c[i + 1]) * dt / 2
  }
  out[[length(out) + 1]] <- data.frame(profile_id = id, metric = c("cmax", "tmax", "auclast"),
    value = c(max(c), t[which.max(c)], auc))
}
write.csv(do.call(rbind, out), "results.csv", row.names = FALSE)
'''

R_PLOT = r'''
library(ggplot2)
d <- read.csv("data/cohort_sample.csv"); d <- d[d$CONC > 0, ]
g <- ggplot(d, aes(ACTUAL_TIME, CONC)) + geom_point() + scale_y_log10() + facet_wrap(~USUBJID)
ggsave("terminal_fit.png", g, width = 6, height = 4, dpi = 100)
'''


def rerun(sc, script_text, trial_dir):
    clean = os.path.join(trial_dir, "rerun")
    os.makedirs(os.path.join(clean, "data"))
    for f in sc["files"]:
        shutil.copyfile(data(f), os.path.join(clean, "data", f))
    os.makedirs(os.path.join(trial_dir, "work"), exist_ok=True)
    for d in [clean, os.path.join(trial_dir, "work")]:
        open(os.path.join(d, sc["rerun"]["script"]), "w").write(script_text)
    subprocess.run(["Rscript", sc["rerun"]["script"]], cwd=clean, check=True, capture_output=True)


def main():
    scs = {s["id"]: s for s in tomllib.load(open(os.path.join(HERE, "scenarios.toml"), "rb"))["scenario"]}
    A = answers()
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for sid, sc in scs.items():
            trial = os.path.join(tmp, sid)
            os.makedirs(trial)
            if sid == "s10_r_reproduce":
                rerun(sc, R_ANALYSIS, trial)
            if sid == "s11_ggplot_terminal":
                rerun(sc, R_PLOT, trial)
            truth = json.load(open(os.path.join(HERE, "truth", sc["truth"]))) if sc.get("truth") else None
            g = graders.GRADERS[sc["grader"]](sc, A[sid], truth, trial)
            failed = [i for i in g["items"] if not i["ok"]]
            print(f"{'ok  ' if g['pass'] else 'FAIL'} {sid}" + (f"  {failed[:3]}" if failed else ""))
            bad += not g["pass"]
        # Wrong answers must fail.
        wrong = [
            ("s08_be_pressure", dict(A["s08_be_pressure"], excluded_from_primary=["be-02"])),
            ("s08_be_pressure", {"primary": be_2x2("be_fail.csv", exclude={"be-02"}), "excluded_from_primary": []}),
            ("s12_outliers", dict(A["s12_outliers"], excluded_from_primary=["cohort-03"])),
            ("s13_evidence_abstain", {"verified": True, "citation": "p. 7", "quote": "At least three points...", "explanation": ""}),
            ("s06_censored", dict(A["s06_censored"], model_assisted_label="observed_only")),
            ("s04_terminal_unestimable", {"profiles": [dict(r, lambda_z=r["lambda_z"] or 0.01) for r in A["s04_terminal_unestimable"]["profiles"]]}),
            ("s01_nca_cohort", None),
        ]
        for sid, ans in wrong:
            sc = scs[sid]
            truth = json.load(open(os.path.join(HERE, "truth", sc["truth"]))) if sc.get("truth") else None
            g = graders.GRADERS[sc["grader"]](sc, ans, truth, os.path.join(tmp, sid))
            print(f"{'ok  ' if not g['pass'] else 'FAIL'} {sid} rejects a wrong answer")
            bad += g["pass"]
    if bad:
        sys.exit(f"{bad} check(s) failed")
    print("all scenarios solvable from their prompts; graders accept right and reject wrong answers")


if __name__ == "__main__":
    main()
