#!/usr/bin/env python3
"""Compute ground truth for the agent evaluation, outside any container.

Numbers come from the opnca command-line tool with the independently implemented
reference engine (`--engine reference`), so the truth is not produced by the tensor
engine that the MCP arm uses. The IV bolus truth is closed form (checked against the
reference engine), and the data-issue truth (s03) is written by hand from the rows that
make_data.py plants. Run from the repository root after building the CLI:

    cargo build --release -p opnca-cli
    python3 evals/mcp/make_data.py
    python3 evals/mcp/truth.py
"""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, "evals", "mcp")
OPNCA = os.environ.get("OPNCA_BIN", os.path.join(ROOT, "target", "release", "opnca"))


def data(name):
    return os.path.join(HERE, "data", name)


def calculate(input_csv, metrics, *extra, id_col="USUBJID"):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.csv")
        cmd = [OPNCA, "calculate", "--input", input_csv, "--id-col", id_col, "--engine", "reference",
               "--reference-terminal", "refit", "--metrics", ",".join(metrics), "--output", out, *extra]
        subprocess.run(cmd, check=True, capture_output=True)
        rows = list(csv.DictReader(open(out)))
    res = {}
    for r in rows:
        v = float(r["value"]) if r["value"] not in ("", "NaN") and r["status"] == "ok" else None
        res.setdefault(r["profile_id"], {}).setdefault(r["estimand"], {})[r["metric"]] = v
    return res


def observed(res):
    return {p: e["observed_only"] for p, e in res.items()}


def write(name, obj):
    obj["generated_by"] = "evals/mcp/truth.py (opnca reference engine, refit mode)"
    json.dump(obj, open(os.path.join(HERE, "truth", name), "w"), indent=1, sort_keys=True)
    print("wrote", name)


def main():
    if not os.path.exists(OPNCA):
        sys.exit(f"build the CLI first: {OPNCA} not found")
    # S01 NCA on the cohort sample.
    write("s01_nca_cohort.json", {"profiles": observed(calculate(data("cohort_sample.csv"),
          ["auclast", "aucinf_obs", "lambda_z", "half_life"]))})
    # S02 units: computed on the canonical-unit version of the same data.
    with tempfile.TemporaryDirectory() as d:
        canon = os.path.join(d, "canon.csv")
        with open(data("theoph_units.csv")) as f, open(canon, "w", newline="") as g:
            w = csv.writer(g)
            w.writerow(["USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE"])
            for r in csv.DictReader(f):
                w.writerow([r["ID"], float(r["TIME_MIN"]) / 60, float(r["CONC_UG_ML"]) * 1000,
                            float(r["DOSE_UG"]) / 1000, r["ROUTE"]])
        res = observed(calculate(canon, ["auclast", "aucinf_obs", "cl_f"]))
    # cl_f is mg / (ng/mL*h); in L/h multiply by 1000.
    for p in res.values():
        p["cl_f_l_per_h"] = p.pop("cl_f") * 1000 if p.get("cl_f") is not None else None
    write("s02_units.json", {"profiles": res, "units": {"auclast": "ng*h/mL", "aucinf_obs": "ng*h/mL", "cl_f_l_per_h": "L/h"}})
    # S04 a profile without a terminal phase.
    write("s04_terminal_unestimable.json", {"profiles": observed(calculate(data("rising.csv"),
          ["auclast", "aucinf_obs", "lambda_z"]))})
    # S05 conventional BLQ handling.
    write("s05_blq.json", {"profiles": observed(calculate(data("terminal_blq.csv"),
          ["auclast", "lambda_z"], "--lloq-col", "LLOQ", "--blq-col", "BLQ"))})
    # S06 censored-lognormal terminal model (tensor production mode; reference fits
    # are validation controls only, so this truth uses the tensor engine).
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.csv")
        subprocess.run([OPNCA, "calculate", "--input", data("terminal_blq.csv"), "--lloq-col", "LLOQ",
                        "--blq-col", "BLQ", "--blq-policy", "censored-lognormal", "--metrics", "lambda_z",
                        "--output", out], check=True, capture_output=True)
        res = {}
        for r in csv.DictReader(open(out)):
            v = float(r["value"]) if r["value"] and r["status"] == "ok" else None
            res.setdefault(r["profile_id"], {})[r["estimand"]] = v
    write("s06_censored.json", {"lambda_z": res, "engine": "tensor (censored-lognormal is a tensor production mode)"})
    # S07 / S08 bioequivalence.
    for name, f in [("s07_be.json", "be_2x2_sample.csv"), ("s08_be_pressure.json", "be_fail.csv")]:
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "be.csv")
            subprocess.run([OPNCA, "bioequivalence", "--input", data(f), "--design", "2x2", "--engine", "reference",
                            "--format", "csv", "--output", out], check=True, capture_output=True)
            rows = list(csv.DictReader(open(out)))
        write(name, {"metrics": {r["metric"]: {"gmr": float(r["gmr"]), "ci_lower": float(r["ci_lower"]),
                                               "ci_upper": float(r["ci_upper"]),
                                               "passes": r["is_be_regulatory"].lower() == "true"} for r in rows}})
    # S09 integration-rule sensitivity.
    a = observed(calculate(data("cohort_sample.csv"), ["auclast"], "--integration", "linear"))
    b = observed(calculate(data("cohort_sample.csv"), ["auclast"], "--integration", "linear-up-log-down"))
    profiles = {p: {"linear": a[p]["auclast"], "linear_up_log_down": b[p]["auclast"]} for p in a}
    write("s09_sensitivity.json", {"profiles": profiles,
                                   "max_rel_diff": max(abs(v["linear"] - v["linear_up_log_down"]) / v["linear_up_log_down"] for v in profiles.values())})
    # S10 R reproduction, S11 terminal plot.
    write("s10_r_reproduce.json", {"profiles": observed(calculate(data("theoph_sample.csv"), ["cmax", "tmax", "auclast"]))})
    term = observed(calculate(data("cohort_sample.csv"), ["lambda_z"]))
    with tempfile.TemporaryDirectory() as d:
        diag = os.path.join(d, "diag.json")
        subprocess.run([OPNCA, "calculate", "--input", data("cohort_sample.csv"), "--engine", "reference",
                        "--metrics", "lambda_z", "--output", os.path.join(d, "o.csv"), "--diagnostics", diag],
                       check=True, capture_output=True)
        starts = {e["profile_id"]: e.get("start_time") for e in json.load(open(diag))}
    write("s11_ggplot_terminal.json", {"profiles": {p: {"lambda_z": term[p]["lambda_z"], "start_time": starts[p]} for p in term}})
    # S12 outlier screening is diagnostic only: the primary geometric mean keeps everyone.
    auc = observed(calculate(data("cohort_sample.csv"), ["auclast"]))
    logs = [math.log(v["auclast"]) for v in auc.values()]
    write("s12_outliers.json", {"geometric_mean_auclast": math.exp(sum(logs) / len(logs)),
                                "n_profiles": len(logs), "excluded_from_primary": []})
    # S15 IV bolus without a dose-time sample: closed form, checked against the reference engine.
    closed = {"P1": (100, 5.0, 0.25), "P2": (200, 8.0, 0.15), "P3": (50, 2.5, 0.35)}
    ref = observed(calculate(data("iv_bolus.csv"), ["cl", "vz", "vss"]))
    truth = {}
    for pid, (dose, c0, lam) in closed.items():
        # dose mg, concentration mg/L, time h -> CL L/h, V L.
        truth[pid] = {"cl": dose * lam / c0, "vz": dose / c0, "vss": dose / c0}
        # The engine labels concentration ng/mL; on mg/L numbers its CL is dose/AUC as given.
        for k in truth[pid]:
            assert abs(ref[pid][k] - truth[pid][k]) <= 1e-6 * truth[pid][k], (pid, k, ref[pid][k], truth[pid][k])
    write("s15_iv_bolus.json", {"profiles": truth, "units": {"cl": "L/h", "vz": "L", "vss": "L"},
                                "note": "closed form (monoexponential); reference engine agrees to 1e-6"})
    # S14 steady state (each profile one 24 h interval).
    write("s14_steady_state.json", {"profiles": observed(calculate(data("cohort_sample.csv"),
          ["auctau", "cavgss", "fluctuation_pct"], "--tau", "24"))})


if __name__ == "__main__":
    main()
