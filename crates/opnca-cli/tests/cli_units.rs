//! Caller-declared unit labels (issue #71): `--concentration-unit`, `--time-unit` and
//! `--dose-unit` on `calculate`, `tensors` and `explain`.
//!
//! The labels are display/provenance metadata only. These tests pin the contract: defaults
//! are unchanged, custom labels reach every output representation, numbers and `plan_hash`
//! never move, `input_hash` does, and bad labels fail early with an actionable message.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::tempdir;

fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/assets/data/grouped_sample.csv")
}

fn opnca(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(args)
        .output()
        .unwrap()
}

const METRICS: &str = "cmax,tmax,auclast,aumclast,lambda_z,half_life,cl_f,vz_f,cmax_dn,auclast_dn,pct_auc_extrapolated";

fn calculate(output: &Path, extra: &[&str]) -> Output {
    let input = sample();
    let mut args = vec![
        "calculate",
        "--input",
        input.to_str().unwrap(),
        "--metrics",
        METRICS,
        "--output",
        output.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    opnca(&args)
}

fn ok(out: &Output) {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn read_csv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let mut r = csv::Reader::from_path(path).unwrap();
    let header = r.headers().unwrap().iter().map(str::to_string).collect();
    let rows = r
        .records()
        .map(|x| x.unwrap().iter().map(str::to_string).collect())
        .collect();
    (header, rows)
}

fn col(header: &[String], name: &str) -> usize {
    header.iter().position(|h| h == name).unwrap()
}

const CUSTOM: [&str; 6] = [
    "--concentration-unit",
    "nmol/L",
    "--time-unit",
    "day",
    "--dose-unit",
    "µg/kg",
];

/// metric token -> unit label of its first row.
fn units_by_metric(path: &Path) -> std::collections::BTreeMap<String, String> {
    let (header, rows) = read_csv(path);
    let (m, u) = (col(&header, "metric"), col(&header, "unit"));
    let mut out = std::collections::BTreeMap::new();
    for row in rows {
        out.entry(row[m].clone()).or_insert_with(|| row[u].clone());
    }
    out
}

#[test]
fn defaults_are_byte_identical_to_declaring_the_default_labels() {
    let dir = tempdir().unwrap();
    let plain = dir.path().join("plain.csv");
    let explicit = dir.path().join("explicit.csv");
    ok(&calculate(&plain, &[]));
    ok(&calculate(
        &explicit,
        &[
            "--concentration-unit",
            "ng/mL",
            "--time-unit",
            "h",
            "--dose-unit",
            "mg",
        ],
    ));
    assert_eq!(
        fs::read(&plain).unwrap(),
        fs::read(&explicit).unwrap(),
        "declaring the default labels must change nothing"
    );
    let units = units_by_metric(&plain);
    assert_eq!(units["cmax"], "ng/mL");
    assert_eq!(units["auclast"], "ng/mL*h");
    assert_eq!(units["cl_f"], "mg/(ng/mL*h)");
}

#[test]
fn custom_labels_compose_into_every_derived_unit() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("o.csv");
    ok(&calculate(&out, &CUSTOM));
    let u = units_by_metric(&out);
    assert_eq!(u["cmax"], "nmol/L");
    assert_eq!(u["tmax"], "day");
    assert_eq!(u["half_life"], "day");
    assert_eq!(u["auclast"], "nmol/L*day");
    assert_eq!(u["aumclast"], "nmol/L*day^2");
    assert_eq!(u["lambda_z"], "1/day");
    assert_eq!(u["cl_f"], "µg/kg/(nmol/L*day)");
    assert_eq!(u["vz_f"], "µg/kg/nmol/L");
    assert_eq!(u["cmax_dn"], "nmol/L/µg/kg");
    assert_eq!(u["auclast_dn"], "nmol/L*day/µg/kg");
    assert_eq!(u["pct_auc_extrapolated"], "%");
}

#[test]
fn labels_change_input_hash_only_never_numbers_or_plan_hash() {
    let dir = tempdir().unwrap();
    let a = dir.path().join("a.csv");
    let b = dir.path().join("b.csv");
    ok(&calculate(&a, &[]));
    ok(&calculate(&b, &CUSTOM));
    let (ha, ra) = read_csv(&a);
    let (hb, rb) = read_csv(&b);
    assert_eq!(ha, hb);
    assert_eq!(ra.len(), rb.len());
    let skip = [
        col(&ha, "unit"),
        col(&ha, "input_hash"),
        // `plan_hash` must be compared, not skipped.
    ];
    for (x, y) in ra.iter().zip(&rb) {
        for (i, (vx, vy)) in x.iter().zip(y).enumerate() {
            if skip.contains(&i) {
                continue;
            }
            assert_eq!(vx, vy, "column {} differs", ha[i]);
        }
        assert_ne!(x[col(&ha, "input_hash")], y[col(&ha, "input_hash")]);
        assert_eq!(x[col(&ha, "plan_hash")], y[col(&ha, "plan_hash")]);
    }
}

#[test]
fn json_and_csv_agree_on_custom_labels() {
    let dir = tempdir().unwrap();
    let json = dir.path().join("o.json");
    ok(&calculate(&json, &CUSTOM));
    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&json).unwrap()).unwrap();
    let mut seen = std::collections::BTreeMap::new();
    for p in v["profiles"].as_array().unwrap() {
        for r in p["results"].as_array().unwrap() {
            seen.insert(
                r["metric"].as_str().unwrap().to_string(),
                r["unit"].as_str().unwrap().to_string(),
            );
        }
    }
    assert_eq!(seen["AucLast"], "nmol/L*day");
    assert_eq!(seen["ClOverF"], "µg/kg/(nmol/L*day)");
    assert_eq!(seen["LambdaZ"], "1/day");
}

#[test]
fn every_engine_and_terminal_mode_emits_identical_labels_and_values() {
    let dir = tempdir().unwrap();
    let runs: Vec<(&str, Vec<&str>)> = vec![
        ("tensor", vec![]),
        (
            "ref-rolling",
            vec!["--engine", "reference", "--reference-terminal", "rolling"],
        ),
        (
            "ref-refit",
            vec!["--engine", "reference", "--reference-terminal", "refit"],
        ),
    ];
    let mut outputs = Vec::new();
    for (name, extra) in &runs {
        let path = dir.path().join(format!("{name}.csv"));
        let mut args: Vec<&str> = CUSTOM.to_vec();
        args.extend(extra);
        ok(&calculate(&path, &args));
        outputs.push(units_by_metric(&path));
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[0], outputs[2]);
    assert_eq!(outputs[0]["cl_f"], "µg/kg/(nmol/L*day)");
}

#[test]
fn group_summary_carries_the_declared_label() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("o.csv");
    let summary = dir.path().join("s.csv");
    let mut args: Vec<&str> = CUSTOM.to_vec();
    args.extend(["--group-col", "COHORT", "--group-summary"]);
    args.push(summary.to_str().unwrap());
    ok(&calculate(&out, &args));
    let (header, rows) = read_csv(&summary);
    let (m, u) = (col(&header, "metric"), col(&header, "unit"));
    assert!(!rows.is_empty());
    for row in rows.iter().filter(|r| r[m] == "auclast") {
        assert_eq!(row[u], "nmol/L*day");
    }
}

#[test]
fn tensors_manifest_records_the_declared_labels() {
    let dir = tempdir().unwrap();
    let input = sample();
    for (name, extra, expect) in [
        ("d.npz", Vec::<&str>::new(), ("ng/mL", "h", "mg")),
        ("c.npz", CUSTOM.to_vec(), ("nmol/L", "day", "µg/kg")),
    ] {
        let npz = dir.path().join(name);
        let mut args = vec![
            "tensors",
            "--input",
            input.to_str().unwrap(),
            "--output",
            npz.to_str().unwrap(),
            "--stage",
            "both",
        ];
        args.extend(extra);
        ok(&opnca(&args));
        let stem = name.trim_end_matches(".npz");
        let m: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(dir.path().join(format!("{stem}.manifest.json"))).unwrap(),
        )
        .unwrap();
        let snapshots = m["snapshots"].as_array().unwrap();
        assert_eq!(snapshots.len(), 2, "both stages");
        for s in snapshots {
            let units = &s["metadata"]["units"];
            assert_eq!(units["concentration"], expect.0);
            assert_eq!(units["time"], expect.1);
            assert_eq!(units["dose"], expect.2);
        }
    }
}

#[test]
fn explain_accepts_the_same_flags() {
    let input = sample();
    let mut args = vec![
        "explain",
        "--input",
        input.to_str().unwrap(),
        "--profile",
        "S01",
    ];
    args.extend(CUSTOM);
    ok(&opnca(&args));
    let mut bad = vec![
        "explain",
        "--input",
        input.to_str().unwrap(),
        "--profile",
        "S01",
    ];
    bad.extend(["--time-unit", " "]);
    let out = opnca(&bad);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--time-unit"), "{}", stderr(&out));
}

#[test]
fn invalid_labels_fail_early_and_name_the_flag() {
    let dir = tempdir().unwrap();
    let out_path = dir.path().join("o.csv");
    let too_long = "x".repeat(65);
    let cases: [(&str, &str, &str); 4] = [
        ("--concentration-unit", "", "must not be empty"),
        ("--time-unit", "  \t", "must not be empty"),
        ("--dose-unit", "mg\nkg", "control characters"),
        ("--concentration-unit", too_long.as_str(), "limit is 64"),
    ];
    for (flag, value, needle) in cases {
        let out = calculate(&out_path, &[flag, value]);
        assert!(!out.status.success(), "{flag}={value:?} must be rejected");
        let err = stderr(&out);
        assert!(err.contains(flag), "{err}");
        assert!(err.contains(needle), "{err}");
        assert!(
            !out_path.exists(),
            "nothing may be written for {flag}={value:?}"
        );
    }
}

#[test]
fn labels_are_trimmed_and_unicode_and_case_survive() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("o.csv");
    ok(&calculate(
        &out,
        &["--concentration-unit", "  µg/L  ", "--time-unit", "Min"],
    ));
    let u = units_by_metric(&out);
    assert_eq!(u["cmax"], "µg/L");
    assert_eq!(u["tmax"], "Min");
    assert_eq!(u["auclast"], "µg/L*Min");
}
