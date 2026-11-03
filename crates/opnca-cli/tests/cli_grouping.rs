//! Grouping columns (issue #68): `calculate --group-col ... --group-summary` and
//! `tensors --group-col`. Grouping is profile metadata: it labels results and drives
//! grouped summaries but never changes an estimate or a provenance hash.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::tempdir;

/// Twelve profiles: COHORT 1 (10 mg, arms A/B alternating) and COHORT 2 (20 and 40 mg).
fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/assets/data/grouped_sample.csv")
}

fn opnca(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(args)
        .output()
        .unwrap()
}

fn calculate(input: &Path, output: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "calculate",
        "--input",
        input.to_str().unwrap(),
        "--metrics",
        "cmax,auclast,lambda_z",
        "--output",
        output.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    opnca(&args)
}

fn ok(out: &Output) -> String {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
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

#[test]
fn labels_follow_profile_id_and_estimates_are_unchanged() {
    let dir = tempdir().unwrap();
    let plain = dir.path().join("plain.csv");
    let grouped = dir.path().join("grouped.csv");
    ok(&calculate(&sample(), &plain, &[]));
    ok(&calculate(
        &sample(),
        &grouped,
        &[
            "--group-col",
            "COHORT",
            "--group-col",
            "ARM",
            "--group-col",
            "DOSE",
        ],
    ));
    let (h_plain, r_plain) = read_csv(&plain);
    let (h_grouped, r_grouped) = read_csv(&grouped);
    assert_eq!(&h_grouped[..4], &["profile_id", "COHORT", "ARM", "DOSE"]);
    // Dropping the three group columns gives the ungrouped file exactly, including
    // plan_hash and input_hash.
    assert_eq!(h_plain[0], h_grouped[0]);
    assert_eq!(&h_plain[1..], &h_grouped[4..]);
    assert_eq!(r_plain.len(), r_grouped.len());
    for (p, g) in r_plain.iter().zip(&r_grouped) {
        assert_eq!(p[0], g[0]);
        assert_eq!(&p[1..], &g[4..]);
    }
    let s07 = r_grouped.iter().find(|r| r[0] == "S07").unwrap();
    assert_eq!(&s07[1..4], &["2", "A", "20"]);

    let json_path = dir.path().join("grouped.json");
    ok(&calculate(
        &sample(),
        &json_path,
        &["--group-col", "ARM", "--group-col", "COHORT"],
    ));
    let v: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(v["group_columns"], serde_json::json!(["ARM", "COHORT"]));
    assert_eq!(
        v["profiles"][0]["groups"],
        serde_json::json!({"ARM": "A", "COHORT": "1"})
    );
    let plain_json = dir.path().join("plain.json");
    ok(&calculate(&sample(), &plain_json, &[]));
    let p: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&plain_json).unwrap()).unwrap();
    assert!(p.get("group_columns").is_none());
    assert!(p["profiles"][0].get("groups").is_none());
    assert_eq!(p["profiles"][0]["results"], v["profiles"][0]["results"]);
}

#[test]
fn summaries_by_one_two_and_three_columns() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("out.csv");
    let counts = |cols: &[&str]| -> Vec<(Vec<String>, usize)> {
        let summary = dir.path().join(format!("sum-{}.csv", cols.join("-")));
        let mut extra: Vec<&str> = Vec::new();
        for c in cols {
            extra.extend(["--group-col", c]);
        }
        extra.extend(["--group-summary", summary.to_str().unwrap()]);
        let o = calculate(&sample(), &out, &extra);
        ok(&o);
        assert!(String::from_utf8_lossy(&o.stdout).contains("group summary row(s)"));
        let (h, rows) = read_csv(&summary);
        assert_eq!(&h[..cols.len()], cols);
        let (m, n) = (col(&h, "metric"), col(&h, "n_profiles"));
        rows.iter()
            .filter(|r| r[m] == "cmax")
            .map(|r| (r[..cols.len()].to_vec(), r[n].parse().unwrap()))
            .collect()
    };
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();

    assert_eq!(counts(&[]), vec![(vec![], 12)]);
    assert_eq!(counts(&["COHORT"]), vec![(s(&["1"]), 6), (s(&["2"]), 6)]);
    assert_eq!(
        counts(&["DOSE", "ARM"]),
        vec![
            (s(&["10", "A"]), 3),
            (s(&["10", "B"]), 3),
            (s(&["20", "A"]), 2),
            (s(&["20", "B"]), 1),
            (s(&["40", "B"]), 2),
            (s(&["40", "A"]), 1),
        ]
    );
    let three = counts(&["COHORT", "ARM", "DOSE"]);
    assert_eq!(three.len(), 6);
    assert_eq!(three.iter().map(|(_, n)| n).sum::<usize>(), 12);

    // The cohort-1 cmax mean equals the mean of the per-profile values.
    let summary = dir.path().join("sum-COHORT.csv");
    let (h, rows) = read_csv(&summary);
    let row = rows
        .iter()
        .find(|r| r[0] == "1" && r[col(&h, "metric")] == "cmax")
        .unwrap();
    let mean: f64 = row[col(&h, "mean")].parse().unwrap();
    let (ho, ro) = read_csv(&out);
    let vals: Vec<f64> = ro
        .iter()
        .filter(|r| r[col(&ho, "COHORT")] == "1" && r[col(&ho, "metric")] == "cmax")
        .map(|r| r[col(&ho, "value")].parse().unwrap())
        .collect();
    assert_eq!(vals.len(), 6);
    let expected = vals.iter().sum::<f64>() / 6.0;
    assert!(
        (mean - expected).abs() <= 1e-12 * expected,
        "{mean} vs {expected}"
    );
    assert_eq!(row[col(&h, "estimand")], "observed_only");
    assert_eq!(row[col(&h, "n_contributing")], "6");

    // JSON summary.
    let sj = dir.path().join("sum.json");
    ok(&calculate(
        &sample(),
        &out,
        &[
            "--group-col",
            "ARM",
            "--group-summary",
            sj.to_str().unwrap(),
        ],
    ));
    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&sj).unwrap()).unwrap();
    assert_eq!(v["schema_version"], "opnca-group-summary/v1");
    assert_eq!(v["rows"][0]["group"], serde_json::json!({"ARM": "A"}));
    assert_eq!(v["rows"][0]["n_profiles"], 6);
}

fn with_edit(dir: &Path, edit: impl Fn(&str, usize) -> String) -> PathBuf {
    let text = fs::read_to_string(sample()).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for (i, line) in lines.iter_mut().enumerate().skip(1) {
        *line = edit(line, i);
    }
    let path = dir.join("edited.csv");
    fs::write(&path, lines.join("\n") + "\n").unwrap();
    path
}

#[test]
fn inconsistent_group_value_within_a_profile_is_an_error() {
    let dir = tempdir().unwrap();
    // S01's second row says ARM B.
    let input = with_edit(dir.path(), |line, i| {
        if i == 2 {
            line.replace(",A", ",B")
        } else {
            line.to_string()
        }
    });
    let out = calculate(&input, &dir.path().join("o.csv"), &["--group-col", "ARM"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("\"ARM\" is not constant within profile \"S01\""),
        "{err}"
    );
    // Without the grouping column the same file runs.
    ok(&calculate(&input, &dir.path().join("o.csv"), &[]));
}

#[test]
fn missing_group_values_are_their_own_level_with_a_note() {
    let dir = tempdir().unwrap();
    // S12 has no ARM on any row; S11 says NA.
    let input = with_edit(dir.path(), |line, _| {
        if line.starts_with("S12,") {
            line.trim_end_matches('B').trim_end_matches('A').to_string()
        } else if line.starts_with("S11,") {
            format!("{}NA", line.trim_end_matches('B').trim_end_matches('A'))
        } else {
            line.to_string()
        }
    });
    let summary = dir.path().join("sum.csv");
    let out = dir.path().join("o.csv");
    let stderr = ok(&calculate(
        &input,
        &out,
        &[
            "--group-col",
            "ARM",
            "--group-summary",
            summary.to_str().unwrap(),
        ],
    ));
    assert!(
        stderr.contains("grouping column \"ARM\" is missing for 2 profile(s)"),
        "{stderr}"
    );
    let (h, rows) = read_csv(&summary);
    let missing = rows
        .iter()
        .find(|r| r[0].is_empty() && r[col(&h, "metric")] == "cmax")
        .expect("a missing ARM group");
    assert_eq!(missing[col(&h, "n_profiles")], "2");
    let (ho, ro) = read_csv(&out);
    assert!(ro
        .iter()
        .filter(|r| r[0] == "S12" || r[0] == "S11")
        .all(|r| r[col(&ho, "ARM")].is_empty()));
}

#[test]
fn unknown_and_reserved_group_columns_are_rejected() {
    let dir = tempdir().unwrap();
    let out = calculate(
        &sample(),
        &dir.path().join("o.csv"),
        &["--group-col", "SITE"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("SITE"));
    let out = calculate(
        &sample(),
        &dir.path().join("o.csv"),
        &["--group-col", "ARM", "--group-col", "ARM"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("more than once"));
    let input = with_edit(dir.path(), |l, _| l.to_string());
    let text = fs::read_to_string(&input)
        .unwrap()
        .replacen("ARM", "metric", 1);
    fs::write(&input, text).unwrap();
    let out = calculate(
        &input,
        &dir.path().join("o.csv"),
        &["--group-col", "metric"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("reserved"));
}

#[test]
fn tensor_manifest_records_groups_only_when_selected() {
    let dir = tempdir().unwrap();
    let npz = dir.path().join("t.npz");
    let input = sample().to_str().unwrap().to_string();
    let output = npz.to_str().unwrap().to_string();
    let args = |extra: &[&'static str]| -> Vec<String> {
        let mut a: Vec<String> = ["tensors", "--input", &input, "--output", &output]
            .iter()
            .map(|s| s.to_string())
            .collect();
        a.extend(extra.iter().map(|s| s.to_string()));
        a
    };
    let run = |a: Vec<String>| {
        let refs: Vec<&str> = a.iter().map(String::as_str).collect();
        opnca(&refs)
    };
    let read = || -> serde_json::Value {
        serde_json::from_str(&fs::read_to_string(dir.path().join("t.manifest.json")).unwrap())
            .unwrap()
    };
    ok(&run(args(&[])));
    assert!(read().get("profile_groups").is_none());
    ok(&run(args(&[
        "--group-col",
        "COHORT",
        "--group-col",
        "DOSE",
    ])));
    let m = read();
    assert_eq!(
        m["profile_groups"]["columns"],
        serde_json::json!(["COHORT", "DOSE"])
    );
    assert_eq!(
        m["profile_groups"]["values"][0],
        serde_json::json!(["1", "10"])
    );
    assert_eq!(
        m["profile_groups"]["values"][11],
        serde_json::json!(["2", "40"])
    );
}
