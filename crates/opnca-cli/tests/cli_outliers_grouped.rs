//! `opnca outliers --group-col ...` (issue #72): cohort-relative checks are fitted within each
//! comparison group. Kinetic curvature and leave-one-timepoint-out sensitivity are
//! within-profile and unaffected. The pooled output (no `--group-col`) is pinned separately
//! by `cli_parity.rs`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use tempfile::tempdir;

/// Twelve profiles: DOSE 10 (S01-S06), 20 (S07-S09) and 40 (S10-S12).
fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/assets/data/grouped_sample.csv")
}

fn opnca(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(args)
        .output()
        .unwrap()
}

fn outliers(input: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "outliers",
        "--input",
        input.to_str().unwrap(),
        "--metrics",
        "auclast,cmax",
    ];
    args.extend_from_slice(extra);
    opnca(&args)
}

fn stdout_of(out: &Output) -> String {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn json_of(input: &Path, extra: &[&str]) -> Value {
    let mut args = vec!["--format", "json"];
    args.extend_from_slice(extra);
    serde_json::from_str(&stdout_of(&outliers(input, &args))).expect("valid JSON")
}

/// The CSV sections of a combined `--format csv` output, split on blank lines.
fn csv_sections(text: &str) -> Vec<Vec<Vec<String>>> {
    text.split("\n\n")
        .filter(|s| !s.trim().is_empty())
        .map(|section| {
            let mut r = csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(section.as_bytes());
            r.records()
                .map(|x| x.unwrap().iter().map(str::to_string).collect())
                .collect()
        })
        .collect()
}

fn idx(header: &[String], name: &str) -> usize {
    header
        .iter()
        .position(|h| h == name)
        .unwrap_or_else(|| panic!("no column {name} in {header:?}"))
}

fn section_starting<'a>(
    sections: &'a [Vec<Vec<String>>],
    first_column: &str,
) -> &'a Vec<Vec<String>> {
    sections
        .iter()
        .find(|s| s[0][0] == first_column)
        .unwrap_or_else(|| panic!("no section starting with {first_column}"))
}

/// A copy of the sample whose S12 is in a one-profile dose group (80), leaving DOSE 40 with
/// two profiles.
fn sample_with_small_strata(dir: &Path) -> PathBuf {
    let text = fs::read_to_string(sample()).unwrap();
    let edited: String = text
        .lines()
        .map(|l| {
            if l.starts_with("S12,") {
                l.replacen(",40,", ",80,", 1)
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let path = dir.join("small_strata.csv");
    fs::write(&path, edited + "\n").unwrap();
    path
}

#[test]
fn every_flag_row_names_its_stratum_and_the_strata_size() {
    let out = stdout_of(&outliers(
        &sample(),
        &["--group-col", "DOSE", "--format", "csv"],
    ));
    let sections = csv_sections(&out);

    let obs = section_starting(&sections, "profile_id");
    let header = &obs[0];
    let (s, n, p) = (
        idx(header, "stratum"),
        idx(header, "stratum_n_profiles"),
        idx(header, "profile_id"),
    );
    assert!(obs.len() > 1, "fixture must produce triggers");
    for row in &obs[1..] {
        let dose = match row[p].as_str() {
            "S01" | "S02" | "S03" | "S04" | "S05" | "S06" => ("DOSE=10", "6"),
            "S07" | "S08" | "S09" => ("DOSE=20", "3"),
            _ => ("DOSE=40", "3"),
        };
        assert_eq!((row[s].as_str(), row[n].as_str()), dose, "row {row:?}");
    }

    let summary = section_starting(&sections, "tier");
    let h = &summary[0];
    let tiers: Vec<&str> = summary[1..]
        .iter()
        .map(|r| r[idx(h, "tier")].as_str())
        .collect();
    for tier in ["observation", "trajectory", "metric", "bias_sensitivity"] {
        assert!(tiers.contains(&tier), "summary lacks {tier}");
    }
    assert!(summary[1..]
        .iter()
        .all(|r| r[idx(h, "status")] == "computed"));
}

#[test]
fn composite_group_labels_are_quoted_in_csv() {
    let out = stdout_of(&outliers(
        &sample(),
        &[
            "--group-col",
            "COHORT",
            "--group-col",
            "ARM",
            "--format",
            "csv",
        ],
    ));
    assert!(out.contains("\"COHORT=1, ARM=A\""), "{out}");
    // Every row of every section still parses to a rectangular table.
    for section in csv_sections(&out) {
        let width = section[0].len();
        assert!(section.iter().all(|r| r.len() == width));
    }
}

#[test]
fn table_names_the_strata_and_how_flags_are_counted() {
    let out = stdout_of(&outliers(&sample(), &["--group-col", "DOSE"]));
    assert!(out.contains("COMPARISON STRATA: DOSE"), "{out}");
    assert!(out.contains("DOSE=10") && out.contains("DOSE=40"));
    assert!(out.contains("flagged point(s) from"), "{out}");
    assert!(out.contains("rule trigger(s)"));
    assert!(out.contains("Kinetic curvature and leave-one-timepoint-out"));
}

#[test]
fn tensor_and_reference_engines_agree_on_the_grouped_cli() {
    let tensor = json_of(&sample(), &["--group-col", "DOSE", "--engine", "tensor"]);
    let reference = json_of(&sample(), &["--group-col", "DOSE", "--engine", "reference"]);

    assert_eq!(tensor["comparison_strata"], reference["comparison_strata"]);
    let key = |v: &Value| {
        let mut k: Vec<String> = v["observation_screening"]["triggers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                format!(
                    "{}|{}|{}|{}",
                    t["profile_index"], t["time_index"], t["rule"], t["stratum"]
                )
            })
            .collect();
        k.sort();
        k
    };
    assert!(!key(&tensor).is_empty());
    assert_eq!(key(&tensor), key(&reference));
    assert_eq!(
        tensor["trajectory_detection"]["flagged_profiles"],
        reference["trajectory_detection"]["flagged_profiles"]
    );
    for (a, b) in tensor["metric_screening"]
        .as_array()
        .unwrap()
        .iter()
        .zip(reference["metric_screening"].as_array().unwrap())
    {
        assert_eq!(a["outlier_indices"], b["outlier_indices"]);
    }
}

#[test]
fn small_groups_are_reported_not_screened_and_do_not_affect_other_groups() {
    let dir = tempdir().unwrap();
    let input = sample_with_small_strata(dir.path());
    let json = json_of(&input, &["--group-col", "DOSE"]);

    let sizes: Vec<u64> = json["comparison_strata"]["strata"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["n_profiles"].as_u64().unwrap())
        .collect();
    assert_eq!(sizes, vec![6, 3, 2, 1]);

    let traj = json["trajectory_detection"]["strata"].as_array().unwrap();
    assert_eq!(traj[0]["status"]["kind"], "computed");
    assert_eq!(traj[1]["status"]["kind"], "computed");
    for (s, n) in [(2, 2), (3, 1)] {
        assert_eq!(traj[s]["status"]["kind"], "insufficient_profiles");
        assert_eq!(traj[s]["status"]["n_profiles"], n);
        assert_eq!(traj[s]["status"]["min_profiles"], 3);
        assert!(traj[s]["cutoff"].is_null());
    }
    // Profiles of a skipped group are never flagged; their distance is null (NaN).
    let flagged = json["trajectory_detection"]["flagged_profiles"]
        .as_array()
        .unwrap();
    let dist = json["trajectory_detection"]["mahalanobis_distance"]
        .as_array()
        .unwrap();
    for p in 9..12 {
        assert_eq!(flagged[p], false);
        assert!(dist[p].is_null(), "profile {p}");
    }
    // The 1-profile group has no cohort mean; the 2-profile group does.
    let bias = json["bias_sensitivity"][0]["strata"].as_array().unwrap();
    assert_eq!(bias[2]["status"]["kind"], "computed");
    assert_eq!(bias[3]["status"]["kind"], "insufficient_profiles");

    // The other groups are unchanged by the edit: DOSE 10 and 20 hold the same profiles.
    let original = json_of(&sample(), &["--group-col", "DOSE"]);
    assert_eq!(
        original["trajectory_detection"]["strata"][0], traj[0],
        "stratum 0 must not depend on the other strata"
    );
    assert_eq!(original["trajectory_detection"]["strata"][1], traj[1]);

    // The table says so in words, and does not read as a clean result.
    let table = stdout_of(&outliers(&input, &["--group-col", "DOSE"]));
    assert!(table.contains("not screened"), "{table}");
    assert!(table.contains("needs at least 3"));
}

#[test]
fn curvature_and_leave_one_timepoint_out_are_identical_to_the_pooled_run() {
    let pooled = json_of(&sample(), &[]);
    let grouped = json_of(&sample(), &["--group-col", "DOSE"]);

    // Tier 4 is per profile: byte-for-byte the pooled sections.
    assert_eq!(
        pooled["sensitivity_leverage"],
        grouped["sensitivity_leverage"]
    );
    assert_eq!(
        pooled["trajectory_detection"]["max_loto_auc_swing"],
        grouped["trajectory_detection"]["max_loto_auc_swing"]
    );

    // Curvature triggers (raw-scale, within profile): the same cells, the same statistics.
    let curvature = |v: &Value| {
        let mut k: Vec<String> = v["observation_screening"]["triggers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|t| t["rule"].as_str().unwrap().starts_with("KineticCurvature"))
            .map(|t| {
                format!(
                    "{}|{}|{}",
                    t["profile_index"], t["time_index"], t["test_statistic"]
                )
            })
            .collect();
        k.sort();
        k
    };
    assert!(
        !curvature(&pooled).is_empty(),
        "fixture must trigger curvature"
    );
    assert_eq!(curvature(&pooled), curvature(&grouped));
}

#[test]
fn missing_group_values_form_their_own_group_with_a_note() {
    let dir = tempdir().unwrap();
    let text = fs::read_to_string(sample()).unwrap();
    // S12 has no ARM on any row (ARM is the last column): a missing group of one profile.
    let edited: String = text
        .lines()
        .map(|l| {
            if l.starts_with("S12,") {
                l[..l.len() - 1].to_string()
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let input = dir.path().join("missing.csv");
    fs::write(&input, edited + "\n").unwrap();

    let out = outliers(&input, &["--group-col", "ARM", "--format", "csv"]);
    let note = stderr_of(&out);
    assert!(note.contains("missing for 1 profile(s)"), "{note}");
    let text = stdout_of(&out);
    assert!(text.contains("ARM=(missing)"), "{text}");
    // The missing group is one profile, so it is listed as such and is not screened for shape.
    let sections = csv_sections(&text);
    let summary = section_starting(&sections, "tier");
    let h = &summary[0];
    let row = summary[1..]
        .iter()
        .find(|r| r[idx(h, "tier")] == "trajectory" && r[idx(h, "stratum")] == "ARM=(missing)")
        .expect("missing-group trajectory row");
    assert_eq!(row[idx(h, "n_profiles")], "1");
    assert_eq!(row[idx(h, "status")], "insufficient_profiles");
}

#[test]
fn bad_group_requests_are_clear_errors() {
    // An unknown column.
    let out = outliers(&sample(), &["--group-col", "NOPE"]);
    assert!(!out.status.success());
    assert!(stderr_of(&out).contains("NOPE"), "{}", stderr_of(&out));

    // A value that varies within a profile.
    let dir = tempdir().unwrap();
    let text = fs::read_to_string(sample()).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    // Second row of S01 gets a different DOSE.
    let i = lines
        .iter()
        .position(|l| l.starts_with("S01,0.50"))
        .unwrap();
    lines[i] = lines[i].replacen(",10,", ",99,", 1);
    let input = dir.path().join("varying.csv");
    fs::write(&input, lines.join("\n") + "\n").unwrap();
    let out = outliers(&input, &["--group-col", "DOSE"]);
    assert!(!out.status.success());
    let err = stderr_of(&out);
    assert!(err.contains("constant within"), "{err}");
    assert!(err.contains("S01"), "{err}");

    // The same column listed twice.
    let out = outliers(&sample(), &["--group-col", "DOSE", "--group-col", "DOSE"]);
    assert!(!out.status.success());
}

#[test]
fn group_col_with_the_crossover_columns_is_rejected() {
    let out = outliers(
        &sample(),
        &[
            "--group-col",
            "DOSE",
            "--period-col",
            "PERIOD",
            "--treatment-col",
            "TREATMENT",
        ],
    );
    assert!(!out.status.success());
    let err = stderr_of(&out);
    assert!(err.contains("crossover-delta"), "{err}");
    assert!(err.contains("--group-col"), "{err}");
}

#[test]
fn without_group_col_there_are_no_stratum_columns() {
    let out = stdout_of(&outliers(&sample(), &["--format", "csv"]));
    assert!(
        !out.contains("stratum"),
        "pooled output must not mention strata"
    );
    let json = json_of(&sample(), &[]);
    assert!(json.get("comparison_strata").is_none());
}

#[test]
fn output_file_receives_the_grouped_report() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("out.json");
    let out = outliers(
        &sample(),
        &[
            "--group-col",
            "DOSE",
            "--format",
            "json",
            "--output",
            path.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", stderr_of(&out));
    let json: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        json["comparison_strata"]["columns"],
        serde_json::json!(["DOSE"])
    );
}
