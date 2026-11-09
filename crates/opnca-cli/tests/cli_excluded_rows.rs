//! ADaM-style tables keep predose, excluded and undosed rows (opnca-r#60). Dose, route and the
//! other per-profile metadata are read from a profile's retained rows, so an excluded row with
//! a blank dose or route, or a profile that is excluded entirely, must not block or
//! contaminate the profiles that remain.

use std::fs;
use std::process::{Command, Output};

use tempfile::tempdir;

/// `A`: IV bolus with an excluded predose row (blank dose and route).
/// `B`: excluded entirely, no dose, no route.
/// `C`..`E`: ordinary profiles so the cohort screens have something to compare.
const CSV: &str = "\
USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,EXCLUDED
A,-0.25,0,,,1
A,0.5,40,100,iv-bolus,0
A,1,30,100,iv-bolus,0
A,2,17,100,iv-bolus,0
A,4,6,100,iv-bolus,0
A,8,0.8,100,iv-bolus,0
B,0,,,,1
B,1,,,,1
B,2,,,,1
C,0.5,38,100,iv-bolus,0
C,1,29,100,iv-bolus,0
C,2,16,100,iv-bolus,0
C,4,6.5,100,iv-bolus,0
C,8,0.9,100,iv-bolus,0
D,0.5,44,100,iv-bolus,0
D,1,31,100,iv-bolus,0
D,2,18,100,iv-bolus,0
D,4,6.2,100,iv-bolus,0
D,8,0.7,100,iv-bolus,0
E,0.5,41,100,iv-bolus,0
E,1,32,100,iv-bolus,0
E,2,15,100,iv-bolus,0
E,4,5.8,100,iv-bolus,0
E,8,0.85,100,iv-bolus,0
";

fn run(subcommand: &str, input: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .arg(subcommand)
        .args(["--input", input])
        .args(extra)
        .output()
        .unwrap()
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn write_input(dir: &std::path::Path) -> String {
    let path = dir.join("adpc.csv");
    fs::write(&path, CSV).unwrap();
    path.to_str().unwrap().to_string()
}

#[test]
fn calculate_reports_the_excluded_profile_without_blocking_the_rest() {
    let dir = tempdir().unwrap();
    let input = write_input(dir.path());
    let out = dir.path().join("out.csv");
    let result = run(
        "calculate",
        &input,
        &[
            "--excluded-col",
            "EXCLUDED",
            "--output",
            out.to_str().unwrap(),
            "--metrics",
            "cmax,auclast",
        ],
    );
    assert!(result.status.success(), "{}", text(&result));
    let csv = fs::read_to_string(&out).unwrap();
    let rows_for = |id: &str| -> Vec<&str> { csv.lines().filter(|l| l.starts_with(id)).collect() };
    assert!(!rows_for("A,").is_empty() && rows_for("A,").iter().all(|r| r.contains(",ok")));
    assert!(
        rows_for("B,")
            .iter()
            .all(|r| r.contains("insufficient_data") && r.contains("no_quantifiable_observation")),
        "{csv}"
    );
    assert!(rows_for("C,").iter().all(|r| r.contains(",ok")));
}

#[test]
fn without_the_exclusion_mapping_the_blank_route_still_blocks() {
    let dir = tempdir().unwrap();
    let input = write_input(dir.path());
    let result = run(
        "calculate",
        &input,
        &[
            "--metrics",
            "cmax",
            "--output",
            dir.path().join("o.csv").to_str().unwrap(),
        ],
    );
    assert!(!result.status.success());
    assert!(text(&result).contains("DOSE"), "{}", text(&result));
}

#[test]
fn outliers_and_morphometry_screen_the_retained_profiles() {
    let dir = tempdir().unwrap();
    let input = write_input(dir.path());
    let outliers = run("outliers", &input, &["--excluded-col", "EXCLUDED"]);
    assert!(outliers.status.success(), "{}", text(&outliers));
    let morphometry = run("morphometry", &input, &["--excluded-col", "EXCLUDED"]);
    assert!(morphometry.status.success(), "{}", text(&morphometry));
}
