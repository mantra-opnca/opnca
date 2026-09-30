//! `opnca calculate --tau` / `--interval-col` carry a dosing interval into the batch so
//! steady-state metrics become identifiable, and dose-normalised units carry the dose unit.

use std::fs;
use std::process::Command;

use tempfile::tempdir;

fn write_csv(path: &std::path::Path) {
    let mut csv = String::from("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,TAU\n");
    for s in 0..3 {
        for t in [0.0_f64, 1.0, 2.0, 4.0, 8.0, 12.0] {
            let c = 10.0 * (-0.2 * t).exp() + 1.0;
            csv.push_str(&format!("S{s},{t},{c:.4},100,extravascular,12\n"));
        }
    }
    fs::write(path, csv).unwrap();
}

fn run(extra: &[&str]) -> (String, bool) {
    let dir = tempdir().unwrap();
    let input = dir.path().join("in.csv");
    let output = dir.path().join("out.csv");
    write_csv(&input);
    let out = Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(["calculate", "--input"])
        .arg(&input)
        .args(["--metrics", "cmax_dn,auclast_dn,auctau,cavgss", "--output"])
        .arg(&output)
        .args(extra)
        .output()
        .unwrap();
    let ok = out.status.success();
    (fs::read_to_string(&output).unwrap_or_default(), ok)
}

fn row<'a>(csv: &'a str, metric: &str) -> Vec<&'a str> {
    csv.lines()
        .find(|l| l.split(',').nth(1) == Some(metric))
        .unwrap_or_else(|| panic!("no {metric} row"))
        .split(',')
        .collect()
}

#[test]
fn tau_and_interval_column_make_steady_state_identifiable() {
    let (by_col, ok1) = run(&["--interval-col", "TAU"]);
    let (by_scalar, ok2) = run(&["--tau", "12"]);
    assert!(ok1 && ok2);
    for csv in [&by_col, &by_scalar] {
        let auctau = row(csv, "auctau");
        assert_eq!(auctau[5], "ok", "auctau must be identifiable: {auctau:?}");
        assert_eq!(row(csv, "cavgss")[5], "ok");
    }
    assert_eq!(row(&by_col, "auctau")[3], row(&by_scalar, "auctau")[3]);
}

#[test]
fn dose_normalised_units_carry_dose_unit() {
    let (csv, ok) = run(&[]);
    assert!(ok);
    assert_eq!(row(&csv, "cmax_dn")[4], "ng/mL/mg");
    assert_eq!(row(&csv, "auclast_dn")[4], "ng/mL*h/mg");
}

#[test]
fn tau_conflicts_with_interval_col() {
    let (_, ok) = run(&["--tau", "12", "--interval-col", "TAU"]);
    assert!(!ok);
}
