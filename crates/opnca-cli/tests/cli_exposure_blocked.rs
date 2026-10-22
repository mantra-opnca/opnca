//! `--exposure-engine blocked` (issue #63) runs the exposure kernel on the blocked layout and
//! must report what `--exposure-engine fused` reports; combined with the reference engine it is
//! rejected.

use std::fs;
use std::process::Command;

use tempfile::tempdir;

/// Eleven profiles (not a multiple of the block width of 8) of different length, one with a
/// below-quantification sample and one with a missing sample.
fn write_csv(path: &std::path::Path) {
    let mut csv = String::from("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,BLQ\n");
    for p in 0..11 {
        let ke = 0.1 + 0.02 * p as f64;
        let n = 6 + p % 5;
        for j in 0..n {
            let t = 0.5 * j as f64 * (1.0 + 0.3 * j as f64);
            let c = 40.0 * ((-ke * t).exp() - (-1.6 * t).exp());
            if p == 3 && j == 2 {
                continue;
            }
            let blq = (p == 5 && j == n - 1) as u8;
            let c = if blq == 1 { 0.01 } else { c };
            csv.push_str(&format!("P{p:02},{t},{c},100,extravascular,{blq}\n"));
        }
    }
    fs::write(path, csv).unwrap();
}

fn run(extra: &[&str]) -> std::process::Output {
    let dir = tempdir().unwrap();
    let input = dir.path().join("in.csv");
    let output = dir.path().join("out.csv");
    write_csv(&input);
    let out = Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(["calculate", "--input"])
        .arg(&input)
        .args([
            "--metrics",
            "cmax,tmax,auclast,aumclast,lambda_z,half_life,aucinf_obs",
            "--blq-col",
            "BLQ",
            "--output",
        ])
        .arg(&output)
        .args(extra)
        .output()
        .unwrap();
    if out.status.success() {
        let mut o = out.clone();
        o.stdout = fs::read(&output).unwrap();
        return o;
    }
    out
}

fn numeric_close(a: &str, b: &str) -> bool {
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => (x - y).abs() <= 1e-12 * (1.0 + x.abs().max(y.abs())),
        _ => a == b,
    }
}

#[test]
fn blocked_reports_what_fused_reports() {
    let fused = run(&["--exposure-engine", "fused"]);
    let blocked = run(&["--exposure-engine", "blocked"]);
    assert!(
        fused.status.success(),
        "{}",
        String::from_utf8_lossy(&fused.stderr)
    );
    assert!(
        blocked.status.success(),
        "{}",
        String::from_utf8_lossy(&blocked.stderr)
    );
    let (f, b) = (
        String::from_utf8(fused.stdout).unwrap(),
        String::from_utf8(blocked.stdout).unwrap(),
    );
    let (fl, bl): (Vec<&str>, Vec<&str>) = (f.lines().collect(), b.lines().collect());
    assert!(fl.len() > 11 * 7, "{} rows", fl.len());
    assert_eq!(fl.len(), bl.len());
    // The plan hash covers the exposure strategy, so it differs between the two runs by design.
    let plan_hash_column = fl[0].split(',').position(|c| c == "plan_hash");
    assert!(plan_hash_column.is_some(), "no plan_hash column");
    for (x, y) in fl.iter().zip(bl.iter()) {
        let (xf, yf): (Vec<&str>, Vec<&str>) = (x.split(',').collect(), y.split(',').collect());
        assert_eq!(xf.len(), yf.len(), "{x} | {y}");
        for (k, (a, c)) in xf.iter().zip(yf.iter()).enumerate() {
            if Some(k) == plan_hash_column {
                continue;
            }
            assert!(numeric_close(a, c), "{x} | {y}");
        }
    }
}

#[test]
fn blocked_is_rejected_with_the_reference_engine() {
    let out = run(&["--engine", "reference", "--exposure-engine", "blocked"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("--exposure-engine blocked only applies to --engine tensor"),
        "{err}"
    );
}
