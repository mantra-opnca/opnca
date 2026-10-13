//! IV-bolus profiles without a dose-time sample (issue #58): `--iv-bolus-c0` selects between
//! back-extrapolating `C0` (default) and integrating from the first sample, and the affected
//! metrics carry `c0_back_extrapolated` / `leading_area_missing` with a stderr warning for
//! the latter.

use std::fs;
use std::process::Command;

use tempfile::tempdir;

/// `C(t) = 10 exp(-0.2 t)`, dose 100: AUCinf = 50, CL = 2, Vz = 10. Profile `A` has no
/// `t = 0` row; profile `B` does.
fn write_csv(path: &std::path::Path) {
    let mut csv = String::from("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n");
    for (id, times) in [
        ("A", vec![0.25_f64, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]),
        ("B", vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]),
    ] {
        for t in times {
            csv.push_str(&format!(
                "{id},{t},{},100,iv-bolus\n",
                10.0 * (-0.2 * t).exp()
            ));
        }
    }
    fs::write(path, csv).unwrap();
}

fn run(extra: &[&str]) -> (String, String) {
    let dir = tempdir().unwrap();
    let input = dir.path().join("in.csv");
    let output = dir.path().join("out.csv");
    write_csv(&input);
    let out = Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(["calculate", "--input"])
        .arg(&input)
        .args(["--metrics", "cmax,auclast,aucinf_obs,cl,vz", "--output"])
        .arg(&output)
        .args(extra)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (
        fs::read_to_string(&output).unwrap(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// `(value, flags)` of one `(profile, metric)` row.
fn cell(csv: &str, profile: &str, metric: &str) -> (f64, String) {
    let row: Vec<&str> = csv
        .lines()
        .find(|l| {
            let f: Vec<&str> = l.split(',').collect();
            f[0] == profile && f[1] == metric
        })
        .unwrap_or_else(|| panic!("no {profile}/{metric} row"))
        .split(',')
        .collect();
    (row[3].parse().unwrap(), row[6].to_string())
}

#[test]
fn default_back_extrapolates_and_flags_without_warning() {
    let (csv, stderr) = run(&[]);
    for (metric, expected) in [("aucinf_obs", 50.0), ("cl", 2.0), ("vz", 10.0)] {
        let (v, flags) = cell(&csv, "A", metric);
        assert!((v - expected).abs() < 1e-9, "{metric}: {v}");
        assert_eq!(flags, "c0_back_extrapolated", "{metric}");
        // Profile with an observed t = 0 sample: same values, no flag.
        let (vb, fb) = cell(&csv, "B", metric);
        assert!((vb - expected).abs() < 1e-9 && fb.is_empty(), "{metric}");
    }
    // Cmax is observed, never the extrapolated C0.
    let (cmax, flags) = cell(&csv, "A", "cmax");
    assert!((cmax - 10.0 * (-0.05_f64).exp()).abs() < 1e-9 && flags.is_empty());
    assert!(!stderr.contains("warning"), "{stderr}");
}

#[test]
fn none_keeps_first_sample_start_flags_and_warns() {
    let (csv, stderr) = run(&["--iv-bolus-c0", "none"]);
    let (auc, flags) = cell(&csv, "A", "aucinf_obs");
    assert!((auc - 50.0 * (-0.05_f64).exp()).abs() < 1e-9, "{auc}");
    assert_eq!(flags, "leading_area_missing");
    let (cl, _) = cell(&csv, "A", "cl");
    assert!(cl > 2.0);
    assert!(cell(&csv, "B", "cl").1.is_empty());
    assert!(
        stderr.contains("warning")
            && stderr.contains("leading_area_missing")
            && stderr.contains(": A."),
        "{stderr}"
    );
}
