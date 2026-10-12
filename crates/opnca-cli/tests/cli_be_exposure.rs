//! `opnca bioequivalence` / `opnca outliers` follow the production exposure path (issue #56):
//! `--integration` and the BLQ/missingness options change the analysed exposure the same way
//! they do for `calculate`, and crossover mode reads the BLQ/missing/excluded columns.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use tempfile::tempdir;

fn sample() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/assets/data/be_2x2_sample.csv")
}

fn opnca(subcommand: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .arg(subcommand)
        .args(args)
        .output()
        .unwrap()
}

/// `gmr` column of the single-row CSV `opnca bioequivalence --format csv` prints.
fn be_gmr(input: &str, extra: &[&str]) -> f64 {
    let mut args = vec!["--input", input, "--metrics", "auclast", "--format", "csv"];
    args.extend_from_slice(extra);
    let out = opnca("bioequivalence", &args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let row: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = header.iter().position(|h| *h == "gmr").unwrap();
    row[col].parse().unwrap()
}

#[test]
fn bioequivalence_defaults_to_linear_up_log_down_like_calculate() {
    let input = sample();
    let input = input.to_str().unwrap();
    // Contrast of the per-profile AUClast `opnca calculate` reports under its default rule
    // (the issue #56 reproducer), versus the plain linear trapezoid.
    assert!((be_gmr(input, &[]) - 0.966104).abs() < 5e-7);
    assert!((be_gmr(input, &["--integration", "linear-up-log-down"]) - 0.966104).abs() < 5e-7);
    assert!((be_gmr(input, &["--integration", "linear"]) - 0.966567).abs() < 5e-7);
}

#[test]
fn bioequivalence_log_down_is_a_distinct_rule_from_linear_up_log_down() {
    // Issue #57: `--integration log-down` used to return the `linear-up-log-down` numbers.
    // The pure rule also log-integrates the rising segments, so the contrast moves.
    let input = sample();
    let input = input.to_str().unwrap();
    for engine in ["tensor", "reference"] {
        let log_down = be_gmr(input, &["--integration", "log-down", "--engine", engine]);
        assert!((log_down - 0.966055).abs() < 5e-7, "{engine}: {log_down}");
        assert!((log_down - 0.966104).abs() > 1e-5, "{engine}: {log_down}");
    }
}

#[test]
fn bioequivalence_engines_agree_for_every_integration_rule() {
    let input = sample();
    let input = input.to_str().unwrap();
    for rule in ["linear", "log-down", "linear-up-log-down"] {
        let tensor = be_gmr(input, &["--integration", rule, "--engine", "tensor"]);
        let reference = be_gmr(input, &["--integration", rule, "--engine", "reference"]);
        assert!(
            (tensor - reference).abs() < 1e-9,
            "{rule}: {tensor} vs {reference}"
        );
    }
}

#[test]
fn bioequivalence_reads_blq_columns_and_applies_the_policy() {
    let dir = tempdir().unwrap();
    // Flag the last two samples of every R-period-1 profile as BLQ (their values stay as
    // measured numbers, so ignoring the column would silently keep them in the AUC).
    let text = fs::read_to_string(sample()).unwrap();
    let mut out = String::from("USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,PERIOD,TREATMENT,LLOQ,BLQ\n");
    let rows: Vec<Vec<&str>> = text
        .lines()
        .skip(1)
        .map(|row| row.split(',').collect())
        .collect();
    // Profile key = (subject, period); a row is among the last two of its profile when fewer
    // than two later rows share the key.
    let key = |f: &Vec<&str>| (f[0].to_string(), f[5].to_string());
    for (i, f) in rows.iter().enumerate() {
        let later = rows[i + 1..].iter().filter(|g| key(g) == key(f)).count();
        let flag = later < 2 && f[6] == "R" && f[5] == "1";
        out.push_str(&format!("{},0.5,{}\n", f.join(","), u8::from(flag)));
    }
    let with_blq = dir.path().join("blq.csv");
    fs::write(&with_blq, &out).unwrap();
    let input = with_blq.to_str().unwrap();

    let ignored = be_gmr(input, &[]);
    let honoured = be_gmr(input, &["--blq-col", "BLQ", "--lloq-col", "LLOQ"]);
    assert!(
        (ignored - honoured).abs() > 1e-6,
        "--blq-col had no effect: {ignored} vs {honoured}"
    );
    // The BLQ policy is applied as in `calculate`: half-LLOQ substitution differs from exclusion.
    let substituted = be_gmr(
        input,
        &[
            "--blq-col",
            "BLQ",
            "--lloq-col",
            "LLOQ",
            "--blq-postdose",
            "half-lloq",
            "--blq-terminal",
            "half-lloq",
        ],
    );
    assert!((honoured - substituted).abs() > 1e-9);
}

#[test]
fn bioequivalence_rejects_unsupported_metric_and_multiple_imputation() {
    let input = sample();
    let input = input.to_str().unwrap();
    let out = opnca(
        "bioequivalence",
        &["--input", input, "--metrics", "aucinf_obs"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("auclast or cmax"));
    let out = opnca(
        "bioequivalence",
        &["--input", input, "--missing-policy", "multiple-imputation"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("model-assisted"));
}

#[test]
fn outliers_reject_metrics_they_cannot_screen_and_accept_integration() {
    let input = sample();
    let input = input.to_str().unwrap();
    let out = opnca("outliers", &["--input", input, "--metrics", "lambda_z"]);
    assert!(!out.status.success());
    let out = opnca(
        "outliers",
        &[
            "--input",
            input,
            "--period-col",
            "PERIOD",
            "--treatment-col",
            "TREATMENT",
            "--metrics",
            "auclast,cmax",
            "--integration",
            "linear",
            "--loto-sensitivity",
            "true",
            "--bias-sensitivity",
            "true",
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
