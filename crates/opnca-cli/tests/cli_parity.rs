//! Byte-for-byte parity of `opnca calculate`, `opnca tensors` and `opnca explain`
//! against goldens captured from the pre-refactor binary (issue #66).
//!
//! The goldens under `tests/parity/golden/` were written by the binary at commit
//! b7a63a2, before `calculate` moved onto the shared `opnca-application` resolver. Every
//! case must keep its stdout, stderr, exit code and output files unchanged. Paths are
//! normalised: the repository root becomes `{ROOT}` and the case's temporary directory
//! `{TMP}`. Resolver `note:` lines on stderr are ignored (they are new and informational).
//!
//! Intentional, CHANGELOG-recorded re-blesses: `explain_theoph` (issue #66: `explain` now
//! gives every candidate's rejection reasons and the production selection).
//!
//! The `outliers_*` cases were added for issue #72 and captured from the binary before
//! group-aware screening, so the pooled (no `--group-col`) output stays byte-compatible.
//!
//! Re-bless only for an intentional, CHANGELOG-recorded change:
//! `OPNCA_PARITY_BLESS=1 cargo test -p opnca-cli --test cli_parity`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// `(name, args)`. `{ROOT}` is the repository root, `{TMP}` the case's output directory.
const CASES: &[(&str, &str)] = &[
    ("theoph_default_csv", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --metrics cmax,tmax,clast,tlast,auclast,aumclast,aucinf_obs,aucinf_pred,pct_auc_extrapolated,lambda_z,half_life,cl_f,vz_f,mrt_inf --output {TMP}/out.csv"),
    ("theoph_default_json", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --metrics cmax,tmax,auclast,aucinf_obs,lambda_z,half_life --output {TMP}/out.json"),
    ("theoph_reference_rolling", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --engine reference --reference-terminal rolling --metrics cmax,auclast,aucinf_obs,lambda_z,half_life --output {TMP}/out.csv"),
    ("theoph_reference_refit", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --engine reference --reference-terminal refit --metrics cmax,auclast,aucinf_obs,lambda_z,half_life --output {TMP}/out.json"),
    ("cohort_linear", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --integration linear --metrics cmax,auclast,aumclast,aucinf_obs,lambda_z --output {TMP}/out.csv"),
    ("cohort_log_down_exact_aumc", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --integration log-down --aumc-linear-rule exact-piecewise-linear --metrics auclast,aumclast,aumcinf_obs,mrt_inf --output {TMP}/out.csv"),
    ("cohort_terminal_rules", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --terminal-exclude-tmax --terminal-min-r2-adjusted 0.9 --terminal-min-points 4 --terminal-compatibility sign-first --metrics lambda_z,half_life,terminal_span,number_terminal_half_lives,aucinf_obs --output {TMP}/out.csv"),
    ("cohort_diagnostics", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --metrics lambda_z,half_life --output {TMP}/out.csv --diagnostics {TMP}/diag.json"),
    ("cohort_reference_diagnostics", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --engine reference --metrics lambda_z --output {TMP}/out.csv --diagnostics {TMP}/diag.json"),
    ("cohort_tau", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --tau 24 --metrics auctau,cavgss,fluctuation_pct,swing_pct,peak_trough_ratio,racc_auc --output {TMP}/out.csv"),
    ("cohort_apso", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --exposure-engine apso --metrics cmax,auclast,aumclast --output {TMP}/out.csv"),
    ("cohort_blocked", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --exposure-engine blocked --metrics cmax,auclast,aumclast --output {TMP}/out.csv"),
    ("cohort_chunked", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --chunk-size 2 --metrics cmax,auclast,lambda_z --output {TMP}/out.csv"),
    ("blq_censored_cli", "calculate --input {ROOT}/validation/censoring/terminal_blq.csv --lloq-col LLOQ --blq-col BLQ --blq-policy censored-lognormal --metrics lambda_z,half_life,aucinf_obs --output {TMP}/out.json --diagnostics {TMP}/diag.json"),
    ("blq_conventional_half_lloq", "calculate --input {ROOT}/validation/censoring/terminal_blq.csv --lloq-col LLOQ --blq-col BLQ --blq-postdose half-lloq --blq-terminal lloq-over-sqrt2 --metrics cmax,auclast,lambda_z --output {TMP}/out.csv"),
    ("blq_config_phase8", "calculate --input {ROOT}/validation/censoring/terminal_blq.csv --lloq-col LLOQ --blq-col BLQ --config {ROOT}/validation/censoring/phase8.toml --metrics lambda_z,half_life,aucinf_obs --output {TMP}/out.json"),
    ("mi_cli", "calculate --input {ROOT}/validation/imputation/occasion_missing.csv --nominal-time-col NOMINAL_TIME --missing-col MISSING --missing-policy multiple-imputation --imputation-replicates 8 --imputation-tile-size 4 --metrics cmax,auclast --output {TMP}/out.csv --diagnostics {TMP}/diag.json"),
    ("mi_config_phase9", "calculate --input {ROOT}/validation/imputation/occasion_missing.csv --nominal-time-col NOMINAL_TIME --missing-col MISSING --config {ROOT}/validation/imputation/phase9.toml --metrics cmax,auclast,lambda_z,half_life --output {TMP}/out.json"),
    ("config_docs_example", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --config {ROOT}/crates/opnca-cli/tests/parity/configs/docs_example.toml --metrics cmax,auclast,aucinf_obs,lambda_z --output {TMP}/out.csv"),
    ("config_minimal", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --config {ROOT}/crates/opnca-cli/tests/parity/configs/minimal.toml --metrics cmax,auclast,aucinf_obs,lambda_z --output {TMP}/out.csv"),
    ("config_memory_section", "calculate --input {ROOT}/docs/assets/data/cohort_sample.csv --config {ROOT}/crates/opnca-cli/tests/parity/configs/memory_section.toml --metrics cmax,auclast,lambda_z --output {TMP}/out.csv"),
    ("err_unsupported_metric", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --metrics cmax,c0 --output {TMP}/out.csv"),
    ("err_censored_reference", "calculate --input {ROOT}/validation/censoring/terminal_blq.csv --lloq-col LLOQ --blq-col BLQ --blq-policy censored-lognormal --engine reference --metrics lambda_z --output {TMP}/out.csv"),
    ("err_apso_reference", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --engine reference --exposure-engine apso --metrics cmax --output {TMP}/out.csv"),
    ("err_bad_tau", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --tau -1 --metrics auctau --output {TMP}/out.csv"),
    ("err_bad_format", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --metrics cmax --format xml --output {TMP}/out.csv"),
    ("tensors_both", "tensors --input {ROOT}/validation/censoring/terminal_blq.csv --lloq-col LLOQ --blq-col BLQ --stage both --output {TMP}/t.npz"),
    ("tensors_config", "tensors --input {ROOT}/validation/censoring/terminal_blq.csv --lloq-col LLOQ --blq-col BLQ --config {ROOT}/validation/censoring/phase8.toml --output {TMP}/t.npz"),
    ("tensors_config_conventional", "tensors --input {ROOT}/docs/assets/data/cohort_sample.csv --config {ROOT}/crates/opnca-cli/tests/parity/configs/docs_example.toml --stage prepared --output {TMP}/t.npz"),
    ("err_nonpositive_tau", "calculate --input {ROOT}/docs/assets/data/theoph_sample.csv --tau=0 --metrics auctau --output {TMP}/out.csv"),
    ("explain_theoph", "explain --input {ROOT}/docs/assets/data/theoph_sample.csv --profile 1 --metric lambda_z --show candidate-table,selection-rules,quality-flags"),
    // Pooled `opnca outliers` output (issue #72 pins it before group-aware screening is added,
    // so the pooled path is checkable as byte-compatible).
    ("outliers_cohort_table", "outliers --input {ROOT}/docs/assets/data/cohort_sample.csv --metrics auclast,cmax"),
    ("outliers_cohort_csv", "outliers --input {ROOT}/docs/assets/data/cohort_sample.csv --metrics auclast,cmax --format csv"),
    ("outliers_cohort_json", "outliers --input {ROOT}/docs/assets/data/cohort_sample.csv --metrics auclast,cmax --format json"),
    ("outliers_cohort_log_csv", "outliers --input {ROOT}/docs/assets/data/cohort_sample.csv --metrics auclast,cmax --scale log --format csv"),
    ("outliers_cohort_reference_csv", "outliers --input {ROOT}/docs/assets/data/cohort_sample.csv --metrics auclast,cmax --engine reference --format csv"),
];

/// Canonical path without the Windows verbatim prefix (`\\?\`), under which `/` in
/// `{TMP}/out.csv` would not be read as a separator.
fn canonical(p: &Path) -> PathBuf {
    let c = p.canonicalize().expect("canonical path");
    let s = c.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) => PathBuf::from(rest),
        None => c,
    }
}

fn root() -> PathBuf {
    canonical(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/golden")
}

fn normalise(bytes: &[u8], root: &str, tmp: &str) -> Vec<u8> {
    match std::str::from_utf8(bytes) {
        Ok(text) => text
            .replace(tmp, "{TMP}")
            .replace(root, "{ROOT}")
            // JSON escapes the backslashes of a Windows path.
            .replace(&tmp.replace('\\', "\\\\"), "{TMP}")
            .replace(&root.replace('\\', "\\\\"), "{ROOT}")
            .replace("{TMP}\\", "{TMP}/")
            .replace("{ROOT}\\", "{ROOT}/")
            .replace("Usage: opnca.exe ", "Usage: opnca ")
            .into_bytes(),
        Err(_) => bytes.to_vec(),
    }
}

/// Byte equality, except that decimal numbers may differ by a relative 1e-13 or an
/// absolute 1e-10: the goldens were written on macOS, and another platform's libm can
/// change the last bits of a logarithm (and so an optimizer's near-zero gradient norm).
/// Everything that is not a decimal number must match exactly.
fn equivalent(golden: &[u8], now: &[u8]) -> bool {
    if golden == now {
        return true;
    }
    let (Ok(a), Ok(b)) = (std::str::from_utf8(golden), std::str::from_utf8(now)) else {
        return false;
    };
    let ta = tokens(a);
    let tb = tokens(b);
    ta.len() == tb.len()
        && ta.iter().zip(&tb).all(|(x, y)| {
            if x == y {
                return true;
            }
            match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(u), Ok(v)) if x.contains('.') && y.contains('.') => {
                    (u - v).abs() <= (1e-13 * u.abs().max(v.abs())).max(1e-10)
                }
                _ => false,
            }
        })
}

/// Splits text into runs of number characters and runs of everything else.
fn tokens(s: &str) -> Vec<&str> {
    let is_num = |c: char| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-' | '+');
    let mut out = Vec::new();
    let mut start = 0;
    let mut kind = None;
    for (i, c) in s.char_indices() {
        let k = is_num(c);
        if kind.is_some_and(|prev| prev != k) {
            out.push(&s[start..i]);
            start = i;
        }
        kind = Some(k);
    }
    out.push(&s[start..]);
    out
}

/// `note:` lines are new, informational resolver notices (e.g. inert TOML v1 keys); they
/// are covered by the resolver tests, and every other stderr byte must be unchanged.
fn strip_notes(bytes: &[u8]) -> Vec<u8> {
    String::from_utf8_lossy(bytes)
        .split_inclusive('\n')
        .filter(|line| !line.starts_with("note: "))
        .collect::<String>()
        .into_bytes()
}

/// Splits on spaces; no case argument contains a space.
fn args_for(template: &str, root: &str, tmp: &str) -> Vec<String> {
    template
        .split(' ')
        .map(|a| a.replace("{ROOT}", root).replace("{TMP}", tmp))
        .collect()
}

#[test]
fn calculate_tensors_explain_match_pre_refactor_goldens() {
    let bless = std::env::var_os("OPNCA_PARITY_BLESS").is_some();
    let root = root();
    let root_s = root.to_string_lossy().to_string();
    let mut failures = Vec::new();

    for (name, template) in CASES {
        let tmp = tempfile::tempdir().unwrap();
        let tmp_path = canonical(tmp.path());
        let tmp_s = tmp_path.to_string_lossy().to_string();
        let output = Command::new(env!("CARGO_BIN_EXE_opnca"))
            .args(args_for(template, &root_s, &tmp_s))
            .current_dir(&tmp_path)
            .output()
            .expect("run opnca");

        // Everything the case produced, as (file name, normalised bytes).
        let mut produced: Vec<(String, Vec<u8>)> = vec![
            (
                "exit".into(),
                format!("{:?}\n", output.status.code()).into_bytes(),
            ),
            ("stdout".into(), normalise(&output.stdout, &root_s, &tmp_s)),
            (
                "stderr".into(),
                strip_notes(&normalise(&output.stderr, &root_s, &tmp_s)),
            ),
        ];
        let mut files: Vec<_> = std::fs::read_dir(&tmp_path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        for file in files {
            let bytes = std::fs::read(&file).unwrap();
            let fname = file.file_name().unwrap().to_string_lossy().to_string();
            produced.push((format!("file.{fname}"), normalise(&bytes, &root_s, &tmp_s)));
        }

        let dir = golden_dir().join(name);
        if bless {
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            for (fname, bytes) in &produced {
                std::fs::write(dir.join(fname), bytes).unwrap();
            }
            continue;
        }
        let mut expected: Vec<_> = std::fs::read_dir(&dir)
            .unwrap_or_else(|_| panic!("missing golden directory for case {name}"))
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        expected.sort();
        let mut got: Vec<_> = produced.iter().map(|(f, _)| f.clone()).collect();
        got.sort();
        if expected != got {
            failures.push(format!(
                "{name}: produced files {got:?}, golden {expected:?}"
            ));
            continue;
        }
        for (fname, bytes) in &produced {
            let golden = std::fs::read(dir.join(fname)).unwrap();
            if !equivalent(&golden, bytes) {
                failures.push(format!(
                    "{name}/{fname} differs\n--- golden\n{}\n--- now\n{}",
                    String::from_utf8_lossy(&golden),
                    String::from_utf8_lossy(bytes)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
