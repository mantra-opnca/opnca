//! `opnca tensors` (issue #55): CLI export of the aligned analysis tensors as a NumPy
//! `.npz` plus a JSON manifest. The NumPy round-trip test is skipped (loudly) where
//! `python3` with `numpy` is unavailable; every other test is pure Rust.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::tempdir;

/// Profiles appear in non-sorted order with unsorted rows and irregular lengths:
/// `Z` has predose/mid/terminal BLQ; `A` has a missing and an excluded interior row.
const CSV: &str = "\
USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,LLOQ,BLQ,MISSING,EXCLUDED
Z,8,0,100,oral,1,1,0,0
Z,0,0,100,oral,1,1,0,0
Z,1,15.5,100,oral,1,0,0,0
Z,2,0,100,oral,1,1,0,0
Z,4,6.25,100,oral,1,0,0,0
A,0,0,100,oral,2,0,0,0
A,1,0,100,oral,2,0,1,0
A,2,9.75,100,oral,2,0,0,1
A,4,5.5,100,oral,2,0,0,0
M,1,12.5,100,oral,3,0,0,0
M,2,8.25,100,oral,3,0,0,0
";

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .arg("tensors")
        .args(args)
        .output()
        .unwrap()
}

fn tensors(dir: &Path, name: &str, extra: &[&str]) -> Output {
    let input = dir.join("in.csv");
    fs::write(&input, CSV).unwrap();
    let output = dir.join(name);
    let mut args = vec![
        "--input",
        input.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--lloq-col",
        "LLOQ",
        "--blq-col",
        "BLQ",
        "--missing-col",
        "MISSING",
        "--excluded-col",
        "EXCLUDED",
    ];
    args.extend_from_slice(extra);
    run(&args)
}

fn manifest(dir: &Path, stem: &str) -> serde_json::Value {
    let text = fs::read_to_string(dir.join(format!("{stem}.manifest.json"))).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn writes_npz_and_manifest_for_both_stages() {
    let dir = tempdir().unwrap();
    let out = tensors(dir.path(), "t.npz", &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(dir.path().join("t.npz").exists());

    let m = manifest(dir.path(), "t");
    assert_eq!(m["schema_version"], "opnca-analysis-tensors/v1");
    assert_eq!(m["data_basis"], "conventional");
    assert_eq!(m["npz_file"], "t.npz");
    assert_eq!(m["input_sha256"].as_str().unwrap().len(), 64);
    let snapshots = m["snapshots"].as_array().unwrap();
    assert_eq!(snapshots.len(), 2);
    assert_eq!(snapshots[0]["stage"], "input");
    assert_eq!(snapshots[1]["stage"], "prepared");
    assert_eq!(
        snapshots[0]["coordinates"]["profile_id"],
        serde_json::json!(["Z", "A", "M"])
    );
    assert_eq!(snapshots[0]["axes"][0]["name"], "profile");
    assert_eq!(snapshots[0]["axes"][1]["size"], 5);
    let names: Vec<&str> = snapshots[1]["arrays"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["name"].as_str().unwrap())
        .collect();
    for expected in [
        "prepared__concentration",
        "prepared__usable",
        "prepared__barrier",
        "prepared__blq_substituted",
    ] {
        assert!(
            names.contains(&expected),
            "{expected} missing from {names:?}"
        );
    }
    assert!(snapshots[0]["policies"].is_null());
    assert_eq!(
        snapshots[1]["policies"]["missingness"],
        "exclude-and-bridge"
    );
}

#[test]
fn stage_and_field_selection_limit_what_is_written() {
    let dir = tempdir().unwrap();
    let out = tensors(
        dir.path(),
        "i.npz",
        &["--stage", "input", "--fields", "concentration,blq"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let m = manifest(dir.path(), "i");
    let snapshots = m["snapshots"].as_array().unwrap();
    assert_eq!(snapshots.len(), 1);
    let names: Vec<&str> = snapshots[0]["arrays"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["input__concentration", "input__blq"]);

    // A prepared-only field with --stage both contributes only to the prepared snapshot.
    let out = tensors(dir.path(), "u.npz", &["--fields", "usable"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let m = manifest(dir.path(), "u");
    let snapshots = m["snapshots"].as_array().unwrap();
    assert_eq!(snapshots[0]["arrays"].as_array().unwrap().len(), 0);
    assert_eq!(snapshots[1]["arrays"][0]["name"], "prepared__usable");
}

#[test]
fn tensor_and_reference_engines_export_identical_arrays() {
    let dir = tempdir().unwrap();
    for (name, engine) in [("a.npz", "tensor"), ("b.npz", "reference")] {
        let out = tensors(
            dir.path(),
            name,
            &[
                "--engine",
                engine,
                "--blq-postdose",
                "half-lloq",
                "--missing-policy",
                "exclude-no-bridge",
            ],
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(
        fs::read(dir.path().join("a.npz")).unwrap(),
        fs::read(dir.path().join("b.npz")).unwrap(),
        "tensor and reference preparation must export byte-identical arrays"
    );
    assert_eq!(manifest(dir.path(), "a")["engine"], "tensor");
    assert_eq!(manifest(dir.path(), "b")["engine"], "reference");
}

#[test]
fn rejects_model_assisted_modes_and_bad_requests() {
    let dir = tempdir().unwrap();
    let out = tensors(
        dir.path(),
        "x.npz",
        &["--missing-policy", "multiple-imputation"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("conventional (observed-only)"));

    let out = tensors(dir.path(), "x.npz", &["--fields", "bogus"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown tensor field"));

    // nominal_time is a real field, but no nominal-time column was supplied.
    let out = tensors(dir.path(), "x.npz", &["--fields", "nominal_time"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("does not carry it"));

    let config = dir.path().join("c.toml");
    fs::write(
        &config,
        "schema_version = 1\n[engine]\nname = \"tensor\"\n[integration]\nmethod = \"linear\"\n\
         [terminal]\nmin_points = 3\n[censored]\nmodel = \"terminal-lognormal-tobit\"\n",
    )
    .unwrap();
    let out = tensors(dir.path(), "x.npz", &["--config", config.to_str().unwrap()]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("conventional (observed-only)"));
}

const NUMPY_CHECK: &str = r#"
import csv, json, sys
import numpy as np

npz_path, manifest_path, csv_path, postdose = sys.argv[1:5]
manifest = json.load(open(manifest_path))
z = np.load(npz_path, allow_pickle=False)
by_name = {a["name"]: a for s in manifest["snapshots"] for a in s["arrays"]}
assert sorted(z.files) == sorted(by_name), (z.files, list(by_name))
for name, entry in by_name.items():
    arr = z[name]
    assert list(arr.shape) == entry["shape"], (name, arr.shape, entry["shape"])
    assert arr.dtype.str == entry["numpy_dtype"], (name, arr.dtype.str)
    assert entry["axes"] == ["profile", "time"]

rows = list(csv.DictReader(open(csv_path)))
order = []
for r in rows:
    if r["USUBJID"] not in order:
        order.append(r["USUBJID"])
assert manifest["snapshots"][0]["coordinates"]["profile_id"] == order
T = max(sum(1 for r in rows if r["USUBJID"] == p) for p in order)
conc = z["input__concentration"]; time = z["input__actual_time"]
struct = z["input__structural"]; blq = z["input__blq"]; lloq = z["input__lloq"]
assert conc.dtype == np.float64 and blq.dtype == np.bool_
for i, p in enumerate(order):
    mine = sorted((r for r in rows if r["USUBJID"] == p), key=lambda r: float(r["ACTUAL_TIME"]))
    n = len(mine)
    assert not struct[i, :n].any() and struct[i, n:].all()
    assert (conc[i, :n] == [float(r["CONC"]) for r in mine]).all()
    assert (time[i, :n] == [float(r["ACTUAL_TIME"]) for r in mine]).all()
    assert (blq[i, :n] == [r["BLQ"] == "1" for r in mine]).all()
    assert (lloq[i, :n] == [float(r["LLOQ"]) for r in mine]).all()

pc = z["prepared__concentration"]; sub = z["prepared__blq_substituted"]
usable = z["prepared__usable"]; barrier = z["prepared__barrier"]
assert pc.dtype == np.float64 and usable.dtype == np.bool_
# Z (row 0): sorted times 0,1,2,4,8; BLQ at 0 (predose, zero), 2 (mid, postdose), 8 (terminal, exclude).
assert pc[0, 0] == 0.0 and sub[0, 0] and usable[0, 0]
if postdose == "half-lloq":
    assert pc[0, 2] == 0.5 and sub[0, 2] and usable[0, 2]
assert not usable[0, 4] and not sub[0, 4]          # terminal BLQ excluded, not substituted
assert z["input__blq"][0, 4]                       # ...and still BLQ in the untouched input stage
assert barrier[1, 4:].all() and barrier[2, 2:].all()   # structural padding is always a barrier
print("numpy round trip ok")
"#;

#[test]
fn numpy_round_trips_values_shapes_dtypes_names_and_alignment() {
    let probe = Command::new("python3")
        .args(["-c", "import numpy"])
        .output();
    if !matches!(probe, Ok(ref o) if o.status.success()) {
        eprintln!("skipping numpy round trip: python3 with numpy is not available");
        return;
    }
    let dir = tempdir().unwrap();
    let out = tensors(dir.path(), "rt.npz", &["--blq-postdose", "half-lloq"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let check = Command::new("python3")
        .arg("-c")
        .arg(NUMPY_CHECK)
        .arg(dir.path().join("rt.npz"))
        .arg(dir.path().join("rt.manifest.json"))
        .arg(dir.path().join("in.csv"))
        .arg("half-lloq")
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );
}
