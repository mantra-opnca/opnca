//! `opnca review`, `opnca evidence review` and `opnca run verify` (issue #66).

use std::process::{Command, Stdio};

use opnca_application::dataset::{import, prepare, Actor, DataLimits, Mapping, Units};
use opnca_application::plan::{
    self, AnalysisKind, EvidenceIndex, Governance, Lineage, PlanPurpose, PlanRequest, StudyContext,
};
use opnca_application::store::Workspace;
use opnca_application::{export, jobs};

fn opnca(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_opnca"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn setup() -> (tempfile::TempDir, Workspace, String, String) {
    let d = tempfile::tempdir().unwrap();
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/assets/data/theoph_sample.csv"),
        d.path().join("t.csv"),
    )
    .unwrap();
    let ws = Workspace::open(d.path()).unwrap();
    let raw = import(&ws, "t.csv", &DataLimits::default()).unwrap();
    let m = Mapping {
        subject: "USUBJID".into(),
        study: None,
        period: None,
        analyte: None,
        occasion: None,
        treatment: None,
        sequence: None,
        time: "ACTUAL_TIME".into(),
        concentration: "CONC".into(),
        dose: Some("DOSE".into()),
        route: Some("ROUTE".into()),
        nominal_time: None,
        infusion_duration: None,
        lloq: None,
        blq: None,
        missing: None,
        excluded: None,
        interval: None,
        units: Some(Units::CANONICAL),
        route_values: Default::default(),
        groups: Vec::new(),
    };
    let actor = Actor {
        label: "t".into(),
        mechanism: "test".into(),
        identity_verified: false,
    };
    let ds = prepare(&ws, &raw.id, &m, &[], actor, false)
        .unwrap()
        .dataset
        .unwrap();
    let req = PlanRequest {
        dataset: ds.id,
        analysis: AnalysisKind::Calculate,
        metrics: vec!["cmax".into(), "auclast".into()],
        settings: Default::default(),
        bioequivalence: None,
        outliers: None,
        context: StudyContext::default(),
        purpose: PlanPurpose::Primary,
        protocol_reference: Some("SAP 1".into()),
    };
    let p = plan::create(
        &ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        true,
    )
    .unwrap();
    let (r, _) = jobs::submit(&ws, &p.id, None, Default::default()).unwrap();
    jobs::execute(&ws, &r.id).unwrap();
    (d, ws, p.id, r.id)
}

#[test]
fn review_decisions_require_an_interactive_terminal() {
    let (d, _ws, plan, _) = setup();
    let ws = d.path().to_str().unwrap();
    let out = opnca(&[
        "review",
        "approve",
        "--workspace",
        ws,
        "--plan",
        &plan,
        "--note",
        "ok",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("interactive terminal"));
    let st = opnca(&["review", "status", "--workspace", ws, "--plan", &plan]);
    assert!(st.status.success());
    assert!(String::from_utf8_lossy(&st.stdout).contains("signoff absent (required: true)"));
    let ev = opnca(&[
        "evidence",
        "review",
        "--claim",
        "x",
        "--state",
        "reviewed",
        "--reviewer",
        "me",
        "--note",
        "n",
    ]);
    assert!(!ev.status.success());
    assert!(String::from_utf8_lossy(&ev.stderr).contains("interactive terminal"));
}

#[test]
fn run_verify_passes_and_detects_tampering() {
    let (_d, ws, _, run) = setup();
    let (dir, _) = export::export_run(&ws, &run, None).unwrap();
    let out = opnca(&["run", "verify", dir.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("bundle verified"));
    let f = dir.join("artifacts/methods.md");
    std::fs::write(&f, std::fs::read_to_string(&f).unwrap() + "\nedited").unwrap();
    let out = opnca(&["run", "verify", dir.to_str().unwrap(), "--format", "json"]);
    assert!(!out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
}

#[test]
fn evidence_list_and_verify() {
    let out = opnca(&["evidence", "list", "--state", "verified_by_test"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("implementation_fact"));
    assert!(!text.contains("regulatory_guidance"));
    assert!(opnca(&["evidence", "verify"]).status.success());
}
