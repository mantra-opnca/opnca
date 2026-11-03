use super::*;
use crate::jobs::tests::{plan_for, workspace_with};
use crate::plan::AnalysisKind;
use crate::scenario::{create_branch, BranchRequest};

fn run(ws: &Workspace, plan: &str) -> String {
    let (r, _) = jobs::submit(ws, plan, None, RunOptions::default()).unwrap();
    assert_eq!(jobs::execute(ws, &r.id).unwrap(), RunState::Completed);
    r.id
}

#[test]
fn export_verify_and_replay() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/cohort_sample.csv", false);
    let pl = plan_for(
        &ws,
        &ds,
        AnalysisKind::Calculate,
        &["cmax", "auclast", "aucinf_obs", "lambda_z"],
    );
    let rid = run(&ws, &pl);
    let (dir, m) = export_run(&ws, &rid, None).unwrap();
    assert!(dir.starts_with(ws.root().join("exports")));
    assert!(m.files.keys().any(|k| k.starts_with("source/")));
    let rep = verify_bundle(&dir, 1e-12, true).unwrap();
    assert!(rep.ok, "{:#?}", rep.checks);
    assert!(rep
        .checks
        .iter()
        .any(|c| c.name == "replay" && c.status == "pass"));
    // Bundles are never overwritten.
    assert!(export_run(&ws, &rid, None).is_err());
}

#[test]
fn tampering_and_substitution_are_detected() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/theoph_sample.csv", false);
    let pl = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax", "auclast"]);
    let rid = run(&ws, &pl);
    let (dir, _) = export_run(&ws, &rid, Some("bundle_a")).unwrap();
    // A modified artifact.
    let f = dir.join("artifacts/results.csv");
    std::fs::write(
        &f,
        std::fs::read_to_string(&f).unwrap().replacen("ok", "OK", 1),
    )
    .unwrap();
    let rep = verify_bundle(&dir, 1e-12, true).unwrap();
    assert!(!rep.ok);
    assert!(rep
        .checks
        .iter()
        .any(|c| c.name == "file_digests" && c.status == "fail"));

    // A substituted plan digest in the manifest.
    let (dir, _) = export_run(&ws, &rid, Some("bundle_b")).unwrap();
    let mp = dir.join("manifest.json");
    let mut m: serde_json::Value = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m["plan"]["digest"] = serde_json::json!("0".repeat(64));
    std::fs::write(&mp, serde_json::to_vec(&m).unwrap()).unwrap();
    let rep = verify_bundle(&dir, 1e-12, true).unwrap();
    assert!(!rep.ok);
    assert!(rep
        .checks
        .iter()
        .any(|c| c.name == "plan_binding" && c.status == "fail"));

    // A substituted raw file (same name, different bytes) with updated file digest.
    let (dir, _) = export_run(&ws, &rid, Some("bundle_c")).unwrap();
    let src = std::fs::read_dir(dir.join("source"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    std::fs::write(&src, "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n1,0,0,1,po\n").unwrap();
    let rep = verify_bundle(&dir, 1e-12, true).unwrap();
    assert!(!rep.ok);

    // Destinations outside the workspace are refused, whether or not their parent exists.
    let outside = std::env::temp_dir().join("opnca-export-outside");
    for d in [
        "/tmp/x".to_string(),
        "../x".to_string(),
        "missing/../../x".to_string(),
        outside.to_string_lossy().into_owned(),
        outside
            .join("missing")
            .join("x")
            .to_string_lossy()
            .into_owned(),
    ] {
        assert_eq!(
            export_run(&ws, &rid, Some(&d)).unwrap_err().code,
            ErrorCode::AccessDenied,
            "{d}"
        );
    }
    // A missing directory inside the workspace is reported as not found.
    assert_eq!(
        export_run(&ws, &rid, Some("missing/x")).unwrap_err().code,
        ErrorCode::NotFound
    );
}

#[test]
fn branch_bundles_replay_too() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/cohort_sample.csv", false);
    let primary = plan_for(&ws, &ds, AnalysisKind::Calculate, &["auclast"]);
    let req = BranchRequest {
        primary_plan: primary,
        label: "exclude row 5".into(),
        rationale: "sensitivity".into(),
        exclusions: vec![crate::dataset::Transform::ExcludeRows {
            rows: vec![5],
            reason: "r".into(),
            authority: "a".into(),
        }],
        settings: None,
    };
    let actor = crate::dataset::Actor {
        label: "t".into(),
        mechanism: "test".into(),
        identity_verified: false,
    };
    let br = create_branch(
        &ws,
        &req,
        crate::plan::Governance::Exploration,
        &EvidenceIndex::default(),
        actor,
    )
    .unwrap();
    let rid = run(&ws, &br.plan.id);
    let (dir, m) = export_run(&ws, &rid, None).unwrap();
    assert_eq!(m.run.label, "sensitivity");
    let rep = verify_bundle(&dir, 1e-12, true).unwrap();
    assert!(rep.ok, "{:#?}", rep.checks);
}

#[test]
fn grouped_runs_replay_with_their_group_summary() {
    let (_d, ws, ds) = crate::jobs::tests::grouped_workspace();
    let pl = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax", "auclast"]);
    let rid = run(&ws, &pl);
    let (dir, m) = export_run(&ws, &rid, None).unwrap();
    assert!(
        m.files.keys().any(|k| k.ends_with("group_summary.json")),
        "{:?}",
        m.files.keys()
    );
    let rep = verify_bundle(&dir, 1e-12, true).unwrap();
    assert!(rep.ok, "{:#?}", rep.checks);
    assert!(rep
        .checks
        .iter()
        .any(|c| c.name == "replay" && c.status == "pass"));
}
