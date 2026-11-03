use super::*;
use crate::dataset::{import, prepare, Actor, DataLimits, Mapping, Units};
use crate::review::{self, Decision};

const CSV: &str = "ID,TIME,CONC,DOSE,ROUTE,LLOQ,BLQ\nA,0,0,100,po,0.5,1\nA,1,10,100,po,0.5,0\nA,2,8,100,po,0.5,0\nA,4,4.1,100,po,0.5,0\nA,8,1.9,100,po,0.5,0\nB,0,0,100,po,0.5,1\nB,1,12,100,po,0.5,0\nB,2,9,100,po,0.5,0\nB,4,5,100,po,0.5,0\nB,8,2.2,100,po,0.5,0\n";

pub(crate) fn setup() -> (tempfile::TempDir, Workspace, String) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("pk.csv"), CSV).unwrap();
    let ws = Workspace::open(dir.path()).unwrap();
    let raw = import(&ws, "pk.csv", &DataLimits::default()).unwrap();
    let m = Mapping {
        subject: "ID".into(),
        study: None,
        period: None,
        analyte: None,
        occasion: None,
        treatment: None,
        sequence: None,
        time: "TIME".into(),
        concentration: "CONC".into(),
        dose: Some("DOSE".into()),
        route: Some("ROUTE".into()),
        nominal_time: None,
        infusion_duration: None,
        lloq: Some("LLOQ".into()),
        blq: Some("BLQ".into()),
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
    (dir, ws, ds.id)
}

pub(crate) fn request(ds: &str, metrics: &[&str]) -> PlanRequest {
    PlanRequest {
        dataset: ds.into(),
        analysis: AnalysisKind::Calculate,
        metrics: metrics.iter().map(|s| s.to_string()).collect(),
        settings: Default::default(),
        bioequivalence: None,
        outliers: None,
        context: StudyContext::default(),
        purpose: PlanPurpose::Exploratory,
        protocol_reference: None,
    }
}

#[test]
fn plan_is_complete_and_reloadable() {
    let (_d, ws, ds) = setup();
    let p = create(
        &ws,
        &request(&ds, &["cmax", "auclast", "lambda_z", "auctau", "cl"]),
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        true,
    )
    .unwrap();
    assert!(p.id.starts_with("pl_"));
    assert_eq!(load(&ws, &p.id).unwrap(), p);
    // auctau needs a dosing interval, cl needs IV data: unresolved questions, not errors.
    assert!(
        p.unresolved.iter().any(|u| u.starts_with("auctau")),
        "{:?}",
        p.unresolved
    );
    assert!(p.unresolved.iter().any(|u| u.starts_with("cl:")));
    assert!(p.unresolved.iter().any(|u| u.contains("purpose")));
    assert!(p.r.reproducible);
    assert!(!p.review_required);
}

#[test]
fn unsupported_metrics_and_modes_fail_at_plan_time() {
    let (_d, ws, ds) = setup();
    let ev = EvidenceIndex::default();
    let err = create(
        &ws,
        &request(&ds, &["c0"]),
        Governance::Exploration,
        &ev,
        Lineage::default(),
        false,
    )
    .unwrap_err();
    assert_eq!(err.code, ErrorCode::UnsupportedCapability);
    let err = create(
        &ws,
        &request(&ds, &["amount_excreted"]),
        Governance::Exploration,
        &ev,
        Lineage::default(),
        false,
    )
    .unwrap_err();
    assert_eq!(err.code, ErrorCode::UnsupportedCapability);
    let mut r = request(&ds, &["cmax"]);
    r.settings =
        serde_json::from_value(json!({"blq": {"analysis": "censored-lognormal"}})).unwrap();
    let err = create(
        &ws,
        &r,
        Governance::Exploration,
        &ev,
        Lineage::default(),
        false,
    )
    .unwrap_err();
    assert!(err.message.contains("terminal metric"), "{}", err.message);
    let mut r = request(&ds, &["cmax"]);
    r.settings =
        serde_json::from_value(json!({"missingness": {"policy": "multiple-imputation"}})).unwrap();
    let err = create(
        &ws,
        &r,
        Governance::Exploration,
        &ev,
        Lineage::default(),
        false,
    )
    .unwrap_err();
    assert!(err.message.contains("nominal"), "{}", err.message);
}

#[test]
fn agent_supplied_approval_is_an_unknown_field() {
    let v = json!({"dataset": "ds_x", "metrics": ["cmax"], "approved": true});
    let err = serde_json::from_value::<PlanRequest>(v).unwrap_err();
    assert!(
        err.to_string().contains("unknown field `approved`"),
        "{err}"
    );
}

#[test]
fn be_and_outlier_plans_reject_settings_they_do_not_read() {
    let (_d, ws, ds) = setup();
    let mut r = request(&ds, &[]);
    r.analysis = AnalysisKind::Outliers;
    r.settings = serde_json::from_value(json!({"terminal": {"min_points": 4}})).unwrap();
    let err = create(
        &ws,
        &r,
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        false,
    )
    .unwrap_err();
    assert_eq!(err.code, ErrorCode::InertSetting);
    r.analysis = AnalysisKind::Bioequivalence;
    r.settings = Default::default();
    let err = create(
        &ws,
        &r,
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        false,
    )
    .unwrap_err();
    assert_eq!(
        err.code,
        ErrorCode::InvalidMapping,
        "no treatment/period mapped"
    );
}

#[test]
fn amendments_carry_a_diff_and_sensitivity_needs_a_branch() {
    let (_d, ws, ds) = setup();
    let ev = EvidenceIndex::default();
    let p = create(
        &ws,
        &request(&ds, &["auclast"]),
        Governance::Exploration,
        &ev,
        Lineage::default(),
        true,
    )
    .unwrap();
    let mut r = request(&ds, &["auclast"]);
    r.settings = serde_json::from_value(json!({"integration": {"method": "linear"}})).unwrap();
    let lineage = Lineage {
        parent: Some(p.id.clone()),
        reason: Some("SAP amendment 1".into()),
        ..Default::default()
    };
    let a = create(&ws, &r, Governance::Exploration, &ev, lineage, true).unwrap();
    assert_eq!(
        a.change_summary,
        vec!["integration.method: linear-up-log-down -> linear"]
    );
    assert_ne!(a.digest, p.digest);
    let same = Lineage {
        parent: Some(p.id.clone()),
        reason: Some("x".into()),
        ..Default::default()
    };
    assert!(create(
        &ws,
        &request(&ds, &["auclast"]),
        Governance::Exploration,
        &ev,
        same,
        false
    )
    .is_err());
    let mut s = request(&ds, &["auclast"]);
    s.purpose = PlanPurpose::Sensitivity;
    assert!(create(
        &ws,
        &s,
        Governance::Exploration,
        &ev,
        Lineage::default(),
        false
    )
    .is_err());
}

#[test]
fn signoff_binds_plan_build_and_evidence() {
    let (_d, ws, ds) = setup();
    let mut r = request(&ds, &["cmax"]);
    r.purpose = PlanPurpose::Primary;
    let p = create(
        &ws,
        &r,
        Governance::Exploration,
        &EvidenceIndex {
            digest: "e1".into(),
            ..Default::default()
        },
        Lineage::default(),
        true,
    )
    .unwrap();
    assert!(p.review_required);
    assert!(p.unresolved.iter().any(|u| u.contains("protocol")));
    let build = crate::build_info::current().clone();
    assert_eq!(review::signoff(&ws, &p, &build).status, "absent");
    review::request(&ws, &p.id, "agent via MCP", "please review").unwrap();
    assert_eq!(review::signoff(&ws, &p, &build).status, "pending");
    assert!(review::decide(
        &ws,
        &p.id,
        Decision::Approved,
        review::local_actor(),
        " ",
        &build
    )
    .is_err());
    review::decide(
        &ws,
        &p.id,
        Decision::Approved,
        review::local_actor(),
        "checked settings vs SAP",
        &build,
    )
    .unwrap();
    let s = review::signoff(&ws, &p, &build);
    assert_eq!(s.status, "approved");
    assert!(!s.identity_verified);
    let mut other = build.clone();
    other.executable_sha256 = "different".into();
    let s = review::signoff(&ws, &p, &other);
    assert_eq!(s.status, "unverified");
    assert_eq!(s.mismatches, vec!["executable_sha256"]);
}

#[test]
fn tampered_plan_is_rejected() {
    let (_d, ws, ds) = setup();
    let p = create(
        &ws,
        &request(&ds, &["cmax"]),
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        true,
    )
    .unwrap();
    let path = plan_dir(&ws, &p.id).unwrap().join("plan.json");
    let text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("\"linear-up-log-down\"", "\"linear\"");
    std::fs::write(&path, text).unwrap();
    assert_eq!(load(&ws, &p.id).unwrap_err().code, ErrorCode::PlanMismatch);
}
