use super::*;
use crate::jobs::tests::{plan_for, workspace_with};
use crate::run::RunOptions;

fn actor() -> Actor {
    Actor {
        label: "t".into(),
        mechanism: "test".into(),
        identity_verified: false,
    }
}

fn run(ws: &Workspace, plan: &str) -> RunRecord {
    let (r, _) = jobs::submit(ws, plan, None, RunOptions::default()).unwrap();
    assert_eq!(
        jobs::execute(ws, &r.id).unwrap(),
        RunState::Completed,
        "{:?}",
        jobs::load(ws, &r.id).unwrap().error
    );
    jobs::load(ws, &r.id).unwrap()
}

#[test]
fn exclusion_branch_changes_only_its_profile_and_keeps_primary_immutable() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/cohort_sample.csv", false);
    let primary = plan_for(
        &ws,
        &ds,
        AnalysisKind::Calculate,
        &["cmax", "auclast", "lambda_z"],
    );
    let ra = run(&ws, &primary);
    let before: Vec<String> = ra.artifacts.iter().map(|a| a.sha256.clone()).collect();
    // Exclude source row 3 (cohort-01, an early sample).
    let req = BranchRequest {
        primary_plan: primary.clone(),
        label: "exclude row 3".into(),
        rationale: "post hoc sensitivity: sample handling deviation".into(),
        exclusions: vec![Transform::ExcludeRows {
            rows: vec![3],
            reason: "handling deviation".into(),
            authority: "deviation log 4".into(),
        }],
        settings: None,
    };
    let br = create_branch(
        &ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        actor(),
    )
    .unwrap();
    assert_eq!(br.plan.request.purpose, PlanPurpose::Sensitivity);
    assert!(br.dataset.is_some());
    let rb = run(&ws, &br.plan.id);
    assert_eq!(rb.label, "sensitivity");
    let cmp = compare(&ws, &ra.id, &rb.id).unwrap();
    assert!(cmp
        .setting_changes
        .iter()
        .any(|c| c.starts_with("dataset:")));
    let changed: BTreeSet<&str> = cmp
        .rows_preview
        .iter()
        .filter(|r| r.abs_delta.is_some_and(|d| d != 0.0) || r.status_flip)
        .map(|r| r.profile_key.as_str())
        .collect();
    assert_eq!(changed.into_iter().collect::<Vec<_>>(), vec!["cohort-01"]);
    assert_eq!(cmp.population["branch_excluded_rows"], json!(1));
    // Primary artifacts are byte-identical.
    let after: Vec<String> = jobs::load(&ws, &ra.id)
        .unwrap()
        .artifacts
        .iter()
        .map(|a| a.sha256.clone())
        .collect();
    assert_eq!(before, after);
    for a in &ra.artifacts {
        jobs::artifact_path(&ws, &ra.id, &a.name).unwrap();
    }
}

#[test]
fn settings_branch_and_guards() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/cohort_sample.csv", false);
    let primary = plan_for(&ws, &ds, AnalysisKind::Calculate, &["auclast", "cmax"]);
    let ra = run(&ws, &primary);
    let req = BranchRequest {
        primary_plan: primary.clone(),
        label: "linear trapezoid".into(),
        rationale: "prespecified sensitivity (SAP 9.2)".into(),
        exclusions: vec![],
        settings: Some(
            serde_json::from_value(json!({"integration": {"method": "linear"}})).unwrap(),
        ),
    };
    let br = create_branch(
        &ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        actor(),
    )
    .unwrap();
    assert_eq!(
        br.plan.change_summary,
        vec!["integration.method: linear-up-log-down -> linear"]
    );
    let rb = run(&ws, &br.plan.id);
    let cmp = compare(&ws, &ra.id, &rb.id).unwrap();
    let auc = cmp.metrics.iter().find(|m| m.metric == "auclast").unwrap();
    let cmax = cmp.metrics.iter().find(|m| m.metric == "cmax").unwrap();
    assert!(auc.changed > 0);
    assert_eq!(
        cmax.changed, 0,
        "cmax does not depend on the integration rule"
    );
    // Guards: no branch from a branch; non-branch runs cannot be compared; no empty branch.
    let again = BranchRequest {
        primary_plan: br.plan.id.clone(),
        ..req.clone()
    };
    assert!(create_branch(
        &ws,
        &again,
        Governance::Exploration,
        &EvidenceIndex::default(),
        actor()
    )
    .is_err());
    let other = run(&ws, &plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax"]));
    assert_eq!(
        compare(&ws, &ra.id, &other.id).unwrap_err().code,
        ErrorCode::InvalidState
    );
    let empty = BranchRequest {
        settings: None,
        ..req
    };
    assert!(create_branch(
        &ws,
        &empty,
        Governance::Exploration,
        &EvidenceIndex::default(),
        actor()
    )
    .is_err());
}

#[test]
fn be_period_exclusion_reports_population_and_conclusion() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/be_2x2_sample.csv", true);
    let primary = plan_for(&ws, &ds, AnalysisKind::Bioequivalence, &[]);
    let ra = run(&ws, &primary);
    let req = BranchRequest {
        primary_plan: primary,
        label: "drop be-01 period 2".into(),
        rationale: "post hoc: vomiting within 2x median Tmax".into(),
        exclusions: vec![Transform::ExcludeProfiles {
            profiles: vec!["be-01|2".into()],
            reason: "emesis".into(),
            authority: "protocol 7.3".into(),
        }],
        settings: None,
    };
    let br = create_branch(
        &ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        actor(),
    )
    .unwrap();
    let (rb, _) = jobs::submit(&ws, &br.plan.id, None, RunOptions::default()).unwrap();
    let state = jobs::execute(&ws, &rb.id).unwrap();
    let rb = jobs::load(&ws, &rb.id).unwrap();
    if state == RunState::Completed {
        let cmp = compare(&ws, &ra.id, &rb.id).unwrap();
        let p = &cmp.population;
        assert_eq!(p["removed_profiles"], json!(["be-01|2"]));
        assert_eq!(p["be_branch"]["non_evaluable_subjects"], json!(["be-01"]));
        assert_eq!(
            p["be_primary"]["subjects"].as_u64().unwrap(),
            p["be_branch"]["subjects"].as_u64().unwrap() + 1,
            "the evaluable-subject set shrinks by one"
        );
        assert!(cmp.bioequivalence.is_some());
    } else {
        // An incomplete subject may be rejected by the design builder; the error must say so.
        panic!("BE branch failed: {:?}", rb.error);
    }
}

#[test]
fn comparisons_report_per_group_deltas() {
    let (_d, ws, ds) = crate::jobs::tests::grouped_workspace();
    let primary = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax", "auclast"]);
    let ra = run(&ws, &primary);
    // Source row 2 is S01's 0.5 h sample (cohort 1, arm A, 10 mg).
    let req = BranchRequest {
        primary_plan: primary.clone(),
        label: "exclude row 2".into(),
        rationale: "post hoc sensitivity".into(),
        exclusions: vec![Transform::ExcludeRows {
            rows: vec![2],
            reason: "handling deviation".into(),
            authority: "deviation log 7".into(),
        }],
        settings: None,
    };
    let br = create_branch(
        &ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        actor(),
    )
    .unwrap();
    let rb = run(&ws, &br.plan.id);
    let cmp = compare(&ws, &ra.id, &rb.id).unwrap();
    assert_eq!(cmp.group_columns, vec!["COHORT", "ARM", "DOSE"]);
    assert!(!cmp
        .setting_changes
        .iter()
        .any(|c| c.starts_with("grouping")));
    let g = |cohort: &str, arm: &str, dose: &str, metric: &str| {
        cmp.groups
            .iter()
            .find(|x| {
                x.group["COHORT"].as_deref() == Some(cohort)
                    && x.group["ARM"].as_deref() == Some(arm)
                    && x.group["DOSE"].as_deref() == Some(dose)
                    && x.delta.metric == metric
            })
            .unwrap()
    };
    assert_eq!(g("1", "A", "10", "auclast").delta.pairs, 3);
    assert_eq!(g("1", "A", "10", "auclast").delta.changed, 1);
    assert_eq!(g("2", "B", "40", "auclast").delta.changed, 0);
    assert!(cmp.rows_preview.iter().all(|r| r.groups.len() == 3));
    let csv = std::fs::read_to_string(
        ws.object_dir(ObjectKind::Comparison, &cmp.id)
            .unwrap()
            .join("comparison.csv"),
    )
    .unwrap();
    assert!(csv.starts_with("PROFILE_KEY,COHORT,ARM,DOSE,METRIC,"));
}
