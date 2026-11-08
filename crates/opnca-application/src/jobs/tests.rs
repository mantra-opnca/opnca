use super::*;
use crate::dataset::{import, prepare, Actor, DataLimits, Mapping, Units};
use crate::plan::{
    AnalysisKind, BeOptions, EvidenceIndex, Governance, Lineage, OutlierOptions, PlanPurpose,
    PlanRequest, StudyContext,
};

fn repo(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn mapping(be: bool) -> Mapping {
    Mapping {
        subject: "USUBJID".into(),
        study: None,
        period: be.then(|| "PERIOD".into()),
        analyte: None,
        occasion: None,
        treatment: be.then(|| "TREATMENT".into()),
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
    }
}

pub(crate) fn workspace_with(file: &str, be: bool) -> (tempfile::TempDir, Workspace, String) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(repo(file), dir.path().join("data.csv")).unwrap();
    let ws = Workspace::open(dir.path()).unwrap();
    let raw = import(&ws, "data.csv", &DataLimits::default()).unwrap();
    let actor = Actor {
        label: "t".into(),
        mechanism: "test".into(),
        identity_verified: false,
    };
    let ds = prepare(&ws, &raw.id, &mapping(be), &[], actor, false)
        .unwrap()
        .dataset
        .unwrap();
    (dir, ws, ds.id)
}

pub(crate) fn plan_for(
    ws: &Workspace,
    ds: &str,
    analysis: AnalysisKind,
    metrics: &[&str],
) -> String {
    let req = PlanRequest {
        dataset: ds.into(),
        analysis,
        metrics: metrics.iter().map(|s| s.to_string()).collect(),
        settings: Default::default(),
        bioequivalence: (analysis == AnalysisKind::Bioequivalence).then(BeOptions::default),
        outliers: (analysis == AnalysisKind::Outliers).then(OutlierOptions::default),
        context: StudyContext::default(),
        purpose: PlanPurpose::Exploratory,
        protocol_reference: None,
    };
    crate::plan::create(
        ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        true,
    )
    .unwrap()
    .id
}

#[test]
fn calculate_run_matches_cli_csv_and_writes_artifacts() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/theoph_sample.csv", false);
    let pl = plan_for(
        &ws,
        &ds,
        AnalysisKind::Calculate,
        &[
            "cmax",
            "tmax",
            "auclast",
            "aucinf_obs",
            "lambda_z",
            "half_life",
        ],
    );
    let (run, reused) = submit(
        &ws,
        &pl,
        None,
        RunOptions {
            secondary_reference_profiles: Some(5),
        },
    )
    .unwrap();
    assert!(!reused);
    assert_eq!(run.state, RunState::Queued);
    assert_eq!(execute(&ws, &run.id).unwrap(), RunState::Completed);
    let r = load(&ws, &run.id).unwrap();
    let names: Vec<&str> = r.artifacts.iter().map(|a| a.name.as_str()).collect();
    for n in [
        "data.csv",
        "results.json",
        "results.csv",
        "diagnostics.json",
        "observations.csv",
        "terminal.csv",
        "methods.md",
    ] {
        assert!(names.contains(&n), "{n} in {names:?}");
    }
    assert_eq!(
        r.summary.as_ref().unwrap()["secondary_reference_verified"],
        serde_json::json!(true)
    );
    // Same numbers as the CLI on the same file (CSV writer, same engine).
    let csv = std::fs::read_to_string(artifact_path(&ws, &run.id, "results.csv").unwrap()).unwrap();
    let line = csv.lines().find(|l| l.contains(",cmax,")).unwrap();
    let cli_golden = std::fs::read_to_string(repo(
        "crates/opnca-cli/tests/parity/golden/theoph_default_csv/file.out.csv",
    ))
    .unwrap();
    let golden = cli_golden.lines().find(|l| l.contains(",cmax,")).unwrap();
    // Value, unit, status columns agree (ids differ: the composite key equals the subject here).
    let cols = |l: &str| {
        l.split(',')
            .skip(1)
            .take(6)
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    assert_eq!(cols(line), cols(golden));
    assert!(!tmp_exists(&ws, &run.id));
}

fn tmp_exists(ws: &Workspace, id: &str) -> bool {
    ws.object_dir(ObjectKind::Run, id)
        .unwrap()
        .join("tmp")
        .exists()
}

#[test]
fn idempotency_keys_bind_to_the_request() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/theoph_sample.csv", false);
    let pl = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax"]);
    let (a, _) = submit(&ws, &pl, Some("k1"), RunOptions::default()).unwrap();
    let (b, reused) = submit(&ws, &pl, Some("k1"), RunOptions::default()).unwrap();
    assert!(reused);
    assert_eq!(a.id, b.id);
    let err = submit(
        &ws,
        &pl,
        Some("k1"),
        RunOptions {
            secondary_reference_profiles: Some(1),
        },
    )
    .unwrap_err();
    assert_eq!(err.code, ErrorCode::IdempotencyConflict);
    let (c, _) = submit(&ws, &pl, Some("k2"), RunOptions::default()).unwrap();
    assert_ne!(a.id, c.id);
}

#[test]
fn recovery_marks_orphaned_runs_interrupted_and_skips_locked_ones() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/theoph_sample.csv", false);
    let pl = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax"]);
    let (orphan, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    let (live, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    let _held = try_lock(&ws, &live.id).unwrap().unwrap(); // a live worker
    let recovered = recover(&ws);
    assert_eq!(recovered, vec![orphan.id.clone()]);
    assert_eq!(load(&ws, &orphan.id).unwrap().state, RunState::Interrupted);
    assert_eq!(load(&ws, &live.id).unwrap().state, RunState::Queued);
    assert!(
        delete(&ws, &live.id).is_err(),
        "cannot delete an in-flight run"
    );
    delete(&ws, &orphan.id).unwrap();
    assert_eq!(load(&ws, &orphan.id).unwrap_err().code, ErrorCode::NotFound);
}

#[test]
fn failed_runs_leave_no_partial_artifacts() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/theoph_sample.csv", false);
    let pl = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax"]);
    let (run, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    // Tamper with the dataset after submission: execution must refuse.
    let p = crate::dataset::dataset_file(&ws, &ds, "canonical.csv").unwrap();
    let mut perms = std::fs::metadata(&p).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(false);
    std::fs::set_permissions(&p, perms).unwrap();
    std::fs::write(
        &p,
        std::fs::read_to_string(&p)
            .unwrap()
            .replacen(",2.84,", ",2.85,", 1),
    )
    .unwrap();
    assert_eq!(execute(&ws, &run.id).unwrap(), RunState::Failed);
    let r = load(&ws, &run.id).unwrap();
    assert_eq!(r.error.unwrap().code, ErrorCode::PlanMismatch);
    assert!(r.artifacts.is_empty());
    assert!(!tmp_exists(&ws, &run.id));
    assert!(!ws
        .object_dir(ObjectKind::Run, &run.id)
        .unwrap()
        .join("artifacts")
        .exists());
}

#[test]
fn bioequivalence_and_outlier_runs() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/be_2x2_sample.csv", true);
    let be = plan_for(&ws, &ds, AnalysisKind::Bioequivalence, &[]);
    let (run, _) = submit(&ws, &be, None, RunOptions::default()).unwrap();
    assert_eq!(
        execute(&ws, &run.id).unwrap(),
        RunState::Completed,
        "{:?}",
        load(&ws, &run.id).unwrap().error
    );
    let s = load(&ws, &run.id).unwrap().summary.unwrap();
    assert_eq!(s["summaries"].as_array().unwrap().len(), 2);
    assert!(s["summaries"][0]["gmr"].as_f64().unwrap() > 0.5);

    let out = plan_for(&ws, &ds, AnalysisKind::Outliers, &[]);
    let (run, _) = submit(&ws, &out, None, RunOptions::default()).unwrap();
    assert_eq!(
        execute(&ws, &run.id).unwrap(),
        RunState::Completed,
        "{:?}",
        load(&ws, &run.id).unwrap().error
    );
    let doc: serde_json::Value = serde_json::from_slice(
        &std::fs::read(artifact_path(&ws, &run.id, "outliers.json").unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(doc["membership_changed"], serde_json::json!(false));
    // Membership: the dataset is untouched.
    assert!(crate::dataset::load(&ws, &ds).is_ok());
}

#[test]
fn artifacts_are_tamper_evident() {
    let (_d, ws, ds) = workspace_with("docs/assets/data/theoph_sample.csv", false);
    let pl = plan_for(&ws, &ds, AnalysisKind::Calculate, &["cmax"]);
    let (run, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    execute(&ws, &run.id).unwrap();
    let p = artifact_path(&ws, &run.id, "results.csv").unwrap();
    std::fs::write(&p, "x").unwrap();
    assert_eq!(
        artifact_path(&ws, &run.id, "results.csv").unwrap_err().code,
        ErrorCode::PlanMismatch
    );
    assert_eq!(
        artifact_path(&ws, &run.id, "../run.json").unwrap_err().code,
        ErrorCode::NotFound
    );
}

pub(crate) fn grouped_workspace() -> (tempfile::TempDir, Workspace, String) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        repo("docs/assets/data/grouped_sample.csv"),
        dir.path().join("data.csv"),
    )
    .unwrap();
    let ws = Workspace::open(dir.path()).unwrap();
    let raw = import(&ws, "data.csv", &DataLimits::default()).unwrap();
    let actor = Actor {
        label: "t".into(),
        mechanism: "test".into(),
        identity_verified: false,
    };
    let m = Mapping {
        groups: vec!["COHORT".into(), "ARM".into(), "DOSE".into()],
        ..mapping(false)
    };
    let ds = prepare(&ws, &raw.id, &m, &[], actor, false)
        .unwrap()
        .dataset
        .unwrap();
    (dir, ws, ds.id)
}

#[test]
fn grouped_calculate_run_carries_labels_and_writes_the_summary() {
    let (_d, ws, ds) = grouped_workspace();
    let pl = plan_for(
        &ws,
        &ds,
        AnalysisKind::Calculate,
        &["cmax", "auclast", "lambda_z"],
    );
    let plan = crate::plan::load(&ws, &pl).unwrap();
    assert_eq!(plan.group_columns, vec!["COHORT", "ARM", "DOSE"]);
    let (run, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    assert_eq!(execute(&ws, &run.id).unwrap(), RunState::Completed);
    let r = load(&ws, &run.id).unwrap();
    let names: Vec<&str> = r.artifacts.iter().map(|a| a.name.as_str()).collect();
    assert!(
        names.contains(&"group_summary.json") && names.contains(&"group_summary.csv"),
        "{names:?}"
    );
    let summary = r.summary.as_ref().unwrap();
    assert_eq!(
        summary["group_columns"],
        serde_json::json!(["COHORT", "ARM", "DOSE"])
    );
    assert_eq!(summary["groups"], serde_json::json!(6));

    let doc: crate::run::ResultsDocument = serde_json::from_slice(
        &std::fs::read(artifact_path(&ws, &run.id, "results.json").unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(doc.group_columns, vec!["COHORT", "ARM", "DOSE"]);
    let s07 = doc.rows.iter().find(|x| x.profile_key == "S07").unwrap();
    assert_eq!(s07.groups["COHORT"].as_deref(), Some("2"));
    assert_eq!(s07.groups["DOSE"].as_deref(), Some("20"));
    assert!(
        !s07.identity.keys().any(|k| k.starts_with("group")),
        "{:?}",
        s07.identity
    );

    let csv = std::fs::read_to_string(artifact_path(&ws, &run.id, "results.csv").unwrap()).unwrap();
    assert!(csv.starts_with("profile_id,COHORT,ARM,DOSE,metric,"));
    let gs =
        std::fs::read_to_string(artifact_path(&ws, &run.id, "group_summary.csv").unwrap()).unwrap();
    assert!(gs.starts_with("COHORT,ARM,DOSE,metric,estimand,"));
    assert!(
        gs.lines()
            .any(|l| l.starts_with("1,A,10,cmax,observed_only,,,ng/mL,3,3,")),
        "{gs}"
    );

    // The same summary from the shared implementation, for a subset in a new order.
    let sub =
        crate::results::group_summary(&doc.rows, &doc.group_columns, Some(&["DOSE".to_string()]))
            .unwrap();
    let cmax: Vec<_> = sub
        .rows
        .iter()
        .filter(|x| x.metric == "cmax")
        .map(|x| x.n_profiles)
        .collect();
    assert_eq!(cmax, vec![6, 3, 3]);
    assert!(crate::results::group_summary(
        &doc.rows,
        &doc.group_columns,
        Some(&["SITE".to_string()])
    )
    .is_err());

    let script =
        std::fs::read_to_string(artifact_path(&ws, &run.id, "analysis.R").unwrap()).unwrap();
    assert!(
        script.contains(
            r#"group_by = c("COHORT" = "GROUP:COHORT", "ARM" = "GROUP:ARM", "DOSE" = "GROUP:DOSE")"#
        ),
        "{script}"
    );
    assert!(script.contains("group_summary.csv"));
    let methods =
        std::fs::read_to_string(artifact_path(&ws, &run.id, "methods.md").unwrap()).unwrap();
    assert!(methods.contains("Grouping columns"));
}

fn outlier_plan_with(ws: &Workspace, ds: &str, options: OutlierOptions) -> String {
    let req = PlanRequest {
        dataset: ds.into(),
        analysis: AnalysisKind::Outliers,
        metrics: vec!["auclast".into(), "cmax".into()],
        settings: Default::default(),
        bioequivalence: None,
        outliers: Some(options),
        context: StudyContext::default(),
        purpose: PlanPurpose::Exploratory,
        protocol_reference: None,
    };
    crate::plan::create(
        ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        true,
    )
    .unwrap()
    .id
}

fn outliers_doc(ws: &Workspace, run_id: &str) -> serde_json::Value {
    serde_json::from_slice(
        &std::fs::read(artifact_path(ws, run_id, "outliers.json").unwrap()).unwrap(),
    )
    .unwrap()
}

#[test]
fn grouped_outlier_run_names_the_strata_and_labels_every_flag() {
    let (_d, ws, ds) = grouped_workspace();
    let pl = outlier_plan_with(
        &ws,
        &ds,
        OutlierOptions {
            group_by: Some(vec!["DOSE".into()]),
            ..OutlierOptions::default()
        },
    );
    let (run, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    assert_eq!(
        execute(&ws, &run.id).unwrap(),
        RunState::Completed,
        "{:?}",
        load(&ws, &run.id).unwrap().error
    );
    let doc = outliers_doc(&ws, &run.id);

    assert_eq!(doc["group_by"], serde_json::json!(["DOSE"]));
    let strata = doc["comparison_strata"].as_array().unwrap();
    let sizes: Vec<u64> = strata
        .iter()
        .map(|s| s["n_profiles"].as_u64().unwrap())
        .collect();
    assert_eq!(sizes, vec![6, 3, 3]);
    assert_eq!(strata[0]["label"], "DOSE=10");
    assert_eq!(strata[0]["key"], serde_json::json!({"DOSE": "10"}));

    let triggers = doc["observation"]["triggers"].as_array().unwrap();
    assert!(!triggers.is_empty());
    for t in triggers {
        let label = t["stratum"].as_str().unwrap();
        let n = t["stratum_n_profiles"].as_u64().unwrap();
        assert!(
            matches!((label, n), ("DOSE=10", 6) | ("DOSE=20", 3) | ("DOSE=40", 3)),
            "{t}"
        );
    }
    assert_eq!(doc["observation"]["strata"].as_array().unwrap().len(), 3);

    let traj = &doc["trajectory"];
    assert_eq!(traj["strata"].as_array().unwrap().len(), 3);
    assert!(traj["strata"][0]["status"] == "computed");
    assert!(traj["strata"][0]["cutoff"].as_f64().is_some());

    for m in doc["metric"].as_array().unwrap() {
        assert_eq!(m["strata"].as_array().unwrap().len(), 3);
        assert!(m["clean_mean"].is_null(), "no pooled mean in a grouped run");
        for t in m["triggers"].as_array().unwrap() {
            assert!(t["stratum"].as_str().unwrap().starts_with("DOSE="));
        }
    }
    for b in doc["cohort_bias_sensitivity"].as_array().unwrap() {
        let st = b["strata"].as_array().unwrap();
        assert_eq!(st.len(), 3);
        assert!(st
            .iter()
            .all(|s| s["status"] == "computed" && s["cohort_mean"].is_number()));
    }
    assert!(doc["multiplicity_note"]
        .as_str()
        .unwrap()
        .contains("comparison stratum"));
    assert!(doc["comparison_note"]
        .as_str()
        .unwrap()
        .contains("dose/scale sensitive"));
    assert_eq!(doc["membership_changed"], serde_json::json!(false));

    // The run summary counts rule triggers and, separately, distinct flagged points.
    let s = load(&ws, &run.id).unwrap().summary.unwrap();
    assert_eq!(s["group_by"], serde_json::json!(["DOSE"]));
    assert!(
        s["observation_flags"].as_u64().unwrap()
            >= s["observation_flagged_points"].as_u64().unwrap()
    );
}

#[test]
fn small_strata_are_reported_as_not_screened_in_a_run() {
    // COHORT x ARM gives four strata of three profiles; COHORT x ARM x DOSE gives six strata
    // of at most two profiles, below the 3-profile minimum for trajectory screening.
    let (_d, ws, ds) = grouped_workspace();
    let pl = outlier_plan_with(
        &ws,
        &ds,
        OutlierOptions {
            group_by: Some(vec!["COHORT".into(), "ARM".into(), "DOSE".into()]),
            ..OutlierOptions::default()
        },
    );
    let (run, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    assert_eq!(execute(&ws, &run.id).unwrap(), RunState::Completed);
    let doc = outliers_doc(&ws, &run.id);
    let traj = doc["trajectory"]["strata"].as_array().unwrap();
    assert!(!traj.is_empty());
    for s in traj {
        let n = s["n_profiles"].as_u64().unwrap();
        if n < 3 {
            assert_eq!(s["status"], "insufficient_profiles", "{s}");
            assert!(s["cutoff"].is_null());
        }
    }
    assert!(traj.iter().any(|s| s["status"] == "insufficient_profiles"));
    // The profiles with no distance are exactly the members of the skipped strata, and none of
    // them is flagged: a skipped stratum is "not screened", never "clean" and never pooled.
    let skipped: usize = traj
        .iter()
        .filter(|s| s["status"] == "insufficient_profiles")
        .map(|s| s["n_profiles"].as_u64().unwrap() as usize)
        .sum();
    let unscreened: Vec<&str> = doc["trajectory"]["mahalanobis_distance"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["distance"].is_null())
        .map(|d| d["profile_id"].as_str().unwrap())
        .collect();
    assert_eq!(unscreened.len(), skipped);
    assert!(doc["trajectory"]["flagged_profiles"]
        .as_array()
        .unwrap()
        .iter()
        .all(|f| !unscreened.contains(&f.as_str().unwrap())));
}

#[test]
fn ungrouped_outlier_run_output_has_no_grouping_keys() {
    let (_d, ws, ds) = grouped_workspace();
    let pl = outlier_plan_with(&ws, &ds, OutlierOptions::default());
    let (run, _) = submit(&ws, &pl, None, RunOptions::default()).unwrap();
    assert_eq!(execute(&ws, &run.id).unwrap(), RunState::Completed);
    let doc = outliers_doc(&ws, &run.id);
    for key in ["group_by", "comparison_strata", "comparison_note"] {
        assert!(
            doc.get(key).is_none(),
            "pooled outliers.json must not have {key}"
        );
    }
    assert!(doc["observation"].get("strata").is_none());
    assert!(doc["observation"]["triggers"][0].get("stratum").is_none());
    let s = load(&ws, &run.id).unwrap().summary.unwrap();
    assert!(s.get("group_by").is_none() && s.get("observation_flagged_points").is_none());
}
