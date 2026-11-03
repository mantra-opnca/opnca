use super::*;
use crate::execute::run_calculation;
use crate::resolve::{resolve, Layer, LayerKind, ResolveInput};
use serde_json::json;

fn raw() -> RawColumns {
    // Rows deliberately out of time order to exercise source-row mapping.
    let rows: &[(&str, f64, f64, bool)] = &[
        ("A", 2.0, 8.1, false),
        ("A", 0.0, 0.0, true),
        ("A", 1.0, 10.0, false),
        ("A", 4.0, 4.2, false),
        ("A", 8.0, 1.9, false),
        ("A", 12.0, 0.88, false),
        ("A", 24.0, 0.0, true),
        ("B", 0.0, 0.0, true),
        ("B", 1.0, 3.0, false),
        ("B", 2.0, 2.9, false),
        ("B", 4.0, 3.1, false),
    ];
    RawColumns {
        ids: rows.iter().map(|r| r.0.to_string()).collect(),
        actual_time: rows.iter().map(|r| r.1).collect(),
        concentration: rows.iter().map(|r| r.2).collect(),
        dose: vec![100.0; rows.len()],
        route: vec!["extravascular".into(); rows.len()],
        nominal_time: None,
        infusion_duration: None,
        lloq: Some(vec![0.5; rows.len()]),
        blq: Some(rows.iter().map(|r| r.3).collect()),
        missing: None,
        excluded: None,
        interval: None,
    }
}

fn plan(engine: &str) -> crate::resolve::ResolvedPlan {
    let mut l = Layer::new(LayerKind::Request, "t");
    l.set("engine.name", json!(engine));
    resolve(&ResolveInput {
        metrics: vec![
            "lambda_z".into(),
            "aucinf_pred".into(),
            "auclast".into(),
            "clast".into(),
        ],
        request: Some(l),
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn terminal_rows_equal_the_run_and_anchor_reproduces_predicted_clast() {
    let raw = raw();
    let source_rows: Vec<usize> = (1..=raw.ids.len()).collect();
    for engine in ["tensor", "reference"] {
        let e = plan(engine).effective().unwrap();
        let d = compute(&raw, &source_rows, &e, None).unwrap();
        let out = run_calculation(&raw, &e).unwrap();
        let a = &d.terminal[0];
        assert!(a.selected, "{engine}");
        let get = |m: opnca_types::MetricId| {
            out.results[0]
                .iter()
                .find(|r| r.metric == m)
                .unwrap()
                .value
                .unwrap()
        };
        let lz = get(opnca_types::MetricId::LambdaZ);
        assert!((a.lambda_z.unwrap() - lz).abs() <= 1e-12 * lz, "{engine}");
        // exp(intercept - lz (tlast - anchor)) is the predicted Clast behind AUCinf_pred.
        let pred = (a.intercept.unwrap() - lz * (a.tlast.unwrap() - a.anchor_time.unwrap())).exp();
        let from_auc =
            (get(opnca_types::MetricId::AucInfPred) - get(opnca_types::MetricId::AucLast)) * lz;
        assert!(
            (pred - from_auc).abs() <= 1e-9 * pred,
            "{engine}: {pred} vs {from_auc}"
        );
        assert_eq!(d.origin, format!("{engine}_engine_run"));
        // B rises at the end: no terminal fit.
        assert!(!d.terminal[1].selected);
        assert!(d
            .warnings
            .iter()
            .any(|w| w.code == "terminal_fit_unavailable" && w.profile_key == "B"));
    }
}

#[test]
fn observations_keep_source_rows_states_and_terminal_membership() {
    let raw = raw();
    let source_rows: Vec<usize> = (101..=100 + raw.ids.len()).collect();
    let e = plan("tensor").effective().unwrap();
    let d = compute(&raw, &source_rows, &e, None).unwrap();
    let a: Vec<_> = d
        .observations
        .iter()
        .filter(|o| o.profile_key == "A")
        .collect();
    let times: Vec<f64> = a.iter().map(|o| o.actual_time).collect();
    assert_eq!(times, vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_eq!(a[0].source_row, Some(102)); // t=0 was the second input row
    assert_eq!(a[2].source_row, Some(101));
    assert_eq!(a[0].state, "blq");
    assert_eq!(a[0].handling, "blq_substituted"); // predose zero rule
    assert_eq!(a[6].handling, "blq_excluded"); // terminal exclude rule
    assert_eq!(a[0].concentration, None);
    let start = d.terminal[0].start_time.unwrap();
    for o in &a {
        assert_eq!(
            o.in_terminal,
            o.actual_time >= start && o.handling == "used",
            "{o:?}"
        );
    }
}

#[test]
fn secondary_reference_is_labelled_and_verified() {
    let raw = raw();
    let e = plan("tensor").effective().unwrap();
    let d = compute(&raw, &(1..=11).collect::<Vec<_>>(), &e, Some(1)).unwrap();
    let s = d.secondary.unwrap();
    assert_eq!(s.origin, "reference_engine_secondary");
    assert!(s.masks_equal && s.verified, "{s:?}");
    assert!(s.truncated);
    assert_eq!(s.profiles.len(), 1);
    let sel: Vec<_> = s.profiles[0]
        .candidates
        .iter()
        .filter(|c| c.selected)
        .collect();
    assert_eq!(sel.len(), 1);
    assert!(s.profiles[0]
        .candidates
        .iter()
        .filter(|c| !c.selected)
        .all(|c| !c.rejections.is_empty()));
}

#[test]
fn cmax_at_first_observation_is_flagged() {
    let mut raw = raw();
    raw.concentration[8] = 5.0; // B: t=1 becomes the peak (5 > 2.9, 3.1)
    let e = plan("tensor").effective().unwrap();
    let d = compute(&raw, &(1..=11).collect::<Vec<_>>(), &e, None).unwrap();
    assert!(d
        .warnings
        .iter()
        .any(|w| w.code == "cmax_at_first_observation" && w.profile_key == "B"));
}
