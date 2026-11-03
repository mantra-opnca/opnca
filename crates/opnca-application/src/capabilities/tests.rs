use super::*;
use crate::execute::run_calculation;
use opnca_io::input::RawColumns;

/// Four profiles on one nominal schedule: two extravascular, one IV bolus, one IV
/// infusion; a dosing interval; LLOQ with a terminal BLQ cell; one missing cell.
fn fixture() -> RawColumns {
    let times = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0];
    let routes = ["extravascular", "extravascular", "iv-bolus", "iv-infusion"];
    let mut c = RawColumns {
        ids: vec![],
        actual_time: vec![],
        concentration: vec![],
        dose: vec![],
        route: vec![],
        nominal_time: Some(vec![]),
        infusion_duration: Some(vec![]),
        lloq: Some(vec![]),
        blq: Some(vec![]),
        missing: Some(vec![]),
        excluded: Some(vec![]),
        interval: Some(vec![]),
    };
    for (p, route) in routes.iter().enumerate() {
        let k = 0.15 + 0.02 * p as f64;
        for (j, &t) in times.iter().enumerate() {
            let conc = if *route == "extravascular" {
                if t == 0.0 {
                    0.0
                } else {
                    100.0 * ((-k * t).exp() - (-1.5 * t).exp())
                }
            } else {
                80.0 * (-k * t).exp()
            };
            let blq = (p == 0 && j == times.len() - 1) || (*route == "extravascular" && t == 0.0);
            let missing = p == 1 && j == 4;
            c.ids.push(format!("P{p}"));
            c.actual_time.push(t + 0.01 * p as f64 * f64::from(t > 0.0));
            // Deterministic +-3% "assay noise" so fits are not exact.
            let noise = 1.0 + 0.03 * (((p * 7 + j * 3) % 5) as f64 - 2.0) / 2.0;
            c.concentration
                .push(if blq || missing { 0.0 } else { conc * noise });
            c.dose.push(100.0);
            c.route.push(route.to_string());
            c.nominal_time.as_mut().unwrap().push(t);
            c.infusion_duration
                .as_mut()
                .unwrap()
                .push(if *route == "iv-infusion" { 0.5 } else { 0.0 });
            c.lloq.as_mut().unwrap().push(0.5);
            c.blq.as_mut().unwrap().push(blq);
            c.missing.as_mut().unwrap().push(missing);
            c.excluded.as_mut().unwrap().push(false);
            c.interval.as_mut().unwrap().push(24.0);
        }
    }
    c
}

#[test]
fn matrix_matches_known_rules() {
    let m = matrix();
    let find = |metric: &str, engine: &str, mode: Mode, exposure: &str| {
        m.iter()
            .find(|c| {
                c.metric == metric && c.engine == engine && c.mode == mode && c.exposure == exposure
            })
            .unwrap()
            .availability
    };
    assert_eq!(
        find("cmax", "tensor", Mode::Conventional, "fused"),
        Availability::Available
    );
    assert_eq!(
        find("c0", "tensor", Mode::Conventional, "fused"),
        Availability::Unavailable
    );
    assert_eq!(
        find("cmax", "reference", Mode::CensoredLognormal, "n/a"),
        Availability::Unavailable
    );
    assert_eq!(
        find("cmax", "tensor", Mode::MultipleImputation, "apso"),
        Availability::Unavailable
    );
    assert_eq!(
        find("auctau", "tensor", Mode::Conventional, "fused"),
        Availability::RequiresData
    );
    assert_eq!(
        find("cmax", "tensor", Mode::CensoredLognormal, "fused"),
        Availability::RequiresData
    );
    assert_eq!(
        find("amount_excreted", "tensor", Mode::Conventional, "fused"),
        Availability::Unavailable
    );
}

/// Every cell the matrix advertises runs through the real executor without an error
/// or an unexplained failed row, with exactly the estimands the matrix lists.
#[test]
fn every_advertised_cell_executes() {
    let raw = fixture();
    let mut checked = 0;
    for cell in matrix()
        .iter()
        .filter(|c| c.availability != Availability::Unavailable)
    {
        let mut pairs = vec![("engine.name", json!(cell.engine))];
        if cell.engine == "tensor" {
            pairs.push(("engine.exposure", json!(cell.exposure)));
        }
        match cell.mode {
            Mode::Conventional => {}
            Mode::CensoredLognormal => pairs.push(("blq.analysis", json!("censored-lognormal"))),
            Mode::MultipleImputation => {
                pairs.push(("missingness.policy", json!("multiple-imputation")));
                pairs.push(("imputation.replicates", json!(4)));
                pairs.push(("imputation.replicate_tile_size", json!(2)));
                pairs.push(("blq.predose", json!("exclude")));
            }
        }
        let mut metrics = vec![cell.metric.clone()];
        if cell.requires.iter().any(|r| r == CENSORED_NEEDS_TERMINAL) {
            metrics.push("lambda_z".into());
        }
        let plan = resolve(&ResolveInput {
            metrics,
            request: Some(layer(&pairs)),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(model_mode_data_problem(&raw, &plan), None, "{cell:?}");
        let out = run_calculation(&raw, &plan.effective().unwrap()).unwrap_or_else(|e| {
            panic!(
                "{} {} {:?} {}: {e}",
                cell.metric, cell.engine, cell.mode, cell.exposure
            )
        });
        let rows: Vec<_> = out
            .results
            .iter()
            .flatten()
            .filter(|r| opnca_io::metric_id::token(r.metric) == cell.metric)
            .collect();
        assert!(!rows.is_empty(), "{cell:?}");
        for r in &rows {
            // A failed row is a legitimate per-profile outcome (e.g. a non-converged
            // censored fit) only when a flag explains it.
            assert!(
                r.status != opnca_types::ResultStatus::Failed || !r.flags.is_empty(),
                "{cell:?}: unexplained failure {r:?}"
            );
            let e = crate::results::estimand_token(r.estimand);
            assert!(
                cell.estimands.iter().any(|x| x == e),
                "{cell:?} produced estimand {e}"
            );
        }
        for expected in &cell.estimands {
            assert!(
                rows.iter()
                    .any(|r| crate::results::estimand_token(r.estimand) == expected),
                "{cell:?} missing estimand {expected}"
            );
        }
        checked += 1;
    }
    assert!(checked > 100, "only {checked} cells checked");
}

#[test]
fn model_mode_data_problems_are_detected_before_running() {
    let mut raw = fixture();
    let mut req = Layer::new(LayerKind::Request, "t");
    req.set("missingness.policy", json!("multiple-imputation"));
    let plan = resolve(&ResolveInput {
        metrics: vec!["cmax".into()],
        request: Some(req),
        ..Default::default()
    })
    .unwrap();
    // Default blq.predose = zero turns the pre-dose BLQ cells into observed zeros.
    let msg = model_mode_data_problem(&raw, &plan).unwrap();
    assert!(
        msg.contains("P0") && msg.contains("P1") && !msg.contains("P2"),
        "{msg}"
    );
    // And the engine agrees.
    assert!(run_calculation(&raw, &plan.effective().unwrap()).is_err());
    // An unflagged observed zero breaks censored mode.
    raw.blq.as_mut().unwrap()[0] = false;
    let mut req = Layer::new(LayerKind::Request, "t");
    req.set("blq.analysis", json!("censored-lognormal"));
    let plan = resolve(&ResolveInput {
        metrics: vec!["lambda_z".into()],
        request: Some(req),
        ..Default::default()
    })
    .unwrap();
    assert!(model_mode_data_problem(&raw, &plan).unwrap().contains("P0"));
    assert!(run_calculation(&raw, &plan.effective().unwrap()).is_err());
}
