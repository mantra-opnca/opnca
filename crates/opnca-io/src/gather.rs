//! The presentation-boundary "gather" step spec §11.11 describes: call the engine's
//! independent per-surface methods, then assemble [`MetricResult`]s per profile,
//! filtered to the requested metric list.
//!
//! No `opnca-metric-graph` dependency-graph optimizer exists yet (deferred, spec §6.1,
//! §11.6 — not a Phase 6 gate requirement). Both [`gather_tensor`] and
//! [`gather_reference`] call every applicable engine method unconditionally (cheap per
//! Phase 5 — these are `O(N)` beyond the terminal scan) and filter down to
//! `metrics` only at final assembly.

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::{
    BlqPolicy, IntegrationMethod, IntegrationPolicy, MissingnessPolicy, RoutePolicy,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::ReferenceEngine;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    BatchInput, MetricId, MetricProvenance, MetricResult, ObservationProvenance, QualityFlag,
    ResultStatus,
};

use crate::error::GatherError;
use crate::metric_id;

/// Metrics gated on route/dose or urine-collection identifiability (spec §11.11:
/// `RouteMetricNotIdentifiable`/`UrineCollectionIncomplete`).
const URINE_GATED: &[MetricId] = &[
    MetricId::AmountExcreted,
    MetricId::FractionExcreted,
    MetricId::RenalClearance,
];

fn check_supported(metrics: &[MetricId]) -> Result<(), GatherError> {
    for &m in metrics {
        if !metric_id::is_supported(m) {
            return Err(GatherError::UnsupportedMetric(m));
        }
    }
    Ok(())
}

fn ok_or_insufficient(value: f64) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if value.is_finite() {
        (Some(value), ResultStatus::Ok, Vec::new())
    } else {
        (None, ResultStatus::InsufficientData, Vec::new())
    }
}

fn ok_or_not_identifiable(
    value: f64,
    identifiable: bool,
    flag: QualityFlag,
) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if !identifiable {
        (None, ResultStatus::NotIdentifiable, vec![flag])
    } else {
        ok_or_insufficient(value)
    }
}

fn terminal_gated(selected: bool, value: f64) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if !selected {
        (
            None,
            ResultStatus::InsufficientData,
            vec![QualityFlag::TerminalInsufficientPoints],
        )
    } else {
        ok_or_insufficient(value)
    }
}

fn unavailable() -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    (None, ResultStatus::InsufficientData, Vec::new())
}

fn provenance(
    engine: &str,
    backend: &str,
    observations: Option<ObservationProvenance>,
) -> MetricProvenance {
    MetricProvenance {
        engine: engine.to_string(),
        backend: backend.to_string(),
        // Plan hashing is an `opnca-metric-graph`-era concept (spec §11.6) that
        // doesn't exist yet — left `None` rather than fabricated.
        plan_hash: None,
        observations,
    }
}

/// Compute [`MetricResult`]s for every profile in `batch` using the tensor engine.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    check_supported(metrics)?;
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let batch = &prepared.batch;
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let n_profiles = batch.concentration.dim().0;
    let backend_name = "ndarray-cpu";

    let simple = engine
        .compute_simple_metrics(batch)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let exposure = engine
        .compute_exposure_metrics(batch, integration)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let term = engine
        .compute_terminal_metrics(batch, integration, terminal)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let dose = engine
        .compute_dose_metrics(batch, integration, terminal, route)
        .map_err(|e| GatherError::Backend(e.to_string()))?;
    let steady = if batch.metadata.interval_bounds.is_some() {
        Some(
            engine
                .compute_steady_state_metrics(batch, integration)
                .map_err(|e| GatherError::Backend(e.to_string()))?,
        )
    } else {
        None
    };
    let urine = if batch.metadata.urine.is_some() {
        Some(
            engine
                .compute_urine_metrics(batch, integration)
                .map_err(|e| GatherError::Backend(e.to_string()))?,
        )
    } else {
        None
    };
    let dose_norm = engine
        .compute_dose_normalized_metrics(batch, integration)
        .map_err(|e| GatherError::Backend(e.to_string()))?;

    let (auc_last_field, aumc_last_field) = match integration.method {
        IntegrationMethod::Linear => (&exposure.auc_last_linear, &exposure.aumc_last_linear),
        _ => (&exposure.auc_last_hybrid, &exposure.aumc_last_hybrid),
    };

    let mut out = Vec::with_capacity(n_profiles);
    for i in 0..n_profiles {
        let mut row = Vec::with_capacity(metrics.len());
        for &metric in metrics {
            let selected = term.selected[[i, 0]];
            let (value, status, mut flags) = match metric {
                MetricId::Cmax => ok_or_insufficient(simple.cmax[[i, 0]]),
                MetricId::Tmax => ok_or_insufficient(simple.tmax[[i, 0]]),
                MetricId::Cmin => ok_or_insufficient(exposure.cmin[[i, 0]]),
                MetricId::Tmin => ok_or_insufficient(exposure.tmin[[i, 0]]),
                MetricId::Clast => ok_or_insufficient(exposure.clast[[i, 0]]),
                MetricId::Tlast => ok_or_insufficient(exposure.tlast[[i, 0]]),
                MetricId::AucLast => ok_or_insufficient(auc_last_field[[i, 0]]),
                MetricId::AumcLast => ok_or_insufficient(aumc_last_field[[i, 0]]),
                MetricId::AucTau => match &steady {
                    Some(s) => ok_or_not_identifiable(
                        s.auc_tau[[i, 0]],
                        s.auc_tau_identifiable[[i, 0]],
                        QualityFlag::RouteMetricNotIdentifiable,
                    ),
                    None => unavailable(),
                },
                MetricId::LambdaZ => terminal_gated(selected, term.lambda_z[[i, 0]]),
                MetricId::HalfLife => terminal_gated(selected, term.half_life[[i, 0]]),
                MetricId::AucInfObs => terminal_gated(selected, term.auc_inf_obs[[i, 0]]),
                MetricId::AucInfPred => terminal_gated(selected, term.auc_inf_pred[[i, 0]]),
                MetricId::PctAucExtrapolated => {
                    terminal_gated(selected, term.pct_auc_extrapolated_obs[[i, 0]])
                }
                MetricId::AumcInfObs => terminal_gated(selected, term.aumc_inf_obs[[i, 0]]),
                MetricId::AumcInfPred => terminal_gated(selected, term.aumc_inf_pred[[i, 0]]),
                MetricId::TerminalSpan => terminal_gated(selected, term.terminal_span[[i, 0]]),
                MetricId::NumberTerminalHalfLives => {
                    terminal_gated(selected, term.n_half_lives[[i, 0]])
                }
                MetricId::Cl => ok_or_not_identifiable(
                    dose.cl[[i, 0]],
                    dose.cl_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::Vz => ok_or_not_identifiable(
                    dose.vz[[i, 0]],
                    dose.vz_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::ClOverF => ok_or_not_identifiable(
                    dose.cl_over_f[[i, 0]],
                    dose.cl_over_f_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::VzOverF => ok_or_not_identifiable(
                    dose.vz_over_f[[i, 0]],
                    dose.vz_over_f_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::MrtInf => ok_or_insufficient(dose.mrt_inf[[i, 0]]),
                MetricId::Vss => ok_or_not_identifiable(
                    dose.vss[[i, 0]],
                    dose.vss_identifiable[[i, 0]],
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::MrtSystem => ok_or_insufficient(dose.mrt_system[[i, 0]]),
                MetricId::Cavgss => match &steady {
                    Some(s) => ok_or_insufficient(s.cavg_ss[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::FluctuationPct => match &steady {
                    Some(s) => ok_or_insufficient(s.fluctuation_pct[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::SwingPct => match &steady {
                    Some(s) => ok_or_insufficient(s.swing_pct[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::PeakTroughRatio => match &steady {
                    Some(s) => ok_or_insufficient(s.peak_trough_ratio[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::RaccAuc => match &steady {
                    Some(s) => ok_or_not_identifiable(
                        s.racc_auc[[i, 0]],
                        s.racc_auc_identifiable[[i, 0]],
                        QualityFlag::RouteMetricNotIdentifiable,
                    ),
                    None => unavailable(),
                },
                MetricId::AmountExcreted => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.amount_excreted[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::FractionExcreted => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.fraction_excreted[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::RenalClearance => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.renal_clearance[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::CmaxDoseNormalized => {
                    ok_or_insufficient(dose_norm.cmax_dose_normalized[[i, 0]])
                }
                MetricId::AucLastDoseNormalized => {
                    ok_or_insufficient(dose_norm.auc_last_dose_normalized[[i, 0]])
                }
                MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
                    return Err(GatherError::UnsupportedMetric(metric))
                }
            };
            if prepared.provenance[i].blq_substituted_cells > 0 {
                flags.push(QualityFlag::BlqSubstituted);
            }
            if prepared.provenance[i].bridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentBridged);
            }
            if prepared.provenance[i].unbridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentNotBridged);
            }
            row.push(MetricResult {
                metric,
                value,
                unit: unit_for(metric, batch),
                status,
                flags,
                provenance: provenance(
                    "tensor",
                    backend_name,
                    Some(prepared.provenance[i].clone()),
                ),
            });
        }
        let _ = URINE_GATED; // referenced for documentation purposes above
        out.push(row);
    }
    Ok(out)
}

/// Compute [`MetricResult`]s for every profile in `batch` using the reference engine.
/// No per-metric identifiability boolean exists on this side — a `None` field is the
/// reference engine's only signal, so metrics known to be route/completeness-gated
/// (see [`URINE_GATED`] and the `Cl`/`Vz`/... list below) map a `None` to
/// `NotIdentifiable` with the matching flag; every other metric maps `None` to plain
/// `InsufficientData`.
#[allow(clippy::too_many_arguments)]
pub fn gather_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    engine_label: &str,
) -> Result<Vec<Vec<MetricResult>>, GatherError> {
    check_supported(metrics)?;
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let batch = &prepared.batch;
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let integration = &effective_integration;
    let n_profiles = batch.concentration.dim().0;

    let simple = engine.compute_simple_metrics(batch);
    let exposure = engine.compute_exposure_metrics_with_policy(batch, integration);
    let term = engine.compute_terminal(batch, integration, terminal);
    let dose = engine.compute_dose_metrics(batch, integration, terminal, route);
    let steady = if batch.metadata.interval_bounds.is_some() {
        Some(engine.compute_steady_state_metrics(batch, integration))
    } else {
        None
    };
    let urine = if batch.metadata.urine.is_some() {
        Some(engine.compute_urine_metrics(batch, integration))
    } else {
        None
    };
    let dose_norm = engine.compute_dose_normalized_metrics(batch, integration);

    fn plain(value: Option<f64>) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
        match value {
            Some(v) if v.is_finite() => (Some(v), ResultStatus::Ok, Vec::new()),
            _ => (None, ResultStatus::InsufficientData, Vec::new()),
        }
    }
    fn gated(
        value: Option<f64>,
        flag: QualityFlag,
    ) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
        match value {
            Some(v) if v.is_finite() => (Some(v), ResultStatus::Ok, Vec::new()),
            None => (None, ResultStatus::NotIdentifiable, vec![flag]),
            Some(_) => (None, ResultStatus::InsufficientData, Vec::new()),
        }
    }

    let mut out = Vec::with_capacity(n_profiles);
    for i in 0..n_profiles {
        let e = &exposure[i];
        let (auc_last, aumc_last) = match integration.method {
            IntegrationMethod::Linear => (e.auc_last_linear, e.aumc_last_linear),
            _ => (e.auc_last_hybrid, e.aumc_last_hybrid),
        };
        let t = term[i].as_ref();
        let d = &dose[i];
        let s = steady.as_ref().map(|v| &v[i]);
        let u = urine.as_ref().map(|v| &v[i]);
        let dn = &dose_norm[i];

        let mut row = Vec::with_capacity(metrics.len());
        for &metric in metrics {
            let (value, status, mut flags) = match metric {
                MetricId::Cmax => plain(simple[i].cmax),
                MetricId::Tmax => plain(simple[i].tmax),
                MetricId::Cmin => plain(e.cmin),
                MetricId::Tmin => plain(e.tmin),
                MetricId::Clast => plain(e.clast),
                MetricId::Tlast => plain(e.tlast),
                MetricId::AucLast => plain(auc_last),
                MetricId::AumcLast => plain(aumc_last),
                MetricId::AucTau => match s {
                    Some(s) => gated(s.auc_tau, QualityFlag::RouteMetricNotIdentifiable),
                    None => unavailable(),
                },
                MetricId::LambdaZ => plain(t.map(|r| r.lambda_z)),
                MetricId::HalfLife => plain(t.map(|r| r.half_life)),
                MetricId::AucInfObs => plain(t.map(|r| r.auc_inf_obs)),
                MetricId::AucInfPred => plain(t.map(|r| r.auc_inf_pred)),
                MetricId::PctAucExtrapolated => plain(t.map(|r| r.pct_auc_extrapolated_obs)),
                MetricId::AumcInfObs => plain(t.map(|r| r.aumc_inf_obs)),
                MetricId::AumcInfPred => plain(t.map(|r| r.aumc_inf_pred)),
                MetricId::TerminalSpan => plain(t.map(|r| r.terminal_span)),
                MetricId::NumberTerminalHalfLives => plain(t.map(|r| r.n_half_lives)),
                MetricId::Cl => gated(d.cl, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::Vz => gated(d.vz, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::ClOverF => gated(d.cl_over_f, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::VzOverF => gated(d.vz_over_f, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::MrtInf => plain(d.mrt_inf),
                MetricId::Vss => gated(d.vss, QualityFlag::RouteMetricNotIdentifiable),
                MetricId::MrtSystem => plain(d.mrt_system),
                MetricId::Cavgss => match s {
                    Some(s) => plain(s.cavg_ss),
                    None => unavailable(),
                },
                MetricId::FluctuationPct => match s {
                    Some(s) => plain(s.fluctuation_pct),
                    None => unavailable(),
                },
                MetricId::SwingPct => match s {
                    Some(s) => plain(s.swing_pct),
                    None => unavailable(),
                },
                MetricId::PeakTroughRatio => match s {
                    Some(s) => plain(s.peak_trough_ratio),
                    None => unavailable(),
                },
                MetricId::RaccAuc => match s {
                    Some(s) => gated(s.racc_auc, QualityFlag::RouteMetricNotIdentifiable),
                    None => unavailable(),
                },
                MetricId::AmountExcreted => match u {
                    Some(u) => gated(u.amount_excreted, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::FractionExcreted => match u {
                    Some(u) => gated(u.fraction_excreted, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::RenalClearance => match u {
                    Some(u) => gated(u.renal_clearance, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::CmaxDoseNormalized => plain(dn.cmax_dose_normalized),
                MetricId::AucLastDoseNormalized => plain(dn.auc_last_dose_normalized),
                MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
                    return Err(GatherError::UnsupportedMetric(metric))
                }
            };
            if prepared.provenance[i].blq_substituted_cells > 0 {
                flags.push(QualityFlag::BlqSubstituted);
            }
            if prepared.provenance[i].bridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentBridged);
            }
            if prepared.provenance[i].unbridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentNotBridged);
            }
            row.push(MetricResult {
                metric,
                value,
                unit: unit_for(metric, batch),
                status,
                flags,
                provenance: provenance(
                    engine_label,
                    "reference",
                    Some(prepared.provenance[i].clone()),
                ),
            });
        }
        out.push(row);
    }
    Ok(out)
}

/// Best-effort display unit for a metric, composed from the batch's own unit labels
/// (spec §11.10's full unit-consistency checking is not a Phase 6 deliverable — this
/// is presentation only).
fn unit_for(metric: MetricId, batch: &BatchInput) -> String {
    let c = &batch.metadata.units.concentration;
    let t = &batch.metadata.units.time;
    let d = &batch.metadata.units.dose;
    match metric {
        MetricId::Cmax | MetricId::Cmin | MetricId::Clast | MetricId::CmaxDoseNormalized => {
            c.clone()
        }
        MetricId::Tmax
        | MetricId::Tmin
        | MetricId::Tlast
        | MetricId::HalfLife
        | MetricId::TerminalSpan
        | MetricId::MrtInf
        | MetricId::MrtSystem => t.clone(),
        MetricId::AucLast
        | MetricId::AucTau
        | MetricId::AucInfObs
        | MetricId::AucInfPred
        | MetricId::AucLastDoseNormalized => format!("{c}*{t}"),
        MetricId::AumcLast | MetricId::AumcInfObs | MetricId::AumcInfPred => {
            format!("{c}*{t}^2")
        }
        MetricId::LambdaZ => format!("1/{t}"),
        MetricId::Cl | MetricId::ClOverF | MetricId::RenalClearance => format!("{d}/({c}*{t})"),
        MetricId::Vz | MetricId::VzOverF | MetricId::Vss => format!("{d}/{c}"),
        MetricId::Cavgss => c.clone(),
        MetricId::PctAucExtrapolated | MetricId::FluctuationPct | MetricId::SwingPct => {
            "%".to_string()
        }
        MetricId::AmountExcreted => d.clone(),
        MetricId::PeakTroughRatio
        | MetricId::RaccAuc
        | MetricId::FractionExcreted
        | MetricId::NumberTerminalHalfLives => String::new(),
        MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::{
        BlqSubstitution, CompatibilityMode, IntegrationMethod as IM, TerminalEstimator,
    };
    use opnca_reference_engine::ReferenceTerminalMode;

    fn integration() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IM::LogDown,
            bridge_missing: true,
            actual_time_required: true,
        }
    }

    fn terminal() -> TerminalSelectionPolicy {
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        }
    }

    fn route() -> RoutePolicy {
        RoutePolicy {
            require_identifiable_systemic_volume: true,
        }
    }

    fn blq() -> BlqPolicy {
        BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        }
    }

    fn monoexponential_batch() -> BatchInput {
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids: vec!["S1".into(); 6],
            actual_time: (0..6).map(|i| i as f64).collect(),
            nominal_time: None,
            concentration: (0..6).map(|i| 80.0 * (-0.2 * i as f64).exp()).collect(),
            dose: vec![500.0; 6],
            route: vec!["iv-bolus".into(); 6],
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
        })
        .unwrap()
    }

    #[test]
    fn tensor_and_reference_agree_on_cl_vz_half_life() {
        let batch = monoexponential_batch();
        let metrics = [
            MetricId::Cl,
            MetricId::Vz,
            MetricId::HalfLife,
            MetricId::LambdaZ,
        ];

        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let tensor_out = gather_tensor(
            &tensor_engine,
            &batch,
            &metrics,
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap();

        let reference_engine =
            ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let reference_out = gather_reference(
            &reference_engine,
            &batch,
            &metrics,
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
            "reference:rolling",
        )
        .unwrap();

        assert_eq!(tensor_out.len(), 1);
        for (t, r) in tensor_out[0].iter().zip(reference_out[0].iter()) {
            assert_eq!(t.status, ResultStatus::Ok, "metric {:?}", t.metric);
            let (tv, rv) = (t.value.unwrap(), r.value.unwrap());
            assert!(
                (tv - rv).abs() <= 1e-6 * tv.abs().max(rv.abs()).max(1.0),
                "metric {:?}: tensor={tv} reference={rv}",
                t.metric
            );
        }

        let cl = tensor_out[0]
            .iter()
            .find(|r| r.metric == MetricId::Cl)
            .unwrap()
            .value
            .unwrap();
        // CL = dose * lambda_z / C0 = 500 * 0.2 / 80 = 1.25
        assert!((cl - 1.25).abs() < 1e-6);
    }

    #[test]
    fn unsupported_metrics_are_rejected() {
        let batch = monoexponential_batch();
        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let err = gather_tensor(
            &tensor_engine,
            &batch,
            &[MetricId::C0],
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap_err();
        assert!(matches!(err, GatherError::UnsupportedMetric(MetricId::C0)));
    }
}
