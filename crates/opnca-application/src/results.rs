//! Result rows as stable snake_case DTOs, with filtering and pagination.
//!
//! Each row keeps the engine's value, unit, status, quality flags, estimand and
//! provenance. Non-finite values never reach JSON: they become `value: null` with the
//! status and a `reason`. Model-assisted and multiple-imputation rows stay separate rows
//! with their own estimand; nothing is blended.

use std::collections::BTreeMap;

use opnca_types::{Estimand, MetricResult, QualityFlag, ResultStatus};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::{AppError, AppResult, ErrorCode, Stage};
use opnca_io::grouping::{
    is_quality_flagged, summarize as summarize_groups, GroupSummary, ProfileGroups, SummaryInput,
};

/// Results schema tag.
pub const RESULTS_SCHEMA: &str = "opnca-mcp-results/v1";

/// Snake-case token of a status (identical to the CSV output).
pub fn status_token(s: ResultStatus) -> &'static str {
    match s {
        ResultStatus::Ok => "ok",
        ResultStatus::NotIdentifiable => "not_identifiable",
        ResultStatus::InsufficientData => "insufficient_data",
        ResultStatus::Failed => "failed",
    }
}

/// Snake-case token of an estimand (identical to the CSV output).
pub fn estimand_token(e: Estimand) -> &'static str {
    match e {
        Estimand::ObservedOnly => "observed_only",
        Estimand::ModelAssisted => "model_assisted",
        Estimand::MultipleImputation => "multiple_imputation",
    }
}

/// Snake-case token of a quality flag (identical to the CSV output).
pub fn flag_token(f: QualityFlag) -> &'static str {
    use QualityFlag::*;
    match f {
        NonIncreasingActualTime => "non_increasing_actual_time",
        DuplicateTimeResolved => "duplicate_time_resolved",
        NoQuantifiableObservation => "no_quantifiable_observation",
        MissingSegmentBridged => "missing_segment_bridged",
        MissingSegmentNotBridged => "missing_segment_not_bridged",
        BlqSubstituted => "blq_substituted",
        BlqCensoredLikelihood => "blq_censored_likelihood",
        TerminalInsufficientPoints => "terminal_insufficient_points",
        TerminalNonDescending => "terminal_non_descending",
        TerminalLowAdjustedR2 => "terminal_low_adjusted_r2",
        TerminalHighExtrapolation => "terminal_high_extrapolation",
        TerminalNonConverged => "terminal_non_converged",
        LikelihoodSeparation => "likelihood_separation",
        LikelihoodBoundaryLimited => "likelihood_boundary_limited",
        InsufficientQuantifiableInformation => "insufficient_quantifiable_information",
        ModelAssistedEstimate => "model_assisted_estimate",
        MultipleImputationEstimate => "multiple_imputation_estimate",
        PartialImputationReplicates => "partial_imputation_replicates",
        RouteMetricNotIdentifiable => "route_metric_not_identifiable",
        C0BackExtrapolated => "c0_back_extrapolated",
        LeadingAreaMissing => "leading_area_missing",
        UrineCollectionIncomplete => "urine_collection_incomplete",
        PostHocOutlierExclusion => "post_hoc_outlier_exclusion",
        Type1ErrorUncalibrated => "type1_error_uncalibrated",
        MorphologicalPeakInterpolated => "morphological_peak_interpolated",
        MorphologicalSecondaryExtremumConfirmed => "morphological_secondary_extremum_confirmed",
        MorphologicalSpikeRejectedAsNoise => "morphological_spike_rejected_as_noise",
        MorphologicalInflectionConfirmed => "morphological_inflection_confirmed",
        MorphologicalVariableLagDetected => "morphological_variable_lag_detected",
        MorphologicalPlateauDetected => "morphological_plateau_detected",
    }
}

/// Per-row provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RowProvenance {
    pub engine: String,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_hash: Option<String>,
    /// Observation counts, model and imputation provenance as produced by the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observations: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imputation: Option<serde_json::Value>,
}

/// One result row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResultRow {
    pub profile_key: String,
    /// Identity values by role (study, subject, period, analyte, occasion, treatment,
    /// sequence) from the dataset's profile map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub identity: BTreeMap<String, String>,
    /// Values of the dataset's declared grouping columns (issue #68), keyed by source
    /// column name; `null` for a missing value. Separate from `identity`: a group is
    /// metadata, never part of the profile key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, Option<String>>,
    pub metric: String,
    pub estimand: String,
    /// `null` when the metric is not available; see `status` and `reason`.
    pub value: Option<f64>,
    pub unit: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub provenance: RowProvenance,
}

fn reason_for(r: &MetricResult) -> Option<String> {
    match r.status {
        ResultStatus::Ok if r.value.is_some_and(f64::is_finite) => None,
        ResultStatus::Ok => {
            Some("the engine returned a non-finite value; it is reported as unavailable".into())
        }
        ResultStatus::NotIdentifiable => Some(
            if r.flags.contains(&QualityFlag::RouteMetricNotIdentifiable) {
                "not identifiable for this route (e.g. CL/Vz need IV data; use cl_f/vz_f for extravascular)".into()
            } else {
                "not identifiable from the available data".into()
            },
        ),
        ResultStatus::InsufficientData => Some(
            if r.flags.contains(&QualityFlag::TerminalInsufficientPoints) {
                "no terminal-phase regression met the selection rules, so lambda_z and extrapolated metrics are unavailable".into()
            } else {
                "insufficient data (e.g. no dosing interval for steady-state metrics, or too few usable samples)".into()
            },
        ),
        ResultStatus::Failed => Some("the calculation failed for this profile".into()),
    }
}

/// Convert engine rows into DTO rows.
pub fn to_rows(
    profile_ids: &[String],
    results: &[Vec<MetricResult>],
    identity: &BTreeMap<String, BTreeMap<String, String>>,
    groups: &ProfileGroups,
) -> Vec<ResultRow> {
    let mut out = Vec::new();
    for (pid, rows) in profile_ids.iter().zip(results) {
        for r in rows {
            let finite = r.value.filter(|v| v.is_finite());
            out.push(ResultRow {
                profile_key: pid.clone(),
                identity: identity.get(pid).cloned().unwrap_or_default(),
                groups: groups.group_values(pid).0.into_iter().collect(),
                metric: opnca_io::metric_id::token(r.metric).to_string(),
                estimand: estimand_token(r.estimand).into(),
                value: if r.status == ResultStatus::Ok {
                    finite
                } else {
                    None
                },
                unit: r.unit.clone(),
                status: if r.status == ResultStatus::Ok && finite.is_none() {
                    "failed".into()
                } else {
                    status_token(r.status).into()
                },
                flags: r.flags.iter().map(|f| flag_token(*f).to_string()).collect(),
                reason: reason_for(r),
                provenance: RowProvenance {
                    engine: r.provenance.engine.clone(),
                    backend: r.provenance.backend.clone(),
                    plan_hash: r.provenance.plan_hash.clone(),
                    input_hash: r.provenance.input_hash.clone(),
                    observations: r
                        .provenance
                        .observations
                        .as_ref()
                        .and_then(|o| serde_json::to_value(o).ok()),
                    model: r
                        .provenance
                        .model
                        .as_ref()
                        .and_then(|o| serde_json::to_value(o).ok()),
                    imputation: r
                        .provenance
                        .imputation
                        .as_ref()
                        .and_then(|o| serde_json::to_value(o).ok()),
                },
            });
        }
    }
    out
}

/// Row filter for queries.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowFilter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profiles: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimands: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statuses: Option<Vec<String>>,
    /// Only rows carrying this flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
    /// Only rows whose declared grouping column has one of these values (`null`
    /// selects a missing value), for example `{"ARM": ["A"], "COHORT": ["1", "2"]}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<BTreeMap<String, Vec<Option<String>>>>,
}

impl RowFilter {
    pub fn matches(&self, r: &ResultRow) -> bool {
        let inside = |set: &Option<Vec<String>>, v: &str| {
            set.as_ref().is_none_or(|s| s.iter().any(|x| x == v))
        };
        inside(&self.profiles, &r.profile_key)
            && inside(&self.metrics, &r.metric)
            && inside(&self.estimands, &r.estimand)
            && inside(&self.statuses, &r.status)
            && self
                .flag
                .as_ref()
                .is_none_or(|f| r.flags.iter().any(|x| x == f))
            && self.groups.as_ref().is_none_or(|g| {
                g.iter().all(|(col, allowed)| {
                    r.groups
                        .get(col)
                        .is_some_and(|v| allowed.iter().any(|a| a == v))
                })
            })
    }

    /// Reject a group filter on a column the run did not declare (groups are never
    /// inferred).
    pub fn check_groups(&self, declared: &[String]) -> AppResult<()> {
        for col in self.groups.iter().flat_map(|g| g.keys()) {
            if !declared.iter().any(|d| d == col) {
                return Err(AppError::new(
                    ErrorCode::InvalidInput,
                    Stage::Results,
                    format!(
                        "{col:?} is not a declared grouping column of this run (declared: {})",
                        if declared.is_empty() {
                            "none".to_string()
                        } else {
                            declared.join(", ")
                        }
                    ),
                )
                .field("filter.groups"));
            }
        }
        Ok(())
    }
}

/// Rebuild the per-profile grouping table from result rows.
pub fn groups_of_rows(rows: &[ResultRow], columns: &[String]) -> AppResult<ProfileGroups> {
    let ids: Vec<&str> = rows.iter().map(|r| r.profile_key.as_str()).collect();
    let values: Vec<Vec<Option<String>>> = columns
        .iter()
        .map(|c| {
            rows.iter()
                .map(|r| r.groups.get(c).cloned().flatten())
                .collect()
        })
        .collect();
    ProfileGroups::from_rows(&ids, columns, &values)
        .map_err(|e| AppError::internal(Stage::Results, e.to_string()))
}

/// Grouped descriptive summary of result rows (the shared `opnca_io::grouping`
/// implementation the CLI's `--group-summary` and the R package use). `by` must be a
/// subset of `columns`, the run's declared grouping columns; `None` is all of them.
pub fn group_summary(
    rows: &[ResultRow],
    columns: &[String],
    by: Option<&[String]>,
) -> AppResult<GroupSummary> {
    let groups = groups_of_rows(rows, columns)?;
    let inputs: Vec<SummaryInput> = rows
        .iter()
        .map(|r| {
            let imputation = r.provenance.imputation.as_ref();
            SummaryInput {
                profile_id: r.profile_key.clone(),
                metric: r.metric.clone(),
                estimand: r.estimand.clone(),
                unit: r.unit.clone(),
                status: r.status.clone(),
                value: r.value,
                flagged: is_quality_flagged(&r.flags),
                sensitivity_index: imputation
                    .and_then(|i| i.get("sensitivity_index"))
                    .and_then(serde_json::Value::as_u64)
                    .map(|x| x as usize),
                sensitivity_shift_log: imputation
                    .and_then(|i| i.get("sensitivity_shift_log"))
                    .and_then(serde_json::Value::as_f64),
            }
        })
        .collect();
    summarize_groups(&inputs, &groups, by).map_err(|e| {
        AppError::new(ErrorCode::InvalidInput, Stage::Results, e.to_string()).field("group_by")
    })
}

/// A page of rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Page<T> {
    pub items: Vec<T>,
    pub total: usize,
    pub offset: usize,
    pub limit: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
}

/// Maximum page size.
pub const MAX_PAGE: usize = 500;

/// Paginate a filtered list.
pub fn paginate<T: Clone>(items: &[T], offset: usize, limit: usize) -> AppResult<Page<T>> {
    if limit == 0 || limit > MAX_PAGE {
        return Err(AppError::new(
            ErrorCode::ResourceLimit,
            Stage::Results,
            format!("limit must be between 1 and {MAX_PAGE}"),
        ));
    }
    let end = (offset + limit).min(items.len());
    let slice = if offset < items.len() {
        items[offset..end].to_vec()
    } else {
        Vec::new()
    };
    Ok(Page {
        items: slice,
        total: items.len(),
        offset,
        limit,
        next_offset: (end < items.len()).then_some(end),
    })
}

/// Counts by status and estimand.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResultSummary {
    pub profiles: usize,
    pub rows: usize,
    pub by_status: BTreeMap<String, usize>,
    pub by_estimand: BTreeMap<String, usize>,
    pub flagged_rows: BTreeMap<String, usize>,
    /// Rows with `value: null`.
    pub unavailable: usize,
}

pub fn summarize(rows: &[ResultRow]) -> ResultSummary {
    let mut s = ResultSummary {
        rows: rows.len(),
        ..Default::default()
    };
    let mut profiles = std::collections::BTreeSet::new();
    for r in rows {
        profiles.insert(&r.profile_key);
        *s.by_status.entry(r.status.clone()).or_default() += 1;
        *s.by_estimand.entry(r.estimand.clone()).or_default() += 1;
        for f in &r.flags {
            *s.flagged_rows.entry(f.clone()).or_default() += 1;
        }
        s.unavailable += usize::from(r.value.is_none());
    }
    s.profiles = profiles.len();
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_types::{MetricId, MetricProvenance};

    const ALL_FLAGS: &[QualityFlag] = &[
        QualityFlag::NonIncreasingActualTime,
        QualityFlag::DuplicateTimeResolved,
        QualityFlag::NoQuantifiableObservation,
        QualityFlag::MissingSegmentBridged,
        QualityFlag::MissingSegmentNotBridged,
        QualityFlag::BlqSubstituted,
        QualityFlag::BlqCensoredLikelihood,
        QualityFlag::TerminalInsufficientPoints,
        QualityFlag::TerminalNonDescending,
        QualityFlag::TerminalLowAdjustedR2,
        QualityFlag::TerminalHighExtrapolation,
        QualityFlag::TerminalNonConverged,
        QualityFlag::LikelihoodSeparation,
        QualityFlag::LikelihoodBoundaryLimited,
        QualityFlag::InsufficientQuantifiableInformation,
        QualityFlag::ModelAssistedEstimate,
        QualityFlag::MultipleImputationEstimate,
        QualityFlag::PartialImputationReplicates,
        QualityFlag::RouteMetricNotIdentifiable,
        QualityFlag::C0BackExtrapolated,
        QualityFlag::LeadingAreaMissing,
        QualityFlag::UrineCollectionIncomplete,
        QualityFlag::PostHocOutlierExclusion,
        QualityFlag::Type1ErrorUncalibrated,
        QualityFlag::MorphologicalPeakInterpolated,
        QualityFlag::MorphologicalSecondaryExtremumConfirmed,
        QualityFlag::MorphologicalSpikeRejectedAsNoise,
        QualityFlag::MorphologicalInflectionConfirmed,
        QualityFlag::MorphologicalVariableLagDetected,
        QualityFlag::MorphologicalPlateauDetected,
    ];

    fn row(
        status: ResultStatus,
        value: Option<f64>,
        flags: Vec<QualityFlag>,
        estimand: Estimand,
    ) -> MetricResult {
        MetricResult {
            metric: MetricId::Cmax,
            estimand,
            value,
            unit: "ng/mL".into(),
            status,
            flags,
            provenance: MetricProvenance {
                engine: "tensor".into(),
                backend: "ndarray-cpu".into(),
                plan_hash: None,
                input_hash: None,
                observations: None,
                model: None,
                imputation: None,
            },
        }
    }

    /// The DTO tokens equal the tokens the CSV writer emits, for every flag, status and
    /// estimand.
    #[test]
    fn tokens_match_csv_writer() {
        let results = vec![vec![
            row(
                ResultStatus::Ok,
                Some(1.0),
                ALL_FLAGS.to_vec(),
                Estimand::ObservedOnly,
            ),
            row(
                ResultStatus::NotIdentifiable,
                None,
                vec![],
                Estimand::ModelAssisted,
            ),
            row(
                ResultStatus::InsufficientData,
                None,
                vec![],
                Estimand::MultipleImputation,
            ),
            row(ResultStatus::Failed, None, vec![], Estimand::ObservedOnly),
        ]];
        let ids = vec!["P".to_string()];
        let env = opnca_io::output::to_envelope(&ids, &results, "tensor");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("o.csv");
        opnca_io::output::write_csv(&path, &env).unwrap();
        let mut rdr = csv::Reader::from_path(&path).unwrap();
        let header = rdr.headers().unwrap().clone();
        let col = |n: &str| header.iter().position(|h| h == n).unwrap();
        let csv_rows: Vec<_> = rdr.records().map(|r| r.unwrap()).collect();
        let dto = to_rows(&ids, &results, &BTreeMap::new(), &ProfileGroups::none());
        for (c, d) in csv_rows.iter().zip(&dto) {
            assert_eq!(&c[col("status")], d.status);
            assert_eq!(&c[col("estimand")], d.estimand);
            assert_eq!(
                c[col("flags")]
                    .split(';')
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>(),
                d.flags
            );
        }
        assert_eq!(dto[0].flags.len(), ALL_FLAGS.len());
    }

    #[test]
    fn nonfinite_becomes_null_with_reason_and_estimands_stay_separate() {
        let results = vec![vec![
            row(
                ResultStatus::Ok,
                Some(f64::NAN),
                vec![],
                Estimand::ObservedOnly,
            ),
            row(
                ResultStatus::InsufficientData,
                Some(0.0),
                vec![QualityFlag::TerminalInsufficientPoints],
                Estimand::ObservedOnly,
            ),
            row(
                ResultStatus::Ok,
                Some(2.0),
                vec![QualityFlag::ModelAssistedEstimate],
                Estimand::ModelAssisted,
            ),
        ]];
        let dto = to_rows(
            &["P".into()],
            &results,
            &BTreeMap::new(),
            &ProfileGroups::none(),
        );
        assert_eq!(dto[0].value, None);
        assert_eq!(dto[0].status, "failed");
        assert_eq!(dto[1].value, None, "unavailable metrics are never zero");
        assert!(dto[1].reason.as_ref().unwrap().contains("terminal"));
        assert_eq!(dto[2].estimand, "model_assisted");
        let json = serde_json::to_string(&dto).unwrap();
        assert!(!json.contains("NaN"));
    }

    #[test]
    fn pagination_bounds() {
        let items: Vec<u32> = (0..10).collect();
        let p = paginate(&items, 8, 5).unwrap();
        assert_eq!(p.items, vec![8, 9]);
        assert_eq!(p.next_offset, None);
        assert_eq!(paginate(&items, 0, 5).unwrap().next_offset, Some(5));
        assert!(paginate(&items, 0, 0).is_err());
        assert!(paginate(&items, 0, MAX_PAGE + 1).is_err());
    }
}
