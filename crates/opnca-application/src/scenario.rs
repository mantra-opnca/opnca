//! Sensitivity branches and scenario comparison.
//!
//! A branch is a new plan with purpose `sensitivity`, linked to its primary plan,
//! carrying a label and a rationale. An exclusion branch re-prepares the *raw* dataset
//! with the primary's mapping and transforms plus the new, documented exclusions, so
//! the primary dataset and its results are never touched. A settings branch overlays
//! explicit setting changes on the primary's settings.
//!
//! Comparison pairs result rows on (profile, metric, **estimand**) — an observed-only
//! row is never compared with a model-assisted one — and reports setting differences,
//! analysis-population changes (including the BE evaluable population), paired deltas,
//! status flips and BE conclusion changes. Nothing here searches settings or exclusions
//! for a desired outcome, and a branch can never be relabelled as primary.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::dataset::{self, Actor, Transform};
use crate::error::{AppError, AppResult, ErrorCode, Stage};
use crate::jobs;
use crate::plan::{
    self, AnalysisKind, EvidenceIndex, Governance, Lineage, PlanPurpose, PlanRecord,
};
use crate::results::ResultRow;
use crate::run::{ResultsDocument, RunRecord, RunState};
use crate::settings::AnalysisSettings;
use crate::store::{now_rfc3339, sha256_hex, write_atomic, write_json, ObjectKind, Workspace};

fn sc_err(code: ErrorCode, message: impl Into<String>) -> AppError {
    AppError::new(code, Stage::Scenario, message)
}

/// A request for a sensitivity branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BranchRequest {
    /// The primary (or exploratory) plan the branch derives from.
    pub primary_plan: String,
    /// Short label, e.g. "exclude subject 7 period 2".
    pub label: String,
    /// Why this sensitivity analysis is run (prespecified or post hoc, and the basis).
    pub rationale: String,
    /// Additional exclusions (`exclude_rows` / `exclude_profiles` only), each with its
    /// own reason and authority.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusions: Vec<Transform>,
    /// Setting changes overlaid on the primary plan's settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<AnalysisSettings>,
}

/// A created branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Branch {
    pub plan: PlanRecord,
    /// A new prepared dataset, when the branch adds exclusions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
}

/// Overlay `overrides` on `base`, section by section.
pub fn merge_settings(
    base: &AnalysisSettings,
    overrides: &AnalysisSettings,
) -> AppResult<AnalysisSettings> {
    let mut b = serde_json::to_value(base).unwrap_or(Value::Null);
    let o = serde_json::to_value(overrides).unwrap_or(Value::Null);
    if let (Value::Object(bm), Value::Object(om)) = (&mut b, o) {
        for (section, fields) in om {
            match (bm.get_mut(&section), fields) {
                (Some(Value::Object(bf)), Value::Object(of)) => {
                    for (k, v) in of {
                        bf.insert(k, v);
                    }
                }
                (_, fields) => {
                    bm.insert(section, fields);
                }
            }
        }
    } else if b.is_null() {
        return Ok(overrides.clone());
    }
    serde_json::from_value(b).map_err(|e| sc_err(ErrorCode::InvalidSetting, e.to_string()))
}

/// Create a sensitivity branch.
pub fn create_branch(
    ws: &Workspace,
    req: &BranchRequest,
    governance: Governance,
    evidence: &EvidenceIndex,
    actor: Actor,
) -> AppResult<Branch> {
    if req.label.trim().is_empty() || req.rationale.trim().is_empty() {
        return Err(sc_err(
            ErrorCode::InvalidSetting,
            "a branch needs a label and a rationale",
        ));
    }
    if req.exclusions.is_empty() && req.settings.is_none() {
        return Err(sc_err(
            ErrorCode::InvalidSetting,
            "a branch must add exclusions or change settings",
        ));
    }
    if let Some(t) = req.exclusions.iter().find(|t| {
        !matches!(
            t,
            Transform::ExcludeRows { .. } | Transform::ExcludeProfiles { .. }
        )
    }) {
        return Err(sc_err(
            ErrorCode::InvalidSetting,
            format!("branch exclusions accept exclude_rows and exclude_profiles only, not {t:?}"),
        ));
    }
    let primary = plan::load(ws, &req.primary_plan)?;
    if primary.request.purpose == PlanPurpose::Sensitivity {
        return Err(sc_err(
            ErrorCode::InvalidState,
            "branch from the primary or exploratory plan, not from another sensitivity branch",
        ));
    }
    let mut request = primary.request.clone();
    let mut new_dataset = None;
    if !req.exclusions.is_empty() {
        let ds = dataset::load(ws, &primary.request.dataset)?;
        let prepared = ds
            .prepared
            .as_ref()
            .ok_or_else(|| sc_err(ErrorCode::InvalidState, "primary dataset is not prepared"))?;
        let raw_parent = ds
            .parent
            .clone()
            .ok_or_else(|| sc_err(ErrorCode::InvalidState, "primary dataset has no raw parent"))?;
        let mut transforms = prepared.transforms.clone();
        transforms.extend(req.exclusions.iter().cloned());
        let p = dataset::prepare(
            ws,
            &raw_parent,
            &prepared.mapping,
            &transforms,
            actor,
            false,
        )?;
        let d = p.dataset.expect("prepared");
        request.dataset = d.id.clone();
        new_dataset = Some(d.id);
    }
    if let Some(s) = &req.settings {
        request.settings = merge_settings(&primary.request.settings, s)?;
    }
    request.purpose = PlanPurpose::Sensitivity;
    let lineage = Lineage {
        parent: Some(primary.id.clone()),
        reason: Some(req.rationale.clone()),
        branch_label: Some(req.label.clone()),
        primary_plan: Some(primary.id.clone()),
    };
    let plan = plan::create(ws, &request, governance, evidence, lineage, true)?;
    Ok(Branch {
        plan,
        dataset: new_dataset,
    })
}

/// One paired metric row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PairedRow {
    pub profile_key: String,
    /// Grouping values of the profile (primary run's declared grouping columns).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, Option<String>>,
    pub metric: String,
    pub estimand: String,
    pub primary_value: Option<f64>,
    pub branch_value: Option<f64>,
    pub abs_delta: Option<f64>,
    pub rel_delta: Option<f64>,
    pub primary_status: Option<String>,
    pub branch_status: Option<String>,
    pub status_flip: bool,
}

/// Per-metric delta summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricDeltaSummary {
    pub metric: String,
    pub estimand: String,
    pub pairs: usize,
    pub changed: usize,
    pub status_flips: usize,
    pub max_abs_rel_delta: Option<f64>,
}

impl MetricDeltaSummary {
    fn new(metric: &str, estimand: &str) -> Self {
        MetricDeltaSummary {
            metric: metric.into(),
            estimand: estimand.into(),
            pairs: 0,
            changed: 0,
            status_flips: 0,
            max_abs_rel_delta: None,
        }
    }

    fn add(&mut self, r: &PairedRow) {
        self.pairs += 1;
        self.status_flips += usize::from(r.status_flip);
        if r.abs_delta
            .is_some_and(|d| d.abs() > 1e-12 * r.primary_value.unwrap_or(1.0).abs().max(1.0))
            || r.status_flip
        {
            self.changed += 1;
        }
        if let Some(rel) = r.rel_delta {
            self.max_abs_rel_delta = Some(self.max_abs_rel_delta.unwrap_or(0.0).max(rel.abs()));
        }
    }
}

/// Per-group, per-metric delta summary (issue #68): the same counts as
/// [`MetricDeltaSummary`] within one tuple of the declared grouping columns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GroupDeltaSummary {
    /// Group values by column; `null` for the missing group.
    pub group: BTreeMap<String, Option<String>>,
    #[serde(flatten)]
    pub delta: MetricDeltaSummary,
}

/// A stored comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    pub schema_version: String,
    pub id: String,
    pub created_at: String,
    pub primary_run: String,
    pub branch_run: String,
    pub branch_label: String,
    pub rationale: String,
    pub label: String,
    pub setting_changes: Vec<String>,
    pub population: Value,
    pub metrics: Vec<MetricDeltaSummary>,
    /// Declared grouping columns of the primary run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_columns: Vec<String>,
    /// `metrics` within each group tuple, in the order of `group_columns`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<GroupDeltaSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bioequivalence: Option<Value>,
    /// Paired rows are in `comparison.csv` / `comparison.json`; this is the first 50.
    pub rows_preview: Vec<PairedRow>,
    pub rows_total: usize,
    pub artifacts: Vec<crate::run::ArtifactDescriptor>,
}

fn results_of(ws: &Workspace, run: &RunRecord) -> AppResult<ResultsDocument> {
    let p = jobs::artifact_path(ws, &run.id, "results.json")?;
    let doc: ResultsDocument = serde_json::from_slice(
        &std::fs::read(p).map_err(|e| sc_err(ErrorCode::Internal, e.to_string()))?,
    )
    .map_err(|e| sc_err(ErrorCode::Internal, e.to_string()))?;
    Ok(doc)
}

fn json_artifact(ws: &Workspace, run: &RunRecord, name: &str) -> AppResult<Value> {
    let p = jobs::artifact_path(ws, &run.id, name)?;
    serde_json::from_slice(
        &std::fs::read(p).map_err(|e| sc_err(ErrorCode::Internal, e.to_string()))?,
    )
    .map_err(|e| sc_err(ErrorCode::Internal, e.to_string()))
}

fn population(ws: &Workspace, run: &RunRecord) -> AppResult<(BTreeSet<String>, usize)> {
    let loaded = dataset::load_prepared(ws, &run.dataset_id)?;
    let mut all: BTreeMap<String, bool> = BTreeMap::new();
    let ex = loaded.raw.excluded.clone().unwrap_or_default();
    let mut excluded_rows = 0;
    for (i, id) in loaded.raw.ids.iter().enumerate() {
        let e = ex.get(i).copied().unwrap_or(false);
        excluded_rows += usize::from(e);
        *all.entry(id.clone()).or_insert(true) &= e;
    }
    Ok((
        all.into_iter()
            .filter(|(_, fully)| !fully)
            .map(|(k, _)| k)
            .collect(),
        excluded_rows,
    ))
}

/// Compare a completed primary run with a completed run of one of its branches.
pub fn compare(ws: &Workspace, primary_run: &str, branch_run: &str) -> AppResult<Comparison> {
    let a = jobs::load(ws, primary_run)?;
    let b = jobs::load(ws, branch_run)?;
    for r in [&a, &b] {
        if r.state != RunState::Completed {
            return Err(sc_err(
                ErrorCode::InvalidState,
                format!("run {} is {:?}; compare completed runs", r.id, r.state),
            ));
        }
    }
    let pa = plan::load(ws, &a.plan_id)?;
    let pb = plan::load(ws, &b.plan_id)?;
    if pb.lineage.primary_plan.as_deref() != Some(pa.id.as_str()) {
        return Err(sc_err(
            ErrorCode::InvalidState,
            format!("run {branch_run} is not a sensitivity branch of plan {} (create it with create_branch)", pa.id),
        ));
    }
    if pa.request.analysis != pb.request.analysis {
        return Err(sc_err(
            ErrorCode::InvalidState,
            "the runs use different analysis kinds",
        ));
    }
    let docs = match pa.request.analysis {
        AnalysisKind::Calculate => Some((results_of(ws, &a)?, results_of(ws, &b)?)),
        _ => None,
    };
    let group_columns = docs
        .as_ref()
        .map(|(x, _)| x.group_columns.clone())
        .unwrap_or_default();
    let setting_changes = {
        let mut c = plan::diff(&pa.resolved, &pb.resolved);
        if let Some((x, y)) = &docs {
            if x.group_columns != y.group_columns {
                c.push(format!(
                    "grouping columns: [{}] -> [{}] (per-group deltas use the primary run's)",
                    x.group_columns.join(", "),
                    y.group_columns.join(", ")
                ));
            }
        }
        if pa.request.dataset != pb.request.dataset {
            c.push(format!(
                "dataset: {} -> {} (exclusions added)",
                pa.request.dataset, pb.request.dataset
            ));
        }
        c
    };
    let (pop_a, ex_a) = population(ws, &a)?;
    let (pop_b, ex_b) = population(ws, &b)?;
    let mut population = json!({
        "primary_profiles": pop_a.len(),
        "branch_profiles": pop_b.len(),
        "removed_profiles": pop_a.difference(&pop_b).collect::<Vec<_>>(),
        "added_profiles": pop_b.difference(&pop_a).collect::<Vec<_>>(),
        "primary_excluded_rows": ex_a,
        "branch_excluded_rows": ex_b,
    });

    let mut rows: Vec<PairedRow> = Vec::new();
    let mut be_change = None;
    match pa.request.analysis {
        AnalysisKind::Calculate => {
            let key = |r: &ResultRow| (r.profile_key.clone(), r.metric.clone(), r.estimand.clone());
            let (da, db) = docs.clone().expect("calculate runs have results");
            let groups_of: BTreeMap<String, BTreeMap<String, Option<String>>> = da
                .rows
                .iter()
                .map(|r| (r.profile_key.clone(), r.groups.clone()))
                .collect();
            let ra: BTreeMap<_, _> = da.rows.into_iter().map(|r| (key(&r), r)).collect();
            let rb: BTreeMap<_, _> = db.rows.into_iter().map(|r| (key(&r), r)).collect();
            let keys: BTreeSet<_> = ra.keys().chain(rb.keys()).cloned().collect();
            for k in keys {
                let x = ra.get(&k);
                let y = rb.get(&k);
                let (va, vb) = (x.and_then(|r| r.value), y.and_then(|r| r.value));
                let abs = va.zip(vb).map(|(p, q)| q - p);
                let groups = if group_columns.is_empty() {
                    BTreeMap::new()
                } else {
                    groups_of.get(&k.0).cloned().unwrap_or_else(|| {
                        // A profile only the branch has: primary columns, values unknown.
                        group_columns.iter().map(|c| (c.clone(), None)).collect()
                    })
                };
                rows.push(PairedRow {
                    groups,
                    profile_key: k.0,
                    metric: k.1,
                    estimand: k.2,
                    primary_value: va,
                    branch_value: vb,
                    abs_delta: abs,
                    rel_delta: va.zip(abs).and_then(|(p, d)| (p != 0.0).then(|| d / p)),
                    primary_status: x.map(|r| r.status.clone()),
                    branch_status: y.map(|r| r.status.clone()),
                    status_flip: x.map(|r| &r.status) != y.map(|r| &r.status),
                });
            }
        }
        AnalysisKind::Bioequivalence => {
            let ja = json_artifact(ws, &a, "be.json")?;
            let jb = json_artifact(ws, &b, "be.json")?;
            population["be_primary"] = ja["population"].clone();
            population["be_branch"] = jb["population"].clone();
            let sa = ja["summaries"].as_array().cloned().unwrap_or_default();
            let sb = jb["summaries"].as_array().cloned().unwrap_or_default();
            let mut per = Vec::new();
            for x in &sa {
                if let Some(y) = sb.iter().find(|y| {
                    y["metric"] == x["metric"] && y["test_treatment"] == x["test_treatment"]
                }) {
                    let ca = x["is_be_regulatory"].as_bool();
                    let cb = y["is_be_regulatory"].as_bool();
                    let metric =
                        serde_json::from_value::<opnca_types::MetricId>(x["metric"].clone())
                            .map(|m| json!(opnca_io::metric_id::token(m)))
                            .unwrap_or_else(|_| x["metric"].clone());
                    per.push(json!({
                        "metric": metric, "test_treatment": x["test_treatment"],
                        "primary": {"gmr": x["geometric_mean_ratio"], "ci": [x["ci_lower"], x["ci_upper"]], "within_limits": ca},
                        "branch": {"gmr": y["geometric_mean_ratio"], "ci": [y["ci_lower"], y["ci_upper"]], "within_limits": cb},
                        "conclusion_changed": ca != cb,
                    }));
                }
            }
            be_change = Some(
                json!({"comparisons": per, "any_conclusion_changed": per.iter().any(|p| p["conclusion_changed"] == json!(true))}),
            );
        }
        AnalysisKind::Outliers => {
            let ja = json_artifact(ws, &a, "outliers.json")?;
            let jb = json_artifact(ws, &b, "outliers.json")?;
            population["outlier_flags"] = json!({
                "primary_metric": ja["metric"].as_array().map(|m| m.iter().map(|x| json!({"metric": x["metric"], "profiles": x["flagged_profiles"]})).collect::<Vec<_>>()),
                "branch_metric": jb["metric"].as_array().map(|m| m.iter().map(|x| json!({"metric": x["metric"], "profiles": x["flagged_profiles"]})).collect::<Vec<_>>()),
            });
        }
    }

    let mut summaries: BTreeMap<(String, String), MetricDeltaSummary> = BTreeMap::new();
    // Group tuples keep first-seen order; metrics within a tuple are sorted as above.
    let mut group_order: Vec<Vec<Option<String>>> = Vec::new();
    let mut by_group: BTreeMap<(usize, String, String), MetricDeltaSummary> = BTreeMap::new();
    for r in &rows {
        summaries
            .entry((r.metric.clone(), r.estimand.clone()))
            .or_insert_with(|| MetricDeltaSummary::new(&r.metric, &r.estimand))
            .add(r);
        if !group_columns.is_empty() {
            let tuple: Vec<Option<String>> = group_columns
                .iter()
                .map(|c| r.groups.get(c).cloned().flatten())
                .collect();
            let g = match group_order.iter().position(|t| *t == tuple) {
                Some(g) => g,
                None => {
                    group_order.push(tuple);
                    group_order.len() - 1
                }
            };
            by_group
                .entry((g, r.metric.clone(), r.estimand.clone()))
                .or_insert_with(|| MetricDeltaSummary::new(&r.metric, &r.estimand))
                .add(r);
        }
    }
    let group_summaries: Vec<GroupDeltaSummary> = by_group
        .into_iter()
        .map(|((g, _, _), delta)| GroupDeltaSummary {
            group: group_columns
                .iter()
                .cloned()
                .zip(group_order[g].iter().cloned())
                .collect(),
            delta,
        })
        .collect();

    let (id, dir) = ws.create_object(ObjectKind::Comparison)?;
    let mut artifacts = Vec::new();
    let mut wtr = csv::Writer::from_writer(Vec::new());
    let e = |e: csv::Error| sc_err(ErrorCode::Internal, e.to_string());
    let mut header: Vec<String> = vec!["PROFILE_KEY".into()];
    header.extend(group_columns.iter().cloned());
    header.extend(
        [
            "METRIC",
            "ESTIMAND",
            "PRIMARY_VALUE",
            "BRANCH_VALUE",
            "ABS_DELTA",
            "REL_DELTA",
            "PRIMARY_STATUS",
            "BRANCH_STATUS",
            "STATUS_FLIP",
        ]
        .map(String::from),
    );
    wtr.write_record(&header).map_err(e)?;
    let f = |x: Option<f64>| x.map(|v| format!("{v}")).unwrap_or_default();
    for r in &rows {
        let mut rec: Vec<String> = vec![r.profile_key.clone()];
        rec.extend(
            group_columns
                .iter()
                .map(|c| r.groups.get(c).cloned().flatten().unwrap_or_default()),
        );
        rec.extend([
            r.metric.clone(),
            r.estimand.clone(),
            f(r.primary_value),
            f(r.branch_value),
            f(r.abs_delta),
            f(r.rel_delta),
            r.primary_status.clone().unwrap_or_default(),
            r.branch_status.clone().unwrap_or_default(),
            r.status_flip.to_string(),
        ]);
        wtr.write_record(&rec).map_err(e)?;
    }
    let bytes = wtr
        .into_inner()
        .map_err(|e| sc_err(ErrorCode::Internal, e.to_string()))?;
    write_atomic(&dir.join("comparison.csv"), &bytes)?;
    artifacts.push(crate::run::ArtifactDescriptor {
        name: "comparison.csv".into(),
        uri: format!("opnca://comparisons/{id}/artifacts/comparison.csv"),
        mime_type: "text/csv".into(),
        bytes: bytes.len() as u64,
        sha256: sha256_hex(&bytes),
        sensitivity: crate::run::Sensitivity::SubjectLevel,
        description: "Paired metric rows (primary vs branch) on (profile, metric, estimand)."
            .into(),
    });
    let cmp = Comparison {
        schema_version: "opnca-comparison/v1".into(),
        id: id.clone(),
        created_at: now_rfc3339(),
        primary_run: a.id.clone(),
        branch_run: b.id.clone(),
        branch_label: pb.lineage.branch_label.clone().unwrap_or_default(),
        rationale: pb.lineage.reason.clone().unwrap_or_default(),
        label: "sensitivity comparison: the primary run and its results are unchanged".into(),
        setting_changes,
        population,
        metrics: summaries.into_values().collect(),
        group_columns,
        groups: group_summaries,
        bioequivalence: be_change,
        rows_preview: rows.iter().take(50).cloned().collect(),
        rows_total: rows.len(),
        artifacts,
    };
    write_json(&dir.join("comparison.json"), &cmp)?;
    ws.audit(
        "comparison.create",
        &[
            ("comparison", &id),
            ("primary", primary_run),
            ("branch", branch_run),
        ],
    );
    Ok(cmp)
}

/// Load a stored comparison.
pub fn load(ws: &Workspace, id: &str) -> AppResult<Comparison> {
    crate::store::read_json(
        &ws.object_dir(ObjectKind::Comparison, id)?
            .join("comparison.json"),
    )
}

#[cfg(test)]
mod tests;
