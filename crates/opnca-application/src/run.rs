//! Runs: executing a frozen plan into immutable, checksummed artifacts.
//!
//! [`execute_into`] is the single computation path used by the job worker (and by
//! offline replay in `verify`): it loads the digest-verified prepared dataset, rebuilds
//! the effective policies from the frozen plan, calls the existing engines over the
//! whole batch, and writes artifacts into a directory. Primary outputs are never
//! modified after a run completes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::outliers::{build_point_rules, PointRuleConfig};
use opnca_io::stats::{
    augment_with_difference_test, bioequivalence_summaries_to_csv, read_crossover_batch,
    CrossoverCsvColumns,
};
use opnca_policy::{BlqPolicy, ExposureSpec, IntegrationPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BioequivalenceCriteria, MetricId, OutlierScale};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::build_info::BuildInfo;
use crate::dataset::{self, canonical};
use crate::error::{AppError, AppResult, ErrorCode, Notice, NoticeCode, Stage};
use crate::execute::run_calculation;
use crate::plan::{AnalysisKind, PlanPurpose, PlanRecord};
use crate::resolve::{EffectiveAnalysis, EngineSpec};
use crate::review::Signoff;
use crate::store::{sha256_hex, write_atomic, write_json, Workspace};

/// Run record schema tag.
pub const RUN_SCHEMA: &str = "opnca-run/v1";

/// Durable run state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    /// The server stopped while the run was in flight; it was not resumed.
    Interrupted,
}

impl RunState {
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
}

/// Sensitivity label of an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Sensitivity {
    /// Contains subject-level data or identifiers.
    SubjectLevel,
    /// Aggregates or settings only.
    Aggregate,
}

/// One stored artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArtifactDescriptor {
    pub name: String,
    pub uri: String,
    pub mime_type: String,
    pub bytes: u64,
    pub sha256: String,
    pub sensitivity: Sensitivity,
    pub description: String,
}

/// Run options chosen at submission.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunOptions {
    /// Also compute the labelled secondary reference candidate table for up to this
    /// many profiles (conventional calculate runs only; at most 200).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_reference_profiles: Option<usize>,
}

/// The stored run record (`run.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RunRecord {
    pub schema_version: String,
    pub id: String,
    pub created_at: String,
    pub plan_id: String,
    pub plan_digest: String,
    pub dataset_id: String,
    pub dataset_digest: String,
    pub analysis: AnalysisKind,
    /// `exploratory`, `primary` or `sensitivity`. A sensitivity run can never be
    /// relabelled.
    pub label: String,
    pub state: RunState,
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    pub request_digest: String,
    pub options: RunOptions,
    pub signoff: Signoff,
    pub build: BuildInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<AppError>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<ArtifactDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Notice>,
}

/// Results document (`results.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResultsDocument {
    pub schema_version: String,
    pub run_id: String,
    pub plan_id: String,
    pub engine: String,
    /// Declared grouping columns of the dataset (issue #68), in summary order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_columns: Vec<String>,
    pub rows: Vec<crate::results::ResultRow>,
}

fn exec_err(e: impl std::fmt::Display) -> AppError {
    AppError::internal(Stage::Execution, e.to_string())
}

/// Identity map: profile key -> role -> value.
pub fn identity_map(
    ws: &Workspace,
    dataset_id: &str,
) -> AppResult<BTreeMap<String, BTreeMap<String, String>>> {
    Ok(dataset::profile_map(ws, dataset_id)?
        .into_iter()
        .filter_map(|mut row| {
            let key = row.remove(canonical::PROFILE_KEY)?;
            let roles = row
                .into_iter()
                .filter(|(k, v)| {
                    k != "ROWS" && !k.starts_with(canonical::GROUP_PREFIX) && !v.is_empty()
                })
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect();
            Some((key, roles))
        })
        .collect())
}

/// Grouping values of every profile of a prepared dataset, from its profile map.
pub fn profile_groups(
    ws: &Workspace,
    dataset_id: &str,
    columns: &[String],
) -> AppResult<opnca_io::grouping::ProfileGroups> {
    if columns.is_empty() {
        return Ok(opnca_io::grouping::ProfileGroups::none());
    }
    let map = dataset::profile_map(ws, dataset_id)?;
    let mut ids = Vec::with_capacity(map.len());
    let mut values: Vec<Vec<Option<String>>> = vec![Vec::with_capacity(map.len()); columns.len()];
    for row in &map {
        ids.push(row.get(canonical::PROFILE_KEY).cloned().unwrap_or_default());
        for (c, col) in columns.iter().enumerate() {
            let v = row
                .get(&canonical::group_header(col))
                .ok_or_else(|| exec_err(format!("profile map has no grouping column {col:?}")))?;
            values[c].push((!v.is_empty()).then(|| v.clone()));
        }
    }
    opnca_io::grouping::ProfileGroups::from_rows(&ids, columns, &values).map_err(exec_err)
}

/// SOURCE_ROW of each canonical row, in file order.
pub fn source_rows(csv_path: &Path) -> AppResult<Vec<usize>> {
    let mut reader = csv::Reader::from_path(csv_path).map_err(exec_err)?;
    let idx = reader
        .headers()
        .map_err(exec_err)?
        .iter()
        .position(|h| h == canonical::SOURCE_ROW)
        .ok_or_else(|| exec_err("canonical CSV has no SOURCE_ROW column"))?;
    reader
        .records()
        .map(|r| {
            let r = r.map_err(exec_err)?;
            r[idx].parse::<usize>().map_err(exec_err)
        })
        .collect()
}

/// The exposure policy bundle shared by BE and outlier analyses (as in the CLI).
pub fn exposure_spec(a: &EffectiveAnalysis) -> ExposureSpec {
    ExposureSpec {
        integration: IntegrationPolicy {
            method: a.integration.method,
            iv_bolus_c0: a.integration.iv_bolus_c0,
            ..IntegrationPolicy::default()
        },
        blq: BlqPolicy { ..a.blq },
        missingness: a.missingness,
    }
}

struct Writer<'a> {
    dir: &'a Path,
    run_id: &'a str,
    artifacts: Vec<ArtifactDescriptor>,
}

impl Writer<'_> {
    fn put(
        &mut self,
        name: &str,
        mime: &str,
        bytes: &[u8],
        sensitivity: Sensitivity,
        description: &str,
    ) -> AppResult<()> {
        write_atomic(&self.dir.join(name), bytes)?;
        self.artifacts.push(ArtifactDescriptor {
            name: name.into(),
            uri: format!("opnca://runs/{}/artifacts/{name}", self.run_id),
            mime_type: mime.into(),
            bytes: bytes.len() as u64,
            sha256: sha256_hex(bytes),
            sensitivity,
            description: description.into(),
        });
        Ok(())
    }
    fn json<T: Serialize>(
        &mut self,
        name: &str,
        value: &T,
        sensitivity: Sensitivity,
        description: &str,
    ) -> AppResult<()> {
        let bytes = serde_json::to_vec_pretty(value).map_err(exec_err)?;
        self.put(name, "application/json", &bytes, sensitivity, description)
    }
}

/// Output of an execution.
#[derive(Debug, Clone)]
pub struct ExecutionOutput {
    pub artifacts: Vec<ArtifactDescriptor>,
    pub summary: Value,
    pub warnings: Vec<Notice>,
}

/// Execute `plan` for run `run_id`, writing artifacts into `out_dir`. Pure with respect
/// to the workspace: it reads the plan's dataset and writes only into `out_dir`.
pub fn execute_into(
    ws: &Workspace,
    run_id: &str,
    plan: &PlanRecord,
    options: &RunOptions,
    signoff: &Signoff,
    build: &BuildInfo,
    out_dir: &Path,
) -> AppResult<ExecutionOutput> {
    std::fs::create_dir_all(out_dir).map_err(exec_err)?;
    let loaded = dataset::load_prepared(ws, &plan.request.dataset)?;
    if loaded.record.digest != plan.dataset_digest {
        return Err(AppError::new(
            ErrorCode::PlanMismatch,
            Stage::Execution,
            "the dataset no longer matches the plan's dataset digest",
        ));
    }
    if plan.resolved.digest() != plan.resolved_digest {
        return Err(AppError::new(
            ErrorCode::PlanMismatch,
            Stage::Execution,
            "the plan's resolved settings were altered",
        ));
    }
    let a = plan.resolved.effective()?;
    let identity = identity_map(ws, &plan.request.dataset)?;
    let group_columns = loaded
        .record
        .prepared
        .as_ref()
        .map(|p| p.mapping.groups.clone())
        .unwrap_or_default();
    let groups = profile_groups(ws, &plan.request.dataset, &group_columns)?;
    let srcrows = source_rows(&loaded.canonical_csv)?;
    let mut w = Writer {
        dir: out_dir,
        run_id,
        artifacts: Vec::new(),
    };
    let mut warnings = Vec::new();
    let canonical_bytes = std::fs::read(&loaded.canonical_csv).map_err(exec_err)?;
    w.put("data.csv", "text/csv", &canonical_bytes, Sensitivity::SubjectLevel,
        "The prepared (canonical) dataset this run used: canonical units ng/mL, h, mg; PROFILE_KEY is the composite profile key; SOURCE_ROW is the original data row.")?;
    let pm = std::fs::read(dataset::dataset_file(
        ws,
        &plan.request.dataset,
        "profile_map.csv",
    )?)
    .map_err(exec_err)?;
    w.put("profile_map.csv", "text/csv", &pm, Sensitivity::SubjectLevel, "Composite profile key to identity values (study, subject, period, analyte, occasion, treatment, sequence).")?;

    let summary = match plan.request.analysis {
        AnalysisKind::Calculate => {
            let out = run_calculation(&loaded.raw, &a)?;
            let rows = crate::results::to_rows(&out.profile_ids, &out.results, &identity, &groups);
            let s = crate::results::summarize(&rows);
            let grouped = (!group_columns.is_empty())
                .then(|| crate::results::group_summary(&rows, &group_columns, None))
                .transpose()?;
            w.json(
                "results.json",
                &ResultsDocument {
                    schema_version: crate::results::RESULTS_SCHEMA.into(),
                    run_id: run_id.into(),
                    plan_id: plan.id.clone(),
                    engine: out.engine_label.clone(),
                    group_columns: group_columns.clone(),
                    rows,
                },
                Sensitivity::SubjectLevel,
                "Per-profile metric rows with value, unit, status, flags, estimand and provenance (plan_hash, input_hash).",
            )?;
            let envelope =
                opnca_io::output::to_envelope(&out.profile_ids, &out.results, &out.engine_label)
                    .with_groups(&groups)
                    .map_err(exec_err)?;
            let tmp = out_dir.join(".results.csv.tmp");
            opnca_io::output::write_csv(&tmp, &envelope).map_err(exec_err)?;
            let csv_bytes = std::fs::read(&tmp).map_err(exec_err)?;
            let _ = std::fs::remove_file(&tmp);
            w.put("results.csv", "text/csv", &csv_bytes, Sensitivity::SubjectLevel,
                "The same results in the opnca CSV format (identical to `opnca calculate` and the R package's result columns).")?;
            if let Some(summary) = &grouped {
                w.json("group_summary.json", summary, Sensitivity::Aggregate,
                    "Descriptive statistics of every metric by the full tuple of the dataset's declared grouping columns, separately per estimand, sensitivity variant and unit; only ok results contribute and every other status is counted (identical to `opnca calculate --group-summary`).")?;
                let header = opnca_io::grouping::group_summary_header(summary);
                let header: Vec<&str> = header.iter().map(String::as_str).collect();
                let bytes = self::csv_bytes(
                    &header,
                    opnca_io::grouping::group_summary_records(summary).into_iter(),
                )?;
                w.put("group_summary.csv", "text/csv", &bytes, Sensitivity::Aggregate,
                    "The grouped summary as CSV (missing group values and statistics are empty cells).")?;
            }
            if let Some(msg) = out.leading_area_warning() {
                warnings.push(Notice {
                    code: NoticeCode::LeadingAreaMissing,
                    key: None,
                    message: msg,
                });
            }
            let limit = options.secondary_reference_profiles.map(|n| n.min(200));
            let diag = crate::diagnostics::compute(&loaded.raw, &srcrows, &a, limit)?;
            for wn in &diag.warnings {
                warnings.push(Notice {
                    code: NoticeCode::Warning,
                    key: Some(wn.profile_key.clone()),
                    message: format!("{}: {}", wn.code, wn.message),
                });
            }
            write_tables(&mut w, &diag)?;
            w.json("diagnostics.json", &diag, Sensitivity::SubjectLevel,
                "Terminal selection from the run's engine (with intercept anchor), observation states and handling, review warnings, model details and the optional secondary reference table.")?;
            let mut summary = json!({
                "engine": out.engine_label,
                "results": s,
                "terminal_fits": diag.terminal.iter().filter(|t| t.selected).count(),
                "warnings": diag.warnings.len(),
                "secondary_reference_verified": diag.secondary.as_ref().map(|s| s.verified),
            });
            if let Some(g) = &grouped {
                let tuples: std::collections::BTreeSet<_> =
                    g.rows.iter().map(|r| r.group.0.clone()).collect();
                summary["group_columns"] = json!(group_columns);
                summary["groups"] = json!(tuples.len());
            }
            summary
        }
        AnalysisKind::Bioequivalence => run_be(&mut w, plan, &a, &loaded.canonical_csv, out_dir)?,
        AnalysisKind::Outliers => run_outliers(&mut w, plan, &a, &loaded, &srcrows, &groups)?,
    };

    // R script and methods.
    if plan.r.reproducible {
        // Calculate runs: the script must reproduce the provenance hashes of the rows just
        // written (every row shares plan_hash; input_hash is per memory chunk, so the
        // first row's is embedded and the script also compares every row's).
        let expected = (plan.request.analysis == AnalysisKind::Calculate)
            .then(|| crate::rcode::expected_hashes_from_results_csv(&out_dir.join("results.csv")))
            .flatten();
        match crate::rcode::script(plan, &loaded.record, expected.as_ref()) {
            Ok(script) => w.put("analysis.R", "text/x-r", script.as_bytes(), Sensitivity::Aggregate,
                "R script that reproduces this run with the opnca R package from data.csv and checks plan_hash.")?,
            Err(e) => warnings.push(Notice { code: NoticeCode::Warning, key: None, message: format!("no R script: {e}") }),
        }
    }
    let methods = crate::rcode::methods_markdown(plan, &loaded.record, signoff, build);
    w.put(
        "methods.md",
        "text/markdown",
        methods.as_bytes(),
        Sensitivity::Aggregate,
        "Deterministic methods and settings table (no narrative interpretation).",
    )?;

    Ok(ExecutionOutput {
        artifacts: w.artifacts,
        summary,
        warnings,
    })
}

fn csv_bytes(header: &[&str], rows: impl Iterator<Item = Vec<String>>) -> AppResult<Vec<u8>> {
    let mut wtr = csv::Writer::from_writer(Vec::new());
    wtr.write_record(header).map_err(exec_err)?;
    for r in rows {
        wtr.write_record(&r).map_err(exec_err)?;
    }
    wtr.into_inner().map_err(exec_err)
}

fn opt(x: Option<f64>) -> String {
    x.map(|v| format!("{v}")).unwrap_or_default()
}

/// `observations.csv` and `terminal.csv` (plot-ready tables).
fn write_tables(w: &mut Writer, d: &crate::diagnostics::Diagnostics) -> AppResult<()> {
    let obs = csv_bytes(
        &[
            "PROFILE_KEY",
            "SOURCE_ROW",
            "ACTUAL_TIME",
            "NOMINAL_TIME",
            "CONC",
            "CONC_PREPARED",
            "LLOQ",
            "STATE",
            "HANDLING",
            "IN_TERMINAL",
        ],
        d.observations.iter().map(|o| {
            vec![
                o.profile_key.clone(),
                o.source_row.map(|r| r.to_string()).unwrap_or_default(),
                format!("{}", o.actual_time),
                opt(o.nominal_time),
                opt(o.concentration),
                opt(o.concentration_prepared),
                opt(o.lloq),
                o.state.clone(),
                o.handling.clone(),
                o.in_terminal.to_string(),
            ]
        }),
    )?;
    w.put("observations.csv", "text/csv", &obs, Sensitivity::SubjectLevel,
        "One row per concentration cell: input state (observed/blq/missing/excluded), conventional handling, prepared value and terminal-suffix membership.")?;
    let term = csv_bytes(
        &[
            "PROFILE_KEY",
            "SELECTED",
            "START_TIME",
            "N_POINTS",
            "LAMBDA_Z",
            "INTERCEPT",
            "ANCHOR_TIME",
            "ADJ_R2",
            "HALF_LIFE",
            "TERMINAL_SPAN",
            "N_HALF_LIVES",
            "TLAST",
            "CLAST",
            "PCT_AUC_EXTRAP",
        ],
        d.terminal.iter().map(|t| {
            vec![
                t.profile_key.clone(),
                t.selected.to_string(),
                opt(t.start_time),
                opt(t.n_points),
                opt(t.lambda_z),
                opt(t.intercept),
                opt(t.anchor_time),
                opt(t.adjusted_r2),
                opt(t.half_life),
                opt(t.terminal_span),
                opt(t.n_half_lives),
                opt(t.tlast),
                opt(t.clast),
                opt(t.pct_auc_extrapolated_obs),
            ]
        }),
    )?;
    w.put("terminal.csv", "text/csv", &term, Sensitivity::SubjectLevel,
        "Selected terminal fit per profile. Fitted log concentration at t: INTERCEPT - LAMBDA_Z * (t - ANCHOR_TIME).")?;
    Ok(())
}

/// Crossover columns of a canonical CSV (the plan requires period and treatment).
fn crossover_columns(present: &[String]) -> CrossoverCsvColumns {
    let has = |c: &str| present.iter().any(|p| p == c);
    CrossoverCsvColumns {
        base: dataset::columns_for(present),
        period: canonical::PERIOD.into(),
        treatment: canonical::TREATMENT.into(),
        sequence: has(canonical::SEQUENCE).then(|| canonical::SEQUENCE.into()),
        subject: Some(canonical::SUBJECT.into()),
    }
}

/// The analysis population of a BE (or crossover) analysis: the canonical CSV without
/// fully excluded profiles and, for complete-block designs (2x2, Williams), without the
/// remaining profiles of subjects left incomplete by those exclusions (they are not
/// evaluable). Returns the path, the excluded profiles and the removed subjects.
fn analysis_population(
    canonical_csv: &Path,
    out_dir: &Path,
    complete_blocks: bool,
) -> AppResult<(PathBuf, Vec<String>, Vec<String>)> {
    let mut reader = csv::Reader::from_path(canonical_csv).map_err(exec_err)?;
    let header = reader.headers().map_err(exec_err)?.clone();
    let col = |n: &str| header.iter().position(|h| h == n);
    let key = col(canonical::PROFILE_KEY).unwrap();
    let ex = col(canonical::EXCLUDED).unwrap();
    let subj = col(canonical::SUBJECT);
    let per = col(canonical::PERIOD);
    let rows: Vec<csv::StringRecord> = reader
        .records()
        .collect::<Result<_, _>>()
        .map_err(exec_err)?;
    let mut all_excluded: BTreeMap<String, bool> = BTreeMap::new();
    for r in &rows {
        let e = all_excluded.entry(r[key].to_string()).or_insert(true);
        *e &= &r[ex] == "true";
    }
    let dropped: BTreeSet<String> = all_excluded
        .iter()
        .filter(|(_, &v)| v)
        .map(|(k, _)| k.clone())
        .collect();
    let mut incomplete: Vec<String> = Vec::new();
    if let (true, Some(s), Some(p)) = (complete_blocks, subj, per) {
        let mut periods: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut all_periods = BTreeSet::new();
        for r in &rows {
            all_periods.insert(r[p].to_string());
            if !dropped.contains(&r[key]) {
                periods
                    .entry(r[s].to_string())
                    .or_default()
                    .insert(r[p].to_string());
            }
        }
        let had: BTreeSet<String> = rows.iter().map(|r| r[s].to_string()).collect();
        for subject in had {
            if periods.get(&subject).is_none_or(|ps| *ps != all_periods) {
                incomplete.push(subject);
            }
        }
    }
    let path = out_dir.join(".analysis_population.csv");
    let mut wtr = csv::Writer::from_path(&path).map_err(exec_err)?;
    wtr.write_record(&header).map_err(exec_err)?;
    for r in rows.iter().filter(|r| {
        !dropped.contains(&r[key]) && !subj.is_some_and(|s| incomplete.iter().any(|x| x == &r[s]))
    }) {
        wtr.write_record(r).map_err(exec_err)?;
    }
    wtr.flush().map_err(exec_err)?;
    Ok((path, dropped.into_iter().collect(), incomplete))
}

fn run_be(
    w: &mut Writer,
    plan: &PlanRecord,
    a: &EffectiveAnalysis,
    canonical_csv: &Path,
    out_dir: &Path,
) -> AppResult<Value> {
    let be = plan.request.bioequivalence.clone().unwrap_or_default();
    let metrics: Vec<MetricId> = a.metrics.clone();
    let present = dataset_present(canonical_csv)?;
    let cols = crossover_columns(&present);
    let complete_blocks = matches!(
        be.design,
        crate::plan::BeDesign::TwoByTwo | crate::plan::BeDesign::Williams
    );
    let (path, dropped, incomplete) = analysis_population(canonical_csv, out_dir, complete_blocks)?;
    let result = read_crossover_batch(&path, &cols, be.design.to_type());
    let _ = std::fs::remove_file(&path);
    let (batch, design) = result
        .map_err(|e| AppError::new(ErrorCode::InvalidInput, Stage::Execution, e.to_string()))?;
    let criteria = BioequivalenceCriteria {
        lower_limit: be.lower_limit,
        upper_limit: be.upper_limit,
        alpha: be.alpha,
        rba_alpha: be.rba_alpha,
    };
    let exposure = exposure_spec(a);
    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let mut summaries = Vec::new();
    for &m in &metrics {
        let s = match a.engine {
            EngineSpec::Tensor { .. } => {
                opnca_tensor_engine::bioequivalence::evaluate_bioequivalence(
                    &tensor, &batch, &design, &criteria, m, &exposure,
                )
            }
            EngineSpec::Reference { .. } => {
                opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference(
                    &reference, &batch, &design, &criteria, m, &exposure,
                )
            }
        }
        .map_err(|e| AppError::new(ErrorCode::InvalidInput, Stage::Execution, e.to_string()))?;
        summaries.push(augment_with_difference_test(&s, criteria.rba_alpha));
    }
    // Per-profile exposures and the evaluable population.
    let mut exposures = Vec::new();
    for &m in &metrics {
        let values = match a.engine {
            EngineSpec::Tensor { .. } => tensor.profile_metric_values(&batch, m, &exposure),
            EngineSpec::Reference { .. } => reference.profile_metric_values(&batch, m, &exposure),
        }
        .map_err(exec_err)?;
        for (i, v) in values.iter().enumerate() {
            exposures.push(json!({
                "profile_id": batch.metadata.profile_ids[i].0,
                "subject_index": design.profile_subject[i],
                "period_index": design.profile_period[i],
                "treatment": design.profile_treatment[i],
                "metric": opnca_io::metric_id::token(m),
                "value": v.is_finite().then_some(*v),
            }));
        }
    }
    let mut subjects: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for (i, s) in design.profile_subject.iter().enumerate() {
        subjects
            .entry(*s)
            .or_default()
            .insert(design.profile_treatment[i].clone());
    }
    let treatments: BTreeSet<String> = design.profile_treatment.iter().cloned().collect();
    let complete = subjects.values().filter(|t| **t == treatments).count();
    let decision = if be.decision_sensitivity {
        let mut reps = Vec::new();
        for &m in &metrics {
            reps.push(
                opnca_tensor_engine::bioequivalence::compute_decision_sensitivity(
                    &tensor, &batch, &design, &criteria, m, &exposure,
                )
                .map_err(exec_err)?,
            );
        }
        Some(serde_json::to_value(reps).map_err(exec_err)?)
    } else {
        None
    };
    let summaries_json = serde_json::to_value(&summaries).map_err(exec_err)?;
    let doc = json!({
        "schema_version": "opnca-be/v1",
        "design": be.design.token(),
        "criteria": {"alpha": be.alpha, "ci_level": 1.0 - 2.0 * be.alpha, "lower_limit": be.lower_limit, "upper_limit": be.upper_limit, "rba_alpha": be.rba_alpha},
        "engine": match a.engine { EngineSpec::Tensor { .. } => "tensor", EngineSpec::Reference { .. } => "reference:rolling" },
        "summaries": summaries_json,
        "population": {
            "profiles": batch.metadata.profile_ids.len(),
            "subjects": subjects.len(),
            "subjects_with_all_treatments": complete,
            "excluded_profiles": dropped,
            "non_evaluable_subjects": incomplete,
        },
        "exposures": exposures,
        "decision_sensitivity": decision,
        "note": "Average bioequivalence by TOST on log-transformed exposure; the 90% CI (for alpha = 0.05) must lie within the limits. Fully excluded profiles are outside the analysis population; in complete-block designs (2x2, Williams) a subject left without all periods by exclusions is not evaluable and is removed (listed in non_evaluable_subjects).",
    });
    w.json("be.json", &doc, Sensitivity::SubjectLevel, "Bioequivalence summaries (GMR, CI, TOST p-value, intra-subject CV), analysis population and per-profile exposures.")?;
    w.put("be_summary.csv", "text/csv", bioequivalence_summaries_to_csv(&summaries).as_bytes(), Sensitivity::Aggregate,
        "Bioequivalence summaries in the opnca CSV format (as `opnca bioequivalence --format csv`).")?;
    let exp_csv = csv_bytes(
        &[
            "PROFILE_ID",
            "SUBJECT_INDEX",
            "PERIOD_INDEX",
            "TREATMENT",
            "METRIC",
            "VALUE",
        ],
        doc["exposures"].as_array().unwrap().iter().map(|e| {
            vec![
                e["profile_id"].as_str().unwrap_or_default().into(),
                e["subject_index"].to_string(),
                e["period_index"].to_string(),
                e["treatment"].as_str().unwrap_or_default().into(),
                e["metric"].as_str().unwrap_or_default().into(),
                e["value"]
                    .as_f64()
                    .map(|v| format!("{v}"))
                    .unwrap_or_default(),
            ]
        }),
    )?;
    w.put(
        "exposures.csv",
        "text/csv",
        &exp_csv,
        Sensitivity::SubjectLevel,
        "Per-profile exposure metric used by the BE model.",
    )?;
    Ok(json!({
        "design": be.design.token(),
        "summaries": summaries.iter().map(|s| json!({
            "metric": opnca_io::metric_id::token(s.metric),
            "gmr": s.geometric_mean_ratio,
            "ci_lower": s.ci_lower,
            "ci_upper": s.ci_upper,
            "within_limits": s.is_be_regulatory,
            "intra_subject_cv": s.intra_subject_cv,
            "test": s.test_treatment,
            "reference": s.reference_treatment,
        })).collect::<Vec<_>>(),
        "population": doc["population"].clone(),
    }))
}

fn dataset_present(canonical_csv: &Path) -> AppResult<Vec<String>> {
    let mut reader = csv::Reader::from_path(canonical_csv).map_err(exec_err)?;
    Ok(reader
        .headers()
        .map_err(exec_err)?
        .iter()
        .map(str::to_string)
        .collect())
}

fn run_outliers(
    w: &mut Writer,
    plan: &PlanRecord,
    a: &EffectiveAnalysis,
    loaded: &dataset::LoadedDataset,
    srcrows: &[usize],
    groups: &opnca_io::grouping::ProfileGroups,
) -> AppResult<Value> {
    use opnca_reference_engine::outliers as ro;
    use opnca_reference_engine::outliers_stratified as ros;
    use opnca_tensor_engine::outliers as to;
    use opnca_tensor_engine::outliers_stratified as tos;
    let o = plan.request.outliers.clone().unwrap_or_default();
    let scale = match o.scale {
        crate::plan::OutlierScaleChoice::Identity => OutlierScale::Identity,
        crate::plan::OutlierScaleChoice::Log => OutlierScale::Log,
    };
    let rules = build_point_rules(&PointRuleConfig {
        zscore_threshold: Some(o.zscore_threshold),
        mad_threshold: Some(o.mad_threshold),
        iqr_multiplier: Some(o.iqr_multiplier),
        dixon_alpha: Some(o.dixon_alpha),
        grubbs_alpha: Some(o.grubbs_alpha),
        max_curvature: Some(o.max_curvature),
    });
    let exposure = exposure_spec(a);
    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let is_tensor = matches!(a.engine, EngineSpec::Tensor { .. });
    let (batch, design) = match o.crossover_design {
        Some(d) => {
            let present = dataset_present(&loaded.canonical_csv)?;
            let (b, s) = read_crossover_batch(
                &loaded.canonical_csv,
                &crossover_columns(&present),
                d.to_type(),
            )
            .map_err(|e| AppError::new(ErrorCode::InvalidInput, Stage::Execution, e.to_string()))?;
            (b, Some(s))
        }
        None => (
            // A fully excluded profile contributes no data and no cohort denominator, so it
            // is left out of the cohort-relative screens rather than failing them.
            opnca_io::input::batch_from_columns(&loaded.raw)
                .map_err(exec_err)?
                .without_fully_excluded_profiles()
                .0,
            None,
        ),
    };
    let e = |s: String| AppError::new(ErrorCode::InvalidInput, Stage::Execution, s);
    // Comparison strata (issue #72). `None` is the pooled screen, whose output is unchanged.
    let strata: Option<opnca_types::StratumMap> = match &o.group_by {
        Some(cols) => {
            if design.is_some() {
                return Err(e(
                    "group_by cannot be combined with crossover-delta screening".to_string(),
                ));
            }
            let ids: Vec<&str> = batch
                .metadata
                .profile_ids
                .iter()
                .map(|p| p.0.as_str())
                .collect();
            Some(groups.stratum_map(&ids, Some(cols)).map_err(exec_err)?)
        }
        None => None,
    };
    let mut obs_strata = None;
    let mut traj_strata = None;
    let obs = match &strata {
        Some(sm) => {
            let r = if is_tensor {
                tos::screen_observation_outliers_stratified(&batch, &rules, scale, sm).map_err(e)?
            } else {
                ros::screen_observation_outliers_stratified_reference(&batch, &rules, scale, sm)
                    .map_err(e)?
            };
            obs_strata = Some(r.strata);
            r.report
        }
        None if is_tensor => to::screen_observation_outliers(&batch, &rules, scale).map_err(e)?,
        None => ro::screen_observation_outliers_reference(&batch, &rules, scale),
    };
    let traj = if let Some(sm) = &strata {
        let r = if is_tensor {
            tos::detect_trajectory_outliers_stratified(
                &tensor,
                &batch,
                o.trajectory_quantile,
                scale,
                &exposure,
                sm,
            )
            .map_err(e)?
        } else {
            ros::detect_trajectory_outliers_stratified_reference(
                &reference,
                &batch,
                o.trajectory_quantile,
                scale,
                &exposure,
                sm,
            )
            .map_err(e)?
        };
        traj_strata = Some(r.strata);
        Some(r.report)
    } else if batch.metadata.profile_ids.len() >= 3 {
        Some(if is_tensor {
            to::detect_trajectory_outliers(&tensor, &batch, o.trajectory_quantile, scale, &exposure)
                .map_err(e)?
        } else {
            ro::detect_trajectory_outliers_reference(
                &reference,
                &batch,
                o.trajectory_quantile,
                scale,
                &exposure,
            )
            .map_err(e)?
        })
    } else {
        None
    };
    let mut metric_reports = Vec::new();
    let mut grouped_metric_reports = Vec::new();
    let mut loto = Vec::new();
    let mut bias = Vec::new();
    let mut crossover = Vec::new();
    for &m in &a.metrics {
        let vals = if is_tensor {
            tensor.profile_metric_values(&batch, m, &exposure)
        } else {
            reference.profile_metric_values(&batch, m, &exposure)
        }
        .map_err(e)?;
        if let Some(sm) = &strata {
            grouped_metric_reports.push(if is_tensor {
                tos::screen_metric_outliers_stratified(
                    &vals,
                    &batch.metadata.profile_ids,
                    m,
                    &rules,
                    scale,
                    sm,
                )
                .map_err(e)?
            } else {
                ros::screen_metric_outliers_stratified_reference(
                    &vals,
                    &batch.metadata.profile_ids,
                    m,
                    &rules,
                    scale,
                    sm,
                )
                .map_err(e)?
            });
        } else {
            metric_reports.push(if is_tensor {
                to::screen_metric_outliers(&vals, &batch.metadata.profile_ids, m, &rules, scale)
                    .map_err(e)?
            } else {
                ro::screen_metric_outliers_reference(
                    &vals,
                    &batch.metadata.profile_ids,
                    m,
                    &rules,
                    scale,
                )
                .map_err(e)?
            });
        }
        if let (Some(d), true) = (&design, matches!(m, MetricId::AucLast | MetricId::Cmax)) {
            crossover.push(if is_tensor {
                to::screen_crossover_delta_outliers(&tensor, &batch, d, m, &rules, &exposure)
                    .map_err(e)?
            } else {
                ro::screen_crossover_delta_outliers_reference(
                    &reference, &batch, d, m, &rules, &exposure,
                )
                .map_err(e)?
            });
        }
        if o.loto_sensitivity && m != MetricId::Clast {
            let r = if is_tensor {
                to::compute_metric_sensitivity_and_loto(&tensor, &batch, m, &exposure).map_err(e)?
            } else {
                ro::compute_metric_sensitivity_and_loto_reference(&reference, &batch, m, &exposure)
                    .map_err(e)?
            };
            loto.push(json!({
                "metric": opnca_io::metric_id::token(m),
                "max_leverage_time_indices": r.max_leverage_time_indices,
            }));
        }
        if let (Some(sm), true) = (&strata, o.bias_sensitivity && m != MetricId::Clast) {
            let r = if is_tensor {
                tos::compute_cohort_mean_sensitivity_stratified(&tensor, &batch, m, &exposure, sm)
                    .map_err(e)?
            } else {
                ros::compute_cohort_mean_sensitivity_stratified_reference(
                    &reference, &batch, m, &exposure, sm,
                )
                .map_err(e)?
            };
            bias.push(json!({
                "metric": opnca_io::metric_id::token(m),
                "mean_kind": format!("{:?}", r.mean_kind),
                "strata": r.strata.iter().map(|st| json!({
                    "stratum": sm.labels[st.stratum],
                    "n_profiles": st.n_profiles,
                    "status": st.status.name(),
                    "status_detail": st.status.describe(),
                    "cohort_mean": st.cohort_mean,
                    "top_influential_samples": r.top_influential_samples.iter()
                        .filter(|x| sm.profile_stratum[x.profile_index] == st.stratum)
                        .take(10)
                        .map(|x| json!({
                            "profile_id": x.profile_id.0, "actual_time": x.actual_time,
                            "concentration": x.concentration, "d_mean_d_conc": x.d_gmr_d_conc,
                        }))
                        .collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            }));
        } else if o.bias_sensitivity
            && m != MetricId::Clast
            && batch.metadata.profile_ids.len() >= 2
        {
            let r = if is_tensor {
                to::compute_cohort_mean_sensitivity(&tensor, &batch, m, &exposure).map_err(e)?
            } else {
                ro::compute_cohort_mean_sensitivity_reference(&reference, &batch, m, &exposure)
                    .map_err(e)?
            };
            bias.push(json!({
                "metric": opnca_io::metric_id::token(m),
                "mean_kind": format!("{:?}", r.mean_kind),
                "cohort_mean": r.cohort_mean,
                "top_influential_samples": r.top_influential_samples.iter().take(10).map(|s| json!({
                    "profile_id": s.profile_id.0, "actual_time": s.actual_time, "concentration": s.concentration, "d_mean_d_conc": s.d_gmr_d_conc,
                })).collect::<Vec<_>>(),
            }));
        }
    }
    // Source rows of observation triggers (non-crossover batches map exactly).
    let rows_by_cell: BTreeMap<(String, String), usize> = if design.is_none() {
        let mut m = BTreeMap::new();
        for (i, id) in loaded.raw.ids.iter().enumerate() {
            m.insert(
                (id.clone(), format!("{}", loaded.raw.actual_time[i])),
                srcrows[i],
            );
        }
        m
    } else {
        BTreeMap::new()
    };
    let mut observation_triggers: Vec<Value> = obs
        .triggers
        .iter()
        .map(|t| json!({
            "tier": 1,
            "profile_id": t.profile_id.0,
            "actual_time": t.actual_time,
            "concentration": t.concentration,
            "rule": t.rule,
            "test_statistic": t.test_statistic,
            "threshold": t.threshold,
            "source_row": rows_by_cell.get(&(t.profile_id.0.clone(), format!("{}", t.actual_time))),
        }))
        .collect();
    if let Some(sm) = &strata {
        let sizes = sm.sizes();
        for (v, t) in observation_triggers.iter_mut().zip(&obs.triggers) {
            let st = sm.profile_stratum[t.profile_index];
            v["stratum"] = json!(sm.labels[st]);
            v["stratum_n_profiles"] = json!(sizes[st]);
        }
    }
    let mut trajectory: Option<Value> = traj.as_ref().map(|t| json!({
        "tier": 2,
        "quantile": o.trajectory_quantile,
        "flagged_profiles": batch.metadata.profile_ids.iter().zip(&t.flagged_profiles).filter(|(_, f)| **f).map(|(p, _)| p.0.clone()).collect::<Vec<_>>(),
        "mahalanobis_distance": batch.metadata.profile_ids.iter().zip(&t.mahalanobis_distance).map(|(p, d)| json!({"profile_id": p.0, "distance": d.is_finite().then_some(*d)})).collect::<Vec<_>>(),
    }));
    if let (Some(tv), Some(ts), Some(sm)) = (trajectory.as_mut(), &traj_strata, &strata) {
        tv["strata"] = json!(ts
            .iter()
            .map(|st| json!({
                "stratum": sm.labels[st.stratum],
                "n_profiles": st.n_profiles,
                "status": st.status.name(),
                "status_detail": st.status.describe(),
                "cutoff": st.cutoff,
            }))
            .collect::<Vec<_>>());
    }
    let metric_json: Vec<Value> = match &strata {
        Some(sm) => grouped_metric_reports
            .iter()
            .map(|r| {
                let sizes = sm.sizes();
                json!({
                    "tier": 3,
                    "metric": opnca_io::metric_id::token(r.metric),
                    "flagged_profiles": r.triggers.iter().map(|t| t.profile_id.0.clone()).collect::<BTreeSet<_>>(),
                    "triggers": r.triggers.iter().map(|t| {
                        let st = sm.profile_stratum[t.profile_index];
                        json!({"profile_id": t.profile_id.0, "value": t.value, "rule": t.rule, "test_statistic": t.test_statistic, "threshold": t.threshold, "stratum": sm.labels[st], "stratum_n_profiles": sizes[st]})
                    }).collect::<Vec<_>>(),
                    "clean_mean": Value::Null,
                    "clean_sd": Value::Null,
                    "strata": r.strata.iter().map(|st| json!({
                        "stratum": sm.labels[st.stratum],
                        "n_profiles": st.n_profiles,
                        "clean_mean": st.clean_mean.is_finite().then_some(st.clean_mean),
                        "clean_sd": st.clean_sd.is_finite().then_some(st.clean_sd),
                    })).collect::<Vec<_>>(),
                })
            })
            .collect(),
        None => metric_reports.iter().map(|r| json!({
        "tier": 3,
        "metric": opnca_io::metric_id::token(r.metric),
        "flagged_profiles": r.triggers.iter().map(|t| t.profile_id.0.clone()).collect::<BTreeSet<_>>(),
        "triggers": r.triggers.iter().map(|t| json!({"profile_id": t.profile_id.0, "value": t.value, "rule": t.rule, "test_statistic": t.test_statistic, "threshold": t.threshold})).collect::<Vec<_>>(),
        "clean_mean": r.clean_mean.is_finite().then_some(r.clean_mean),
        "clean_sd": r.clean_sd.is_finite().then_some(r.clean_sd),
    })).collect(),
    };
    let crossover_json: Vec<Value> = crossover.iter().map(|r| json!({
        "tier": "crossover_delta",
        "metric": opnca_io::metric_id::token(r.metric),
        "flagged_subject_indices": r.flagged_subjects,
        "triggers": r.triggers.iter().map(|t| json!({"profile_id": t.profile_id.0, "value": t.value, "rule": t.rule, "test_statistic": t.test_statistic, "threshold": t.threshold})).collect::<Vec<_>>(),
    })).collect();
    let rule_names: Vec<String> = rules.iter().map(|r| format!("{r:?}")).collect();
    let mut doc = json!({
        "schema_version": "opnca-outliers/v1",
        "plan_id": plan.id,
        "dataset_digest": plan.dataset_digest,
        "scale": format!("{:?}", scale).to_lowercase(),
        "rules": rule_names,
        "thresholds": {
            "zscore": o.zscore_threshold, "mad": o.mad_threshold, "iqr_multiplier": o.iqr_multiplier,
            "dixon_alpha": o.dixon_alpha, "grubbs_alpha": o.grubbs_alpha, "max_curvature": o.max_curvature,
            "trajectory_quantile": o.trajectory_quantile,
        },
        "multiplicity_note": format!(
            "{} rules are applied to every cell of {} profiles and to {} metric(s); with many tests some flags are expected by chance. No multiplicity adjustment is applied.",
            rules.len(), batch.metadata.profile_ids.len(), a.metrics.len()
        ),
        "observation": {"tier": 1, "flags_per_profile": batch.metadata.profile_ids.iter().zip(&obs.flags_per_profile).map(|(p, n)| json!({"profile_id": p.0, "flags": n})).collect::<Vec<_>>(), "triggers": observation_triggers},
        "trajectory": trajectory,
        "metric": metric_json,
        "crossover_delta": crossover_json,
        "loto_sensitivity": loto,
        "cohort_bias_sensitivity": bias,
        "membership_changed": false,
        "interpretation": "Flags identify statistically unusual values or influential observations. They are not evidence of a data error, do not justify exclusion by themselves (statistical extremeness alone is not a sufficient exclusion rationale in BE under ICH M13A), and do not imply assay reanalysis. Any exclusion requires an explicit sensitivity branch with a documented reason and authority.",
    });
    if let Some(sm) = &strata {
        let sizes = sm.sizes();
        doc["group_by"] = json!(o.group_by);
        doc["comparison_strata"] = json!(sm
            .labels
            .iter()
            .enumerate()
            .map(|(i, label)| json!({
                "index": i,
                "label": label,
                "key": sm.columns.iter().zip(&sm.keys[i]).map(|(c, v)| (c.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
                "n_profiles": sizes[i],
            }))
            .collect::<Vec<_>>());
        doc["multiplicity_note"] = json!(format!(
            "{} rules are applied to every cell within each of {} comparison stratum/strata ({} profiles in all) and to {} metric(s); with many tests some flags are expected by chance. No multiplicity adjustment is applied. A stratum below a tier's minimum profile count is reported as not screened for that tier, not pooled into another stratum.",
            rules.len(), sm.n_strata(), batch.metadata.profile_ids.len(), a.metrics.len()
        ));
        doc["comparison_note"] = json!("Cohort-relative checks (point fences, trajectory shape, parameter fences, cohort bias) are fitted within each stratum. Kinetic curvature uses a raw-scale threshold on each profile's own second difference, so it is dose/scale sensitive and grouping does not normalise it; leave-one-timepoint-out sensitivity is also within-profile. Counts: `observation.triggers` lists rule triggers (one per rule per cell); `observation_flagged_points` counts distinct flagged cells.");
        doc["observation"]["strata"] = json!(obs_strata.as_ref().map(|v| v
            .iter()
            .map(|st| json!({
                "stratum": sm.labels[st.stratum],
                "n_profiles": st.n_profiles,
                "max_occasion_cohort": st.max_occasion_cohort,
            }))
            .collect::<Vec<_>>()));
    }
    w.json("outliers.json", &doc, Sensitivity::SubjectLevel, "Diagnostic-only outlier screen (tiers 1-3, crossover deltas, LOTO and cohort-bias sensitivity). Never changes membership.")?;
    let mut summary = json!({
        "observation_flags": doc["observation"]["triggers"].as_array().map(|a| a.len()),
        "trajectory_flagged": doc["trajectory"]["flagged_profiles"].clone(),
        "metric_flagged": metric_json.iter().map(|m| json!({"metric": m["metric"], "profiles": m["flagged_profiles"]})).collect::<Vec<_>>(),
        "membership_changed": false,
    });
    if let Some(sm) = &strata {
        summary["group_by"] = json!(o.group_by);
        summary["comparison_strata"] = json!(sm.labels);
        // `observation_flags` counts rule triggers; this counts distinct flagged cells.
        summary["observation_flagged_points"] = json!(obs.flags_per_profile.iter().sum::<usize>());
    }
    Ok(summary)
}

/// Label of a run from its plan.
pub fn label_of(plan: &PlanRecord) -> &'static str {
    match plan.request.purpose {
        PlanPurpose::Exploratory => "exploratory",
        PlanPurpose::Primary => "primary",
        PlanPurpose::Sensitivity => "sensitivity",
    }
}

/// Persist a run record atomically.
pub fn save(dir: &Path, record: &RunRecord) -> AppResult<()> {
    write_json(&dir.join("run.json"), record)
}
