//! Deterministic R and ggplot2 code generation (stub; implemented in rcode.rs proper).

use crate::build_info::BuildInfo;
use crate::dataset::DatasetRecord;
use crate::plan::PlanRecord;
use crate::review::Signoff;

/// R script reproducing a run.
pub fn script(_plan: &PlanRecord, _dataset: &DatasetRecord) -> Result<String, String> {
    Err("R script generation is not implemented yet".into())
}

/// Deterministic methods text.
pub fn methods_markdown(
    plan: &PlanRecord,
    _dataset: &DatasetRecord,
    _signoff: &Signoff,
    _build: &BuildInfo,
) -> String {
    format!("# Methods\n\nPlan {}\n", plan.id)
}
