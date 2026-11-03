//! Prompts: optional, user-selectable workflow guides. The server enforces every check
//! itself; prompts only help discovery.

use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{PromptMessage, Role};
use rmcp::{prompt, prompt_router};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::server::OpncaServer;

/// Arguments naming a file.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct FileArg {
    /// CSV path inside the workspace.
    pub path: String,
}

/// Arguments naming a plan.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PlanArg {
    /// Plan handle.
    pub plan: String,
}

/// Arguments naming a run.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct RunArg {
    /// Run handle.
    pub run: String,
}

fn user(text: String) -> Vec<PromptMessage> {
    vec![PromptMessage::new_text(Role::User, text)]
}

#[allow(missing_docs)]
#[prompt_router(vis = "pub(crate)")]
impl OpncaServer {
    /// Prepare a concentration-time CSV for NCA with opnca.
    #[prompt(name = "prepare_nca")]
    async fn prepare_nca(&self, Parameters(a): Parameters<FileArg>) -> Vec<PromptMessage> {
        user(format!(
            "Prepare {} for noncompartmental analysis with opnca.\n\
             1. Ask me for the analysis purpose, study design, population, analyte/matrix, route, dose, dosing interval and units if they are not stated in the file; do not guess units from values.\n\
             2. Call import_dataset, then inspect_dataset with a mapping (composite identity: subject plus period/analyte/occasion when present; declared units). Declare grouping columns the user names (cohort, arm, dose, ...) in mapping.groups; never derive a group from the profile id or subject code.\n\
             3. Resolve every error issue with explicit transforms in prepare_dataset preview = true, explain each change to me, then prepare with preview = false.\n\
             4. Summarise the lineage (changes, exclusions with reasons and authorities) before planning.",
            a.path
        ))
    }

    /// Review a plan before running it.
    #[prompt(name = "review_plan")]
    async fn review_plan(&self, Parameters(a): Parameters<PlanArg>) -> Vec<PromptMessage> {
        user(format!(
            "Review plan {} with me. Read it (opnca://plans/{}), list every setting whose origin is not default with its consequence (explain_setting), the unresolved questions, the evidence claims mapped to settings (get_evidence; say which are implementation facts and which are reviewed guidance), and whether review is required. Do not mark anything approved: if review is required, call request_review and tell me the `opnca review approve` command to run myself.",
            a.plan, a.plan
        ))
    }

    /// Review a run's diagnostics.
    #[prompt(name = "review_diagnostics")]
    async fn review_diagnostics(&self, Parameters(a): Parameters<RunArg>) -> Vec<PromptMessage> {
        user(format!(
            "Review the diagnostics of run {}: get_output kind = warnings, terminal and results with statuses. For each profile without a terminal fit, with high extrapolation or with Cmax at the first sample, say what it means for which metrics. Report values only as the server returned them, with status, flags and estimand. Suggest ggplot recipes (r_code) that would help me inspect them. Do not propose excluding data; if I decide to, use create_branch with my documented reason and authority.",
            a.run
        ))
    }

    /// Report a completed run.
    #[prompt(name = "report_run")]
    async fn report_run(&self, Parameters(a): Parameters<RunArg>) -> Vec<PromptMessage> {
        user(format!(
            "Write a factual report of run {}: start from its methods.md artifact and the result rows, keep estimands separate (for grouped results use get_output kind groups and report each group's profile and status counts; never pool estimands or statuses across rows), state signoff status exactly as recorded, list sensitivity branches as sensitivity analyses, cite evidence by claim id only, and end with export_run and verify_run results. Do not add clinical or regulatory conclusions that the server did not return.",
            a.run
        ))
    }

    /// Build an R analysis script and plots for a run.
    #[prompt(name = "r_analysis_script")]
    async fn r_analysis_script(&self, Parameters(a): Parameters<RunArg>) -> Vec<PromptMessage> {
        user(format!(
            "Give me R code for run {}: call r_code kind = script for the reproducing opnca R script (it checks plan_hash and values), then r_code kind = ggplot for the recipes that apply (conc_time, terminal_fit, metric_distribution, and for BE/outliers/scenarios the matching ones). Explain what each plot shows and what it does not prove, and how to run the script in the run's artifacts directory.",
            a.run
        ))
    }
}
