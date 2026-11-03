//! Deterministic R and ggplot2 code generation.
//!
//! Everything here is a fixed template filled from typed records (the frozen plan, the
//! dataset record, the run's artifacts by name). No language model writes or edits any
//! of it at run time, and the same inputs always give byte-identical code.
//!
//! - [`script`]: an R script that reproduces a run with the opnca R package from the
//!   run's `data.csv`, with every resolved setting written explicitly, and checks the
//!   result against the run's own artifacts (`plan_hash`, `input_hash` and values for
//!   `calculate`; summaries for bioequivalence; flags for outlier screening).
//! - [`methods_markdown`]: a deterministic methods document.
//! - [`ggplot`]: ggplot2 plotting recipes over run artifacts ([`Recipe`]).
//! - [`r_api`]: a curated catalogue of the R package's analysis functions
//!   (`rcode/r_api.json`), checked against the R sources and the installed package by
//!   a drift test.

use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod api;
mod ggplot;
mod methods;
mod script;

pub use api::{r_api, R_API_JSON};
pub use ggplot::{ggplot, Recipe, RecipeCode, RecipeOptions};
pub use methods::methods_markdown;
pub use script::script;

/// The provenance hashes a reproduced `calculate` run must report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExpectedHashes {
    /// `plan_hash` of the run's result rows (identical for every row of a run).
    pub plan_hash: String,
    /// `input_hash` of the first result row. A run split into several memory chunks
    /// has one `input_hash` per chunk; the script then also compares every row's
    /// `input_hash` with `results.csv`, so later chunks are checked too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_hash: Option<String>,
}

/// The first row's `plan_hash` / `input_hash` of an opnca results CSV, if it has rows
/// and a non-empty `plan_hash`.
pub fn expected_hashes_from_results_csv(path: &Path) -> Option<ExpectedHashes> {
    let mut reader = csv::Reader::from_path(path).ok()?;
    let header = reader.headers().ok()?.clone();
    let plan = header.iter().position(|h| h == "plan_hash")?;
    let input = header.iter().position(|h| h == "input_hash");
    let row = reader.records().next()?.ok()?;
    let plan_hash = row.get(plan)?.to_string();
    if plan_hash.is_empty() {
        return None;
    }
    let input_hash = input
        .and_then(|i| row.get(i))
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some(ExpectedHashes {
        plan_hash,
        input_hash,
    })
}

// ---------------------------------------------------------------------------------------
// R literal helpers (shared by the templates).
// ---------------------------------------------------------------------------------------

/// A double-quoted R string literal.
pub(crate) fn r_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// An R double literal that parses back to exactly `x` (shortest round-trip digits).
pub(crate) fn r_num(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        if x > 0.0 { "Inf" } else { "-Inf" }.into()
    } else {
        // `{:?}` is the shortest representation that round-trips, using an exponent
        // for very large or small magnitudes; both forms are valid R numerals.
        format!("{x:?}")
    }
}

/// An R integer literal (`3L`). R integers are 32-bit.
pub(crate) fn r_int(n: u64, what: &str) -> Result<String, String> {
    if n > i32::MAX as u64 {
        return Err(format!(
            "{what} = {n} does not fit an R integer (at most {})",
            i32::MAX
        ));
    }
    Ok(format!("{n}L"))
}

pub(crate) fn r_bool(b: bool) -> &'static str {
    if b {
        "TRUE"
    } else {
        "FALSE"
    }
}

/// `c("a", "b")` (or `character(0)`).
pub(crate) fn r_chr_vec<S: AsRef<str>>(items: &[S]) -> String {
    if items.is_empty() {
        return "character(0)".into();
    }
    format!(
        "c({})",
        items
            .iter()
            .map(|s| r_str(s.as_ref()))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Prefix every line of `text` with `# ` (an R comment block).
pub(crate) fn r_comment(text: &str) -> String {
    text.lines()
        .map(|l| {
            if l.is_empty() {
                "#".to_string()
            } else {
                format!("# {}", l.replace(['\r'], ""))
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod e2e;
