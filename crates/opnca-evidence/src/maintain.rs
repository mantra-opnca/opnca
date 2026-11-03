//! Maintainer operations on a corpus directory: recording review decisions and
//! publishing immutable bundles with a semantic diff.
//!
//! These are library functions. The CLI (`opnca evidence review|publish|verify`) wires
//! them up and is responsible for requiring an interactive terminal for reviews.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::corpus::{valid_date, BundleManifest, Corpus};
use crate::error::{EvidenceError, Result};
use crate::model::{ClaimType, ReviewEvent, ReviewState};

/// A review decision for one claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReviewDecision {
    /// `reviewed`, `withdrawn` or `superseded`.
    pub state: ReviewState,
    /// Named reviewer.
    pub reviewer: String,
    /// Decision date (`YYYY-MM-DD`).
    pub date: String,
    /// Free-text note recorded in the history.
    #[serde(default)]
    pub note: String,
}

/// A revision change recorded in a [`SemanticDiff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RevisedClaim {
    /// Claim id.
    pub id: String,
    /// Revision in the previous bundle.
    pub from_revision: u32,
    /// Revision now.
    pub to_revision: u32,
    /// Whether the statement text changed.
    pub statement_changed: bool,
}

/// A review-state change recorded in a [`SemanticDiff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StateChange {
    /// Claim id.
    pub id: String,
    /// State in the previous bundle.
    pub from: ReviewState,
    /// State now.
    pub to: ReviewState,
}

/// Claim-level difference between a new bundle and the previous one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticDiff {
    /// Previous bundle version, if any.
    pub from_version: Option<String>,
    /// New bundle version.
    pub to_version: String,
    /// Claims added.
    pub added: Vec<String>,
    /// Claims removed.
    pub removed: Vec<String>,
    /// Claims whose revision or statement changed.
    pub revised: Vec<RevisedClaim>,
    /// Claims whose review state changed.
    pub state_changed: Vec<StateChange>,
    /// Setting keys borne on by any added, removed, revised or state-changed claim
    /// (the presets and explanations to re-check).
    pub affected_settings: Vec<String>,
    /// Implementation-fact claims among the changes (their mechanical tests to re-run).
    pub affected_implementation_checks: Vec<String>,
}

fn valid_version(version: &str) -> bool {
    !version.is_empty()
        && !version.starts_with('.')
        && version.len() <= 64
        && version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Render a `[review]` table (and its history) as TOML text.
fn render_review(review: &crate::model::Review) -> String {
    let q = |s: &str| toml::Value::String(s.to_string()).to_string();
    let mut out = String::from("[review]\n");
    out.push_str(&format!("state = {}\n", q(review.state.as_str())));
    out.push_str(&format!("drafted_by = {}\n", q(&review.drafted_by)));
    out.push_str(&format!("drafted_at = {}\n", q(&review.drafted_at)));
    out.push_str(&format!("reviewer = {}\n", q(&review.reviewer)));
    out.push_str(&format!("reviewed_at = {}\n", q(&review.reviewed_at)));
    for event in &review.history {
        out.push_str("\n[[review.history]]\n");
        out.push_str(&format!("state = {}\n", q(event.state.as_str())));
        out.push_str(&format!("reviewer = {}\n", q(&event.reviewer)));
        out.push_str(&format!("date = {}\n", q(&event.date)));
        out.push_str(&format!("revision = {}\n", event.revision));
        out.push_str(&format!("note = {}\n", q(&event.note)));
    }
    out
}

/// Replace the `[review]` table and any `[[review.history]]` tables in `text`, keeping
/// every other line (including comments and key order) unchanged.
fn replace_review_section(text: &str, rendered: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().position(|l| l.trim() == "[review]")?;
    let mut end = start + 1;
    while end < lines.len() {
        let t = lines[end].trim();
        if t.starts_with('[') && t != "[[review.history]]" {
            break;
        }
        end += 1;
    }
    let mut out = String::new();
    for l in &lines[..start] {
        out.push_str(l);
        out.push('\n');
    }
    out.push_str(rendered);
    if end < lines.len() {
        out.push('\n');
        for l in &lines[end..] {
            out.push_str(l);
            out.push('\n');
        }
    }
    Some(out)
}

/// Record a review decision on `claim_id` in the corpus at `corpus_dir`.
///
/// Rewrites only the claim file's `[review]` table: sets `state`, `reviewer` and
/// `reviewed_at`, and appends a `[[review.history]]` entry with the reviewer, date,
/// claim revision and note. The rest of the file is preserved byte for byte. The whole
/// corpus is re-validated afterwards; on failure the original file is restored.
pub fn review_claim(corpus_dir: &Path, claim_id: &str, decision: ReviewDecision) -> Result<()> {
    if !matches!(
        decision.state,
        ReviewState::Reviewed | ReviewState::Withdrawn | ReviewState::Superseded
    ) {
        return Err(EvidenceError::InvalidArgument(format!(
            "a review decision must be reviewed, withdrawn or superseded (got {})",
            decision.state.as_str()
        )));
    }
    if decision.reviewer.trim().is_empty() {
        return Err(EvidenceError::InvalidArgument(
            "a review decision needs a named reviewer".into(),
        ));
    }
    if !valid_date(&decision.date) {
        return Err(EvidenceError::InvalidArgument(
            "the review date must be YYYY-MM-DD".into(),
        ));
    }
    let corpus = Corpus::from_dir(corpus_dir)?;
    let claim = corpus
        .claims
        .get(claim_id)
        .ok_or_else(|| EvidenceError::UnknownClaim(claim_id.to_string()))?;
    if decision.state == ReviewState::Reviewed
        && claim.claim_type == ClaimType::ImplementationFact
        && claim.implementation_check.is_none()
    {
        return Err(EvidenceError::InvalidArgument(format!(
            "{claim_id} is an implementation fact without an implementation_check"
        )));
    }
    let rel = corpus
        .claim_path(claim_id)
        .expect("every public claim has a path")
        .to_string();
    let path = corpus_dir.join(&rel);
    let original = fs::read_to_string(&path).map_err(|e| EvidenceError::io(&path, e))?;

    let mut review = claim.review.clone();
    review.state = decision.state;
    review.reviewer = decision.reviewer.trim().to_string();
    review.reviewed_at = decision.date.clone();
    review.history.push(ReviewEvent {
        state: decision.state,
        reviewer: review.reviewer.clone(),
        date: decision.date,
        revision: claim.revision,
        note: decision.note,
    });
    let updated = replace_review_section(&original, &render_review(&review)).ok_or_else(|| {
        EvidenceError::Parse {
            path: rel.clone(),
            message: "no [review] table header found".into(),
        }
    })?;
    // Keep the file's own line endings (a Windows checkout may use CRLF), so a review
    // changes only the [review] table.
    let updated = if original.contains("\r\n") {
        updated.replace("\r\n", "\n").replace('\n', "\r\n")
    } else {
        updated
    };
    fs::write(&path, &updated).map_err(|e| EvidenceError::io(&path, e))?;
    match Corpus::from_dir(corpus_dir) {
        Ok(c) if c.claims.get(claim_id).map(|c| &c.review) == Some(&review) => Ok(()),
        Ok(_) => {
            let _ = fs::write(&path, &original);
            Err(EvidenceError::Parse {
                path: rel,
                message: "rewritten review table did not round-trip".into(),
            })
        }
        Err(e) => {
            let _ = fs::write(&path, &original);
            Err(e)
        }
    }
}

/// Compute the semantic diff from `previous` (if any) to `current`.
pub fn semantic_diff(previous: Option<&BundleManifest>, current: &BundleManifest) -> SemanticDiff {
    let empty = Default::default();
    let prev = previous.map_or(&empty, |p| &p.claim_states);
    let cur = &current.claim_states;
    let added: Vec<String> = cur
        .keys()
        .filter(|k| !prev.contains_key(*k))
        .cloned()
        .collect();
    let removed: Vec<String> = prev
        .keys()
        .filter(|k| !cur.contains_key(*k))
        .cloned()
        .collect();
    let mut revised = Vec::new();
    let mut state_changed = Vec::new();
    for (id, now) in cur {
        let Some(before) = prev.get(id) else { continue };
        let statement_changed = before.statement_sha256 != now.statement_sha256;
        if before.revision != now.revision || statement_changed {
            revised.push(RevisedClaim {
                id: id.clone(),
                from_revision: before.revision,
                to_revision: now.revision,
                statement_changed,
            });
        }
        if before.state != now.state {
            state_changed.push(StateChange {
                id: id.clone(),
                from: before.state,
                to: now.state,
            });
        }
    }
    let changed: BTreeSet<&String> = added
        .iter()
        .chain(&removed)
        .chain(revised.iter().map(|r| &r.id))
        .chain(state_changed.iter().map(|s| &s.id))
        .collect();
    let mut affected_settings = BTreeSet::new();
    let mut affected_checks = BTreeSet::new();
    for id in changed {
        for state in [prev.get(id), cur.get(id)].into_iter().flatten() {
            affected_settings.extend(state.settings.iter().cloned());
            if state.claim_type == ClaimType::ImplementationFact {
                affected_checks.insert(id.clone());
            }
        }
    }
    SemanticDiff {
        from_version: previous.map(|p| p.version.clone()),
        to_version: current.version.clone(),
        added,
        removed,
        revised,
        state_changed,
        affected_settings: affected_settings.into_iter().collect(),
        affected_implementation_checks: affected_checks.into_iter().collect(),
    }
}

/// Publish the corpus at `corpus_dir` as bundle `version` dated `date`.
///
/// Refuses if `bundles/<version>.json` exists (published bundles are immutable). Writes
/// the manifest and `bundles/<version>.diff.json` (the semantic diff against the latest
/// previous bundle by `created`, then version). Private namespaces are never included.
pub fn publish_bundle(
    corpus_dir: &Path,
    version: &str,
    date: &str,
) -> Result<(BundleManifest, SemanticDiff)> {
    if !valid_version(version) {
        return Err(EvidenceError::InvalidArgument(format!(
            "invalid bundle version {version:?} (use letters, digits, '.', '_' or '-')"
        )));
    }
    if !valid_date(date) {
        return Err(EvidenceError::InvalidArgument(
            "the bundle date must be YYYY-MM-DD".into(),
        ));
    }
    let bundles_dir = corpus_dir.join("bundles");
    let manifest_path = bundles_dir.join(format!("{version}.json"));
    let diff_path = bundles_dir.join(format!("{version}.diff.json"));
    if manifest_path.exists() || diff_path.exists() {
        return Err(EvidenceError::BundleExists(version.to_string()));
    }
    let corpus = Corpus::from_dir(corpus_dir)?;
    let manifest = corpus.manifest(version, date);
    let diff = semantic_diff(corpus.latest_bundle(), &manifest);
    fs::create_dir_all(&bundles_dir).map_err(|e| EvidenceError::io(&bundles_dir, e))?;
    let write_new = |path: &Path, value: String| -> Result<()> {
        use std::io::Write;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    EvidenceError::BundleExists(version.to_string())
                } else {
                    EvidenceError::io(path, e)
                }
            })?;
        f.write_all(value.as_bytes())
            .map_err(|e| EvidenceError::io(path, e))
    };
    write_new(&manifest_path, pretty(&manifest))?;
    write_new(&diff_path, pretty(&diff))?;
    Ok((manifest, diff))
}

fn pretty<T: Serialize>(value: &T) -> String {
    serde_json::to_string_pretty(value).expect("bundle types serialize") + "\n"
}
