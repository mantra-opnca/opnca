//! The evidence corpus as seen by plans and the MCP adapter.
//!
//! The corpus itself lives in `opnca-evidence` (no engine dependencies). This module
//! builds the per-setting claim index that plans record, and mechanically verifies the
//! `implementation_fact` claims against the real code: a claim in state
//! `verified_by_test` is only allowed because the test in this module executes its
//! `implementation_check` and fails the build when the code no longer matches.

use std::collections::BTreeMap;
use std::path::Path;

pub use opnca_evidence::{Corpus, ImplementationCheck};
use serde_json::Value;

use crate::error::{AppError, AppResult, ErrorCode, Stage};
use crate::plan::EvidenceIndex;
use crate::resolve::{resolve, Layer, LayerKind, ResolveInput};
use crate::settings::{self, Kind};

/// Load the embedded corpus, plus the workspace's private study claims when present.
pub fn load(private_dir: Option<&Path>) -> AppResult<Corpus> {
    let corpus = Corpus::embedded()
        .map_err(|e| AppError::new(ErrorCode::Internal, Stage::Evidence, e.to_string()))?;
    match private_dir {
        Some(dir) if dir.join("claims").is_dir() => corpus
            .with_private_dir(dir)
            .map_err(|e| AppError::new(ErrorCode::InvalidInput, Stage::Evidence, e.to_string())),
        _ => Ok(corpus),
    }
}

/// Claim ids per setting key for plans, and the corpus digest. Only claims served by
/// default (reviewed, published, verified by test) are indexed.
pub fn index(corpus: &Corpus) -> EvidenceIndex {
    let mut by_setting: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for spec in settings::REGISTRY {
        let ids: Vec<String> = corpus
            .claims_for_setting(spec.key)
            .into_iter()
            .filter(|c| {
                matches!(
                    c.review.state,
                    opnca_evidence::ReviewState::VerifiedByTest
                        | opnca_evidence::ReviewState::Reviewed
                        | opnca_evidence::ReviewState::Published
                )
            })
            .map(|c| c.id.clone())
            .collect();
        if !ids.is_empty() {
            by_setting.insert(spec.key.to_string(), ids);
        }
    }
    EvidenceIndex {
        digest: corpus.current_digest(),
        by_setting,
    }
}

fn num_eq(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) if a.is_number() && b.is_number() => x == y,
        _ => a == b,
    }
}

/// Execute one implementation check against the code. `workspace_root` resolves
/// `documented_limit` paths (the source repository root).
pub fn run_check(check: &ImplementationCheck, workspace_root: &Path) -> Result<(), String> {
    match check {
        ImplementationCheck::SettingDefault { key, value } => {
            let spec = settings::spec(key).ok_or(format!("unknown setting {key}"))?;
            let d = (spec.default)();
            if num_eq(&d, value) {
                Ok(())
            } else {
                Err(format!("{key}: default is {d}, claim says {value}"))
            }
        }
        ImplementationCheck::SettingValues { key, values } => {
            let spec = settings::spec(key).ok_or(format!("unknown setting {key}"))?;
            let Kind::Enum { values: actual, .. } = spec.kind else {
                return Err(format!("{key} is not an enumerated setting"));
            };
            let mut a: Vec<&str> = actual.to_vec();
            a.sort_unstable();
            let mut e: Vec<&str> = values.iter().map(String::as_str).collect();
            e.sort_unstable();
            if a == e {
                Ok(())
            } else {
                Err(format!("{key}: values {a:?}, claim says {e:?}"))
            }
        }
        ImplementationCheck::MetricSupported { metric, supported } => {
            let m = opnca_io::metric_id::parse(metric).ok_or(format!("unknown metric {metric}"))?;
            if opnca_io::metric_id::is_supported(m) == *supported {
                Ok(())
            } else {
                Err(format!("{metric}: support is {}", !supported))
            }
        }
        ImplementationCheck::CombinationRejected {
            settings: s,
            error_code,
        } => {
            let mut layer = Layer::new(LayerKind::Request, "evidence check");
            for (k, v) in s {
                layer.set(k, v.clone());
            }
            match resolve(&ResolveInput {
                metrics: vec!["cmax".into()],
                request: Some(layer),
                ..Default::default()
            }) {
                Ok(_) => Err("the combination is accepted".into()),
                Err(e) if e.code.as_str() == error_code => Ok(()),
                Err(e) => Err(format!(
                    "rejected with {} ({}), claim says {error_code}",
                    e.code.as_str(),
                    e.message
                )),
            }
        }
        ImplementationCheck::DocumentedLimit { path, needle } => {
            let text = std::fs::read_to_string(workspace_root.join(path))
                .map_err(|e| format!("{path}: {e}"))?;
            if text.contains(needle.as_str()) {
                Ok(())
            } else {
                Err(format!("{path} no longer contains {needle:?}"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every `verified_by_test` claim is checked against the code here; this test is
    /// what entitles those claims to that review state.
    #[test]
    fn implementation_facts_hold_against_the_code() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let corpus = load(None).unwrap();
        let facts = corpus.implementation_facts();
        assert!(facts.len() >= 20);
        let mut failures = Vec::new();
        for c in &facts {
            let check = c
                .implementation_check
                .as_ref()
                .expect("facts carry a check");
            if let Err(e) = run_check(check, &root) {
                failures.push(format!("{}: {e}", c.id));
            }
        }
        for c in corpus.claims() {
            for k in &c.settings {
                if settings::spec(k).is_none() {
                    failures.push(format!("{} maps unknown setting {k}", c.id));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn index_contains_only_served_claims() {
        let corpus = load(None).unwrap();
        let idx = index(&corpus);
        assert_eq!(idx.digest, corpus.current_digest());
        for ids in idx.by_setting.values() {
            for id in ids {
                let claim = corpus.claim(id).expect("indexed ids exist");
                assert!(
                    claim.review.state.served_by_default(),
                    "claim {id} indexed in state {:?}",
                    claim.review.state
                );
            }
        }
        assert!(idx
            .by_setting
            .contains_key("terminal.adjusted_r2_tolerance"));
    }
}
