//! Tests on the real, embedded corpus.

use std::path::PathBuf;

use opnca_evidence::*;

fn be_oral_ir(route: &str) -> Context {
    Context {
        purpose: Some("bioequivalence".into()),
        dosage_form: Some("oral_immediate_release".into()),
        route: Some(route.into()),
        population: Some("human".into()),
        design: Some("crossover".into()),
        jurisdiction: Some("ich".into()),
        ..Default::default()
    }
}

const M13A_OUTLIER_QUERY: &str =
    "Can extreme values or outliers be removed from the bioequivalence analysis?";

#[test]
fn embedded_corpus_loads_and_matches_the_source_tree() {
    let embedded = Corpus::embedded().unwrap();
    let on_disk = Corpus::from_dir(SOURCE_CORPUS_DIR).unwrap();
    assert_eq!(embedded.files(), on_disk.files());
    assert_eq!(embedded.current_digest(), on_disk.current_digest());
    assert!(embedded.claims().count() >= 50);
    for bundle in embedded.bundles().keys() {
        let v = embedded.verify_bundle(bundle).unwrap();
        assert!(v.manifest_digest_valid, "{bundle}");
    }
}

#[test]
fn every_claim_validates_and_facts_are_mechanical() {
    let corpus = Corpus::embedded().unwrap();
    let facts = corpus.implementation_facts();
    assert!(facts.len() >= 25);
    for fact in facts {
        assert!(fact.implementation_check.is_some(), "{}", fact.id);
        assert_eq!(
            fact.material,
            Some(Material::ImplementedTested),
            "{}",
            fact.id
        );
        assert_eq!(fact.source.id, REPOSITORY_SOURCE_ID, "{}", fact.id);
        assert_eq!(
            fact.review.state,
            ReviewState::VerifiedByTest,
            "{}",
            fact.id
        );
        assert!(
            !fact.settings.is_empty()
                || matches!(
                    fact.implementation_check,
                    Some(
                        ImplementationCheck::MetricSupported { .. }
                            | ImplementationCheck::DocumentedLimit { .. }
                    )
                ),
            "{}",
            fact.id
        );
        // Locator convention: section is a workspace-relative file that exists.
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(&fact.source.section);
        assert!(path.is_file(), "{}: {}", fact.id, fact.source.section);
    }
    // The regulatory drafts await human review and stay proposed.
    for claim in corpus.claims() {
        if claim.claim_type == ClaimType::RegulatoryGuidance {
            assert_eq!(claim.review.state, ReviewState::Proposed, "{}", claim.id);
            assert!(claim.source.excerpt.is_empty(), "{}", claim.id);
        }
    }
}

#[test]
fn m13a_extreme_values_supported_only_when_unreviewed_requested() {
    let corpus = Corpus::embedded().unwrap();
    let mut req = SearchRequest::new(M13A_OUTLIER_QUERY, be_oral_ir("extravascular"));
    req.include_unreviewed = true;
    let r = corpus.search(&req);
    assert_eq!(r.outcome, Outcome::Supported);
    let hit = r
        .hits
        .iter()
        .find(|h| h.claim_id == "ich-m13a.2-2-1-1.extreme-values")
        .expect("cites the M13A extreme-values claim");
    assert_eq!(hit.applicability, ApplicabilityStatus::Applicable);
    assert_eq!(hit.review_state, ReviewState::Proposed);
    assert_eq!(hit.source_id, "ich-m13a-2024");
    assert_eq!(hit.locator.section, "2.2.1.1");
    assert!(r.notes.iter().any(|n| n.contains("UNREVIEWED")));

    req.include_unreviewed = false;
    let r = corpus.search(&req);
    assert!(
        r.hits
            .iter()
            .all(|h| h.claim_type != ClaimType::RegulatoryGuidance),
        "{:?}",
        r.hits
    );
    assert_ne!(r.outcome, Outcome::Supported);
}

#[test]
fn iv_bolus_be_question_is_out_of_scope() {
    let corpus = Corpus::embedded().unwrap();
    let mut req = SearchRequest::new(M13A_OUTLIER_QUERY, be_oral_ir("iv_bolus"));
    req.include_unreviewed = true;
    let r = corpus.search(&req);
    assert_eq!(r.outcome, Outcome::OutOfScope);
    assert!(r
        .hits
        .iter()
        .filter(|h| h.claim_id.starts_with("ich-m13a"))
        .all(|h| h.out_of_scope.contains(&"route".to_string())));
}

#[test]
fn m13a_question_without_context_asks_for_it() {
    let corpus = Corpus::embedded().unwrap();
    let mut req = SearchRequest::new(M13A_OUTLIER_QUERY, Context::default());
    req.include_unreviewed = true;
    let r = corpus.search(&req);
    assert_eq!(r.outcome, Outcome::ContextNeeded);
    for dim in [
        "purpose",
        "dosage_form",
        "route",
        "population",
        "jurisdiction",
    ] {
        assert!(r.missing_context.contains(&dim.to_string()), "{dim}");
    }
}

#[test]
fn settings_map_to_claims() {
    let corpus = Corpus::embedded().unwrap();
    let ids: Vec<&str> = corpus
        .claims_for_setting("blq.terminal")
        .iter()
        .map(|c| c.id.as_str())
        .collect();
    assert!(ids.contains(&"ich-m13a.2-2-2-2.blq-handling"));
    assert!(ids.contains(&"opnca.default.blq-terminal"));
    assert!(ids.contains(&"opnca.values.blq-terminal"));
    assert!(corpus
        .claims_for_setting("terminal.adjusted_r2_tolerance")
        .iter()
        .any(|c| c.id == "opnca.default.terminal-adjusted-r2-tolerance"));
}

#[test]
fn implementation_defaults_are_served_without_unreviewed_claims() {
    let corpus = Corpus::embedded().unwrap();
    let r = corpus.search(&SearchRequest::new(
        "default AUC integration method",
        Context::default(),
    ));
    assert_eq!(r.outcome, Outcome::Supported);
    assert_eq!(r.hits[0].claim_id, "opnca.default.integration-method");
    assert!(r.notes.iter().any(|n| n.contains("implementation facts")));
}

#[test]
fn get_returns_source_records_and_rejects_fabricated_ids() {
    let corpus = Corpus::embedded().unwrap();
    let views = corpus
        .get(&["ich-m13a.2-2-1-1.extreme-values".into()])
        .unwrap();
    assert_eq!(views[0].source.sha256.len(), 64);
    assert!(views[0].url.starts_with("https://database.ich.org/"));
    assert_eq!(views[0].locator.page, "10 (pdf p.14)");
    assert!(!views[0].served_by_default);
    assert!(matches!(
        corpus.get(&["ich-m13a.9-9-9.invented".into()]),
        Err(EvidenceError::UnknownClaim(_))
    ));
}
