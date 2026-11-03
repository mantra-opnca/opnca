//! Golden outcome tests over the small fixture corpus in `tests/fixtures/basic`.

use std::path::PathBuf;

use opnca_evidence::*;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn corpus() -> Corpus {
    Corpus::from_dir(fixture("basic")).expect("fixture corpus is valid")
}

fn be_context() -> Context {
    Context {
        purpose: Some("bioequivalence".into()),
        dosage_form: Some("oral_immediate_release".into()),
        route: Some("extravascular".into()),
        population: Some("human".into()),
        jurisdiction: Some("ich".into()),
        ..Default::default()
    }
}

fn search(corpus: &Corpus, query: &str, context: Context) -> SearchResponse {
    corpus.search(&SearchRequest::new(query, context))
}

const OUTLIER_QUERY: &str = "Can extreme values or outliers be removed?";

#[test]
fn supported_with_full_context() {
    let r = search(&corpus(), OUTLIER_QUERY, be_context());
    assert_eq!(r.outcome, Outcome::Supported);
    let top = &r.hits[0];
    assert_eq!(top.claim_id, "be.outliers");
    assert_eq!(top.applicability, ApplicabilityStatus::Applicable);
    assert_eq!(top.review_state, ReviewState::Reviewed);
    assert_eq!(top.source_id, "guide-final");
    assert_eq!(top.locator.section, "2.1");
    assert_eq!(top.url, "https://example.invalid/guide-final");
    assert!(r.conflicts.is_empty());
    assert_eq!(r.corpus_digest, corpus().current_digest());
}

#[test]
fn missing_purpose_is_context_needed_not_a_wildcard() {
    let mut ctx = be_context();
    ctx.purpose = None;
    let r = search(&corpus(), OUTLIER_QUERY, ctx);
    assert_eq!(r.outcome, Outcome::ContextNeeded);
    assert_eq!(r.missing_context, vec!["purpose".to_string()]);
    let hit = r.hits.iter().find(|h| h.claim_id == "be.outliers").unwrap();
    assert_eq!(hit.applicability, ApplicabilityStatus::NeedsContext);
    assert_eq!(hit.missing_context, vec!["purpose".to_string()]);
}

#[test]
fn empty_context_lists_every_restricted_dimension_in_order() {
    let r = search(&corpus(), OUTLIER_QUERY, Context::default());
    assert_eq!(r.outcome, Outcome::ContextNeeded);
    assert_eq!(
        r.missing_context,
        [
            "purpose",
            "dosage_form",
            "route",
            "population",
            "jurisdiction"
        ]
    );
}

#[test]
fn iv_nonclinical_and_modified_release_are_out_of_scope() {
    type Tweak = fn(&mut Context);
    let cases: [(&str, Tweak); 3] = [
        ("route", |c| c.route = Some("iv_bolus".into())),
        ("population", |c| c.population = Some("nonclinical".into())),
        ("dosage_form", |c| {
            c.dosage_form = Some("oral modified-release".into())
        }),
    ];
    for (dim, change) in cases {
        let mut ctx = be_context();
        change(&mut ctx);
        let r = search(&corpus(), OUTLIER_QUERY, ctx);
        assert_eq!(r.outcome, Outcome::OutOfScope, "{dim}");
        let hit = r.hits.iter().find(|h| h.claim_id == "be.outliers").unwrap();
        assert_eq!(hit.applicability, ApplicabilityStatus::OutOfScope);
        assert_eq!(hit.out_of_scope, vec![dim.to_string()]);
    }
}

#[test]
fn unknown_jurisdiction_is_out_of_scope_with_a_note() {
    let mut ctx = be_context();
    ctx.jurisdiction = Some("jp".into());
    let r = search(&corpus(), OUTLIER_QUERY, ctx);
    assert_eq!(r.outcome, Outcome::OutOfScope);
    assert!(r
        .notes
        .iter()
        .any(|n| n.contains("jurisdiction") && n.contains("not used by any claim")));
}

#[test]
fn context_values_are_normalised() {
    let mut ctx = be_context();
    ctx.dosage_form = Some("Oral-Immediate Release".into());
    let r = search(&corpus(), OUTLIER_QUERY, ctx);
    assert_eq!(r.outcome, Outcome::Supported);
}

#[test]
fn superseded_source_is_stale_review() {
    let r = search(
        &corpus(),
        "sampling schedule terminal half-lives",
        be_context(),
    );
    assert_eq!(r.outcome, Outcome::StaleReview);
    let hit = r
        .hits
        .iter()
        .find(|h| h.claim_id == "old.sampling")
        .unwrap();
    assert!(hit.stale_reason.as_deref().unwrap().contains("superseded"));
}

#[test]
fn withdrawn_source_is_stale_review() {
    let r = search(&corpus(), "reanalysis of study samples", be_context());
    assert_eq!(r.outcome, Outcome::StaleReview);
    assert!(r.hits[0]
        .stale_reason
        .as_deref()
        .unwrap()
        .contains("withdrawn"));
}

#[test]
fn superseded_claim_is_stale_review() {
    let r = search(&corpus(), "metabolite data", be_context());
    assert_eq!(r.outcome, Outcome::StaleReview);
    assert_eq!(r.hits[0].claim_id, "retired.metabolite");
    assert_eq!(r.hits[0].review_state, ReviewState::Superseded);
}

#[test]
fn conflicting_applicable_claims_are_a_conflict() {
    let r = search(&corpus(), "truncated partial AUC", be_context());
    assert_eq!(r.outcome, Outcome::Conflict);
    assert_eq!(
        r.conflicts,
        vec![("conflict.a".to_string(), "conflict.b".to_string())]
    );
    // Without the purpose neither applies: context first, no conflict asserted.
    let r = search(&corpus(), "truncated partial AUC", Context::default());
    assert_eq!(r.outcome, Outcome::ContextNeeded);
    assert!(r.conflicts.is_empty());
}

#[test]
fn draft_source_is_served_but_labelled() {
    let r = search(&corpus(), "washout period", be_context());
    assert_eq!(r.outcome, Outcome::Supported);
    assert_eq!(r.hits[0].claim_id, "draft.washout");
    assert_eq!(r.hits[0].source_status, SourceStatus::Draft);
    assert!(r
        .notes
        .iter()
        .any(|n| n.contains("draft") && n.contains("draft.washout")));
}

#[test]
fn proposed_claims_are_excluded_by_default_and_labelled_when_included() {
    let corpus = corpus();
    let query = "BLQ samples below the LLOQ";
    let r = search(&corpus, query, be_context());
    assert_eq!(r.outcome, Outcome::NoSupportedAnswer);
    assert!(r.hits.iter().all(|h| h.claim_id != "be.blq"));
    assert!(r.notes.iter().any(|n| n.contains("proposed")));

    let mut req = SearchRequest::new(query, be_context());
    req.include_unreviewed = true;
    let r = corpus.search(&req);
    assert_eq!(r.outcome, Outcome::Supported);
    assert_eq!(r.hits[0].claim_id, "be.blq");
    assert_eq!(r.hits[0].review_state, ReviewState::Proposed);
    assert!(r.notes.iter().any(|n| n.contains("UNREVIEWED")));
}

#[test]
fn implementation_fact_support_is_labelled() {
    let r = search(
        &corpus(),
        "adjusted R-squared tolerance default",
        Context::default(),
    );
    assert_eq!(r.outcome, Outcome::Supported);
    assert_eq!(r.hits[0].claim_id, "impl.tolerance");
    assert_eq!(r.hits[0].claim_type, ClaimType::ImplementationFact);
    assert!(r.notes.iter().any(|n| n.contains("implementation facts")));
}

#[test]
fn unrelated_or_empty_queries_have_no_supported_answer() {
    let corpus = corpus();
    for q in ["zebra giraffe", "", "what should we do?"] {
        let r = search(&corpus, q, be_context());
        assert_eq!(r.outcome, Outcome::NoSupportedAnswer, "{q:?}");
        assert!(r.hits.is_empty(), "{q:?}");
    }
}

#[test]
fn unknown_id_fails_and_known_ids_return_source_and_locator() {
    let corpus = corpus();
    let err = corpus
        .get(&["be.outliers".into(), "made.up".into()])
        .unwrap_err();
    assert!(matches!(err, EvidenceError::UnknownClaim(id) if id == "made.up"));

    let views = corpus
        .get(&["be.outliers".into(), "be.blq".into()])
        .unwrap();
    assert_eq!(views[0].source.id, "guide-final");
    assert_eq!(views[0].url, "https://example.invalid/guide-final");
    assert_eq!(views[0].locator.paragraph, "1");
    assert!(views[0].served_by_default);
    assert!(
        !views[1].served_by_default,
        "proposed claims are not served by default"
    );
    let stale = corpus.get(&["old.sampling".into()]).unwrap();
    assert!(!stale[0].served_by_default);
    assert!(stale[0].stale_reason.is_some());
}

#[test]
fn private_namespace_is_isolated() {
    let public = corpus();
    let digest = public.current_digest();
    let corpus = public.with_private_dir(fixture("private")).unwrap();
    assert_eq!(
        corpus.current_digest(),
        digest,
        "private files never change the digest"
    );
    assert!(corpus.files().keys().all(|p| !p.contains("study")));

    let query = "emesis exclusion analysis population";
    let r = search(&corpus, query, be_context());
    assert!(r.hits.iter().all(|h| !h.private));
    assert_eq!(r.outcome, Outcome::NoSupportedAnswer);

    let mut req = SearchRequest::new(query, be_context());
    req.include_private = true;
    let r = corpus.search(&req);
    assert_eq!(r.outcome, Outcome::Supported);
    assert_eq!(r.hits[0].claim_id, "study:exclusions");
    assert!(r.hits[0].private);

    let views = corpus.get(&["study:exclusions".into()]).unwrap();
    assert!(views[0].private);
    // Without the private directory the id is unknown.
    assert!(public_corpus_get_fails());
}

fn public_corpus_get_fails() -> bool {
    corpus().get(&["study:exclusions".into()]).is_err()
}

#[test]
fn private_claims_must_be_namespaced_study_protocols() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("claims")).unwrap();
    std::fs::write(
        dir.path().join("claims/bad.toml"),
        r#"id = "not-namespaced"
revision = 1
type = "regulatory_guidance"
strength = "recommendation"
statement = "x"
[source]
id = "guide-final"
section = "1"
[review]
state = "reviewed"
reviewer = "r"
reviewed_at = "2026-11-02"
"#,
    )
    .unwrap();
    let err = corpus().with_private_dir(dir.path()).unwrap_err();
    let text = err.to_string();
    assert!(text.contains("must start with \"study:\""), "{text}");
    assert!(text.contains("study_protocol"), "{text}");
}

#[test]
fn search_is_deterministic_and_ordered() {
    let corpus = corpus();
    let mut req = SearchRequest::new("bioequivalence study values", be_context());
    req.include_unreviewed = true;
    let a = corpus.search(&req);
    let b = corpus.search(&req);
    assert_eq!(a, b);
    for w in a.hits.windows(2) {
        assert!(
            w[0].score > w[1].score || (w[0].score == w[1].score && w[0].claim_id < w[1].claim_id)
        );
    }
}

#[test]
fn limit_is_clamped_and_truncates_hits_only() {
    let corpus = corpus();
    let mut req = SearchRequest::new("bioequivalence", be_context());
    req.include_unreviewed = true;
    req.limit = 1;
    let r = corpus.search(&req);
    assert_eq!(r.hits.len(), 1);
    req.limit = 500;
    let r = corpus.search(&req);
    assert!(r.notes.iter().any(|n| n.contains("clamped to 50")));
}

#[test]
fn claims_for_setting_maps_keys() {
    let corpus = corpus();
    let ids: Vec<&str> = corpus
        .claims_for_setting("blq.terminal")
        .iter()
        .map(|c| c.id.as_str())
        .collect();
    assert_eq!(ids, ["be.blq"]);
    assert!(corpus.claims_for_setting("no.such").is_empty());
}

#[test]
fn request_json_rejects_unknown_fields_and_defaults_limit() {
    let req: SearchRequest = serde_json::from_str(r#"{"query":"x"}"#).unwrap();
    assert_eq!(req.limit, DEFAULT_LIMIT);
    assert!(!req.include_unreviewed && !req.include_private);
    assert!(serde_json::from_str::<SearchRequest>(r#"{"query":"x","corpus":"y"}"#).is_err());
    assert!(
        serde_json::from_str::<SearchRequest>(r#"{"query":"x","context":{"species":"rat"}}"#)
            .is_err()
    );
    let schema = serde_json::to_value(schemars::schema_for!(SearchRequest)).unwrap();
    assert!(schema.to_string().contains("include_unreviewed"));
    let schema = serde_json::to_value(schemars::schema_for!(SearchResponse)).unwrap();
    assert!(schema.to_string().contains("no_supported_answer"));
}
