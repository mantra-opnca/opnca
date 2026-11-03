//! Review, publish and verify against a scratch copy of the fixture corpus.

use std::fs;
use std::path::{Path, PathBuf};

use opnca_evidence::*;

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn scratch() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("corpus");
    copy_dir(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/basic"),
        &dir,
    );
    (tmp, dir)
}

fn decision(state: ReviewState) -> ReviewDecision {
    ReviewDecision {
        state,
        reviewer: "J. Reviewer".into(),
        date: "2026-11-03".into(),
        note: "checked against section 2.2".into(),
    }
}

#[test]
fn review_then_publish_then_verify() {
    let (_tmp, dir) = scratch();
    let path = dir.join("claims/be.blq.toml");
    let before = fs::read_to_string(&path).unwrap();

    review_claim(&dir, "be.blq", decision(ReviewState::Reviewed)).unwrap();

    let after = fs::read_to_string(&path).unwrap();
    // Everything above the [review] table is preserved byte for byte.
    let head = |s: &str| s[..s.find("[review]").unwrap()].to_string();
    assert_eq!(head(&before), head(&after));
    assert!(after.contains("[[review.history]]"));

    let corpus = Corpus::from_dir(&dir).unwrap();
    let review = &corpus.claim("be.blq").unwrap().review;
    assert_eq!(review.state, ReviewState::Reviewed);
    assert_eq!(review.reviewer, "J. Reviewer");
    assert_eq!(review.reviewed_at, "2026-11-03");
    assert_eq!(review.drafted_by, "fixture");
    assert_eq!(review.history.len(), 1);
    assert_eq!(review.history[0].revision, 1);
    assert_eq!(review.history[0].note, "checked against section 2.2");

    // Now served by default.
    let r = corpus.search(&SearchRequest::new(
        "BLQ samples below the LLOQ",
        Context {
            purpose: Some("bioequivalence".into()),
            dosage_form: Some("oral_immediate_release".into()),
            route: Some("extravascular".into()),
            population: Some("human".into()),
            jurisdiction: Some("eu".into()),
            ..Default::default()
        },
    ));
    assert_eq!(r.outcome, Outcome::Supported);
    assert_eq!(r.hits[0].claim_id, "be.blq");

    // A second decision appends to the history.
    review_claim(&dir, "be.blq", decision(ReviewState::Withdrawn)).unwrap();
    let corpus = Corpus::from_dir(&dir).unwrap();
    assert_eq!(corpus.claim("be.blq").unwrap().review.history.len(), 2);
    review_claim(&dir, "be.blq", decision(ReviewState::Reviewed)).unwrap();

    let (manifest, diff) = publish_bundle(&dir, "2026.11.0", "2026-11-03").unwrap();
    assert_eq!(manifest.schema_version, BUNDLE_SCHEMA);
    assert_eq!(manifest.digest, files_digest(&manifest.files));
    assert_eq!(diff.from_version, None);
    assert_eq!(diff.added.len(), manifest.claim_states.len());
    assert!(dir.join("bundles/2026.11.0.json").is_file());
    assert!(dir.join("bundles/2026.11.0.diff.json").is_file());
    assert_eq!(manifest.claim_states["be.blq"].state, ReviewState::Reviewed);

    let corpus = Corpus::from_dir(&dir).unwrap();
    assert_eq!(corpus.bundles().len(), 1);
    let v = corpus.verify_bundle("2026.11.0").unwrap();
    assert!(v.ok, "{v:?}");
    assert_eq!(v.current_digest, v.bundle_digest);
    assert_eq!(corpus.current_digest(), manifest.digest);

    // Tampering with a claim file is detected.
    let washout = dir.join("claims/draft.washout.toml");
    let text = fs::read_to_string(&washout).unwrap();
    fs::write(&washout, text.replace("long enough", "short enough")).unwrap();
    let v = Corpus::from_dir(&dir)
        .unwrap()
        .verify_bundle("2026.11.0")
        .unwrap();
    assert!(!v.ok);
    assert_eq!(v.changed, vec!["claims/draft.washout.toml".to_string()]);
    assert!(v.manifest_digest_valid);

    // CRLF checkouts hash the same as LF.
    fs::write(&washout, text.replace("\r\n", "\n").replace('\n', "\r\n")).unwrap();
    let v = Corpus::from_dir(&dir)
        .unwrap()
        .verify_bundle("2026.11.0")
        .unwrap();
    assert!(v.ok, "{v:?}");

    assert!(matches!(
        corpus.verify_bundle("9.9.9"),
        Err(EvidenceError::UnknownBundle(_))
    ));
}

#[test]
fn publish_refuses_to_overwrite() {
    let (_tmp, dir) = scratch();
    publish_bundle(&dir, "1.0.0", "2026-11-03").unwrap();
    let manifest = fs::read_to_string(dir.join("bundles/1.0.0.json")).unwrap();
    let err = publish_bundle(&dir, "1.0.0", "2026-11-04").unwrap_err();
    assert!(matches!(err, EvidenceError::BundleExists(v) if v == "1.0.0"));
    assert_eq!(
        fs::read_to_string(dir.join("bundles/1.0.0.json")).unwrap(),
        manifest
    );
    assert!(matches!(
        publish_bundle(&dir, "../escape", "2026-11-04"),
        Err(EvidenceError::InvalidArgument(_))
    ));
    assert!(matches!(
        publish_bundle(&dir, "1.0.1", "Nov 4"),
        Err(EvidenceError::InvalidArgument(_))
    ));
}

#[test]
fn semantic_diff_detects_revision_bump_and_state_change() {
    let (_tmp, dir) = scratch();
    publish_bundle(&dir, "1.0.0", "2026-11-03").unwrap();

    let path = dir.join("claims/be.outliers.toml");
    let text = fs::read_to_string(&path).unwrap();
    let text = text
        .replace("revision = 1", "revision = 2")
        .replace("solely because", "only because");
    fs::write(&path, text).unwrap();
    review_claim(&dir, "be.blq", decision(ReviewState::Reviewed)).unwrap();
    fs::remove_file(dir.join("claims/draft.washout.toml")).unwrap();

    let (_, diff) = publish_bundle(&dir, "1.1.0", "2026-11-04").unwrap();
    assert_eq!(diff.from_version.as_deref(), Some("1.0.0"));
    assert_eq!(diff.removed, vec!["draft.washout".to_string()]);
    assert!(diff.added.is_empty());
    assert_eq!(
        diff.revised,
        vec![RevisedClaim {
            id: "be.outliers".into(),
            from_revision: 1,
            to_revision: 2,
            statement_changed: true,
        }]
    );
    assert_eq!(
        diff.state_changed,
        vec![StateChange {
            id: "be.blq".into(),
            from: ReviewState::Proposed,
            to: ReviewState::Reviewed,
        }]
    );
    assert_eq!(diff.affected_settings, ["blq.postdose", "blq.terminal"]);
    assert!(diff.affected_implementation_checks.is_empty());

    // Both bundles are retained; the old one no longer matches the files.
    let corpus = Corpus::from_dir(&dir).unwrap();
    assert_eq!(corpus.latest_bundle().unwrap().version, "1.1.0");
    assert!(corpus.verify_bundle("1.1.0").unwrap().ok);
    let old = corpus.verify_bundle("1.0.0").unwrap();
    assert!(!old.ok);
    assert_eq!(old.missing, vec!["claims/draft.washout.toml".to_string()]);
}

#[test]
fn review_rejects_bad_decisions_and_unknown_claims() {
    let (_tmp, dir) = scratch();
    let mut d = decision(ReviewState::Published);
    assert!(matches!(
        review_claim(&dir, "be.blq", d.clone()),
        Err(EvidenceError::InvalidArgument(_))
    ));
    d.state = ReviewState::Reviewed;
    d.reviewer = "  ".into();
    assert!(matches!(
        review_claim(&dir, "be.blq", d.clone()),
        Err(EvidenceError::InvalidArgument(_))
    ));
    assert!(matches!(
        review_claim(&dir, "no.such", decision(ReviewState::Reviewed)),
        Err(EvidenceError::UnknownClaim(_))
    ));
}

#[test]
fn private_namespace_is_never_bundled() {
    let (tmp, dir) = scratch();
    let private = tmp.path().join("private");
    copy_dir(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/private"),
        &private,
    );
    let (manifest, _) = publish_bundle(&dir, "1.0.0", "2026-11-03").unwrap();
    assert!(manifest
        .claim_states
        .keys()
        .all(|k| !k.starts_with("study:")));
    let corpus = Corpus::from_dir(&dir)
        .unwrap()
        .with_private_dir(&private)
        .unwrap();
    assert!(corpus.verify_bundle("1.0.0").unwrap().ok);
    let m = corpus.manifest("x", "2026-11-03");
    assert!(m.claim_states.keys().all(|k| !k.starts_with("study:")));
}

#[test]
fn review_round_trips_on_a_copy_of_the_real_corpus() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("corpus");
    copy_dir(Path::new(SOURCE_CORPUS_DIR), &dir);
    let _ = fs::remove_dir_all(dir.join("bundles"));
    let id = "ich-m13a.2-2-2-2.blq-handling";
    let path = dir.join(format!("claims/{id}.toml"));
    let before = fs::read_to_string(&path).unwrap();
    review_claim(&dir, id, decision(ReviewState::Reviewed)).unwrap();
    let after = fs::read_to_string(&path).unwrap();
    let head = |s: &str| s[..s.find("[review]").unwrap()].to_string();
    assert_eq!(head(&before), head(&after));
    let corpus = Corpus::from_dir(&dir).unwrap();
    let claim = corpus.claim(id).unwrap();
    assert_eq!(claim.review.state, ReviewState::Reviewed);
    assert_eq!(
        claim.review.drafted_by,
        "Claude (drafting assistant, issue #66)"
    );
    let (manifest, diff) = publish_bundle(&dir, "0.1.0", "2026-11-03").unwrap();
    assert_eq!(manifest.claim_states[id].state, ReviewState::Reviewed);
    assert!(diff.affected_settings.contains(&"blq.terminal".to_string()));
}
