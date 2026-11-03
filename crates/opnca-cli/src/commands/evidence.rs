//! `opnca evidence`: maintainer operations on the curated evidence corpus.

use std::path::{Path, PathBuf};

use opnca_evidence::{
    publish_bundle, review_claim, Corpus, ReviewDecision, ReviewState, SOURCE_CORPUS_DIR,
};

use crate::cli::{EvidenceAction, EvidenceArgs};
use crate::commands::review::require_tty;

fn corpus_dir(dir: Option<PathBuf>) -> PathBuf {
    dir.unwrap_or_else(|| PathBuf::from(SOURCE_CORPUS_DIR))
}

fn today() -> String {
    opnca_application::store::now_rfc3339()[..10].to_string()
}

pub fn run(args: EvidenceArgs) -> Result<(), String> {
    match args.action {
        EvidenceAction::List(a) => {
            let corpus = Corpus::from_dir(corpus_dir(a.corpus)).map_err(|e| e.to_string())?;
            for c in corpus.claims() {
                let state = serde_json::to_value(c.review.state).unwrap();
                let state = state.as_str().unwrap_or_default();
                if a.state.as_deref().is_some_and(|s| s != state) {
                    continue;
                }
                println!(
                    "{:<16} {:<22} {}",
                    state,
                    serde_json::to_value(c.claim_type)
                        .unwrap()
                        .as_str()
                        .unwrap_or_default(),
                    c.id
                );
            }
            println!("corpus digest: {}", corpus.current_digest());
            Ok(())
        }
        EvidenceAction::Review(a) => {
            require_tty("reviewing an evidence claim")?;
            let state = match a.state.as_str() {
                "reviewed" => ReviewState::Reviewed,
                "withdrawn" => ReviewState::Withdrawn,
                _ => ReviewState::Superseded,
            };
            let dir = corpus_dir(a.corpus);
            review_claim(
                Path::new(&dir),
                &a.claim,
                ReviewDecision {
                    state,
                    reviewer: a.reviewer,
                    date: a.date.unwrap_or_else(today),
                    note: a.note,
                },
            )
            .map_err(|e| e.to_string())?;
            println!(
                "recorded {} as {} in {}",
                a.claim,
                serde_json::to_value(state).unwrap(),
                dir.display()
            );
            Ok(())
        }
        EvidenceAction::Publish(a) => {
            let dir = corpus_dir(a.corpus);
            let (m, diff) =
                publish_bundle(Path::new(&dir), &a.version, &a.date.unwrap_or_else(today))
                    .map_err(|e| e.to_string())?;
            println!("published bundle {} (digest {})", m.version, m.digest);
            println!(
                "{}",
                serde_json::to_string_pretty(&diff).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        EvidenceAction::Verify(a) => {
            let corpus = Corpus::from_dir(corpus_dir(a.corpus)).map_err(|e| e.to_string())?;
            match a.version {
                None => {
                    println!("current corpus digest: {}", corpus.current_digest());
                    Ok(())
                }
                Some(v) => {
                    let r = corpus.verify_bundle(&v).map_err(|e| e.to_string())?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?
                    );
                    if r.ok {
                        Ok(())
                    } else {
                        Err(format!("the corpus does not match bundle {v}"))
                    }
                }
            }
        }
    }
}
