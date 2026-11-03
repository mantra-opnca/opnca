//! Embeds the evidence corpus (`corpus/sources`, `corpus/claims`, `corpus/bundles`) into
//! the crate so retrieval works offline and without a checkout.
//!
//! Emits `OUT_DIR/corpus_files.rs` containing
//! `static CORPUS_FILES: &[(&str, &str)] = &[(relative_path, include_str!(abs_path)), …];`
//! sorted by relative path so the generated code is deterministic.

use std::fs;
use std::path::{Path, PathBuf};

const ROOTS: &[&str] = &["sources", "claims", "bundles"];

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            println!("cargo:rerun-if-changed={}", path.display());
            walk(&path, out);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("toml") | Some("json")
        ) {
            out.push(path);
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let corpus = manifest_dir.join("corpus");
    println!("cargo:rerun-if-changed=build.rs");
    // A directory path makes Cargo rescan the whole tree, which also catches files that
    // are added later (including a first bundle in a not-yet-existing `bundles/`).
    println!("cargo:rerun-if-changed={}", corpus.display());

    let mut files = Vec::new();
    for root in ROOTS {
        let dir = corpus.join(root);
        if dir.is_dir() {
            println!("cargo:rerun-if-changed={}", dir.display());
            walk(&dir, &mut files);
        }
    }
    let mut rows: Vec<(String, String)> = files
        .iter()
        .map(|abs| {
            let rel = abs
                .strip_prefix(&corpus)
                .expect("file under corpus")
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            println!("cargo:rerun-if-changed={}", abs.display());
            (rel, abs.to_string_lossy().into_owned())
        })
        .collect();
    rows.sort();

    let mut code = String::from(
        "/// Embedded corpus files: (path relative to `corpus/`, contents).\n\
         pub(crate) static CORPUS_FILES: &[(&str, &str)] = &[\n",
    );
    for (rel, abs) in rows {
        code.push_str(&format!("    ({rel:?}, include_str!({abs:?})),\n"));
    }
    code.push_str("];\n");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("corpus_files.rs");
    fs::write(out, code).expect("write corpus_files.rs");
}
