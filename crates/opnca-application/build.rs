//! Embeds the git commit (and whether the working tree was dirty) for run provenance.
//! `OPNCA_BUILD_COMMIT` in the environment overrides the git lookup (e.g. release CI).

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-env-changed=OPNCA_BUILD_COMMIT");
    if let Some(root) = git(&["rev-parse", "--show-toplevel"]) {
        println!("cargo:rerun-if-changed={root}/.git/HEAD");
        println!("cargo:rerun-if-changed={root}/.git/index");
    }
    let commit = std::env::var("OPNCA_BUILD_COMMIT")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| git(&["rev-parse", "HEAD"]))
        .unwrap_or_else(|| "unknown".into());
    let dirty = git(&[
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--ignore-submodules",
    ])
    .map(|s| !s.is_empty())
    .unwrap_or(false);
    println!("cargo:rustc-env=OPNCA_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=OPNCA_BUILD_DIRTY={dirty}");
}
