//! Invariant test: workspace version consistency across VERSION and Cargo.toml (issue #47).

#[test]
fn test_version_file_matches_cargo_package_version() {
    let version_file = include_str!("../../../VERSION").trim();
    let cargo_pkg_version = env!("CARGO_PKG_VERSION");
    assert_eq!(
        version_file, cargo_pkg_version,
        "VERSION file ('{}') does not match Cargo.toml [workspace.package] version ('{}'). \
         Run `./scripts/sync_version.sh` to synchronize them.",
        version_file, cargo_pkg_version
    );
}
