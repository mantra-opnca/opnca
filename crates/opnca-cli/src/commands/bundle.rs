//! `opnca bundle` (spec §14.8, Phase 10 / Issue #11 deliverable).
//!
//! Generates and verifies formal reproducibility manifests containing:
//! - Content SHA-256 checksums of all analytical, PKNCA, censoring, and imputation fixtures
//! - Build environment and platform metadata
//! - Canonical execution plan hashes (spec §11.6)
//! - Pinned simulation assessment summaries

use std::fs;
use std::path::PathBuf;

use opnca_io::bundle::{generate_bundle_manifest, verify_bundle_manifest, ReproducibilityManifest};

use crate::cli::BundleArgs;

fn find_workspace_root() -> PathBuf {
    let mut curr = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for _ in 0..10 {
        let cargo_toml = curr.join("Cargo.toml");
        if cargo_toml.exists() {
            if let Ok(contents) = fs::read_to_string(&cargo_toml) {
                if contents.contains("[workspace]") {
                    return curr;
                }
            }
        }
        if let Some(parent) = curr.parent() {
            curr = parent.to_path_buf();
        } else {
            break;
        }
    }
    PathBuf::from(".")
}

pub fn run(args: BundleArgs) -> Result<(), String> {
    let workspace_root = find_workspace_root();
    let default_manifest_path = workspace_root.join("reproducibility/bundle_manifest.json");

    if args.verify
        && args.output.is_none()
        && (args.manifest.is_some() || default_manifest_path.exists())
    {
        let manifest_path = args.manifest.unwrap_or(default_manifest_path);
        if !manifest_path.exists() {
            return Err(format!(
                "manifest file not found at {}",
                manifest_path.display()
            ));
        }
        let json_str = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
        let manifest: ReproducibilityManifest =
            serde_json::from_str(&json_str).map_err(|e| format!("invalid manifest JSON: {e}"))?;

        println!(
            "Verifying reproducibility manifest: {}",
            manifest_path.display()
        );
        let report = verify_bundle_manifest(&manifest, &workspace_root)
            .map_err(|e| format!("verification error: {e}"))?;

        println!("------------------------------------------------------------");
        println!("Total fixtures checked : {}", report.total_fixtures_checked);
        println!("Matching fixtures       : {}", report.matching_fixtures);
        println!("Canonical plans match   : {}", report.plan_hashes_match);
        if !report.missing_fixtures.is_empty() {
            println!("Missing fixtures ({}):", report.missing_fixtures.len());
            for m in &report.missing_fixtures {
                println!("  - {m}");
            }
        }
        if !report.mismatched_fixtures.is_empty() {
            println!(
                "Mismatched checksums ({}):",
                report.mismatched_fixtures.len()
            );
            for m in &report.mismatched_fixtures {
                println!("  - {m}");
            }
        }
        println!("------------------------------------------------------------");

        if report.valid {
            println!("REPRODUCIBILITY AUDIT: PASSED (all fixtures and plan hashes valid)");
            return Ok(());
        } else {
            return Err(
                "REPRODUCIBILITY AUDIT: FAILED (mismatches or missing files detected)".to_string(),
            );
        }
    }

    println!(
        "Generating formal reproducibility manifest for workspace: {}",
        workspace_root.display()
    );
    let manifest = generate_bundle_manifest(&workspace_root)
        .map_err(|e| format!("failed to generate manifest: {e}"))?;

    let out_path = args.output.unwrap_or(default_manifest_path);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(&out_path, json).map_err(|e| e.to_string())?;

    println!("Wrote reproducibility manifest to: {}", out_path.display());
    println!("  - Package Version : {}", manifest.package_version);
    println!(
        "  - OS / Arch       : {} / {}",
        manifest.system_environment.os, manifest.system_environment.arch
    );
    println!("  - Fixtures Hashed : {}", manifest.fixture_checksums.len());
    println!(
        "  - Canonical Plans : {}",
        manifest.canonical_plan_hashes.len()
    );
    println!(
        "  - Pinned Reports  : Phase 8 (censoring) = {}, Phase 9 (imputation) = {}",
        manifest
            .pinned_assessments
            .phase8_censoring_assessment_present,
        manifest
            .pinned_assessments
            .phase9_imputation_assessment_present,
    );

    if args.verify {
        println!("Verifying generated manifest against workspace...");
        let report = verify_bundle_manifest(&manifest, &workspace_root)
            .map_err(|e| format!("verification error: {e}"))?;
        if !report.valid {
            return Err("Generated manifest failed self-verification audit".to_string());
        }
        println!("Self-verification audit: PASSED");
    }

    Ok(())
}
