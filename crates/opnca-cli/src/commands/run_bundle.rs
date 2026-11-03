//! `opnca run verify`: verify an exported run bundle offline.

use opnca_application::export;

use crate::cli::{RunAction, RunArgs};

pub fn run(args: RunArgs) -> Result<(), String> {
    match args.action {
        RunAction::Verify(a) => {
            if !(a.tolerance >= 0.0 && a.tolerance < 1e-3) {
                return Err("--tolerance must be in [0, 1e-3)".into());
            }
            let r = export::verify_bundle(&a.bundle, a.tolerance, !a.no_replay)
                .map_err(|e| e.to_string())?;
            if a.format == "json" {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?
                );
            } else {
                for c in &r.checks {
                    println!("{:<5} {:<18} {}", c.status, c.name, c.detail);
                }
                println!(
                    "{}",
                    if r.ok {
                        "bundle verified"
                    } else {
                        "bundle NOT verified"
                    }
                );
            }
            if r.ok {
                Ok(())
            } else {
                Err("verification failed".into())
            }
        }
    }
}
