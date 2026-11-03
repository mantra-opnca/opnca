//! `opnca review`: record a human scientific review decision on a plan.
//!
//! Decisions require an interactive terminal and a typed confirmation of the plan
//! digest, so an agent driving the MCP server cannot record one. The actor is the local
//! OS user and git `user.name`, recorded with `identity_verified: false`; this is not an
//! authenticated electronic signature.

use std::io::{BufRead, IsTerminal, Write};

use opnca_application::review::{self, Decision};
use opnca_application::store::Workspace;
use opnca_application::{build_info, plan};

use crate::cli::{ReviewAction, ReviewArgs, ReviewDecisionArgs, ReviewStatusArgs};

pub fn run(args: ReviewArgs) -> Result<(), String> {
    match args.action {
        ReviewAction::Approve(a) => decide(a, Decision::Approved),
        ReviewAction::Reject(a) => decide(a, Decision::Rejected),
        ReviewAction::Status(a) => status(a),
    }
}

/// Require an interactive terminal on stdin and stdout.
pub(crate) fn require_tty(what: &str) -> Result<(), String> {
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return Err(format!(
            "{what} must be done by a person at an interactive terminal; it cannot be run from a script or an agent"
        ));
    }
    Ok(())
}

fn decide(a: ReviewDecisionArgs, decision: Decision) -> Result<(), String> {
    require_tty("recording a review decision")?;
    let ws = Workspace::open(&a.workspace).map_err(|e| e.to_string())?;
    let p = plan::load(&ws, &a.plan).map_err(|e| e.to_string())?;
    println!(
        "plan {} ({:?}, purpose {:?})",
        p.id, p.request.analysis, p.request.purpose
    );
    println!(
        "  dataset {} (digest {})",
        p.request.dataset,
        &p.dataset_digest[..16]
    );
    println!("  metrics: {}", p.resolved.metrics.join(", "));
    println!("  settings that differ from defaults:");
    for c in &p.change_summary {
        println!("    {c}");
    }
    if !p.unresolved.is_empty() {
        println!("  unresolved questions:");
        for u in &p.unresolved {
            println!("    - {u}");
        }
    }
    let build = build_info::current();
    println!(
        "  binds: plan digest {}, build {} (dirty: {}), evidence {}",
        &p.digest[..16],
        &build.commit[..build.commit.len().min(12)],
        build.dirty,
        &p.evidence_digest[..p.evidence_digest.len().min(16)]
    );
    print!(
        "type the first 8 characters of the plan digest to {} it: ",
        if decision == Decision::Approved {
            "approve"
        } else {
            "reject"
        }
    );
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    if line.trim() != &p.digest[..8] {
        return Err("confirmation did not match; nothing was recorded".into());
    }
    let r = review::decide(&ws, &p.id, decision, review::local_actor(), &a.note, build)
        .map_err(|e| e.to_string())?;
    println!(
        "recorded review {} ({:?}) by {} via {}; identity_verified = false",
        r.id, r.decision, r.actor.os_user, r.actor.mechanism
    );
    Ok(())
}

fn status(a: ReviewStatusArgs) -> Result<(), String> {
    let ws = Workspace::open(&a.workspace).map_err(|e| e.to_string())?;
    let p = plan::load(&ws, &a.plan).map_err(|e| e.to_string())?;
    let s = review::signoff(&ws, &p, build_info::current());
    println!(
        "plan {}: signoff {} (required: {})",
        p.id, s.status, s.required
    );
    if !s.mismatches.is_empty() {
        println!(
            "  the latest decision does not bind to this plan/build: {}",
            s.mismatches.join(", ")
        );
    }
    for r in review::decisions(&ws, &p.id) {
        println!(
            "  {} {:?} by {} at {}: {}",
            r.id, r.decision, r.actor.os_user, r.created_at, r.note
        );
    }
    Ok(())
}
