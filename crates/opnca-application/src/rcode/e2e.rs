//! End-to-end tests: execute runs, then run the generated `analysis.R` and every
//! applicable ggplot2 recipe with `Rscript` on a copy of the run's artifacts.
//!
//! They need R. Without `Rscript`, an installed opnca R package that reports
//! `plan_hash`/`input_hash` (opnca-r 83fc2f3 or later), ggplot2 or jsonlite, the
//! affected checks are skipped with a note on stderr. Point R at a library with
//! `R_LIBS=/path/to/lib cargo test`.

#![allow(clippy::print_stderr)]

use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use serde_json::json;

use super::tests::{
    be_mapping, blq_mapping, fixture, fixture_from, make_plan, mapping, mi_csv, mi_mapping, repo,
    Fx,
};
use super::*;
use crate::dataset::{ConcentrationUnit, DoseUnit, Mapping, TimeUnit, Transform, Units};
use crate::jobs;
use crate::plan::{AnalysisKind, BeOptions, OutlierOptions, PlanRecord};
use crate::run::{RunOptions, RunState};
use crate::store::ObjectKind;

#[derive(Debug, Clone, Default)]
struct REnv {
    /// opnca installed and reports plan_hash/input_hash.
    opnca_hashes: bool,
    opnca: bool,
    ggplot2: bool,
    jsonlite: bool,
}

const PROBE: &str = r#"
has <- function(p) requireNamespace(p, quietly = TRUE)
cat("opnca=", has("opnca"), "\n", sep = "")
cat("ggplot2=", has("ggplot2"), "\n", sep = "")
cat("jsonlite=", has("jsonlite"), "\n", sep = "")
if (has("opnca")) {
  d <- data.frame(USUBJID = "a", ACTUAL_TIME = c(0, 1, 2, 4), CONC = c(0, 5, 3, 1), DOSE = 1, ROUTE = "extravascular")
  ok <- tryCatch("plan_hash" %in% names(as.data.frame(opnca::opnca(d, metrics = "cmax"))), error = function(e) FALSE)
  cat("hashes=", ok, "\n", sep = "")
}
"#;

fn r_env() -> Option<&'static REnv> {
    static ENV: OnceLock<Option<REnv>> = OnceLock::new();
    ENV.get_or_init(|| {
        let out = Command::new("Rscript")
            .args(["--vanilla", "-e", PROBE])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let flag = |k: &str| text.lines().any(|l| l == format!("{k}=TRUE"));
        Some(REnv {
            opnca: flag("opnca"),
            opnca_hashes: flag("hashes"),
            ggplot2: flag("ggplot2"),
            jsonlite: flag("jsonlite"),
        })
    })
    .as_ref()
}

fn skip(what: &str, why: &str) {
    // CI's R job sets OPNCA_REQUIRE_R so a missing R toolchain fails instead of skipping.
    if std::env::var_os("OPNCA_REQUIRE_R").is_some() {
        panic!("{what} requires R but was about to be skipped: {why}");
    }
    eprintln!("note: skipping {what}: {why} (set R_LIBS to a library with a current opnca R package, ggplot2 and jsonlite)");
}

/// Execute a plan and copy its artifacts to a fresh directory.
fn run_copy(fx: &Fx, plan: &PlanRecord) -> (String, tempfile::TempDir) {
    let (run, _) = jobs::submit(&fx.ws, &plan.id, None, RunOptions::default()).unwrap();
    let state = jobs::execute(&fx.ws, &run.id).unwrap();
    let rec = jobs::load(&fx.ws, &run.id).unwrap();
    assert_eq!(state, RunState::Completed, "{:?}", rec.error);
    let src = fx
        .ws
        .object_dir(ObjectKind::Run, &run.id)
        .unwrap()
        .join("artifacts");
    let dst = tempfile::tempdir().unwrap();
    for a in &rec.artifacts {
        std::fs::copy(src.join(&a.name), dst.path().join(&a.name)).unwrap();
    }
    (run.id, dst)
}

fn rscript(dir: &Path, file: &str) -> (bool, String) {
    let out = Command::new("Rscript")
        .args(["--vanilla", file])
        .current_dir(dir)
        .output()
        .expect("Rscript runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

/// Run analysis.R in `dir`; assert it exits 0 and prints PASS.
fn assert_script_passes(label: &str, dir: &Path) {
    let Some(env) = r_env() else {
        return skip(label, "Rscript is not available");
    };
    if !env.opnca_hashes {
        return skip(
            label,
            if env.opnca {
                "the installed opnca R package does not report plan_hash (it predates opnca-r 83fc2f3)"
            } else {
                "the opnca R package is not installed"
            },
        );
    }
    if !env.jsonlite
        && std::fs::read_to_string(dir.join("analysis.R"))
            .unwrap()
            .contains("jsonlite::fromJSON")
    {
        return skip(label, "jsonlite is not installed");
    }
    assert!(dir.join("analysis.R").is_file(), "{label}: no analysis.R");
    if let Some(keep) = std::env::var_os("OPNCA_RCODE_KEEP_PLOTS") {
        let _ = std::fs::create_dir_all(&keep);
        let _ = std::fs::copy(
            dir.join("analysis.R"),
            Path::new(&keep).join(format!("{}_analysis.R", label.replace([' ', ','], "_"))),
        );
    }
    let (ok, text) = rscript(dir, "analysis.R");
    eprintln!("---- {label}: Rscript analysis.R ----\n{text}");
    assert!(ok, "{label}: analysis.R failed:\n{text}");
    assert!(
        text.lines().any(|l| l.starts_with("PASS: ")),
        "{label}: no PASS line:\n{text}"
    );
    assert!(!text.contains(" FAIL"), "{label}:\n{text}");
}

/// Run every given recipe in `dir` with an active ggsave; assert a PNG is written.
fn assert_recipes_plot(
    label: &str,
    dir: &Path,
    plan: &PlanRecord,
    recipes: &[(Recipe, RecipeOptions)],
) {
    let Some(env) = r_env() else {
        return skip(label, "Rscript is not available");
    };
    if !env.ggplot2 {
        return skip(label, "ggplot2 is not installed");
    }
    for (i, (recipe, opts)) in recipes.iter().enumerate() {
        let png = format!("plot_{i}_{}.png", recipe.token());
        let opts = RecipeOptions {
            save_as: Some(png.clone()),
            ..opts.clone()
        };
        let code = ggplot(*recipe, plan, &opts).unwrap();
        if code.code.contains("jsonlite") && !env.jsonlite {
            skip(
                &format!("{label} {}", recipe.token()),
                "jsonlite is not installed",
            );
            continue;
        }
        for input in &code.inputs {
            assert!(
                dir.join(input).is_file(),
                "{label}: {} needs {input}",
                recipe.token()
            );
        }
        let file = format!("recipe_{i}.R");
        std::fs::write(dir.join(&file), &code.code).unwrap();
        let (ok, text) = rscript(dir, &file);
        assert!(
            ok,
            "{label} {}: Rscript failed:\n{text}\n---- code ----\n{}",
            recipe.token(),
            code.code
        );
        let bytes = std::fs::read(dir.join(&png)).unwrap_or_default();
        assert!(
            bytes.len() > 2000 && bytes.starts_with(b"\x89PNG"),
            "{label} {}: no PNG ({} bytes)\n{text}",
            recipe.token(),
            bytes.len()
        );
        eprintln!(
            "{label}: {} -> {png} ({} bytes)",
            recipe.token(),
            bytes.len()
        );
        // OPNCA_RCODE_KEEP_PLOTS=<dir> keeps the PNGs for visual review.
        if let Some(keep) = std::env::var_os("OPNCA_RCODE_KEEP_PLOTS") {
            let name = format!("{}_{png}", label.replace(' ', "_"));
            let _ = std::fs::create_dir_all(&keep);
            let _ = std::fs::write(Path::new(&keep).join(name), &bytes);
        }
    }
}

fn opts() -> RecipeOptions {
    RecipeOptions::default()
}

const METRICS: &[&str] = &[
    "cmax",
    "tmax",
    "auclast",
    "aumclast",
    "aucinf_obs",
    "lambda_z",
    "half_life",
    "cl_f",
    "vz_f",
];

#[test]
fn calculate_default_reproduces_in_r_and_plots() {
    let fx = fixture("docs/assets/data/theoph_sample.csv", mapping(), vec![]);
    let plan = make_plan(&fx, AnalysisKind::Calculate, METRICS, json!({}), None, None);
    let (_, dir) = run_copy(&fx, &plan);
    let s = std::fs::read_to_string(dir.path().join("analysis.R")).unwrap();
    let csv_hashes = expected_hashes_from_results_csv(&dir.path().join("results.csv")).unwrap();
    assert!(
        s.contains(&csv_hashes.plan_hash),
        "the run's plan_hash is embedded"
    );
    assert_script_passes("theoph calculate", dir.path());
    assert_recipes_plot(
        "theoph calculate",
        dir.path(),
        &plan,
        &[
            (Recipe::ConcTime, opts()),
            (
                Recipe::ConcTime,
                RecipeOptions {
                    log_scale: true,
                    ..opts()
                },
            ),
            (Recipe::TerminalFit, opts()),
            (Recipe::Spaghetti, opts()),
            (
                Recipe::MetricDistribution,
                RecipeOptions {
                    metric: Some("aucinf_obs".into()),
                    ..opts()
                },
            ),
            (
                Recipe::MetricDistribution,
                RecipeOptions {
                    metric: Some("lambda_z".into()),
                    ..opts()
                },
            ),
        ],
    );
}

#[test]
fn grouped_calculate_reproduces_labels_and_summary_in_r() {
    // Grouping columns (opnca#68): the script passes group_by and checks the per-profile
    // labels and the grouped summary against the run's group_summary.csv. One profile has
    // no ARM, so the missing group is checked too.
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/assets/data/grouped_sample.csv"),
    )
    .unwrap();
    let edited: String = src
        .lines()
        .map(|l| {
            if l.starts_with("S12,") {
                format!("{},", l.trim_end_matches(",A").trim_end_matches(",B"))
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("grouped.csv");
    std::fs::write(&path, edited).unwrap();
    let grouped = Mapping {
        groups: vec!["COHORT".into(), "ARM".into(), "DOSE".into()],
        ..mapping()
    };
    let fx = fixture_from(&path, grouped, vec![]);
    let plan = make_plan(&fx, AnalysisKind::Calculate, METRICS, json!({}), None, None);
    let (_, out) = run_copy(&fx, &plan);
    let s = std::fs::read_to_string(out.path().join("analysis.R")).unwrap();
    assert!(s.contains("group_by = c("), "{s}");
    let summary = std::fs::read_to_string(out.path().join("group_summary.csv")).unwrap();
    assert!(
        summary.lines().any(|l| l.starts_with("2,,40,")),
        "a missing ARM group:\n{summary}"
    );
    assert_script_passes("grouped calculate", out.path());
    assert_recipes_plot(
        "grouped calculate",
        out.path(),
        &plan,
        &[(
            Recipe::Spaghetti,
            RecipeOptions {
                color_by: Some("ARM".into()),
                ..opts()
            },
        )],
    );
}

#[test]
fn calculate_with_unit_conversion_reproduces_input_hash() {
    // Converted values need up to 17 significant digits (e.g. 0.25 min = 0.004166666666666667 h):
    // R's parser must give the same doubles for input_hash to match.
    let units = Mapping {
        units: Some(Units {
            concentration: ConcentrationUnit::UgPerMl,
            time: TimeUnit::Minute,
            dose: DoseUnit::Ug,
        }),
        ..mapping()
    };
    let fx = fixture(
        "docs/assets/data/theoph_sample.csv",
        units,
        vec![Transform::ConvertUnits {
            reason: "test: declared ug/mL, min, ug".into(),
        }],
    );
    let plan = make_plan(&fx, AnalysisKind::Calculate, METRICS, json!({}), None, None);
    let (_, dir) = run_copy(&fx, &plan);
    let data = std::fs::read_to_string(dir.path().join("data.csv")).unwrap();
    assert!(
        data.lines().any(|l| l.split(',').any(|c| c.len() >= 18)),
        "expected long decimals in data.csv:\n{data}"
    );
    assert_script_passes("theoph converted units", dir.path());
}

#[test]
fn reference_engine_refit_chunked_reproduces_in_r() {
    let dir = tempfile::tempdir().unwrap();
    let fx = fixture_from(&mi_csv(dir.path()), mi_mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        METRICS,
        json!({"engine": {"name": "reference", "reference_terminal": "refit"}, "integration": {"method": "linear"}, "terminal": {"min_adjusted_r2": 0.8}, "memory": {"chunk_size": 2}}),
        None,
        None,
    );
    let (_, run_dir) = run_copy(&fx, &plan);
    let csv = std::fs::read_to_string(run_dir.path().join("results.csv")).unwrap();
    let inputs: std::collections::BTreeSet<&str> = csv
        .lines()
        .skip(1)
        .filter_map(|l| l.rsplit(',').next())
        .collect();
    assert!(
        inputs.len() > 1,
        "chunk_size = 2 gives one input_hash per chunk"
    );
    assert_script_passes("reference refit, 3 chunks", run_dir.path());
}

#[test]
fn blocked_exposure_reproduces_in_r() {
    let fx = fixture("docs/assets/data/theoph_sample.csv", mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        METRICS,
        json!({"engine": {"exposure": "blocked"}, "memory": {"max_memory_mb": 0}}),
        None,
        None,
    );
    let (_, dir) = run_copy(&fx, &plan);
    assert_script_passes("tensor blocked exposure", dir.path());
}

#[test]
fn censored_lognormal_reproduces_in_r_and_plots() {
    let fx = fixture(
        "validation/censoring/terminal_blq.csv",
        blq_mapping(),
        vec![],
    );
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        &["cmax", "auclast", "lambda_z", "half_life", "aucinf_obs"],
        json!({"blq": {"analysis": "censored-lognormal"}}),
        None,
        None,
    );
    let (_, dir) = run_copy(&fx, &plan);
    let csv = std::fs::read_to_string(dir.path().join("results.csv")).unwrap();
    assert!(csv.contains("model_assisted") && csv.contains("observed_only"));
    assert_script_passes("censored lognormal", dir.path());
    assert_recipes_plot(
        "censored lognormal",
        dir.path(),
        &plan,
        &[
            (
                Recipe::ConcTime,
                RecipeOptions {
                    log_scale: true,
                    ..opts()
                },
            ),
            (Recipe::TerminalFit, opts()),
            (
                Recipe::MetricDistribution,
                RecipeOptions {
                    metric: Some("lambda_z".into()),
                    ..opts()
                },
            ),
        ],
    );
}

#[test]
fn multiple_imputation_reproduces_in_r() {
    let dir = tempfile::tempdir().unwrap();
    let fx = fixture_from(&mi_csv(dir.path()), mi_mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        &["cmax", "auclast"],
        json!({"missingness": {"policy": "multiple-imputation"}, "imputation": {"replicates": 8, "seed": 11, "sensitivity_shifts": [0.0, 0.3]}}),
        None,
        None,
    );
    let (_, run_dir) = run_copy(&fx, &plan);
    let csv = std::fs::read_to_string(run_dir.path().join("results.csv")).unwrap();
    assert!(csv.contains("multiple_imputation"));
    assert_script_passes("multiple imputation", run_dir.path());
    assert_recipes_plot(
        "multiple imputation",
        run_dir.path(),
        &plan,
        &[(
            Recipe::MetricDistribution,
            RecipeOptions {
                metric: Some("auclast".into()),
                ..opts()
            },
        )],
    );
}

#[test]
fn bioequivalence_reproduces_in_r_and_plots() {
    let fx = fixture("docs/assets/data/be_2x2_sample.csv", be_mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Bioequivalence,
        &["auclast", "cmax"],
        json!({}),
        Some(BeOptions::default()),
        None,
    );
    let (_, dir) = run_copy(&fx, &plan);
    assert_script_passes("bioequivalence 2x2", dir.path());
    assert_recipes_plot(
        "bioequivalence 2x2",
        dir.path(),
        &plan,
        &[
            (Recipe::BeForest, opts()),
            (
                Recipe::MetricDistribution,
                RecipeOptions {
                    metric: Some("cmax".into()),
                    ..opts()
                },
            ),
            (
                Recipe::Spaghetti,
                RecipeOptions {
                    color_by: Some("TREATMENT".into()),
                    log_scale: true,
                    ..opts()
                },
            ),
            (
                Recipe::Spaghetti,
                RecipeOptions {
                    color_by: Some("PERIOD".into()),
                    ..opts()
                },
            ),
            (
                Recipe::ConcTime,
                RecipeOptions {
                    max_profiles: Some(6),
                    ..opts()
                },
            ),
        ],
    );
}

#[test]
fn bioequivalence_population_filter_matches_the_run() {
    // Excluding one period of be-01 makes that subject non-evaluable in a 2x2 design.
    let fx = fixture(
        "docs/assets/data/be_2x2_sample.csv",
        be_mapping(),
        vec![Transform::ExcludeProfiles {
            profiles: vec!["be-01|2".into()],
            reason: "test".into(),
            authority: "test".into(),
        }],
    );
    let plan = make_plan(
        &fx,
        AnalysisKind::Bioequivalence,
        &["auclast", "cmax"],
        json!({"engine": {"name": "reference"}, "integration": {"method": "linear"}}),
        Some(BeOptions::default()),
        None,
    );
    let (_, dir) = run_copy(&fx, &plan);
    let be: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("be.json")).unwrap()).unwrap();
    assert_eq!(be["population"]["excluded_profiles"], json!(["be-01|2"]));
    assert_script_passes("bioequivalence with a non-evaluable subject", dir.path());
}

#[test]
fn outlier_screen_reproduces_in_r_and_plots() {
    let fx = fixture("docs/assets/data/be_2x2_sample.csv", be_mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Outliers,
        &["auclast", "cmax", "tmax"],
        json!({}),
        None,
        Some(OutlierOptions {
            iqr_multiplier: 1.0,
            ..OutlierOptions::default()
        }),
    );
    let (_, dir) = run_copy(&fx, &plan);
    assert_script_passes("outlier screening", dir.path());
    assert_recipes_plot(
        "outlier screening",
        dir.path(),
        &plan,
        &[
            (Recipe::OutlierFlags, opts()),
            (
                Recipe::OutlierFlags,
                RecipeOptions {
                    log_scale: true,
                    max_profiles: Some(4),
                    ..opts()
                },
            ),
            (Recipe::ConcTime, opts()),
        ],
    );
}

/// A grouped outlier plan (issue #72) reproduces in R with `screen_outliers(group_by = )`:
/// the same flags, the same strata and the same stratum sizes as `outliers.json`.
#[test]
fn grouped_outlier_screen_reproduces_in_r() {
    let fx = fixture(
        "docs/assets/data/grouped_sample.csv",
        Mapping {
            groups: vec!["COHORT".into(), "ARM".into(), "DOSE".into()],
            ..mapping()
        },
        vec![],
    );
    let plan = make_plan(
        &fx,
        AnalysisKind::Outliers,
        &["auclast", "cmax"],
        json!({}),
        None,
        Some(OutlierOptions {
            group_by: Some(vec!["DOSE".into()]),
            ..OutlierOptions::default()
        }),
    );
    let (_, dir) = run_copy(&fx, &plan);
    assert_script_passes("grouped outlier screening", dir.path());
}

#[test]
fn scenario_deltas_plot_from_a_real_comparison() {
    let fx = fixture("docs/assets/data/be_2x2_sample.csv", be_mapping(), vec![]);
    let primary = make_plan(&fx, AnalysisKind::Calculate, METRICS, json!({}), None, None);
    let branch = crate::scenario::create_branch(
        &fx.ws,
        &crate::scenario::BranchRequest {
            primary_plan: primary.id.clone(),
            label: "linear trapezoid".into(),
            rationale: "test".into(),
            exclusions: vec![],
            settings: Some(
                serde_json::from_value(json!({"integration": {"method": "linear"}})).unwrap(),
            ),
        },
        crate::plan::Governance::Exploration,
        &crate::plan::EvidenceIndex::default(),
        crate::dataset::Actor {
            label: "test".into(),
            mechanism: "test".into(),
            identity_verified: false,
        },
    )
    .unwrap();
    let (a, _) = run_copy(&fx, &primary);
    let (b, _) = run_copy(&fx, &branch.plan);
    let cmp = crate::scenario::compare(&fx.ws, &a, &b).unwrap();
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        fx.ws
            .object_dir(ObjectKind::Comparison, &cmp.id)
            .unwrap()
            .join("comparison.csv"),
        dir.path().join("comparison.csv"),
    )
    .unwrap();
    assert_recipes_plot(
        "scenario comparison",
        dir.path(),
        &primary,
        &[
            (Recipe::ScenarioDeltas, opts()),
            (
                Recipe::ScenarioDeltas,
                RecipeOptions {
                    metric: Some("auclast".into()),
                    ..opts()
                },
            ),
        ],
    );
}

// ---- Catalogue drift --------------------------------------------------------------

/// Dump `function<TAB>argument<TAB>deparsed default` for the catalogued functions,
/// either from the R sources (`source_dir`) or from the installed package.
fn formals_dump(source_dir: Option<&Path>) -> Option<String> {
    let all = r_api(None).unwrap();
    let names: Vec<String> = all["functions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| format!("\"{}\"", f["name"].as_str().unwrap()))
        .collect();
    let env = match source_dir {
        Some(dir) => format!(
            r#"env <- new.env()
for (f in list.files({dir:?}, pattern = "[.]R$", full.names = TRUE)) {{
  for (e in parse(f, keep.source = FALSE)) {{
    if (is.call(e) && identical(e[[1L]], as.name("<-")) && is.name(e[[2L]]) &&
        is.call(e[[3L]]) && identical(e[[3L]][[1L]], as.name("function"))) {{
      assign(as.character(e[[2L]]), eval(e[[3L]], env), envir = env)
    }}
  }}
}}"#,
            dir = dir.display().to_string()
        ),
        None => "if (!requireNamespace(\"opnca\", quietly = TRUE)) quit(status = 3)\nenv <- asNamespace(\"opnca\")".into(),
    };
    let code = format!(
        r#"{env}
for (f in c({names})) {{
  fo <- formals(get(f, envir = env))
  for (a in names(fo)) {{
    d <- if (identical(fo[[a]], quote(expr = ))) "<required>" else paste(deparse(fo[[a]], width.cutoff = 500L), collapse = " ")
    cat(f, "\t", a, "\t", d, "\n", sep = "")
  }}
}}"#,
        names = names.join(", ")
    );
    let out = Command::new("Rscript")
        .args(["--vanilla", "-e", &code])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn catalogue_dump() -> String {
    let all = r_api(None).unwrap();
    let mut out = String::new();
    for f in all["functions"].as_array().unwrap() {
        for a in f["arguments"].as_array().unwrap() {
            out.push_str(&format!(
                "{}\t{}\t{}\n",
                f["name"].as_str().unwrap(),
                a["name"].as_str().unwrap(),
                a["default"].as_str().unwrap_or("<required>")
            ));
        }
    }
    out
}

fn assert_same(label: &str, catalogue: &str, r: &str) {
    let c: Vec<&str> = catalogue.lines().collect();
    let r: Vec<&str> = r.lines().collect();
    let missing: Vec<_> = r.iter().filter(|l| !c.contains(l)).collect();
    let extra: Vec<_> = c.iter().filter(|l| !r.contains(l)).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "r_api.json drifted from {label}.\nIn R but not the catalogue:\n{missing:#?}\nIn the catalogue but not R:\n{extra:#?}"
    );
    assert_eq!(c, r, "argument order differs from {label}");
}

#[test]
fn r_api_matches_the_r_sources() {
    let dir = repo("bindings/r/R");
    if !dir.join("opnca.R").is_file() {
        return skip(
            "R source drift check",
            "the bindings/r submodule is not checked out",
        );
    }
    if r_env().is_none() {
        return skip("R source drift check", "Rscript is not available");
    }
    let dump = formals_dump(Some(&dir)).expect("formals dump from the R sources");
    assert_same("the R sources (bindings/r/R)", &catalogue_dump(), &dump);
}

#[test]
fn r_api_matches_the_installed_package() {
    let Some(env) = r_env() else {
        return skip("installed-package drift check", "Rscript is not available");
    };
    if !env.opnca_hashes {
        return skip(
            "installed-package drift check",
            "the installed opnca R package is missing or predates the catalogued API (opnca-r 83fc2f3)",
        );
    }
    let dump = formals_dump(None).expect("formals dump from the installed package");
    assert_same("the installed opnca R package", &catalogue_dump(), &dump);
}

#[test]
fn catalogue_signatures_match_arguments() {
    // Pure Rust: the signature string lists exactly the catalogued arguments.
    let all = r_api(None).unwrap();
    for f in all["functions"].as_array().unwrap() {
        let sig = f["signature"].as_str().unwrap();
        for a in f["arguments"].as_array().unwrap() {
            let name = a["name"].as_str().unwrap();
            let expect = match a["default"].as_str() {
                Some(d) => format!("{name} = {d}"),
                None => name.to_string(),
            };
            assert!(
                sig.contains(&expect),
                "{}: {expect} not in {sig}",
                f["name"]
            );
        }
    }
}
