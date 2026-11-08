//! Unit tests of the generated R code (no R needed) and shared fixtures.

use std::path::PathBuf;

use serde_json::{json, Value};

use super::*;
use crate::dataset::{import, prepare, Actor, DataLimits, Mapping, Transform, Units};
use crate::plan::{
    AnalysisKind, BeDesign, BeOptions, EvidenceIndex, Governance, Lineage, OutlierOptions,
    PlanPurpose, PlanRecord, PlanRequest, StudyContext,
};
use crate::review::Signoff;
use crate::store::Workspace;

pub(super) fn repo(path: &str) -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

pub(super) fn mapping() -> Mapping {
    Mapping {
        subject: "USUBJID".into(),
        study: None,
        period: None,
        analyte: None,
        occasion: None,
        treatment: None,
        sequence: None,
        time: "ACTUAL_TIME".into(),
        concentration: "CONC".into(),
        dose: Some("DOSE".into()),
        route: Some("ROUTE".into()),
        nominal_time: None,
        infusion_duration: None,
        lloq: None,
        blq: None,
        missing: None,
        excluded: None,
        interval: None,
        units: Some(Units::CANONICAL),
        route_values: Default::default(),
        groups: Vec::new(),
    }
}

pub(super) fn be_mapping() -> Mapping {
    Mapping {
        period: Some("PERIOD".into()),
        treatment: Some("TREATMENT".into()),
        ..mapping()
    }
}

pub(super) fn blq_mapping() -> Mapping {
    Mapping {
        lloq: Some("LLOQ".into()),
        blq: Some("BLQ".into()),
        ..mapping()
    }
}

pub(super) struct Fx {
    pub _dir: tempfile::TempDir,
    pub ws: Workspace,
    pub ds: String,
}

/// A workspace with `file` imported (as `data.csv`) and prepared under `mapping`.
pub(super) fn fixture_from(
    src: &std::path::Path,
    mapping: Mapping,
    transforms: Vec<Transform>,
) -> Fx {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(src, dir.path().join("data.csv")).unwrap();
    let ws = Workspace::open(dir.path()).unwrap();
    let raw = import(&ws, "data.csv", &DataLimits::default()).unwrap();
    let actor = Actor {
        label: "test".into(),
        mechanism: "test".into(),
        identity_verified: false,
    };
    let ds = prepare(&ws, &raw.id, &mapping, &transforms, actor, false)
        .unwrap()
        .dataset
        .unwrap();
    Fx {
        _dir: dir,
        ws,
        ds: ds.id,
    }
}

pub(super) fn fixture(file: &str, mapping: Mapping, transforms: Vec<Transform>) -> Fx {
    fixture_from(&repo(file), mapping, transforms)
}

pub(super) fn make_plan(
    fx: &Fx,
    analysis: AnalysisKind,
    metrics: &[&str],
    settings: Value,
    bioequivalence: Option<BeOptions>,
    outliers: Option<OutlierOptions>,
) -> PlanRecord {
    let req = PlanRequest {
        dataset: fx.ds.clone(),
        analysis,
        metrics: metrics.iter().map(|s| s.to_string()).collect(),
        settings: serde_json::from_value(settings).unwrap(),
        bioequivalence,
        outliers,
        context: StudyContext::default(),
        purpose: PlanPurpose::Exploratory,
        protocol_reference: None,
    };
    crate::plan::create(
        &fx.ws,
        &req,
        Governance::Exploration,
        &EvidenceIndex::default(),
        Lineage::default(),
        true,
    )
    .unwrap()
}

/// Theophylline-like synthetic cohort with nominal times and one missing sample (for
/// multiple imputation).
pub(super) fn mi_csv(dir: &std::path::Path) -> PathBuf {
    let nominal = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let mut out = String::from("USUBJID,NOMINAL_TIME,ACTUAL_TIME,CONC,DOSE,ROUTE,MISSING\n");
    for (s, (ka, ke, scale)) in [
        (1.2f64, 0.09f64, 10.0f64),
        (0.9, 0.11, 8.5),
        (1.5, 0.08, 11.0),
        (1.1, 0.10, 9.2),
        (0.8, 0.12, 7.7),
    ]
    .iter()
    .enumerate()
    {
        for (j, t) in nominal.iter().enumerate() {
            let at = if *t == 0.0 {
                0.0
            } else {
                t + 0.05 * ((s + j) % 3) as f64
            };
            let c = scale * ka / (ka - ke) * ((-ke * at).exp() - (-ka * at).exp());
            let missing = s == 2 && j == 4;
            let conc = if missing {
                String::new()
            } else {
                format!("{:.3}", c.max(0.0))
            };
            out.push_str(&format!(
                "S{},{t},{at},{conc},100,extravascular,{}\n",
                s + 1,
                if missing { "true" } else { "false" }
            ));
        }
    }
    let p = dir.join("mi_cohort.csv");
    std::fs::write(&p, out).unwrap();
    p
}

pub(super) fn mi_mapping() -> Mapping {
    Mapping {
        nominal_time: Some("NOMINAL_TIME".into()),
        missing: Some("MISSING".into()),
        ..mapping()
    }
}

fn dataset_of(fx: &Fx) -> crate::dataset::DatasetRecord {
    crate::dataset::load(&fx.ws, &fx.ds).unwrap()
}

fn theoph() -> Fx {
    fixture("docs/assets/data/theoph_sample.csv", mapping(), vec![])
}

const METRICS: &[&str] = &[
    "cmax",
    "tmax",
    "auclast",
    "aucinf_obs",
    "lambda_z",
    "half_life",
];

#[test]
fn r_literals_round_trip_and_escape() {
    assert_eq!(r_str("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
    assert_eq!(r_num(512.0), "512.0");
    assert_eq!(r_num(1e-4), "0.0001");
    assert_eq!(r_num(1e-300), "1e-300");
    assert_eq!(r_num(0.1 + 0.2), "0.30000000000000004");
    assert_eq!(r_int(3, "x").unwrap(), "3L");
    assert!(r_int(1 << 40, "x").is_err());
    assert_eq!(r_chr_vec::<&str>(&[]), "character(0)");
    assert_eq!(r_comment("a\n\nb"), "# a\n#\n# b");
}

#[test]
fn calculate_script_writes_every_setting_explicitly() {
    let fx = theoph();
    let plan = make_plan(&fx, AnalysisKind::Calculate, METRICS, json!({}), None, None);
    let expected = ExpectedHashes {
        plan_hash: "p".repeat(64),
        input_hash: Some("i".repeat(64)),
    };
    let s = script(&plan, &dataset_of(&fx), Some(&expected)).unwrap();
    for needle in [
        "fit <- opnca::opnca(",
        "id = \"PROFILE_KEY\"",
        "blq = \"BLQ\"",
        "lloq = NULL",
        "tau = NULL",
        "engine = \"tensor\"",
        "exposure_engine = \"fused\"",
        "integration = \"linear-up-log-down\"",
        "method = \"conventional\"",
        "method = \"none\"",
        "min_points = 3L",
        "adjusted_r2_tolerance = 0.0001",
        "max_memory_mb = 512.0",
        "chunk_size = NULL",
        "seed = 20260824",
        "metrics = c(\"cmax\", \"tmax\", \"auclast\", \"aucinf_obs\", \"lambda_z\", \"half_life\")",
        "results.csv",
        "plan_hash",
        "no language",
        "quit(save = \"no\", status = 1)",
    ] {
        assert!(s.contains(needle), "missing {needle:?} in\n{s}");
    }
    assert!(s.contains(&expected.plan_hash) && s.contains(expected.input_hash.as_ref().unwrap()));
    assert!(s.contains(&plan.id) && s.contains(&plan.digest));
    // Every executable setting is named next to the argument that carries it.
    for spec in crate::settings::REGISTRY {
        if matches!(
            spec.key,
            "integration.bridge_missing" | "integration.actual_time_required"
        ) {
            continue; // TOML v1 only; never read
        }
        assert!(
            s.contains(spec.key),
            "{} not written in the script",
            spec.key
        );
    }
    // Deterministic.
    assert_eq!(s, script(&plan, &dataset_of(&fx), Some(&expected)).unwrap());
}

#[test]
fn settings_variants_map_to_r_arguments() {
    let fx = theoph();
    let ds = dataset_of(&fx);
    let reference = make_plan(
        &fx,
        AnalysisKind::Calculate,
        METRICS,
        json!({"engine": {"name": "reference", "reference_terminal": "refit"}, "integration": {"method": "linear"}, "memory": {"max_memory_mb": 0, "chunk_size": 1}}),
        None,
        None,
    );
    let s = script(&reference, &ds, None).unwrap();
    assert!(s.contains("engine = \"reference\""));
    assert!(s.contains("reference_terminal = \"refit\""));
    assert!(s.contains("integration = \"linear\""));
    assert!(s.contains("max_memory_mb = NULL"));
    assert!(s.contains("chunk_size = 1L"));
    assert!(s.contains("[request]"));
    assert!(s.contains(".expected_plan_hash <- NA_character_"));

    let blocked = make_plan(
        &fx,
        AnalysisKind::Calculate,
        METRICS,
        json!({"engine": {"exposure": "blocked"}, "terminal": {"min_adjusted_r2": 0.9, "exclude_tmax": true}}),
        None,
        None,
    );
    let s = script(&blocked, &ds, None).unwrap();
    assert!(s.contains("exposure_engine = \"blocked\""));
    assert!(s.contains("min_adjusted_r2 = 0.9"));
    assert!(s.contains("exclude_tmax = TRUE"));

    let apso = make_plan(
        &fx,
        AnalysisKind::Calculate,
        METRICS,
        json!({"engine": {"exposure": "apso"}}),
        None,
        None,
    );
    assert!(!apso.r.reproducible);
    let err = script(&apso, &ds, None).unwrap_err();
    assert!(err.contains("apso"), "{err}");
}

#[test]
fn censored_and_imputation_scripts() {
    let fx = fixture(
        "validation/censoring/terminal_blq.csv",
        blq_mapping(),
        vec![],
    );
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        &["lambda_z", "half_life"],
        json!({"blq": {"analysis": "censored-lognormal"}, "censored": {"criterion": "aic", "shortlist_size": 3}}),
        None,
        None,
    );
    let s = script(&plan, &dataset_of(&fx), None).unwrap();
    assert!(s.contains("method = \"censored_lognormal\""));
    assert!(s.contains("criterion = \"aic\""));
    assert!(s.contains("shortlist_size = 3L"));
    assert!(s.contains("lloq = \"LLOQ\""));
    assert!(s.contains("censored.exclude_tmax = false"));

    let dir = tempfile::tempdir().unwrap();
    let fx = fixture_from(&mi_csv(dir.path()), mi_mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        &["auclast", "cmax"],
        json!({"missingness": {"policy": "multiple-imputation"}, "imputation": {"replicates": 10, "seed": 7, "sensitivity_shifts": [0.0, 0.5], "include_observed_only": false}}),
        None,
        None,
    );
    let s = script(&plan, &dataset_of(&fx), None).unwrap();
    assert!(s.contains("missingness = \"multiple-imputation\""));
    assert!(s.contains("method = \"occasion_lognormal\""));
    assert!(s.contains("replicates = 10L"));
    assert!(s.contains("seed = 7"));
    assert!(s.contains("sensitivity_shifts = c(0.0, 0.5)"));
    assert!(s.contains("nominal_time = \"NOMINAL_TIME\""));
    // R reads the observed-only switch for imputation from blq_model().
    let model = &s[s.find("model = opnca::blq_model(").unwrap()..];
    assert!(model.contains("include_observed_only = FALSE,  # imputation.include_observed_only"));
}

#[test]
fn bioequivalence_and_outlier_scripts() {
    let fx = fixture("docs/assets/data/be_2x2_sample.csv", be_mapping(), vec![]);
    let ds = dataset_of(&fx);
    let be = make_plan(
        &fx,
        AnalysisKind::Bioequivalence,
        &["auclast", "cmax"],
        json!({}),
        Some(BeOptions {
            lower_limit: 0.8,
            upper_limit: 1.25,
            ..BeOptions::default()
        }),
        None,
    );
    let s = script(&be, &ds, None).unwrap();
    assert!(s.contains("be <- opnca::opnca_bioequivalence("));
    assert!(s.contains("design = \"2x2\""));
    assert!(s.contains(".complete_blocks <- TRUE"));
    assert!(
        s.contains("data$BE_PROFILE_ID <- paste0(data$SUBJECT, \"_P\", as.integer(data$PERIOD))")
    );
    assert!(s.contains("be_summary.csv"));
    let parallel = make_plan(
        &fx,
        AnalysisKind::Bioequivalence,
        &["auclast"],
        json!({}),
        Some(BeOptions {
            design: BeDesign::Parallel,
            ..BeOptions::default()
        }),
        None,
    );
    assert!(script(&parallel, &ds, None)
        .unwrap()
        .contains(".complete_blocks <- FALSE"));

    let out = make_plan(
        &fx,
        AnalysisKind::Outliers,
        &["auclast", "cmax"],
        json!({}),
        None,
        Some(OutlierOptions::default()),
    );
    let s = script(&out, &ds, None).unwrap();
    assert!(s.contains("screen <- opnca::screen_outliers("));
    assert!(s.contains("excluded_col = \"EXCLUDED\""));
    assert!(s.contains("outliers.json"));
    let crossover = make_plan(
        &fx,
        AnalysisKind::Outliers,
        &["auclast"],
        json!({}),
        None,
        Some(OutlierOptions {
            crossover_design: Some(BeDesign::TwoByTwo),
            ..OutlierOptions::default()
        }),
    );
    assert!(script(&crossover, &ds, None)
        .unwrap_err()
        .contains("crossover"));
}

#[test]
fn expected_hashes_are_read_from_the_first_row() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("results.csv");
    std::fs::write(
        &p,
        "profile_id,metric,plan_hash,input_hash\n1,cmax,aa,bb\n1,tmax,aa,cc\n",
    )
    .unwrap();
    assert_eq!(
        expected_hashes_from_results_csv(&p),
        Some(ExpectedHashes {
            plan_hash: "aa".into(),
            input_hash: Some("bb".into())
        })
    );
    std::fs::write(&p, "profile_id,metric,plan_hash\n").unwrap();
    assert_eq!(expected_hashes_from_results_csv(&p), None);
}

#[test]
fn methods_document_is_deterministic_and_complete() {
    let dir = tempfile::tempdir().unwrap();
    let fx = fixture_from(&mi_csv(dir.path()), mi_mapping(), vec![]);
    let plan = make_plan(
        &fx,
        AnalysisKind::Calculate,
        &["auclast", "cmax"],
        json!({"missingness": {"policy": "multiple-imputation"}}),
        None,
        None,
    );
    let ds = dataset_of(&fx);
    let signoff = Signoff {
        status: "absent".into(),
        review_id: None,
        mismatches: vec![],
        required: false,
        identity_verified: false,
    };
    let build = crate::build_info::current();
    let a = methods_markdown(&plan, &ds, &signoff, build);
    assert_eq!(a, methods_markdown(&plan, &ds, &signoff, build));
    for needle in [
        "# Methods",
        "## Software and build",
        &build.commit,
        &ds.source.sha256,
        &plan.mapping_digest,
        "| `missingness.policy` | multiple-imputation | request |",
        "| `imputation.seed` | 20260824 | default |",
        "separate estimand",
        "identity_verified: false",
        "## Unresolved questions",
        "not an electronic signature",
        "no language model",
        "Outlier flags",
    ] {
        assert!(a.contains(needle), "missing {needle:?} in\n{a}");
    }
    // Inactive settings are not listed.
    assert!(!a.contains("`censored.shortlist_size`"));
}

#[test]
fn recipes_apply_by_analysis_kind_and_reject_unused_options() {
    let fx = fixture("docs/assets/data/be_2x2_sample.csv", be_mapping(), vec![]);
    let calc = make_plan(&fx, AnalysisKind::Calculate, METRICS, json!({}), None, None);
    let be = make_plan(
        &fx,
        AnalysisKind::Bioequivalence,
        &["auclast", "cmax"],
        json!({}),
        Some(BeOptions::default()),
        None,
    );
    let out = make_plan(
        &fx,
        AnalysisKind::Outliers,
        &["auclast"],
        json!({}),
        None,
        Some(OutlierOptions::default()),
    );
    let o = RecipeOptions::default();
    let applicable = |p: &PlanRecord| -> Vec<Recipe> {
        Recipe::ALL
            .into_iter()
            .filter(|r| ggplot(*r, p, &o).is_ok())
            .collect()
    };
    assert_eq!(
        applicable(&calc),
        [
            Recipe::ConcTime,
            Recipe::TerminalFit,
            Recipe::Spaghetti,
            Recipe::MetricDistribution,
            Recipe::ScenarioDeltas
        ]
    );
    assert_eq!(
        applicable(&be),
        [
            Recipe::ConcTime,
            Recipe::Spaghetti,
            Recipe::MetricDistribution,
            Recipe::BeForest
        ]
    );
    assert_eq!(
        applicable(&out),
        [Recipe::ConcTime, Recipe::Spaghetti, Recipe::OutlierFlags]
    );
    assert!(ggplot(Recipe::BeForest, &calc, &o)
        .unwrap_err()
        .contains("be_summary.csv"));
    for (recipe, opts) in [
        (
            Recipe::ConcTime,
            RecipeOptions {
                color_by: Some("TREATMENT".into()),
                ..Default::default()
            },
        ),
        (
            Recipe::Spaghetti,
            RecipeOptions {
                color_by: Some("CONC".into()),
                ..Default::default()
            },
        ),
        (
            Recipe::TerminalFit,
            RecipeOptions {
                log_scale: true,
                ..Default::default()
            },
        ),
        (
            Recipe::MetricDistribution,
            RecipeOptions {
                metric: Some("vz".into()),
                ..Default::default()
            },
        ),
        (
            Recipe::ConcTime,
            RecipeOptions {
                save_as: Some("../plot.png".into()),
                ..Default::default()
            },
        ),
        (
            Recipe::ConcTime,
            RecipeOptions {
                save_as: Some("plot.svg".into()),
                ..Default::default()
            },
        ),
        (
            Recipe::ConcTime,
            RecipeOptions {
                max_profiles: Some(0),
                ..Default::default()
            },
        ),
        (
            Recipe::Spaghetti,
            RecipeOptions {
                max_profiles: Some(5),
                ..Default::default()
            },
        ),
    ] {
        assert!(ggplot(recipe, &calc, &opts).is_err(), "{recipe:?} {opts:?}");
    }
    for p in [&calc, &be, &out] {
        for r in applicable(p) {
            let c = ggplot(r, p, &o).unwrap();
            assert!(c.code.contains("library(ggplot2)"));
            assert!(c.code.contains("\nprint(p)\n"));
            assert!(c.code.contains(&format!("# ggsave(\"{}.png\"", r.token())));
            assert!(c.code.contains("not written by a"));
            assert!(c.code.contains(&c.shows) && c.code.contains(&c.does_not_show));
            assert!(!c.inputs.is_empty());
            for i in &c.inputs {
                assert!(c.code.contains(&format!("\"{i}\"")), "{r:?} reads {i}");
            }
            // ggplot2 and base R only (jsonlite through requireNamespace/::).
            assert_eq!(c.code.matches("library(").count(), 1, "{r:?}");
            let saved = ggplot(
                r,
                p,
                &RecipeOptions {
                    save_as: Some("plot.png".into()),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(saved.code.contains("\nggsave(\"plot.png\", p,"));
        }
    }
    let c = ggplot(Recipe::BeForest, &be, &o).unwrap();
    assert!(c.code.contains(".lower <- 0.8") && c.code.contains(".upper <- 1.25"));
    assert!(c.shows.contains("90% confidence interval"));
    let c = ggplot(Recipe::OutlierFlags, &out, &o).unwrap();
    assert!(c.does_not_show.contains("not evidence of a data error"));
    let c = ggplot(Recipe::TerminalFit, &calc, &o).unwrap();
    assert!(c
        .code
        .contains("exp(line$INTERCEPT - line$LAMBDA_Z * (line$ACTUAL_TIME - line$ANCHOR_TIME))"));
    assert!(c
        .does_not_show
        .contains("does not validate the terminal phase"));
    let c = ggplot(Recipe::MetricDistribution, &calc, &o).unwrap();
    assert!(c.does_not_show.contains("never pooled"));
}

#[test]
fn recipe_schema_is_snake_case() {
    assert_eq!(
        serde_json::to_value(Recipe::BeForest).unwrap(),
        json!("be_forest")
    );
    let r: Recipe = serde_json::from_value(json!("scenario_deltas")).unwrap();
    assert_eq!(r, Recipe::ScenarioDeltas);
    assert!(serde_json::from_value::<RecipeOptions>(json!({"colour": "x"})).is_err());
    let _ = schemars::schema_for!(RecipeOptions);
    let _ = schemars::schema_for!(Recipe);
}

#[test]
fn r_api_catalogue() {
    let all = r_api(None).unwrap();
    let names: Vec<&str> = all["functions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();
    for n in [
        "opnca",
        "terminal_rules",
        "blq_model",
        "imputation_model",
        "as.data.frame.opnca_fit",
        "diagnostics",
        "terminal_candidates",
        "validate_engines",
        "opnca_bioequivalence",
        "point_outlier_rules",
        "screen_outliers",
        "opnca_tensors",
        "check_data_format",
        "suggest_opnca_args",
        "opnca_app",
        "benchmark_opnca",
    ] {
        assert!(names.contains(&n), "{n} not catalogued");
    }
    for f in all["functions"].as_array().unwrap() {
        assert!(
            f["signature"].is_string() && f["summary"].is_string() && f["returns"].is_string(),
            "{}",
            f["name"]
        );
        for a in f["arguments"].as_array().unwrap() {
            assert!(a["name"].is_string() && a["meaning"].is_string());
            assert!(a["default"].is_string() || a["default"].is_null());
        }
    }
    let one = r_api(Some("opnca")).unwrap();
    assert_eq!(one["function"]["name"], "opnca");
    assert!(one["function"]["result_columns"]["plan_hash"].is_string());
    assert!(one["function"]["mcp_mapping"]["engine.exposure"].is_string());
    let err = r_api(Some("nope")).unwrap_err();
    assert!(err.contains("screen_outliers"));
}

#[test]
fn grouped_outlier_script_and_methods_state_the_comparison_strata() {
    let fx = fixture(
        "docs/assets/data/grouped_sample.csv",
        Mapping {
            groups: vec!["COHORT".into(), "DOSE".into()],
            ..mapping()
        },
        vec![],
    );
    let ds = dataset_of(&fx);
    let make = |group_by: Option<Vec<String>>| {
        make_plan(
            &fx,
            AnalysisKind::Outliers,
            &["auclast", "cmax"],
            json!({}),
            None,
            Some(OutlierOptions {
                group_by,
                ..OutlierOptions::default()
            }),
        )
    };

    let grouped = make(Some(vec!["DOSE".into()]));
    let s = script(&grouped, &ds, None).unwrap();
    // Only the selected column, labelled by its source name, goes to R.
    assert!(s.contains("group_by = c(\"DOSE\" = \"GROUP:DOSE\")"), "{s}");
    assert!(!s.contains("\"COHORT\" = \"GROUP:COHORT\""));
    // An R package that predates the argument fails with an explanation, not a bare error.
    assert!(s.contains("\"group_by\" %in% names(formals(opnca::screen_outliers))"));
    assert!(s.contains("opnca-r#55"));
    // Trajectory screening is attempted in every stratum, and the strata are cross-checked.
    assert!(s.contains(".run_trajectory <- TRUE"));
    assert!(!s.contains(">= 3L"));
    assert!(s.contains("comparison strata"));

    let pooled = make(None);
    let p = script(&pooled, &ds, None).unwrap();
    for absent in ["group_by", "comparison strata", "screen_outliers))"] {
        assert!(
            !p.contains(absent),
            "pooled script must not contain {absent:?}"
        );
    }
    assert!(p.contains(".run_trajectory <- length(unique(data$PROFILE_KEY)) >= 3L"));

    let signoff = Signoff {
        status: "absent".into(),
        review_id: None,
        mismatches: vec![],
        required: false,
        identity_verified: false,
    };
    let build = crate::build_info::current();
    let m = methods_markdown(&grouped, &ds, &signoff, build);
    assert!(m.contains("strata defined by DOSE"), "{m}");
    assert!(m.contains("not stratified"));
    assert!(!methods_markdown(&pooled, &ds, &signoff, build).contains("strata defined by"));
}
