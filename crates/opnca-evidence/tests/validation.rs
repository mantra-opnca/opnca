//! Load-time validation rules.

use opnca_evidence::*;

const SOURCE: &str = r#"id = "src"
issuer = "Fixture"
title = "Fixture source"
document_version = "1"
status = "final"
url = "https://example.invalid/src"
jurisdiction = "ich"
language = "en"
retrieved_at = "2026-11-02"
verified_at = "2026-11-02"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
media_type = "application/pdf"
redistribution = "link_only"
"#;

fn claim(id: &str, extra_top: &str, extra_tables: &str, review: &str) -> String {
    format!(
        r#"id = "{id}"
revision = 1
type = "regulatory_guidance"
strength = "recommendation"
statement = "A statement."
{extra_top}

[source]
id = "src"
section = "1"

{extra_tables}

[review]
{review}
"#
    )
}

const PROPOSED: &str = "state = \"proposed\"";

fn load(claims: &[(&str, String)]) -> Result<Corpus> {
    load_with_source(SOURCE, claims)
}

fn load_with_source(source: &str, claims: &[(&str, String)]) -> Result<Corpus> {
    let mut files: Vec<(String, String)> = vec![("sources/src.toml".into(), source.into())];
    for (name, text) in claims {
        files.push((format!("claims/{name}.toml"), text.clone()));
    }
    Corpus::from_files(files.iter().map(|(p, t)| (p.as_str(), t.as_str())))
}

fn invalid(result: Result<Corpus>, needle: &str) {
    match result {
        Err(e) => {
            let text = e.to_string();
            assert!(text.contains(needle), "expected {needle:?} in: {text}");
        }
        Ok(_) => panic!("expected an error containing {needle:?}"),
    }
}

#[test]
fn minimal_corpus_is_valid() {
    let corpus = load(&[("a", claim("a", "", "", PROPOSED))]).unwrap();
    assert_eq!(corpus.claims().count(), 1);
    assert_eq!(corpus.files().len(), 2);
    assert_eq!(corpus.current_digest().len(), 64);
}

#[test]
fn unknown_keys_are_rejected() {
    invalid(
        load(&[("a", claim("a", "colour = \"red\"", "", PROPOSED))]),
        "unknown field",
    );
    invalid(
        load(&[(
            "a",
            claim("a", "", "[applicability]\nspecies = [\"rat\"]", PROPOSED),
        )]),
        "unknown field",
    );
}

#[test]
fn duplicate_ids_and_dangling_references_are_rejected() {
    invalid(
        load(&[
            ("a", claim("a", "", "", PROPOSED)),
            ("a2", claim("a", "", "", PROPOSED)),
        ]),
        "duplicate claim id",
    );
    invalid(
        load(&[("a", claim("a", "related = [\"ghost\"]", "", PROPOSED))]),
        "related claim \"ghost\" does not exist",
    );
    invalid(
        load(&[(
            "a",
            claim("a", "", "", PROPOSED).replace("id = \"src\"", "id = \"nope\""),
        )]),
        "unknown source",
    );
}

#[test]
fn conflicts_must_be_symmetric() {
    invalid(
        load(&[
            ("a", claim("a", "conflicts = [\"b\"]", "", PROPOSED)),
            ("b", claim("b", "", "", PROPOSED)),
        ]),
        "must be listed on both claims",
    );
    load(&[
        ("a", claim("a", "conflicts = [\"b\"]", "", PROPOSED)),
        ("b", claim("b", "conflicts = [\"a\"]", "", PROPOSED)),
    ])
    .unwrap();
}

#[test]
fn review_state_rules() {
    invalid(
        load(&[("a", claim("a", "", "", "state = \"reviewed\""))]),
        "requires reviewer and reviewed_at",
    );
    invalid(
        load(&[("a", claim("a", "", "", "state = \"verified_by_test\""))]),
        "verified_by_test is only valid for implementation_fact",
    );
    load(&[(
        "a",
        claim(
            "a",
            "",
            "",
            "state = \"published\"\nreviewer = \"R\"\nreviewed_at = \"2026-11-02\"",
        ),
    )])
    .unwrap();
}

#[test]
fn excerpts_respect_redistribution_and_length() {
    let with_excerpt = |excerpt: &str| {
        claim("a", "", "", PROPOSED).replace(
            "section = \"1\"",
            &format!("section = \"1\"\nexcerpt = \"{excerpt}\""),
        )
    };
    invalid(load(&[("a", with_excerpt("short quote"))]), "link_only");
    let permitted = SOURCE.replace("link_only", "excerpts_permitted");
    load_with_source(&permitted, &[("a", with_excerpt("short quote"))]).unwrap();
    invalid(
        load_with_source(&permitted, &[("a", with_excerpt(&"x".repeat(301)))]),
        "exceeds 300",
    );
}

#[test]
fn empty_statement_and_empty_applicability_lists_are_rejected() {
    invalid(
        load(&[(
            "a",
            claim("a", "", "", PROPOSED).replace("A statement.", "  "),
        )]),
        "statement is empty",
    );
    invalid(
        load(&[(
            "a",
            claim("a", "", "[applicability]\npurpose = []", PROPOSED),
        )]),
        "applicability.purpose",
    );
}

#[test]
fn implementation_facts_need_material_and_a_check() {
    let fact = |top: &str, tables: &str| {
        claim("a", top, tables, "state = \"verified_by_test\"")
            .replace("regulatory_guidance", "implementation_fact")
    };
    invalid(
        load(&[("a", fact("material = \"implemented_tested\"", ""))]),
        "require an implementation_check",
    );
    invalid(
        load(&[(
            "a",
            fact(
                "",
                "[implementation_check]\nkind = \"metric_supported\"\nmetric = \"c0\"\nsupported = false",
            ),
        )]),
        "require material",
    );
    let ok = fact(
        "material = \"implemented_tested\"",
        "[implementation_check]\nkind = \"setting_default\"\nkey = \"terminal.min_points\"\nvalue = 3",
    );
    let corpus = load(&[("a", ok)]).unwrap();
    assert_eq!(
        corpus.claim("a").unwrap().implementation_check,
        Some(ImplementationCheck::SettingDefault {
            key: "terminal.min_points".into(),
            value: serde_json::json!(3),
        })
    );
    invalid(
        load(&[(
            "a",
            fact(
                "material = \"implemented_tested\"",
                "[implementation_check]\nkind = \"documented_limit\"\npath = \"../etc/passwd\"\nneedle = \"x\"",
            ),
        )]),
        "workspace-relative",
    );
    invalid(
        load(&[(
            "a",
            fact(
                "material = \"implemented_tested\"",
                "[implementation_check]\nkind = \"setting_default\"\nkey = \"x\"\nvalue = 1\nextra = 2",
            ),
        )]),
        "unknown field",
    );
    invalid(
        load(&[(
            "a",
            claim(
                "a",
                "",
                "[implementation_check]\nkind = \"metric_supported\"\nmetric = \"c0\"\nsupported = false",
                PROPOSED,
            ),
        )]),
        "only allowed on implementation_fact",
    );
}

#[test]
fn sha256_rules() {
    invalid(
        load_with_source(&SOURCE.replace(&"0".repeat(64), ""), &[]),
        "sha256",
    );
    let repo = SOURCE
        .replace("id = \"src\"", &format!("id = \"{REPOSITORY_SOURCE_ID}\""))
        .replace(&"0".repeat(64), "");
    load_with_source(&repo, &[]).unwrap();
}

#[test]
fn public_corpus_cannot_use_the_private_namespace() {
    invalid(
        load(&[("a", claim("study:a", "", "", PROPOSED))]),
        "reserved for the private namespace",
    );
    invalid(
        load(&[(
            "a",
            claim("a", "", "", PROPOSED).replace("regulatory_guidance", "study_protocol"),
        )]),
        "private study namespace",
    );
}

#[test]
fn settings_keys_must_be_dotted() {
    invalid(
        load(&[(
            "a",
            claim("a", "settings = [\"BLQ Terminal\"]", "", PROPOSED),
        )]),
        "not a setting key",
    );
}
