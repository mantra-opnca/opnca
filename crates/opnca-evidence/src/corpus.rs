//! Loading, validating and digesting the corpus, and verifying published bundles.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{EvidenceError, Result};
use crate::model::{
    Claim, ClaimType, ImplementationCheck, Redistribution, ReviewState, Source, SourceStatus,
};

include!(concat!(env!("OUT_DIR"), "/corpus_files.rs"));

/// Source id of the pinned opnca repository. It is the only public source allowed an
/// empty `sha256`: the repository is pinned by the release commit, not by a fetched file.
pub const REPOSITORY_SOURCE_ID: &str = "opnca-repo";

/// Prefix required on every private (study-namespace) claim and source id.
pub const PRIVATE_PREFIX: &str = "study:";

/// Schema tag of [`BundleManifest`].
pub const BUNDLE_SCHEMA: &str = "opnca-evidence-bundle/v1";

/// Maximum excerpt length in characters.
pub const MAX_EXCERPT_CHARS: usize = 300;

/// The corpus directory of this crate's source tree (for maintainer commands run from a
/// checkout). Installed binaries should use [`Corpus::embedded`].
pub const SOURCE_CORPUS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/corpus");

/// Revision and review state of one claim, as recorded in a bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleClaimState {
    /// Claim revision.
    pub revision: u32,
    /// Review state at publication.
    pub state: ReviewState,
    /// SHA-256 of the claim statement (detects wording changes without a revision bump).
    pub statement_sha256: String,
    /// Setting keys the claim bears on.
    #[serde(default)]
    pub settings: Vec<String>,
    /// Claim type.
    pub claim_type: ClaimType,
}

/// An immutable, published corpus version (`corpus/bundles/<version>.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    /// Always [`BUNDLE_SCHEMA`].
    pub schema_version: String,
    /// Bundle version (also the file stem).
    pub version: String,
    /// Publication date (`YYYY-MM-DD`).
    pub created: String,
    /// Corpus-relative path to SHA-256 of every public source and claim file.
    pub files: BTreeMap<String, String>,
    /// Claim id to its revision and review state.
    pub claim_states: BTreeMap<String, BundleClaimState>,
    /// SHA-256 over the canonical JSON of `files`.
    pub digest: String,
}

/// Result of comparing a published bundle with the loaded corpus files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BundleVerification {
    /// Bundle version checked.
    pub version: String,
    /// Whether the loaded files are exactly the bundle's files.
    pub ok: bool,
    /// Whether the manifest's own `digest` matches its `files` map.
    pub manifest_digest_valid: bool,
    /// Digest recorded in the manifest.
    pub bundle_digest: String,
    /// Digest of the loaded files.
    pub current_digest: String,
    /// Files listed in the bundle but not loaded.
    pub missing: Vec<String>,
    /// Files loaded but not in the bundle.
    pub added: Vec<String>,
    /// Files whose SHA-256 differs.
    pub changed: Vec<String>,
}

/// A loaded, validated evidence corpus.
#[derive(Debug, Clone)]
pub struct Corpus {
    pub(crate) sources: BTreeMap<String, Source>,
    pub(crate) claims: BTreeMap<String, Claim>,
    pub(crate) claim_paths: BTreeMap<String, String>,
    pub(crate) files: BTreeMap<String, String>,
    pub(crate) bundles: BTreeMap<String, BundleManifest>,
    pub(crate) private_sources: BTreeMap<String, Source>,
    pub(crate) private_claims: BTreeMap<String, Claim>,
}

/// SHA-256 (lowercase hex) of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// SHA-256 of a text file's contents with CRLF normalised to LF, so the digest does not
/// depend on a platform's line-ending checkout settings.
pub fn file_sha256(text: &str) -> String {
    sha256_hex(text.replace("\r\n", "\n").as_bytes())
}

/// Digest of a `files` map: SHA-256 over its canonical (sorted-key, compact) JSON.
pub fn files_digest(files: &BTreeMap<String, String>) -> String {
    sha256_hex(
        serde_json::to_string(files)
            .expect("string map serializes")
            .as_bytes(),
    )
}

fn walk(dir: &Path, base: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(EvidenceError::io(dir, e)),
    };
    let mut paths = Vec::new();
    for entry in entries {
        paths.push(entry.map_err(|e| EvidenceError::io(dir, e))?.path());
    }
    paths.sort();
    for path in paths {
        let meta = fs::symlink_metadata(&path).map_err(|e| EvidenceError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            // Never follow links out of the evidence directory.
            continue;
        }
        if meta.is_dir() {
            walk(&path, base, out)?;
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("toml") | Some("json")
        ) {
            let rel = path
                .strip_prefix(base)
                .expect("walked under base")
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel, path));
        }
    }
    Ok(())
}

/// Read every `sources/`, `claims/` and `bundles/` file under `dir`.
fn read_dir_files(dir: &Path) -> Result<Vec<(String, String)>> {
    if !dir.is_dir() {
        return Err(EvidenceError::io(
            dir,
            std::io::Error::new(std::io::ErrorKind::NotFound, "not a directory"),
        ));
    }
    let mut found = Vec::new();
    for root in ["sources", "claims", "bundles"] {
        walk(&dir.join(root), dir, &mut found)?;
    }
    found
        .into_iter()
        .map(|(rel, abs)| {
            fs::read_to_string(&abs)
                .map(|text| (rel, text))
                .map_err(|e| EvidenceError::io(abs, e))
        })
        .collect()
}

struct Parsed {
    sources: Vec<(String, Source)>,
    claims: Vec<(String, Claim)>,
    bundles: Vec<(String, BundleManifest)>,
    files: BTreeMap<String, String>,
}

fn parse_files<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Parsed> {
    let mut parsed = Parsed {
        sources: Vec::new(),
        claims: Vec::new(),
        bundles: Vec::new(),
        files: BTreeMap::new(),
    };
    for (rel, text) in files {
        let parse_err = |message: String| EvidenceError::Parse {
            path: rel.to_string(),
            message,
        };
        if rel.starts_with("bundles/") {
            if rel.ends_with(".diff.json") || !rel.ends_with(".json") {
                continue;
            }
            let manifest: BundleManifest =
                serde_json::from_str(text).map_err(|e| parse_err(e.to_string()))?;
            parsed.bundles.push((rel.to_string(), manifest));
            continue;
        }
        if !rel.ends_with(".toml") {
            continue;
        }
        if rel.starts_with("sources/") {
            let source: Source = toml::from_str(text).map_err(|e| parse_err(e.to_string()))?;
            parsed.sources.push((rel.to_string(), source));
        } else if rel.starts_with("claims/") {
            let claim: Claim = toml::from_str(text).map_err(|e| parse_err(e.to_string()))?;
            parsed.claims.push((rel.to_string(), claim));
        } else {
            continue;
        }
        parsed.files.insert(rel.to_string(), file_sha256(text));
    }
    Ok(parsed)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':'))
}

pub(crate) fn valid_date(date: &str) -> bool {
    let b = date.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

fn valid_setting_key(key: &str) -> bool {
    let mut parts = key.split('.');
    let ok = |p: Option<&str>| {
        p.is_some_and(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        })
    };
    ok(parts.next()) && ok(parts.next()) && parts.next().is_none()
}

fn check_source(source: &Source, private: bool, errors: &mut Vec<String>) {
    let at = format!("source {:?}", source.id);
    if !valid_id(&source.id) {
        errors.push(format!("{at}: invalid id"));
    }
    if private != source.id.starts_with(PRIVATE_PREFIX) {
        errors.push(if private {
            format!("{at}: private source ids must start with {PRIVATE_PREFIX:?}")
        } else {
            format!(
                "{at}: ids starting with {PRIVATE_PREFIX:?} are reserved for the private namespace"
            )
        });
    }
    if (source.redistribution == Redistribution::Private) != private {
        errors.push(format!(
            "{at}: redistribution = \"private\" is required for, and only allowed on, private sources"
        ));
    }
    for (field, value) in [
        ("title", &source.title),
        ("issuer", &source.issuer),
        ("url", &source.url),
        ("jurisdiction", &source.jurisdiction),
    ] {
        if value.trim().is_empty() {
            errors.push(format!("{at}: {field} is empty"));
        }
    }
    let hex_ok = source.sha256.len() == 64
        && source
            .sha256
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c));
    let empty_allowed = private || source.id == REPOSITORY_SOURCE_ID;
    if !(hex_ok || (source.sha256.is_empty() && empty_allowed)) {
        errors.push(format!(
            "{at}: sha256 must be 64 lowercase hex characters (empty only for {REPOSITORY_SOURCE_ID:?} and private sources)"
        ));
    }
}

fn check_implementation_check(check: &ImplementationCheck, at: &str, errors: &mut Vec<String>) {
    match check {
        ImplementationCheck::SettingDefault { key, .. } => {
            if !valid_setting_key(key) {
                errors.push(format!(
                    "{at}: implementation_check key {key:?} is not a setting key"
                ));
            }
        }
        ImplementationCheck::SettingValues { key, values } => {
            if !valid_setting_key(key) {
                errors.push(format!(
                    "{at}: implementation_check key {key:?} is not a setting key"
                ));
            }
            if values.is_empty() || values.iter().any(|v| v.trim().is_empty()) {
                errors.push(format!(
                    "{at}: implementation_check values must be non-empty"
                ));
            }
        }
        ImplementationCheck::MetricSupported { metric, .. } => {
            if metric.trim().is_empty() {
                errors.push(format!("{at}: implementation_check metric is empty"));
            }
        }
        ImplementationCheck::CombinationRejected {
            settings,
            error_code,
        } => {
            if settings.is_empty() {
                errors.push(format!("{at}: implementation_check settings are empty"));
            }
            for key in settings.keys() {
                if !valid_setting_key(key) {
                    errors.push(format!(
                        "{at}: implementation_check key {key:?} is not a setting key"
                    ));
                }
            }
            if error_code.is_empty()
                || !error_code
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c == '_')
            {
                errors.push(format!(
                    "{at}: implementation_check error_code must be a snake_case token"
                ));
            }
        }
        ImplementationCheck::DocumentedLimit { path, needle } => {
            let bad = path.is_empty()
                || path.starts_with('/')
                || path.contains('\\')
                || path.contains(':')
                || path.split('/').any(|p| p == ".." || p.is_empty());
            if bad {
                errors.push(format!(
                    "{at}: documented_limit path {path:?} must be workspace-relative with '/' separators"
                ));
            }
            if needle.is_empty() {
                errors.push(format!("{at}: documented_limit needle is empty"));
            }
        }
    }
}

fn check_claim(
    claim: &Claim,
    private: bool,
    source_of: &dyn Fn(&str) -> Option<Source>,
    claim_exists: &dyn Fn(&str) -> bool,
    conflicts_of: &dyn Fn(&str) -> Option<Vec<String>>,
    errors: &mut Vec<String>,
) {
    let at = format!("claim {:?}", claim.id);
    if !valid_id(&claim.id) {
        errors.push(format!("{at}: invalid id"));
    }
    if private {
        if !claim.id.starts_with(PRIVATE_PREFIX) {
            errors.push(format!(
                "{at}: private claim ids must start with {PRIVATE_PREFIX:?}"
            ));
        }
        if claim.claim_type != ClaimType::StudyProtocol {
            errors.push(format!(
                "{at}: private claims must have type study_protocol"
            ));
        }
    } else {
        if claim.id.starts_with(PRIVATE_PREFIX) {
            errors.push(format!(
                "{at}: ids starting with {PRIVATE_PREFIX:?} are reserved for the private namespace"
            ));
        }
        if claim.claim_type == ClaimType::StudyProtocol {
            errors.push(format!(
                "{at}: study_protocol claims belong in a private study namespace"
            ));
        }
    }
    if claim.revision == 0 {
        errors.push(format!("{at}: revision must be >= 1"));
    }
    if claim.statement.trim().is_empty() {
        errors.push(format!("{at}: statement is empty"));
    }
    match source_of(&claim.source.id) {
        None => errors.push(format!("{at}: unknown source {:?}", claim.source.id)),
        Some(source) => {
            let excerpt = &claim.source.excerpt;
            if !excerpt.is_empty() {
                if source.redistribution == Redistribution::LinkOnly {
                    errors.push(format!(
                        "{at}: source {:?} is link_only, so the excerpt must be empty",
                        source.id
                    ));
                }
                if excerpt.chars().count() > MAX_EXCERPT_CHARS {
                    errors.push(format!(
                        "{at}: excerpt exceeds {MAX_EXCERPT_CHARS} characters"
                    ));
                }
            }
        }
    }
    if claim.source.section.trim().is_empty() {
        errors.push(format!("{at}: source.section is empty"));
    }
    for id in &claim.related {
        if !claim_exists(id) {
            errors.push(format!("{at}: related claim {id:?} does not exist"));
        }
    }
    for id in &claim.conflicts {
        if id == &claim.id {
            errors.push(format!("{at}: a claim cannot conflict with itself"));
        } else {
            match conflicts_of(id) {
                None => errors.push(format!("{at}: conflicting claim {id:?} does not exist")),
                Some(theirs) if !theirs.contains(&claim.id) => errors.push(format!(
                    "{at}: conflict with {id:?} must be listed on both claims"
                )),
                Some(_) => {}
            }
        }
    }
    for (dim, values) in claim.applicability.restricted() {
        if values.is_empty() || values.iter().any(|v| v.trim().is_empty()) {
            errors.push(format!(
                "{at}: applicability.{dim} must be omitted or list non-empty values"
            ));
        }
    }
    for key in &claim.settings {
        if !valid_setting_key(key) {
            errors.push(format!("{at}: settings entry {key:?} is not a setting key"));
        }
    }
    let is_fact = claim.claim_type == ClaimType::ImplementationFact;
    match (&claim.implementation_check, is_fact) {
        (None, true) => errors.push(format!(
            "{at}: implementation_fact claims require an implementation_check"
        )),
        (Some(_), false) => errors.push(format!(
            "{at}: implementation_check is only allowed on implementation_fact claims"
        )),
        (Some(check), true) => check_implementation_check(check, &at, errors),
        (None, false) => {}
    }
    if is_fact && claim.material.is_none() {
        errors.push(format!("{at}: implementation_fact claims require material"));
    }
    let review = &claim.review;
    match review.state {
        ReviewState::VerifiedByTest if !is_fact => errors.push(format!(
            "{at}: verified_by_test is only valid for implementation_fact claims"
        )),
        ReviewState::Reviewed | ReviewState::Published
            if review.reviewer.trim().is_empty() || review.reviewed_at.trim().is_empty() =>
        {
            errors.push(format!(
                "{at}: state {} requires reviewer and reviewed_at",
                review.state.as_str()
            ))
        }
        _ => {}
    }
    for (field, date) in [
        ("drafted_at", &review.drafted_at),
        ("reviewed_at", &review.reviewed_at),
    ] {
        if !date.is_empty() && !valid_date(date) {
            errors.push(format!("{at}: review.{field} must be YYYY-MM-DD"));
        }
    }
    for event in &review.history {
        if event.revision > claim.revision || event.revision == 0 {
            errors.push(format!(
                "{at}: review history refers to revision {} (claim is at {})",
                event.revision, claim.revision
            ));
        }
        if !valid_date(&event.date) || event.reviewer.trim().is_empty() {
            errors.push(format!(
                "{at}: review history entries need a reviewer and a YYYY-MM-DD date"
            ));
        }
    }
}

impl Corpus {
    /// The corpus compiled into this crate (works offline, without a checkout).
    pub fn embedded() -> Result<Corpus> {
        Self::from_files(CORPUS_FILES.iter().copied())
    }

    /// Load and validate a corpus directory containing `sources/`, `claims/` and
    /// (optionally) `bundles/`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Corpus> {
        let files = read_dir_files(dir.as_ref())?;
        Self::from_files(files.iter().map(|(p, t)| (p.as_str(), t.as_str())))
    }

    /// Load and validate a corpus from `(corpus-relative path, contents)` pairs.
    pub fn from_files<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Corpus> {
        let parsed = parse_files(files)?;
        let mut errors = Vec::new();
        let mut sources = BTreeMap::new();
        for (path, source) in parsed.sources {
            if let Some(prev) = sources.insert(source.id.clone(), source) {
                errors.push(format!("{path}: duplicate source id {:?}", prev.id));
            }
        }
        let mut claims = BTreeMap::new();
        let mut claim_paths = BTreeMap::new();
        for (path, claim) in parsed.claims {
            claim_paths.insert(claim.id.clone(), path.clone());
            if let Some(prev) = claims.insert(claim.id.clone(), claim) {
                errors.push(format!("{path}: duplicate claim id {:?}", prev.id));
            }
        }
        for source in sources.values() {
            check_source(source, false, &mut errors);
            for id in source.supersedes.iter().chain(&source.superseded_by) {
                if !sources.contains_key(id) {
                    errors.push(format!(
                        "source {:?}: supersession link {id:?} does not exist",
                        source.id
                    ));
                }
            }
        }
        let source_of = |id: &str| sources.get(id).cloned();
        let claim_exists = |id: &str| claims.contains_key(id);
        let conflicts_of = |id: &str| claims.get(id).map(|c: &Claim| c.conflicts.clone());
        for claim in claims.values() {
            check_claim(
                claim,
                false,
                &source_of,
                &claim_exists,
                &conflicts_of,
                &mut errors,
            );
        }
        let mut bundles = BTreeMap::new();
        for (path, manifest) in parsed.bundles {
            let stem = path
                .trim_start_matches("bundles/")
                .trim_end_matches(".json")
                .to_string();
            if manifest.schema_version != BUNDLE_SCHEMA {
                errors.push(format!("{path}: schema_version must be {BUNDLE_SCHEMA:?}"));
            }
            if manifest.version != stem {
                errors.push(format!(
                    "{path}: version {:?} does not match the file name",
                    manifest.version
                ));
            }
            bundles.insert(stem, manifest);
        }
        if !errors.is_empty() {
            return Err(EvidenceError::Invalid(errors));
        }
        Ok(Corpus {
            sources,
            claims,
            claim_paths,
            files: parsed.files,
            bundles,
            private_sources: BTreeMap::new(),
            private_claims: BTreeMap::new(),
        })
    }

    /// Add a study-private namespace from `dir` (with `sources/` and `claims/`
    /// subdirectories; either may be absent). Private claims must have type
    /// `study_protocol` and ids starting with `study:`; private sources must use
    /// `redistribution = "private"` and ids starting with `study:`. Private records are
    /// searchable only with [`crate::SearchRequest::include_private`], never change the
    /// public corpus digest, and are never written into bundles.
    pub fn with_private_dir(mut self, dir: impl AsRef<Path>) -> Result<Corpus> {
        let dir = dir.as_ref();
        let mut found = Vec::new();
        for root in ["sources", "claims"] {
            walk(&dir.join(root), dir, &mut found)?;
        }
        let mut texts = Vec::new();
        for (rel, abs) in found {
            let text = fs::read_to_string(&abs).map_err(|e| EvidenceError::io(&abs, e))?;
            texts.push((format!("private/{rel}"), rel, text));
        }
        let mut errors = Vec::new();
        let mut psources = BTreeMap::new();
        let mut pclaims = BTreeMap::new();
        for (label, rel, text) in &texts {
            let parse_err = |message: String| EvidenceError::Parse {
                path: label.clone(),
                message,
            };
            if !rel.ends_with(".toml") {
                continue;
            }
            if rel.starts_with("sources/") {
                let s: Source = toml::from_str(text).map_err(|e| parse_err(e.to_string()))?;
                if self.sources.contains_key(&s.id) || psources.contains_key(&s.id) {
                    errors.push(format!("{label}: duplicate source id {:?}", s.id));
                }
                psources.insert(s.id.clone(), s);
            } else {
                let c: Claim = toml::from_str(text).map_err(|e| parse_err(e.to_string()))?;
                if self.claims.contains_key(&c.id) || pclaims.contains_key(&c.id) {
                    errors.push(format!("{label}: duplicate claim id {:?}", c.id));
                }
                pclaims.insert(c.id.clone(), c);
            }
        }
        for source in psources.values() {
            check_source(source, true, &mut errors);
        }
        let source_of = |id: &str| psources.get(id).or_else(|| self.sources.get(id)).cloned();
        let claim_exists = |id: &str| pclaims.contains_key(id) || self.claims.contains_key(id);
        let conflicts_of = |id: &str| {
            pclaims
                .get(id)
                .map(|c: &Claim| c.conflicts.clone())
                // A private claim may conflict with a public one without the public
                // corpus naming it (the public corpus never references private ids).
                .or_else(|| {
                    self.claims
                        .get(id)
                        .map(|_| pclaims_ids_conflicting(&pclaims, id))
                })
        };
        for claim in pclaims.values() {
            check_claim(
                claim,
                true,
                &source_of,
                &claim_exists,
                &conflicts_of,
                &mut errors,
            );
        }
        if !errors.is_empty() {
            return Err(EvidenceError::Invalid(errors));
        }
        self.private_sources = psources;
        self.private_claims = pclaims;
        Ok(self)
    }

    /// Public claims, by id.
    pub fn claims(&self) -> impl Iterator<Item = &Claim> {
        self.claims.values()
    }

    /// Public sources, by id.
    pub fn sources(&self) -> impl Iterator<Item = &Source> {
        self.sources.values()
    }

    /// Private (study-namespace) claims, if a private directory was loaded.
    pub fn private_claims(&self) -> impl Iterator<Item = &Claim> {
        self.private_claims.values()
    }

    /// A claim by id (public, then private).
    pub fn claim(&self, id: &str) -> Option<&Claim> {
        self.claims.get(id).or_else(|| self.private_claims.get(id))
    }

    /// A source by id (public, then private).
    pub fn source(&self, id: &str) -> Option<&Source> {
        self.sources
            .get(id)
            .or_else(|| self.private_sources.get(id))
    }

    /// Corpus-relative file path of a public claim.
    pub fn claim_path(&self, id: &str) -> Option<&str> {
        self.claim_paths.get(id).map(String::as_str)
    }

    /// Every implementation-fact claim (each carries an `implementation_check`).
    pub fn implementation_facts(&self) -> Vec<&Claim> {
        self.claims
            .values()
            .filter(|c| c.claim_type == ClaimType::ImplementationFact)
            .collect()
    }

    /// Public claims that list `key` in their `settings`, ordered by id.
    pub fn claims_for_setting(&self, key: &str) -> Vec<&Claim> {
        self.claims
            .values()
            .filter(|c| c.settings.iter().any(|s| s == key))
            .collect()
    }

    /// Corpus-relative path to SHA-256 (CRLF-normalised) of every public source and
    /// claim file. Bundles and private files are not included.
    pub fn files(&self) -> &BTreeMap<String, String> {
        &self.files
    }

    /// Digest of the currently loaded public files (see [`files_digest`]). Available
    /// whether or not any bundle has been published.
    pub fn current_digest(&self) -> String {
        files_digest(&self.files)
    }

    /// Published bundle manifests, by version.
    pub fn bundles(&self) -> &BTreeMap<String, BundleManifest> {
        &self.bundles
    }

    /// The most recent bundle by `created`, then version.
    pub fn latest_bundle(&self) -> Option<&BundleManifest> {
        self.bundles
            .values()
            .max_by(|a, b| (&a.created, &a.version).cmp(&(&b.created, &b.version)))
    }

    /// Whether a claim is stale: its source is withdrawn or superseded, or the claim
    /// itself is superseded or withdrawn. Returns the reason.
    pub fn stale_reason(&self, claim: &Claim) -> Option<String> {
        match claim.review.state {
            ReviewState::Superseded => return Some("claim superseded".into()),
            ReviewState::Withdrawn => return Some("claim withdrawn".into()),
            _ => {}
        }
        let source = self.source(&claim.source.id)?;
        if source.status == SourceStatus::Withdrawn {
            return Some(format!("source {} withdrawn", source.id));
        }
        if !source.superseded_by.is_empty() {
            return Some(format!(
                "source {} superseded by {}",
                source.id,
                source.superseded_by.join(", ")
            ));
        }
        None
    }

    /// Compare the published bundle `version` with the loaded files.
    pub fn verify_bundle(&self, version: &str) -> Result<BundleVerification> {
        let manifest = self
            .bundles
            .get(version)
            .ok_or_else(|| EvidenceError::UnknownBundle(version.to_string()))?;
        let missing: Vec<String> = manifest
            .files
            .keys()
            .filter(|p| !self.files.contains_key(*p))
            .cloned()
            .collect();
        let added: Vec<String> = self
            .files
            .keys()
            .filter(|p| !manifest.files.contains_key(*p))
            .cloned()
            .collect();
        let changed: Vec<String> = manifest
            .files
            .iter()
            .filter(|(p, h)| self.files.get(*p).is_some_and(|cur| cur != *h))
            .map(|(p, _)| p.clone())
            .collect();
        let manifest_digest_valid = files_digest(&manifest.files) == manifest.digest;
        Ok(BundleVerification {
            version: version.to_string(),
            ok: missing.is_empty()
                && added.is_empty()
                && changed.is_empty()
                && manifest_digest_valid,
            manifest_digest_valid,
            bundle_digest: manifest.digest.clone(),
            current_digest: self.current_digest(),
            missing,
            added,
            changed,
        })
    }

    /// Build (without writing) the manifest of the loaded public corpus.
    pub fn manifest(&self, version: &str, created: &str) -> BundleManifest {
        let claim_states = self
            .claims
            .values()
            .map(|c| {
                (
                    c.id.clone(),
                    BundleClaimState {
                        revision: c.revision,
                        state: c.review.state,
                        statement_sha256: sha256_hex(c.statement.as_bytes()),
                        settings: c.settings.clone(),
                        claim_type: c.claim_type,
                    },
                )
            })
            .collect();
        BundleManifest {
            schema_version: BUNDLE_SCHEMA.into(),
            version: version.to_string(),
            created: created.to_string(),
            files: self.files.clone(),
            claim_states,
            digest: self.current_digest(),
        }
    }

    /// Distinct values used for each applicability dimension across the loaded claims
    /// (public and private). Used to tell callers when a context value is unknown.
    pub fn vocabulary(&self) -> BTreeMap<&'static str, BTreeSet<String>> {
        let mut vocab: BTreeMap<&'static str, BTreeSet<String>> = BTreeMap::new();
        for claim in self.claims.values().chain(self.private_claims.values()) {
            for (dim, values) in claim.applicability.restricted() {
                vocab
                    .entry(dim)
                    .or_default()
                    .extend(values.iter().map(|v| crate::search::normalize(v)));
            }
        }
        vocab
    }
}

/// Ids of private claims that list `public_id` as a conflict (makes the symmetry check
/// pass for private-to-public conflicts, which only the private side can record).
fn pclaims_ids_conflicting(pclaims: &BTreeMap<String, Claim>, public_id: &str) -> Vec<String> {
    pclaims
        .values()
        .filter(|c| c.conflicts.iter().any(|x| x == public_id))
        .map(|c| c.id.clone())
        .collect()
}
