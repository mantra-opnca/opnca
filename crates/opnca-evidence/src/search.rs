//! Deterministic, abstaining retrieval: lexical BM25 relevance followed by explicit
//! applicability checks against the caller's context.
//!
//! The algorithm never treats a missing context value as a wildcard, never ranks by
//! anything but the BM25 score and the claim id, and returns an explicit non-answer
//! outcome (`context_needed`, `out_of_scope`, `conflict`, `stale_review`,
//! `no_supported_answer`) whenever no served claim fully applies. It is a retrieval
//! contract, not a guarantee about how a consuming agent will use the result.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::corpus::Corpus;
use crate::error::{EvidenceError, Result};
use crate::model::{Claim, ClaimType, ReviewState, Source, SourceStatus, Strength, DIMENSIONS};

/// BM25 term-frequency saturation.
pub const BM25_K1: f64 = 1.2;
/// BM25 length normalisation.
pub const BM25_B: f64 = 0.75;
/// A claim is relevant only if its score is positive and at least this fraction of the
/// best score over the whole corpus index (including claims not served to this request).
/// This keeps weak incidental matches from standing in for a better-matching claim that
/// is unreviewed, stale or out of scope.
pub const RELATIVE_CUTOFF: f64 = 0.3;
/// A claim is relevant only if the query terms it contains carry at least this share of
/// the query's total IDF weight. Terms that occur nowhere in the corpus carry the most
/// weight, so a question about something the corpus does not cover abstains instead of
/// matching on its generic words. Rephrasing with the corpus's own terms (reported in
/// the notes) is the intended remedy.
pub const MIN_COVERAGE: f64 = 0.5;
/// Default number of hits.
pub const DEFAULT_LIMIT: usize = 10;
/// Maximum number of hits.
pub const MAX_LIMIT: usize = 50;

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been",
    "explain", "give", "help", "know", "like", "need", "please", "show", "tell", "want", "before",
    "being", "but", "by", "can", "could", "do", "does", "doing", "done", "e", "eg", "for", "from",
    "g", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "me",
    "might", "must", "my", "of", "on", "or", "our", "should", "so", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to", "under", "use",
    "used", "using", "was", "we", "were", "what", "when", "where", "which", "while", "who", "why",
    "will", "with", "would", "you", "your",
];

/// The study context a question is asked in. Every field is optional; a claim that
/// restricts a dimension the context leaves unset is reported as needing that context.
/// Values are compared case-insensitively with `-` and spaces read as `_`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Context {
    /// Analysis purpose, e.g. `bioequivalence`, `relative_bioavailability`,
    /// `descriptive_nca`, `bioanalysis`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
    /// Dosage form, e.g. `oral_immediate_release`, `oral_modified_release`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dosage_form: Option<String>,
    /// Route, e.g. `extravascular`, `iv_bolus`, `iv_infusion`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    /// Population, e.g. `human`, `nonclinical`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<String>,
    /// Regimen, e.g. `single_dose`, `steady_state`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regimen: Option<String>,
    /// Design, e.g. `crossover`, `parallel`, `replicate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design: Option<String>,
    /// Jurisdiction, e.g. `ich`, `eu`, `us`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jurisdiction: Option<String>,
    /// Matrix, e.g. `plasma`, `urine`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<String>,
}

impl Context {
    fn get(&self, dim: &str) -> Option<&str> {
        match dim {
            "purpose" => self.purpose.as_deref(),
            "dosage_form" => self.dosage_form.as_deref(),
            "route" => self.route.as_deref(),
            "population" => self.population.as_deref(),
            "regimen" => self.regimen.as_deref(),
            "design" => self.design.as_deref(),
            "jurisdiction" => self.jurisdiction.as_deref(),
            "matrix" => self.matrix.as_deref(),
            _ => None,
        }
        .filter(|v| !v.trim().is_empty())
    }
}

fn default_limit() -> usize {
    DEFAULT_LIMIT
}

/// A search request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchRequest {
    /// Free-text question or keywords.
    pub query: String,
    /// Study context used for applicability checks.
    #[serde(default)]
    pub context: Context,
    /// Also consider `proposed` (unreviewed) claims; they are labelled in every hit.
    #[serde(default)]
    pub include_unreviewed: bool,
    /// Also consider claims from the loaded private study namespace.
    #[serde(default)]
    pub include_private: bool,
    /// Maximum hits returned (default 10, clamped to 1..=50). The outcome is computed
    /// over all relevant claims, not only the returned ones.
    #[serde(default = "default_limit")]
    #[schemars(range(min = 1, max = 50))]
    pub limit: usize,
}

impl SearchRequest {
    /// A request with default flags and limit.
    pub fn new(query: impl Into<String>, context: Context) -> Self {
        Self {
            query: query.into(),
            context,
            include_unreviewed: false,
            include_private: false,
            limit: DEFAULT_LIMIT,
        }
    }
}

/// Overall result of a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// At least one served, non-stale, relevant claim fully applies to the context.
    Supported,
    /// Relevant claims exist but need context dimensions that were not given.
    ContextNeeded,
    /// Applicable claims conflict with each other.
    Conflict,
    /// Relevant claims exist but none applies to the given context.
    OutOfScope,
    /// No relevant served claim.
    NoSupportedAnswer,
    /// The only relevant claims are stale (superseded or withdrawn claim or source).
    StaleReview,
}

/// Applicability of one claim to the request context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApplicabilityStatus {
    /// Every restricted dimension is given and matches.
    Applicable,
    /// No given dimension mismatches, but some restricted dimensions are not given.
    NeedsContext,
    /// At least one given dimension is not in the claim's list.
    OutOfScope,
}

/// A claim's source locator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Locator {
    /// Section number, heading or (for the repository) file path.
    pub section: String,
    /// Page, or empty.
    pub page: String,
    /// Paragraph ordinal, or (for the repository) symbol.
    pub paragraph: String,
}

/// One ranked claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Hit {
    /// Claim id.
    pub claim_id: String,
    /// Claim revision.
    pub revision: u32,
    /// BM25 score (rounded to 6 decimals).
    pub score: f64,
    /// Applicability to the request context.
    pub applicability: ApplicabilityStatus,
    /// Restricted dimensions the context did not give.
    pub missing_context: Vec<String>,
    /// Given dimensions that are outside the claim's scope.
    pub out_of_scope: Vec<String>,
    /// Review state; `proposed` means unreviewed.
    pub review_state: ReviewState,
    /// Claim type.
    pub claim_type: ClaimType,
    /// Normative strength.
    pub strength: Strength,
    /// Source id.
    pub source_id: String,
    /// Source status (`draft` sources are served but labelled).
    pub source_status: SourceStatus,
    /// Source URL.
    pub url: String,
    /// Locator in the source.
    pub locator: Locator,
    /// The claim statement.
    pub statement: String,
    /// Why the claim is stale, if it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_reason: Option<String>,
    /// Whether the claim is from the private study namespace.
    pub private: bool,
}

/// Search result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchResponse {
    /// Overall outcome.
    pub outcome: Outcome,
    /// Ranked hits (score descending, then id ascending), at most `limit`.
    pub hits: Vec<Hit>,
    /// Union of restricted dimensions, missing from the context, of relevant claims that
    /// need context (in canonical dimension order).
    pub missing_context: Vec<String>,
    /// Pairs of applicable claims that conflict (each pair ordered, list sorted).
    pub conflicts: Vec<(String, String)>,
    /// Labels and caveats (unreviewed or draft-source hits, unknown context values, …).
    pub notes: Vec<String>,
    /// Digest of the loaded public corpus files.
    pub corpus_digest: String,
}

/// A claim with its source record, for `get`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClaimView {
    /// The claim record.
    pub claim: Claim,
    /// The cited source record.
    pub source: Source,
    /// Source URL.
    pub url: String,
    /// Locator in the source.
    pub locator: Locator,
    /// Whether this claim is served by default (`verified_by_test`, `reviewed`,
    /// `published`) and not stale.
    pub served_by_default: bool,
    /// Why the claim is stale, if it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_reason: Option<String>,
    /// Whether the claim is from the private study namespace.
    pub private: bool,
}

/// Normalise a context or applicability token.
pub fn normalize(value: &str) -> String {
    value
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c == '-' || c == ' ' { '_' } else { c })
        .collect()
}

/// A deliberately small suffix stripper: plural `-s`/`-ies`, then `-ing`/`-ed`, then a
/// final `-e`, so that e.g. `handled`, `handling` and `handle` share one stem. It only
/// needs to be consistent, not linguistically correct.
fn stem(token: &str) -> String {
    if !token.chars().all(|c| c.is_ascii_lowercase()) {
        return token.to_string();
    }
    let mut t = token.to_string();
    if t.len() > 4 && t.ends_with("ies") {
        t.truncate(t.len() - 3);
        t.push('y');
    } else if t.len() > 3
        && t.ends_with('s')
        && !t.ends_with("ss")
        && !t.ends_with("us")
        && !t.ends_with("is")
    {
        t.pop();
    }
    if t.len() > 5 && t.ends_with("ing") {
        t.truncate(t.len() - 3);
    } else if t.len() > 4 && t.ends_with("ed") {
        t.truncate(t.len() - 2);
    }
    if t.len() > 4 && t.ends_with('e') {
        t.pop();
    }
    t
}

/// Tokenize: lowercase, split on non-alphanumerics, drop stopwords, light plural stem.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty() && !STOPWORDS.contains(t))
        .map(stem)
        .collect()
}

fn document(claim: &Claim, source: Option<&Source>) -> Vec<String> {
    let mut text = String::new();
    text.push_str(&claim.id);
    text.push(' ');
    text.push_str(&claim.statement);
    for t in &claim.tags {
        text.push(' ');
        text.push_str(t);
    }
    for e in &claim.exceptions {
        text.push(' ');
        text.push_str(e);
    }
    if let Some(s) = source {
        text.push(' ');
        text.push_str(&s.title);
    }
    text.push(' ');
    text.push_str(&claim.source.section);
    tokenize(&text)
}

/// BM25 score and IDF-weighted query coverage of every document.
fn bm25(docs: &[Vec<String>], query: &[String]) -> (Vec<f64>, Vec<f64>, Vec<String>) {
    let n = docs.len() as f64;
    let terms: BTreeSet<&String> = query.iter().collect();
    if docs.is_empty() || terms.is_empty() {
        return (vec![0.0; docs.len()], vec![0.0; docs.len()], Vec::new());
    }
    let avgdl = docs.iter().map(Vec::len).sum::<usize>() as f64 / n;
    let avgdl = if avgdl > 0.0 { avgdl } else { 1.0 };
    let idf: BTreeMap<&String, f64> = terms
        .iter()
        .map(|t| {
            let nq = docs.iter().filter(|d| d.contains(t)).count() as f64;
            (*t, (1.0 + (n - nq + 0.5) / (nq + 0.5)).ln())
        })
        .collect();
    let unknown: Vec<String> = terms
        .iter()
        .filter(|t| !docs.iter().any(|d| d.contains(t)))
        .map(|t| (*t).clone())
        .collect();
    let total_idf: f64 = idf.values().sum();
    let mut scores = Vec::with_capacity(docs.len());
    let mut coverage = Vec::with_capacity(docs.len());
    for doc in docs {
        let dl = doc.len() as f64;
        let mut score = 0.0;
        let mut matched = 0.0;
        for t in &terms {
            let tf = doc.iter().filter(|x| x == t).count() as f64;
            if tf == 0.0 {
                continue;
            }
            matched += idf[*t];
            score += idf[*t] * tf * (BM25_K1 + 1.0)
                / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / avgdl));
        }
        scores.push(score);
        coverage.push(if total_idf > 0.0 {
            matched / total_idf
        } else {
            0.0
        });
    }
    (scores, coverage, unknown)
}

/// Applicability of `claim` under `context`: status, missing dims, out-of-scope dims.
pub fn applicability(
    claim: &Claim,
    context: &Context,
) -> (ApplicabilityStatus, Vec<String>, Vec<String>) {
    let mut missing = Vec::new();
    let mut outside = Vec::new();
    for (dim, allowed) in claim.applicability.restricted() {
        match context.get(dim) {
            None => missing.push(dim.to_string()),
            Some(value) => {
                let value = normalize(value);
                if !allowed.iter().any(|a| normalize(a) == value) {
                    outside.push(dim.to_string());
                }
            }
        }
    }
    let status = if !outside.is_empty() {
        ApplicabilityStatus::OutOfScope
    } else if !missing.is_empty() {
        ApplicabilityStatus::NeedsContext
    } else {
        ApplicabilityStatus::Applicable
    };
    (status, missing, outside)
}

fn locator(claim: &Claim) -> Locator {
    Locator {
        section: claim.source.section.clone(),
        page: claim.source.page.clone(),
        paragraph: claim.source.paragraph.clone(),
    }
}

impl Corpus {
    /// Search the corpus. See the module documentation for the contract.
    pub fn search(&self, request: &SearchRequest) -> SearchResponse {
        let mut notes = Vec::new();
        let limit = request.limit.clamp(1, MAX_LIMIT);
        if limit != request.limit {
            notes.push(format!("limit {} clamped to {limit}", request.limit));
        }

        // Unknown context values: say so rather than silently matching nothing.
        let vocab = self.vocabulary();
        for dim in DIMENSIONS {
            if let Some(value) = request.context.get(dim) {
                let known = vocab
                    .get(dim)
                    .is_some_and(|v| v.contains(&normalize(value)));
                if !known {
                    notes.push(format!(
                        "context {dim} = {value:?} is not used by any claim in this corpus; claims restricted on {dim} will be out of scope"
                    ));
                }
            }
        }

        // The index covers every public claim (and private ones when requested), so
        // scores and the relative cutoff do not depend on the review-state filter.
        let indexed: Vec<(&Claim, bool)> = self
            .claims
            .values()
            .map(|c| (c, false))
            .chain(
                self.private_claims
                    .values()
                    .filter(|_| request.include_private)
                    .map(|c| (c, true)),
            )
            .collect();
        let docs: Vec<Vec<String>> = indexed
            .iter()
            .map(|(c, _)| document(c, self.source(&c.source.id)))
            .collect();
        let query = tokenize(&request.query);
        if query.is_empty() {
            notes.push("the query has no searchable terms".into());
        }
        let (scores, coverage, unknown_terms) = bm25(&docs, &query);
        if !unknown_terms.is_empty() {
            notes.push(format!(
                "query terms not found anywhere in the corpus (they count against relevance): {}",
                unknown_terms.join(", ")
            ));
        }
        let best = scores.iter().copied().fold(0.0_f64, f64::max);
        let threshold = best * RELATIVE_CUTOFF;

        let mut hits: Vec<Hit> = Vec::new();
        let mut hidden_unreviewed = 0usize;
        for (((claim, private), &score), &covered) in indexed.iter().zip(&scores).zip(&coverage) {
            if score <= 0.0 || score < threshold || covered < MIN_COVERAGE {
                continue;
            }
            let stale = self.stale_reason(claim);
            let state = claim.review.state;
            // Superseded/withdrawn claims are considered only so they can be reported as
            // stale; proposed claims only on request, stale or not.
            let considered = state != ReviewState::Proposed || request.include_unreviewed;
            if !considered {
                if state == ReviewState::Proposed {
                    hidden_unreviewed += 1;
                }
                continue;
            }
            let (status, missing, outside) = applicability(claim, &request.context);
            let source = self.source(&claim.source.id);
            hits.push(Hit {
                claim_id: claim.id.clone(),
                revision: claim.revision,
                score: (score * 1e6).round() / 1e6,
                applicability: status,
                missing_context: missing,
                out_of_scope: outside,
                review_state: state,
                claim_type: claim.claim_type,
                strength: claim.strength,
                source_id: claim.source.id.clone(),
                source_status: source.map_or(SourceStatus::Final, |s| s.status),
                url: source.map(|s| s.url.clone()).unwrap_or_default(),
                locator: locator(claim),
                statement: claim.statement.clone(),
                stale_reason: stale,
                private: *private,
            });
        }
        if hidden_unreviewed > 0 {
            notes.push(format!(
                "{hidden_unreviewed} relevant claim(s) are proposed (unreviewed) and were not considered; set include_unreviewed to see them, labelled"
            ));
        }

        let live = |h: &&Hit| h.stale_reason.is_none();
        let applicable: Vec<&Hit> = hits
            .iter()
            .filter(live)
            .filter(|h| h.applicability == ApplicabilityStatus::Applicable)
            .collect();

        // Conflicts among applicable, non-stale claims (including partners that are
        // applicable but did not match the query lexically).
        let mut conflicts: BTreeSet<(String, String)> = BTreeSet::new();
        let mut partners: Vec<Hit> = Vec::new();
        for hit in &applicable {
            let Some(claim) = self.claim(&hit.claim_id) else {
                continue;
            };
            for other_id in &claim.conflicts {
                let Some(other) = self.claim(other_id) else {
                    continue;
                };
                let other_private = self.private_claims.contains_key(other_id);
                if other_private && !request.include_private {
                    continue;
                }
                let state = other.review.state;
                let served = state.served_by_default()
                    || (state == ReviewState::Proposed && request.include_unreviewed);
                if !served || self.stale_reason(other).is_some() {
                    continue;
                }
                let (status, missing, outside) = applicability(other, &request.context);
                if status != ApplicabilityStatus::Applicable {
                    continue;
                }
                let pair = if hit.claim_id < other.id {
                    (hit.claim_id.clone(), other.id.clone())
                } else {
                    (other.id.clone(), hit.claim_id.clone())
                };
                conflicts.insert(pair);
                if !hits.iter().any(|h| h.claim_id == other.id)
                    && !partners.iter().any(|h| h.claim_id == other.id)
                {
                    let source = self.source(&other.source.id);
                    let idx = indexed.iter().position(|(c, _)| c.id == other.id);
                    let score = idx.map_or(0.0, |i| scores[i]);
                    partners.push(Hit {
                        claim_id: other.id.clone(),
                        revision: other.revision,
                        score: (score * 1e6).round() / 1e6,
                        applicability: status,
                        missing_context: missing,
                        out_of_scope: outside,
                        review_state: state,
                        claim_type: other.claim_type,
                        strength: other.strength,
                        source_id: other.source.id.clone(),
                        source_status: source.map_or(SourceStatus::Final, |s| s.status),
                        url: source.map(|s| s.url.clone()).unwrap_or_default(),
                        locator: locator(other),
                        statement: other.statement.clone(),
                        stale_reason: None,
                        private: other_private,
                    });
                }
            }
        }
        let any_applicable = !applicable.is_empty();
        let only_facts = applicable
            .iter()
            .all(|h| h.claim_type == ClaimType::ImplementationFact);
        hits.extend(partners);

        let mut missing_dims: BTreeSet<usize> = BTreeSet::new();
        let mut needs = false;
        let mut outside = false;
        let mut stale = false;
        for h in &hits {
            if h.stale_reason.is_some() {
                stale = true;
                continue;
            }
            match h.applicability {
                ApplicabilityStatus::NeedsContext => {
                    needs = true;
                    for d in &h.missing_context {
                        if let Some(i) = DIMENSIONS.iter().position(|x| x == d) {
                            missing_dims.insert(i);
                        }
                    }
                }
                ApplicabilityStatus::OutOfScope => outside = true,
                ApplicabilityStatus::Applicable => {}
            }
        }
        let outcome = if any_applicable {
            if conflicts.is_empty() {
                Outcome::Supported
            } else {
                Outcome::Conflict
            }
        } else if needs {
            Outcome::ContextNeeded
        } else if outside {
            Outcome::OutOfScope
        } else if stale {
            Outcome::StaleReview
        } else {
            Outcome::NoSupportedAnswer
        };

        if any_applicable && only_facts {
            notes.push(
                "supported only by implementation facts: they state what opnca does, not what a study should do".into(),
            );
        }
        if hits.iter().any(|h| h.review_state == ReviewState::Proposed) {
            notes.push(
                "hits with review_state = proposed are UNREVIEWED drafts: not scientifically reviewed, not served by default".into(),
            );
        }
        let drafts: Vec<&str> = hits
            .iter()
            .filter(|h| h.source_status == SourceStatus::Draft)
            .map(|h| h.claim_id.as_str())
            .collect();
        if !drafts.is_empty() {
            notes.push(format!(
                "claims citing a draft (not final) source: {}",
                drafts.join(", ")
            ));
        }
        if stale && outcome != Outcome::StaleReview {
            notes.push("some relevant claims are stale and do not count as support".into());
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.claim_id.cmp(&b.claim_id))
        });
        hits.truncate(limit);

        SearchResponse {
            outcome,
            hits,
            missing_context: missing_dims
                .into_iter()
                .map(|i| DIMENSIONS[i].to_string())
                .collect(),
            conflicts: conflicts.into_iter().collect(),
            notes,
            corpus_digest: self.current_digest(),
        }
    }

    /// Exact claim records with their source and locator. Fails on the first unknown
    /// id; never returns a partial result. Private ids resolve only when a private
    /// directory was loaded.
    pub fn get(&self, ids: &[String]) -> Result<Vec<ClaimView>> {
        ids.iter()
            .map(|id| {
                let claim = self
                    .claim(id)
                    .ok_or_else(|| EvidenceError::UnknownClaim(id.clone()))?;
                let source = self
                    .source(&claim.source.id)
                    .cloned()
                    .ok_or_else(|| EvidenceError::UnknownClaim(id.clone()))?;
                let stale = self.stale_reason(claim);
                Ok(ClaimView {
                    url: source.url.clone(),
                    locator: locator(claim),
                    served_by_default: claim.review.state.served_by_default() && stale.is_none(),
                    stale_reason: stale,
                    private: self.private_claims.contains_key(id),
                    claim: claim.clone(),
                    source,
                })
            })
            .collect()
    }
}
