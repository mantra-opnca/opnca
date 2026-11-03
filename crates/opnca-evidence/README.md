# opnca-evidence

`opnca-evidence` holds the curated, versioned evidence corpus that the opnca MCP server and
`opnca evidence` commands serve, together with the deterministic retrieval code. The corpus is
compiled into the crate, so retrieval works offline. The crate contains no language model and
makes no network requests.

The guarantees are narrow on purpose. The crate validates provenance (every claim cites a known
source with an exact locator), retrieves reproducibly (the same corpus and request give the same
response), checks scope explicitly (a claim restricted to a context dimension is never matched
when that dimension is missing or different), and refuses to invent support (unknown claim ids
fail; a question with no applicable reviewed claim gets an explicit non-answer). It cannot
guarantee that an external agent will read a claim correctly or apply it appropriately, and
nothing in the corpus is a regulatory certification or a statement that a study complies with a
guideline.

## Layout

| Path | Content |
|---|---|
| `corpus/sources/*.toml` | Source manifests: issuer, title, version, status (`final`, `draft`, `withdrawn`), official URL, dates, jurisdiction, SHA-256 and size of the fetched bytes, extraction tool, redistribution disposition, supersession links and regional adoptions. |
| `corpus/claims/**/*.toml` | Claims: an independently written statement, its type and strength, a source locator (section, page, paragraph), applicability predicates, exceptions, related and conflicting claims, the opnca settings it bears on, and the review state with its history. |
| `corpus/claims/impl/*.toml` | Implementation facts about opnca itself. Each carries an `implementation_check` that the `opnca-application` test suite executes against the code. |
| `corpus/bundles/<version>.json` | Immutable published manifests: the SHA-256 of every source and claim file, each claim's revision and state, and a digest over the file map. |
| `corpus/bundles/<version>.diff.json` | The semantic diff of that bundle against the previous one. |
| `corpus/DRAFTING_NOTES.md` | Reviewer aid for the drafted claims. It is not served. |

File digests normalise CRLF to LF, so a Windows checkout verifies against the same bundle as a
Unix checkout.

## Roles

The scientific reviewer is the repository owner. The reviewer decides whether a claim's
statement, locator, strength and applicability are faithful to the source, and is the only role
that moves a claim to `reviewed`, `superseded` or `withdrawn`.

The corpus maintainer fetches sources, records their hashes, drafts claims in the `proposed`
state, keeps implementation facts in step with the code, and cuts bundles. A drafting assistant
may act as maintainer, but cannot review its own drafts.

## Review states

| State | Meaning | Served by default |
|---|---|---|
| `proposed` | Drafted, not reviewed. | No. Served only when a request sets `include_unreviewed`, and then labelled in every hit and in the response notes. |
| `verified_by_test` | An implementation fact whose `implementation_check` passes in the `opnca-application` tests. Valid only for `implementation_fact` claims. | Yes. |
| `reviewed` | Checked by the named reviewer on the recorded date. Requires `reviewer` and `reviewed_at`. | Yes. |
| `published` | Reviewed and included in a published bundle. Requires `reviewer` and `reviewed_at`. | Yes. |
| `superseded` | Replaced by a newer claim. | No. Reported only as stale. |
| `withdrawn` | Found to be wrong or no longer appropriate. | No. Reported only as stale. |

A claim is also stale when its source is `withdrawn` or lists a newer version in `superseded_by`.
Stale claims never count as support; a question whose only relevant claims are stale returns
`stale_review`.

Transitions:

- `proposed` to `reviewed`, `withdrawn` or `superseded`: a reviewer decision through
  `review_claim` (the `opnca evidence review` command, which requires an interactive terminal).
- `reviewed` to `published`: by inclusion in a bundle the reviewer approves.
- Any state to `superseded` or `withdrawn`: a reviewer decision.
- An implementation fact is `verified_by_test` while its check passes. A failing check fails CI;
  the fix is to correct the claim (with a revision bump) or the code, never to skip the test.

`review_claim` rewrites only the claim file's `[review]` table and appends a
`[[review.history]]` entry with the reviewer, date, claim revision and note. Everything above the
table is preserved byte for byte. Any change to a claim's meaning, including its statement,
locator, strength or applicability, requires a `revision` bump and a new review.

## Retrieval contract

`Corpus::search` scores claims with BM25 (k1 = 1.2, b = 0.75) over the claim id, statement, tags,
exceptions, source title and section, using a lowercase tokenizer, a small English stopword list
and a light suffix stripper. A claim counts as relevant only if its score is positive, at least
30% of the best score in the corpus index, and its matched query terms carry at least half of
the query's IDF weight. Query terms that occur nowhere in the corpus carry the most weight and
are listed in the response notes, so an off-topic question abstains instead of matching on
generic words. The cutoffs are conservative by design: a missed match costs a rephrased query,
while a false match could put an unrelated claim in front of an agent.

Each relevant claim is then checked against the request context, one restricted dimension at a
time. A matching value is applicable, a different value is out of scope, and a missing value is
missing context; a missing value is never a wildcard. The outcome is `supported` when a served,
non-stale claim fully applies (`conflict` if two such claims list each other as conflicting),
otherwise `context_needed`, `out_of_scope`, `stale_review` or `no_supported_answer`, in that
order. A response supported only by implementation facts says so in its notes, because those
claims describe what opnca does, not what a study should do. Hits are ordered by score and then
claim id. `Corpus::get` fails on any unknown id.

## Cadence

The corpus is reviewed whenever a cited guidance changes (a new version, an adoption, a Q&A or a
withdrawal), whenever the implementation behind a claim changes, and at least once per release.
A timer alone is not the trigger: a materially changed source or implementation is.

## Source drift and quarantine

Re-fetching a source and finding a different SHA-256 does not update the corpus. The maintainer
records the new hash and date in a branch, marks every claim citing the source for re-review in
the pull request, and leaves the published bundle untouched. New source text never becomes
authoritative automatically, and a bundle is never published from a drifted source until the
reviewer has re-checked the affected locators. Dynamic web pages drift with site templates even
when the regulatory content is unchanged, so the content is compared before a hash change is
treated as a change to the guidance.

## Publishing

`publish_bundle` (the `opnca evidence publish` command) refuses to run if the version already
exists, so published bundles are immutable and old bundles stay available for reproducing old
runs. It writes the manifest and a semantic diff against the latest previous bundle (by
`created`, then version) listing added, removed, revised and state-changed claims, the opnca
settings they bear on, and the implementation facts whose tests to re-run. `Corpus::verify_bundle`
(`opnca evidence verify`) reports files that are missing, added or changed relative to a bundle.

## Corrections

Anyone may report an error through the issue tracker. The maintainer drafts the correction as a
revision bump (statement, locator or applicability) or as a withdrawal, and the reviewer reviews
it like any other claim. The correction reaches users in the next published bundle, and its
semantic diff names the claim. Published bundles are never edited in place.

## Licensing

The default disposition is `link_only`: the corpus stores the official link, the locator and an
independently written statement, and no text from the source. An excerpt (at most 300
characters) is allowed only for a source whose recorded permission is `excerpts_permitted` or
`redistributable`. A downloadable public PDF is not assumed to be freely redistributable. No
PKNCA (AGPL-3) material, paywalled textbook or vendor source is ingested.

## Privacy and the private namespace

The corpus works offline and never sends a query, a context or study data anywhere. Study-specific
protocol or SAP decisions live in a separate private directory (for the MCP server,
`<workspace>/.opnca/evidence/private`, with `sources/` and `claims/` subdirectories) loaded with
`Corpus::with_private_dir`. Private claims must have type `study_protocol` and ids starting with
`study:`; private sources use `redistribution = "private"`. They are searched only when a request
sets `include_private`, they never change the public corpus digest, and they are never written
into a bundle. They cannot modify or override a public claim.

## Repository source

Implementation facts cite the source `opnca-repo`, the repository at the commit the corpus is
compiled into. It is the only public source allowed an empty `sha256`, because the commit pins it.
Its locators use the workspace-relative file path as `section`, an empty `page`, and the symbol as
`paragraph`.

## Limits

- Retrieval is lexical. A question phrased in words the corpus does not use can miss an applicable
  claim, and a claim can match a question it does not answer; the agent and the user still read
  the statement and the cited source.
- The schema expresses applicability as independent lists per dimension. It cannot express a
  conjunction such as "bioanalysis within a comparative BA/BE study"; such conditions are stated in
  the claim text and exceptions.
- No corpus can stop an external agent from misinterpreting or misapplying a claim, and the corpus
  does not certify regulatory compliance.
