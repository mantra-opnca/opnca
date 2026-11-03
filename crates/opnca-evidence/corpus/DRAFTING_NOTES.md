# Seed evidence corpus: drafting notes (reviewer aid, not served)

Drafted 2026-11-02 by Claude (drafting assistant, issue #66). Every claim is in review state
`proposed`. None has been reviewed. The short quotations below are locator anchors for the
reviewer only (at most 15 words each). They are not claim content and must not be served by the
MCP server.

## Source fetch log

All fetches ran on 2026-11-02 with `curl 8.7.1 -sSL -A "opnca-evidence-ingest/0.1"`. Each file
went into its own directory under the session scratchpad
(`/private/tmp/claude-501/-Users-jprybylski-opnca/1b829823-2608-4949-84c7-710fef9cab8e/scratchpad/evidence_sources/`).
Nothing in the downloads was executed.

| Source id | URL | HTTP | Content-Type | Bytes | sha256 |
|---|---|---|---|---|---|
| `ich-m13a-2024` | https://database.ich.org/sites/default/files/ICH_M13A_Step4_Final_Guideline_2024_0723.pdf | 200 | application/pdf | 575978 | `97504546d6d4fc8c9626ae9f606d26ba6466c2e131fd4f3aa010a5222f084ec8` |
| `fda-m10-2022` | https://www.fda.gov/media/162903/download | 200 | application/pdf | 659359 | `589229be2ca6c83dc7762c9479cf644fea0a437c4bdb13bc6af199d2b6051a82` |
| `ema-m13a-overview-page` | https://www.ema.europa.eu/en/scientific-guidelines/ich-guideline-m13a-bioequivalence-immediate-release-solid-oral-dosage-forms | 200 | text/html; charset=utf-8 | 75584 | `e1b8acbf087e18958dc56ac330eea41f5629dcf34f20fa23126f685aa88e81b2` |
| `fda-m10-status-page` | https://www.fda.gov/regulatory-information/search-fda-guidance-documents/m10-bioanalytical-method-validation-and-study-sample-analysis | 200 | text/html; charset=UTF-8 | 35071 | `c9cf6e9a571354fb436317af7c242f8aea96b18a82e7b43fd6063a9889a807e6` |

No URL redirected (the effective URL matched the requested URL in every case).

How text was extracted:

- PDFs: `pdftotext -layout`, poppler 26.09.0. The output was split on form feeds into numbered PDF
  pages, and each PDF page was matched to its printed page number.
  - M13A has 25 pages. The body's printed page N is PDF page N+4 (printed 1 = pdf p.5).
  - FDA M10 has 55 pages. The body's printed page N is PDF page N+5 (printed 1 = pdf p.6).
- HTML: an ad hoc tag stripper using the Python 3.14.6 stdlib `html.parser`, run with
  `python3 -I`, skipping script and style content.
- The two HTML pages are dynamic. Their hashes will change whenever the site templates change,
  even if the regulatory content does not. Compare the content before treating a hash change as
  a change to the guidance.

PDF metadata worth noting:

- M13A was created and last modified on 2024-07-23.
- FDA M10 was created on 2022-11-03 and **modified on 2025-02-03**. The document still prints
  "November 2022" and shows no revision marker. **Reviewer: check whether the 2025 modification
  changed the content.**

## Corrections against the research notes

1. **§2.2.1 content.** The notes describe §2.2.1 as about "prospective plans". The section is
   actually headed *Considerations for the Bioequivalence Analysis Population*. It covers
   inclusion and exclusion criteria defined in the protocol, and documenting exclusions before
   bioanalysis. The phrase about a "prospective plan … for removing data" is in **§2.2.1.1,
   paragraph 1**. Both claims cite the paragraph where each statement actually appears.
2. **§2.2.1.1 title.** The printed title is *Removal of Data Due to Low Exposure*, not
   "extreme values". Paragraph 1 still carries the general extreme-value statement.
3. **M10 §3.3.4 is confirmed.** In the FDA PDF it appears as "III.C.4 Reanalysis of Study
   Samples (3.3.4)", under Chromatography. Ligand-binding assays have a parallel section,
   **§4.3.4** (printed p.25–26, pdf p.30–31), with near-identical text, including the
   BA/BE sentence about reanalysis for PK reasons. The claims cite §3.3.4 and mention §4.3.4 in
   `notes`/`exceptions`.
4. **FDA M10 locators use the ICH numbers.** FDA headings use roman numerals and letters, with
   the ICH number in parentheses. The `section` field holds the ICH number, and `notes` gives
   the FDA heading.

## Paragraph-numbering convention

`paragraph` counts paragraphs from the start of the cited section, not from the top of the page.
A bulleted or lettered list belongs to the paragraph that introduces it.

## Per-claim verification

### `ich-m13a.1-3.scope`: §1.3, printed p.2 (pdf p.6), paragraphs 1, 2, 5
- Anchor ¶1: "describes the scientific and technical aspects of study design and data analysis"
- Anchor ¶5: "These guidelines do not cover PK study design or data analysis"
- ¶3 (M13B) and ¶4 (M13C) are cited in `exceptions`.
- §1.2.1 ¶1 (printed p.1, pdf p.5) extends the PK principles to some oral solutions and non-oral
  products. The claim deliberately leaves this out and records it as an exception.
  **Reviewer: decide whether this needs its own claim.**

### `ich-m13a.2-2-1.analysis-population-protocol`: §2.2.1, printed p.9 (pdf p.13), paragraph 1
- Anchor: "be documented prior to bioanalytical analysis"
- The source says "It is imperative". I recorded the strength as `recommendation`.
  **Reviewer: consider `requirement_if_applicable`.**

### `ich-m13a.2-2-1-1.extreme-values`: §2.2.1.1, printed p.10 (pdf p.14), paragraph 1
- Anchor: "should not be removed from the statistical analysis of BE studies solely on this basis"
- Anchor: "A prospective plan should be included in the study protocol"

### `ich-m13a.2-2-1-1.low-exposure-exception`: §2.2.1.1, printed p.10 (pdf p.14), paragraph 2
- Anchor: "less than 5% of the geometric mean AUC of the drug product in question"
- Anchor: "in general with no more than 1 subject in each study"
- The paragraph does not say which AUC applies (0–t or 0–inf). **Reviewer: check the EMA M13A
  Q&A (not fetched) before anything encodes this threshold.**

### `ich-m13a.2-2-1-1.submit-all-data`: §2.2.1.1, printed p.10 (pdf p.14), paragraphs 3–4
- Anchor ¶3: "are not considered evidence to support removal of extreme values"
- Anchor ¶4: "all subject data should be submitted, and potential extreme values flagged"

### `ich-m13a.2-2-2-2.actual-times-and-methods`: §2.2.2.2, printed p.11 (pdf p.15), paragraph 2
- Anchor: "calculated using the actual time of sampling for each concentration data point"
- Anchor: "The non-compartmental methods used to derive the PK parameters"
- "Linear trapezoidal" is given only as an example of a method to report.
- The contrasting nominal-time rule for mean plots (§2.2.2.1 ¶2, printed p.10, pdf p.14) is
  recorded in `exceptions`.

### `ich-m13a.2-2-2-2.blq-handling`: §2.2.2.2, printed p.11 (pdf p.15), paragraph 4
- Anchor: "should be treated as zero in PK parameter calculations"
- Anchor: "omitted from the calculation of kel and t1/2"
- **High priority for the reviewer:**
  - The rule does not depend on where the BLQ value falls in the profile.
  - It must not be mapped automatically onto any opnca BLQ preset (M1–M7).
  - It is scoped to M13A BE only.
  - Check how it interacts with AUC(0-t), which the glossary defines as running to the last
    quantifiable concentration.
  - Check whether the EMA Q&A refines it.

### `ich-m13a.2-2-3-1.documented-exclusions`: §2.2.3.1, printed p.11–12 (pdf p.15–16), paragraph 1
- Anchor: "documented at the end of the clinical blood sampling portion of the study"
- ¶1 continues across the page break: the sentence on fewer than 12 subjects is on printed p.12.
- Two candidate future claims were not drafted:
  - ¶4: the model is pre-specified, and "post hoc and data-driven adjustments are not
    acceptable".
  - ¶5: the report must allow the analyses to be repeated, including actual sampling times.
    The same requirement appears in §4, printed p.18 (pdf p.22).

### Additional M13A claims (4, within the allowance)

**`ich-m13a.2-2-2-2.parameters-and-auc-coverage`: §2.2.2.2, printed p.11 (pdf p.15), paragraph 1**
- Anchor: "AUC(0-t) should cover at least 80% of AUC(0-inf)"
- Anchor: "less than 80% in more than 20% of the observations"
- Restricted to `single_dose`. The steady-state primary parameters in ¶3 are excluded.

**`ich-m13a.2-1-8-2.truncated-auc`: §2.1.8.2, printed p.9 (pdf p.13), paragraph 1**
- Anchor: "AUC(0‐72h) may be used in place of AUC(0-t)"
- The source prints a non-ASCII hyphen inside "0‐72h".
- Supported by §2.2.2.2 ¶1 (additional parameters are not required) and §2.2.4 ¶2 (printed
  p.13, pdf p.17).

**`ich-m13a.2-1-8.sampling-and-terminal-points`: §2.1.8, printed p.8 (pdf p.12), paragraphs 2–3**
- Anchor ¶2: "The exact times at which the samples are taken should be recorded"
- Anchor ¶3: "three or more data points in the terminal log-linear phase"
- This is a study-design recommendation. It is not a software default. The opnca defaults were
  not checked in this pass. (A `min_points: 3` value in `opnca-policy` belongs to a test
  fixture, not the default.)

**`ich-m13a.2-1-8-1.first-point-cmax`: §2.1.8.1, printed p.9 (pdf p.13), paragraph 2**
- Anchor: "the robustness of the study results in relation to the potential missed Cmax"
- No first-point-Cmax flag was found in the opnca crates. The claim notes only that the issue
  #66 report proposes such a warning.

Other NCA-relevant candidates were found but not drafted (the extras limit was reached):

- §2.2.3.3 ¶2 (printed p.12, pdf p.16): exclude a period when its pre-dose concentration is
  above 5% of Cmax.
- §3.1 (printed p.14–15, pdf p.18–19): baseline correction for endogenous compounds, with
  negative values set to zero, a prespecified method, and analyses both with and without
  correction.
- §2.2.2.2 ¶3: steady-state parameters.
- §2.2.4: the 90% CI acceptance range of 80.00–125.00%.

### `ema-m13a.overview.eu-effective-date`: EMA page, overview paragraph 3 and the "Current version" listing
- Anchor: "On 25 January 2025, the date of coming into effect, ICH M13A will supersede"
- Anchor: "Legal effective date: 25/01/2025"
- Reference number EMA/CHMP/ICH/953493/2022 (Step 5), first published 02/08/2024.
- The page also lists:
  - a Q&A, EMA/CHMP/ICH/325575/2024, effective 25/01/2025;
  - implementation considerations, EMA/531548/2024, first published 26/02/2025.
- None of the linked PDFs were fetched.
- The HTML locator has no page number. `page = ""` is intentional.

### `fda-m10.1-3.scope`: §1.3 (FDA I.C), printed p.2 (pdf p.7), paragraphs 1, 3, 4
- Anchor ¶1: "including comparative bioavailability/bioequivalence (BA/BE) studies"
- Anchor ¶4: "biomarkers and bioanalytical methods used for the assessment of immunogenicity"
- The statement that M10 is "not an NCA method guide" is my inference. It is labelled as such
  in `notes`, not presented as a statement in the source.

### `fda-m10.1-3.nonbinding`: §1.3 (FDA I.C), printed p.2 (pdf p.7), paragraph 5
- Anchor: "do not establish legally enforceable responsibilities"
- Also supported by the boxed statement on printed p.1 (pdf p.6) and the page header
  "Contains Nonbinding Recommendations".
- This is FDA-specific text, so the claim is scoped to `us` only.

### `fda-m10.3-3-4.reanalysis-predefined-and-documented`: §3.3.4 (FDA III.C.4), printed p.15–16 (pdf p.20–21), paragraphs 1 and 5
- Anchor ¶1: "should be predefined in the protocol, study plan, or SOP"
- Anchor ¶5: "the initial value, the reason for reanalysis, the values obtained"

### `fda-m10.3-3-4.no-pk-reanalysis-comparative-ba-be`: §3.3.4 (FDA III.C.4), printed p.16 (pdf p.21), paragraph 4
- Anchor: "reanalysis of study samples for a PK reason … should not be done"
- The `purpose` field has to express a conjunction (bioanalysis *within* comparative BA/BE),
  which the schema cannot represent. I listed `bioanalysis`, `bioequivalence` and
  `relative_bioavailability` so that either way of framing a query retrieves the claim, and
  stated the condition in the statement and the exceptions. Mapping "comparative BA" to
  `relative_bioavailability` is my choice. **Reviewer: confirm.**

### `fda-m10.status-page.final-guidance`: FDA status page, header block and summary
- Anchor: "The guidance replaces the draft guidance “M10 Bioanalytical Method Validation”"
- The page shows "Final", "November 2022", docket FDA-2019-D-1469, and "Content current as of
  06/12/2024".

## Items the human reviewer must double-check

1. **US adoption of M13A was not verified.** M13A claims therefore list
   `jurisdiction = ["ich", "eu"]` and omit `us`. If FDA has issued M13A as final guidance, add an
   adoption entry and fetch FDA's version.
2. **M10 claims cite only the FDA issuance**, so their jurisdiction is `["us"]`. To extend them
   to `ich` or `eu`, fetch and cite the ICH M10 Step 4 PDF or the EMA adoption.
3. **The `publication_date` for `fda-m10-2022`** (2022-11-07) comes from the date in the
   Federal Register notice URL. The document itself prints only "November 2022".
4. **The FDA M10 PDF was modified on 2025-02-03** according to its metadata. It is unclear
   whether the content changed.
5. **The BLQ claim's scope and the opnca-preset mapping.** See
   `ich-m13a.2-2-2-2.blq-handling`.
6. **Strength labels.** All guideline "should" statements are labelled `recommendation`. The
   `requirement_if_applicable` label was not used. Revisit §2.2.1 ("It is imperative").
7. **The design applicability `["crossover", "parallel"]` on §2.2 claims** is an approximation
   of "non-replicate designs". The schema cannot express "non-replicate". Replicate designs are
   flagged in `exceptions`.
8. **The EMA Q&A and the implementation considerations** may qualify several M13A claims (BLQ,
   low exposure, truncated AUC). They have not been reviewed yet.
9. **The `ema-m13a-overview-page` source has `status = "final"`.** It is a web page, not a
   guideline. Confirm that the parser accepts this, or reclassify it.

## Setting mappings added (2026-11-02)

The claim schema gained an optional `settings = [...]` list: the opnca setting keys a claim
*bears on*. It drives discovery (`Corpus::claims_for_setting`, the MCP `explain_setting` tool and
the bundle diff's `affected_settings`). It does **not** assert that a guideline and an opnca
setting or preset are equivalent. Only the line `settings = [...]` was added; no statement,
locator, applicability or review state was changed. Both claims remain `proposed`.

| Claim | Added `settings` | Why it is unambiguous | Reviewer check |
|---|---|---|---|
| `ich-m13a.2-2-2-2.blq-handling` | `blq.predose`, `blq.postdose`, `blq.terminal` | The paragraph is about BLQ handling in parameter calculations, which is exactly what these three keys control. | The opnca defaults differ from the claim (`blq.predose = zero`, `blq.postdose = exclude`, `blq.terminal = exclude`; see the `opnca.default.blq-*` implementation facts). The mapping must not be read as "the default implements M13A". Confirm the mapping, or remove it if even a "bears on" link is misleading. |
| `ich-m13a.2-1-8.sampling-and-terminal-points` | `terminal.min_points` | The three-or-more-points recommendation for kel bears directly on the minimum terminal regression size. | The claim is a study-design recommendation. The opnca default is 3 (implementation fact `opnca.default.terminal-min-points`), which the claim's own `notes` said had not been checked; it has now been checked mechanically. |

Considered and **not** mapped (ambiguous):

- `ich-m13a.2-2-2-2.parameters-and-auc-coverage` and `terminal.max_auc_extrapolated_pct`. The
  80% AUC(0-t)/AUC(0-inf) criterion is a study-level validity discussion ("more than 20% of the
  observations"), not a per-profile acceptance filter. Mapping it to a per-profile
  extrapolation threshold could be read as advice to reject fits at 20%.
- `ich-m13a.2-2-2-2.actual-times-and-methods`. opnca always uses actual times (there is no
  setting), and the "report the trapezoidal method" clause is a reporting duty, not a setting
  choice.
- All other drafts: no opnca setting controls the behaviour they describe (exclusions, outlier
  removal, reanalysis, scope, legal status).

## Implementation facts added (2026-11-02)

36 `implementation_fact` claims live under `claims/impl/`, citing the new source
`sources/opnca-repo.toml` (the pinned repository; the only public source allowed an empty
`sha256`). Each carries an `implementation_check` and is in state `verified_by_test`. They were
written from `crates/opnca-application/src/settings.rs` (`REGISTRY`),
`crates/opnca-application/src/resolve.rs` (rejections), `crates/opnca-io/src/metric_id.rs`
(`is_supported`) and `crates/opnca-io/src/input.rs` (fixed unit labels). Before handoff every
check was executed once against that code with a throwaway harness (outside the repository),
and all 36 passed. The permanent executor belongs in the `opnca-application` test suite.

## Maintainer decisions (2026-11-03)

- M13A and M10 are harmonised ICH guidelines. Every M13A and M10 claim applies to
  `jurisdiction = ["ich", "eu", "us"]`, including the claims drawn from FDA or EMA pages.
  This settles reviewer items 1 and 2 above.
- The remaining drafting choices (BLQ scope and setting mapping, strength labels, design
  applicability, the `purpose` mapping for M10 section 3.3.4) are accepted as drafted.
