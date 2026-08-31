# Randomized differential tests

The randomized tensor/reference comparisons live in
`crates/opnca-validation/tests/`, where Cargo discovers integration tests. This
directory is retained as a locator and as a possible home for minimized regression
fixtures if a property test produces one; it currently contains no generated
artifacts.

The property suites cover exposure and extrema, partial intervals, terminal selection,
missingness and BLQ policies, likelihoods, associative summaries, bioequivalence,
outlier routines, memory chunking, and backend behavior. They compare independently
implemented engines within documented floating-point tolerances and also assert
domain-specific invariants.

Run them as part of the workspace suite:

```bash
cargo test -p opnca-validation
```

The exact test inventory is the set of files under
`crates/opnca-validation/tests/`; this README intentionally does not duplicate a
release-by-release list.
