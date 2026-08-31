# Analytical fixtures

This directory contains exact-answer fixtures derived from constant, linear, and
monoexponential concentration profiles. Coverage includes AUC/AUMC identities,
actual-time deviations, duplicate-Tmax ties, missing-gap policies, and IV
bolus-versus-infusion residence corrections.

The JSON files use `opnca_io::validate::Fixture` and mirror closed-form assertions in
`crates/opnca-validation/tests/analytical_*.rs`. Run them with:

```bash
cargo run -p opnca-cli -- validate --fixtures validation/analytical
```

Agreement here is against derived mathematics, not another software implementation.
External scientific-comparator fixtures are documented separately under
`validation/pknca-fixtures/`.
