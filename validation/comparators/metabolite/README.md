# validation/comparators/metabolite/

Implementation-equivalence comparator for `opnca-ml`'s metabolite/unbound module
(`crates/opnca-ml/src/metabolite/{ratio,unbound,gradients}.rs`) — the fixed-input,
independently-generated-expected-output check, as distinct from
`validation/ml/metabolite/`'s self-simulation calibration/coverage research. Mirrors
the shape of `validation/pknca-fixtures/`.

- `generate_metabolite_comparator.R`: three fixed, literal (non-random) scenarios —
  the MW-adjusted metabolite-to-parent ratio (MPR) via base-R arithmetic, linear
  (constant) fu unbound exposure via `numDeriv::grad`, and saturable Langmuir
  Kd/Bmax unbound exposure via `numDeriv::grad` on an independently re-derived (not
  transcribed) R reimplementation of the Langmuir binding equation. Regenerate with
  `Rscript validation/comparators/metabolite/generate_metabolite_comparator.R`.
- `metabolite_comparator.json`: the fixture this script writes, checked against
  opnca's own `compute_metabolite_ratios` /
  `compute_constant_unbound_exposure_with_uncertainty` /
  `propagate_saturable_unbound_uncertainty` by
  `crates/opnca-ml/tests/metabolite_comparator_equivalence.rs`.

Achieved agreement: the MPR and linear-fu cases are exact closed-form arithmetic on
both sides (agreement at `1e-9` relative, effectively machine precision). The
saturable Kd/Bmax case compares opnca's analytic delta-method Jacobian against
`numDeriv`'s independent numerical gradient — measured agreement is ~`1e-9` relative
(numDeriv's default Richardson extrapolation is highly accurate), well inside the
`1e-6` tolerance the test asserts.
