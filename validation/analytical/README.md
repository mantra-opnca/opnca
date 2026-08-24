# validation/analytical/

Manually-derived exact-answer fixtures (spec §14.2): constant/linear/monoexponential
concentration profiles, known exact AUC/AUMC, the exact actual-time-deviation identity
(§5.3, §5.5), duplicate-Tmax tie rules, bridge-vs-no-bridge missingness, and known IV
bolus vs infusion residence corrections. This is validation Layer 1 of 3 (spec §14.1) —
agreement here is against exact closed-form math, not against another implementation.

Phase 6 (issue #7) added the first real fixture files here — `iv_bolus_monoexponential.json`,
`linear_ramp_auc.json`, `duplicate_tmax_tie.json` — transcribed from the equivalent
closed-form assertions already in `opnca-validation/tests/analytical_*.rs`, in the JSON
schema `opnca_io::validate::Fixture` defines, consumed by `opnca validate --fixtures
validation/analytical`. `validation/pknca-fixtures/` (Layer 3, needs R + PKNCA
installed and a generation script) is still empty — a documented, not silently
dropped, known gap.
