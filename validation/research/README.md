# Illustrative research artifacts

This directory contains deterministic example datasets, figures, and reports for
experimental modules in `opnca-ml`. The CLI and R package expose selected workflows,
but the modules remain outside the production NCA engines.

These reports answer “what did the implementation produce on this fixed example?” They
are not repeated-sampling calibration and are not independent implementation
comparisons. For those questions, use the corresponding directories under
[`validation/ml/`](../ml/) and [`validation/comparators/`](../comparators/).

## Reports

| Module | Illustrative report | Separate evidence |
|---|---|---|
| C-QTc | [`cqt/`](cqt/) | [Calibration](../ml/cqt/) and fixed-input comparator artifacts under `validation/comparators/cqt/`. |
| Dose proportionality | [`dose_proportionality/`](dose_proportionality/) | [Calibration](../ml/dose_proportionality/) and [implementation comparator](../comparators/dose_proportionality/). |
| Metabolite and unbound PK | [`metabolite/`](metabolite/) | [Calibration](../ml/metabolite/) and [implementation comparator](../comparators/metabolite/). |

The leaf reports describe their formulas, fixed datasets, measured outputs, and
limitations. Machine-readable JSON or CSV beside each report is the source for its
numbers.

## Regenerate

```bash
python3 scripts/generate_research_validation_artifacts.py
cargo test -p opnca-ml --all-targets
```

Generation requires the Python packages imported by the script. Rust examples and
fixed-input comparator scripts document their own narrower reproduction commands.
