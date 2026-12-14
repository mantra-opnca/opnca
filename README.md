# opnca

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25209795.svg)](https://doi.org/10.5281/zenodo.25209795)

`opnca` is a Rust implementation of pharmacokinetic noncompartmental analysis
(NCA). It evaluates whole batches through tensor operations over concentration,
actual sampling time, observation state, dose, route, and related metadata.

The production engine is paired with an independently implemented profile-wise
reference engine. The two implementations support differential validation, while
the reference engine's refit and rolling terminal-slope modes provide distinct
algorithmic baselines. Tensor notation itself is not treated as a performance
guarantee; benchmarks compare equivalent workloads under matched conditions.

## Intended use

**opnca is a research tool, provided for research use only.** It has not been validated for clinical, diagnostic, or regulatory decision-making, and its output is not a substitute for a validated system or for professional judgement.

The project's own validation (analytical fixtures, tensor-versus-reference differential tests, and comparisons with other NCA software) covers a selection of synthetic cases. It does not establish that the software is accurate for any particular dataset, study design or intended use. **It is the responsibility of the end user to verify the accuracy and suitability of the results for their own application**, for example by independent calculation or comparison with a validated tool, before relying on them.

The software is provided "as is", without warranty of any kind, express or implied, and the authors and contributors accept no liability for its use, as set out in the [licence](LICENSE). This applies equally to the command-line interface, the Rust libraries and the R package.

## What it supports

- Exposure and extrema metrics, partial intervals, terminal slope, extrapolation,
  clearance, volume, steady-state, and urine metrics.
- Explicit policies for BLQ observations, missing samples, censored terminal
  likelihoods, and multiple imputation.
- Bioequivalence analysis for built-in and custom crossover designs, relative
  bioavailability summaries, and outlier/sensitivity diagnostics.
- A command-line interface and an R package over the same batch-level Rust core.
- The `opnca-ml` crate: cohort morphometry, C-QTc, dose-proportionality, and
  metabolite/unbound analyses used unconditionally by the CLI/R bindings. A
  separate, feature-gated `opnca-ml-research` crate preserves Burn/Flex-based
  neural-reconstruction and tensor-backend experiments as documented negative
  results; it compiles to an empty stub unless explicitly opted into and is not
  used by production code.

The project is under active development; see the
[releases](https://github.com/mantra-opnca/opnca/releases) for the current version.
Model-assisted results are labeled separately from observed-only estimates, and
the default numerical backend is CPU `f64` via `ndarray`.

## Build and run

Install a Rust toolchain, clone the repository, and build the CLI:

```bash
cargo build --release
./target/release/opnca --help
```

Run the checked-in Theophylline example:

```bash
./target/release/opnca calculate \
  --input docs/assets/data/theoph_sample.csv \
  --metrics cmax,tmax,auclast,lambda_z,half_life \
  --integration linear-up-log-down \
  --output results.csv \
  --format csv
```

For installation details, input formats, scientific policies, and complete CLI
examples, start with the [user guide](docs/index.md). The R interface is documented
in [bindings/r](bindings/r/README.md).

## Development and validation

The workspace is organized by responsibility in the [crate map](crates/README.md).
Validation includes analytical fixtures, randomized tensor/reference comparisons,
external implementation comparators, and fixed-seed calibration studies; see
[validation](validation/README.md). Benchmark design and reproduction commands are
documented in [benches](benches/README.md).

Run the main checks with:

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --check
```

`reproducibility/reproduce_all.sh` regenerates the principal validation and benchmark
reports. Some external comparator fixtures additionally require R and their named R
packages.

## Citation

If you use `opnca` in your research, please cite it. The concept DOI
[10.5281/zenodo.25209795](https://doi.org/10.5281/zenodo.25209795) always resolves to
the latest release; each release also has its own version DOI on Zenodo, for citing
the exact version you used. [`CITATION.cff`](CITATION.cff) holds the full metadata,
and GitHub's "Cite this repository" button formats it.
