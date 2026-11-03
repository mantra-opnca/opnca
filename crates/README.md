# Workspace crates

The Rust workspace separates scientific policy, execution, presentation, and
validation so the production tensor engine can be compared with an independently
implemented reference engine.

| Crate | Responsibility |
|---|---|
| `opnca-types` | Batch inputs, metadata, results, estimands, provenance, and quality flags. |
| `opnca-policy` | Scientific policies and execution-plan configuration. |
| `opnca-backend-api` | Backend contracts and ordered associative summary types. |
| `opnca-backend-ndarray` | Default CPU `f64` tensor primitives and fused kernels. |
| `opnca-tensor-engine` | Production whole-batch NCA operators and tensor-native statistical routines. |
| `opnca-reference-engine` | Independent profile-wise calculations, including refit and rolling terminal baselines. |
| `opnca-metric-graph` | Metric dependency planning, shared-node execution, and plan hashing. |
| `opnca-likelihood` | Censored-likelihood fitting and multiple-imputation machinery. |
| `opnca-io` | CSV/config parsing, batch construction, result gathering, output, and custom-design loading. |
| `opnca-validation` | Analytical, differential, property, comparator, and simulation validation. |
| `opnca-application` | Protocol-independent application service shared by the CLI and the MCP server: settings resolver, capabilities, datasets with lineage, plans, reviews, runs, diagnostics, scenarios, bundles and R code generation. No scientific algorithms. |
| `opnca-evidence` | Curated, versioned evidence corpus with applicability-filtered, abstaining retrieval and review states. No engine dependencies. |
| `opnca-mcp` | Optional Model Context Protocol (stdio) server over `opnca-application`; enabled by `opnca-cli`'s `mcp` feature. |
| `opnca-cli` | The `opnca` command-line application. |
| `opnca-ml` | C-QTc, dose-proportionality, metabolite/unbound, morphometry, and other model-assisted NCA extensions used unconditionally by `opnca-cli`. No optional features, no `burn` dependency. |
| `opnca-ml-research` | Burn/Flex-gated neural-reconstruction and tensor-backend research; empty by default, documented negative results (issues #18/#19). |

The top-level `benches/` package contains Criterion harnesses. The R package in
`bindings/r/` is a separate submodule with a self-contained Rust workspace for source
distribution.

The architectural constraint is deliberate: production execution is expressed over
whole batches, while the reference engine remains independently implemented and
profile-wise. Shared public types and low-level numerical primitives are allowed;
scientific algorithm implementations are not shared between the engines.
