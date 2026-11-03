---
layout: default
title: "ADR 0001: MCP adapter"
description: "Decisions behind the opnca Model Context Protocol server (issue #66): SDK, protocol revisions, client matrix, units, signoff, workers, retention, evidence review and measurements."
parent: "Specifications & Theory"
nav_order: 10
---

# ADR 0001: an optional Rust MCP adapter over a shared application service

Status: accepted (issue #66), 2026-11-02. Re-audit at each release.

## Decision

opnca exposes its workflow to agents through a local stdio Model Context Protocol
server, `opnca mcp` (Cargo feature `mcp`) or the companion `opnca-mcp` binary. Both
call one protocol-independent service crate, `opnca-application`, which the CLI also
uses. The scientific crates gained no MCP, async-runtime, HTTP or schema dependencies.

```text
opnca-cli ──(feature "mcp")──> opnca-mcp ──> rmcp 3.8.0 + tokio (stdio)
   │                              │
   └──────> opnca-application <───┘   sync; settings, datasets, plans, runs, exports, R code
                │      └──> opnca-evidence (curated corpus; no engine dependencies)
                └──> opnca-io / policy / metric-graph / tensor + reference engines / likelihood
```

## Choices recorded before the schema freeze

| Topic | Decision |
|---|---|
| SDK | `rmcp = "=3.8.0"` (official Rust SDK, Apache-2.0, MSRV 1.88; toolchain 1.98). Features: `server`, `macros`, `transport-io`; tests add `client`, `transport-child-process`. |
| Protocol revisions | `2026-07-28` (per-request `_meta`, no `initialize`) and `2025-11-25` (handshake). Both paths are tested on raw stdio. Older revisions negotiate through the SDK but are not tested. |
| Transport | stdio only. stdout carries protocol messages only; logs go to stderr (`OPNCA_LOG`). Streamable HTTP is a later milestone. |
| Client matrix | Tested: the rmcp 3.8.0 client (CI workflow tests) and Claude Code 2.1.x (agent evaluation). Documented but untested: Claude Desktop, VS Code. |
| Units | Inputs declare mass/volume units (ng/mL, ug/mL, mg/L, ng/L, pg/mL; h, min, d; mg, ug, ng, g). Non-canonical units need an explicit `convert_units` transform to ng/mL, h, mg, the labels every result carries. Units are never inferred. Molar units are not supported. |
| Time | Numeric elapsed time since dose only; clock times, dates and time zones are rejected (`unsupported_time_format`). |
| Settings | One registry and resolver for the CLI, TOML configs and MCP. TOML `schema_version = 1` keeps its legacy defaults (origin `config_v1_default`) but rejects unknown keys; `schema_version = 2` and MCP share the CLI defaults and reject inert settings. |
| Signoff | The MCP server can only request a review. A decision is recorded by `opnca review approve|reject` at an interactive terminal after typing part of the plan digest; it binds plan, dataset, mapping, settings, evidence and build (commit, dirty flag, executable SHA-256) and records the OS user and git user with `identity_verified: false`. It is not an electronic signature. |
| Workers | Each run executes in a worker process (`opnca mcp-worker` / `opnca-mcp worker`) under a concurrency semaphore (default 1) and a wall-time limit (default 900 s). `cancel_run` kills the worker. The worker holds an OS file lock; after a restart, a queued or running run whose lock is free is marked `interrupted`. Nothing resumes. |
| Disconnect | Closing stdin (EOF) shuts the server down but does not cancel durable runs; only `cancel_run` does. A transport-level `notifications/cancelled` cancels the request, not the run. |
| Tasks extension | Not used in this release. Durable `run_id` handles with `get_run` (optional wait) work with every client; rmcp's in-memory task manager is not restart-durable, so the run handle stays the source of truth. |
| Retention | Objects are kept until `delete_run` (runs) or manual removal of the workspace `.opnca/` directory. |
| Evidence review | The repository owner is the scientific reviewer. Drafted regulatory claims are `proposed` until reviewed with `opnca evidence review`; implementation facts are `verified_by_test`, checked by a test against the code. Review cadence: whenever cited guidance or the implementation changes, and at least once per release. |
| R reproducibility | Generated R scripts call the opnca R package with every resolved setting and check `plan_hash`; plans the R package cannot express exactly (e.g. the `apso` exposure engine) get no script and say why. |

## Isolation guarantee

`scripts/check_r_isolation.sh` (CI job `isolation`) proves that:

* the R sync whitelist excludes `opnca-application`, `opnca-evidence`, `opnca-mcp` and
  `opnca-cli`;
* no R-vendored crate depends (transitively) on `rmcp`, `tokio`, `hyper`, `reqwest`,
  `tower`, `schemars` or the new crates;
* the default `opnca-cli` build contains no MCP SDK or async runtime. (It does contain
  `schemars`, a compile-time derive library used by `opnca-application` for typed
  schemas.)

## Measurements (macOS arm64, release, 2026-11-02)

| Build | Binary size |
|---|---|
| `opnca` before #66 | 6.4 MB |
| `opnca` default features after #66 (application service, evidence corpus) | 11.2 MB |
| `opnca --features mcp` | 19.2 MB |
| `opnca-mcp` | about 19 MB |

Start-up to the `initialize` response: median 6.7 ms, maximum 29.8 ms over 10 starts.

Licences of the 179 normal dependencies of `opnca-cli --features mcp`: MIT, Apache-2.0,
dual MIT/Apache-2.0, Unlicense/MIT, Unicode-3.0 and BSD-2-Clause alternatives. No
copyleft licence. Release archives include `THIRD_PARTY_LICENSES.txt`.

## Alternatives considered

A Bun/TypeScript adapter (separate or in-repo) would need a versioned subprocess contract,
binary distribution and a second dependency stack. It remains an option if an
independently owned product or a client capability that rmcp lacks requires it.

## Limits

The server supplies typed operations and curated evidence; it cannot guarantee that an
agent will not misread or misstate them. Evidence-grounded and auditable is the claim;
regulatory compliance, GxP validation and clinical interpretation are not.
