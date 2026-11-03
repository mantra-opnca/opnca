#!/usr/bin/env bash
# ==============================================================================
# opnca: prove the R package and the default CLI stay free of the MCP stack (#66)
# ==============================================================================
# 1. The R sync whitelist (scripts/sync_r_crates.sh) must not include the
#    application, evidence, MCP or CLI crates.
# 2. No whitelisted (R-vendored) crate may depend, transitively, on the MCP SDK,
#    an async runtime, an HTTP stack, JSON-schema generation or the new crates.
# 3. The default opnca-cli build (no `mcp` feature) must not contain the MCP SDK or
#    an async runtime.
# 4. If the R submodule is checked out, its own Rust workspace is checked too.
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
fail=0

forbidden_new='^(opnca-application|opnca-evidence|opnca-mcp|opnca-cli)$'
whitelist=$(sed -n '/^CRATES=(/,/^)/p' scripts/sync_r_crates.sh | grep -o '"[^"]*"' | tr -d '"')
for c in ${whitelist}; do
    if [[ "${c}" =~ ${forbidden_new} ]]; then
        echo "FAIL: ${c} is in the R sync whitelist"
        fail=1
    fi
done

r_forbidden='^(rmcp|rmcp-macros|tokio|tokio-util|hyper|reqwest|axum|tower|schemars|opnca-application|opnca-evidence|opnca-mcp) '
for c in ${whitelist}; do
    hits=$(cargo tree -p "${c}" -e normal --prefix none 2>/dev/null | grep -E "${r_forbidden}" | sort -u || true)
    if [ -n "${hits}" ]; then
        echo "FAIL: R-vendored crate ${c} depends on: ${hits//$'\n'/, }"
        fail=1
    else
        echo "ok:   ${c}"
    fi
done

cli_forbidden='^(rmcp|rmcp-macros|tokio|tokio-util|hyper|reqwest|opnca-mcp) '
hits=$(cargo tree -p opnca-cli -e normal --prefix none 2>/dev/null | grep -E "${cli_forbidden}" | sort -u || true)
if [ -n "${hits}" ]; then
    echo "FAIL: default opnca-cli depends on: ${hits//$'\n'/, }"
    fail=1
else
    echo "ok:   opnca-cli (default features) has no MCP SDK or async runtime"
fi
if ! cargo tree -p opnca-cli -e normal --features mcp --prefix none 2>/dev/null | grep -qE '^rmcp '; then
    echo "FAIL: opnca-cli --features mcp does not include rmcp (feature wiring broken)"
    fail=1
fi

R_MANIFEST="bindings/r/src/rust/Cargo.toml"
if [ ! -f "${R_MANIFEST}" ]; then
    echo "skip: ${R_MANIFEST} not checked out"
elif ! tree=$(cargo tree --manifest-path "${R_MANIFEST}" -e normal --prefix none 2>&1); then
    echo "FAIL: cargo tree could not resolve ${R_MANIFEST}:"
    echo "${tree}" | tail -5
    fail=1
else
    hits=$(echo "${tree}" | grep -E "${r_forbidden}" | sort -u || true)
    if [ -n "${hits}" ]; then
        echo "FAIL: the R package's Rust workspace depends on: ${hits//$'\n'/, }"
        fail=1
    else
        echo "ok:   ${R_MANIFEST}"
    fi
fi

if [ "${fail}" -ne 0 ]; then
    echo "R/default-CLI isolation check FAILED"
    exit 1
fi
echo "R/default-CLI isolation check passed"
